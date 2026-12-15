# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""The random_walk explore operator."""

import asyncio
import logging
import typing
import uuid
from builtins import anext
from collections.abc import AsyncGenerator
from queue import Empty, Queue
from typing import Annotated

import pydantic
import ray

from ado.core.operation.config import (
    DiscoveryOperationEnum,
    OperatorMetadata,
)
from ado.modules.operators.base import Explore, measure_or_replay
from ado.modules.operators.collections import explore_operation
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
from ado.modules.operators.random_walk.entity_count import (
    resolve_number_entities_to_sample,
)
from ado.modules.operators.random_walk.parameters import RandomWalkParameters
from ado.modules.operators.random_walk.sampler import (
    BaseSamplerConfiguration,
    is_selector_sampler,
)
from ado.modules.operators.random_walk.submission_tracker import EntitySubmissionTracker
from ado.schema.entity import Entity
from ado.schema.measurementspace import MeasurementSpace
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.utilities.environment import enable_ray_actor_coverage
from ado.utilities.logging import configure_logging
from ado.utilities.support import prepare_dependent_experiment_input

if typing.TYPE_CHECKING:
    from ado.modules.actuators.base import ActuatorBase
    from ado.modules.actuators.measurement_queue import MeasurementQueue
    from ado.schema.entityspace import EntitySpaceRepresentation

import sys

if sys.stdout.isatty() or sys.stderr.isatty():
    ENTITY = "\033[95m"
    EXPERIMENT = "\033[95m"
    SUMMARY = "\033[1;97m"
    SUBMIT = "\033[96m"
    COMPLETE = "\033[92m"
    REQUEST = "\033[96m"
    MAXED = "\033[93m"
    FAILED = "\033[91m"
    RESET = "\033[0m"
else:
    ENTITY = ""
    EXPERIMENT = ""
    SUMMARY = ""
    SUBMIT = ""
    COMPLETE = ""
    REQUEST = ""
    RESET = ""
    MAXED = ""
    FAILED = ""


class RequestRetry(pydantic.BaseModel):
    measurementRequest: Annotated[
        MeasurementRequest, pydantic.Field(description="The request being retried")
    ]
    retries: Annotated[
        int, pydantic.Field(description="Number of times it has been retried")
    ] = 0
    finalStatus: Annotated[
        MeasurementRequestStateEnum | None,
        pydantic.Field(description="The final status"),
    ] = None

    def __str__(self) -> str:

        return (
            f"Request {self.measurementRequest.requestid}. Entity: {self.measurementRequest.entities[0]}. "
            f"Experiment: {self.measurementRequest.experimentReference}. "
            f"Retried: {self.retries} times. Final status: {self.finalStatus}"
        )


@explore_operation
class RandomWalk(Explore):
    """Performs a random walk through a set of known entities in a space

    Args:
        operationActorName: The name of the actor running the operation.
        namespace: The Ray namespace the operation runs in.
        discovery_space_manager: The manager of the discovery space to sample from.
        actuators: Mapping from actuator identifier to the actuator used to run experiments.
        params: The parameters of the random walk. If None, the defaults are used.
    """

    @classmethod
    def description(cls) -> str:

        return """RandomWalk provides capabilities for sampling points in an entity space and applying
            measurements to them via a variety of walk and sampling filters.

            Walk types supported include fully random or sequential grid (if supported by entity space)
            with or without entities grouping. Sampling filters allow skipping points in the space according
            to various criteria e.g. not-measured, measured."""

    def __init__(
        self,
        operationActorName: str,
        namespace: str,
        discovery_space_manager: DiscoverySpaceManager,
        actuators: dict[str, "ActuatorBase"],
        params: dict | None = None,
    ) -> None:

        enable_ray_actor_coverage("random_walk")
        configure_logging()

        self.runid = str(uuid.uuid4())[:6]
        self.params = (
            RandomWalkParameters(**params)
            if params is not None
            else RandomWalkParameters()
        )
        self.log = logging.getLogger("RandomWalk")

        self.criticalError = False

        self.update_queue = asyncio.queues.Queue()
        self._entitiesSampled = 0
        self._experimentsRequested = 0
        # Key is requestIndex, value is RequestRetry
        # IMPORTANT: We can map one request index/one retry as we know in RandomWalk
        # we only submit one entity per request -> we know only one MeasurementRequest will be created for each request
        # If this was not true we would need to use the entity id+requestIndex
        self._retriedExperimentRequests = {}  # type: dict[int, RequestRetry]

        super().__init__(
            operationActorName=operationActorName,
            namespace=namespace,
            discovery_space_manager=discovery_space_manager,
            actuators=actuators,
        )

    def onUpdate(self, measurementRequest: MeasurementRequest) -> None:

        self.update_queue.put_nowait(measurementRequest)

    def onCompleted(self) -> None:

        self.log.info("Completed")

    def onError(self, error: Exception) -> None:

        self.update_queue.put_nowait(error)

    async def run(self) -> None:
        """Sample entities and submit their experiments in batches.

        Submits independent experiments for an initial batch of ``batchSize``
        entities. Then waits for completions, queues dependents and retries, and
        samples another entity when the ready queue is empty and a batch slot is
        free. Leaves the loop when a critical error is received.

        Raises:
            Exception: Re-raised when the number of entities cannot be resolved,
                after unsubscribing from updates.
        """  # noqa: DOC503

        from ado.modules.operators.console_output import (
            RichConsoleProgressMessage,
        )

        self.log.debug(
            f"Starting random walk. Sampler config is: {self.params.samplerConfig}"
        )
        # noinspection PyUnresolvedReferences
        measurement_queue = await self.ds_manager.measurement_queue.remote()
        sampler = self.params.samplerConfig.sampler()
        self.log.debug(sampler)

        # noinspection PyUnresolvedReferences
        ds = await self.ds_manager.discoverySpace.remote()  # type: DiscoverySpace

        measurement_space = ds.measurementSpace
        entity_space: EntitySpaceRepresentation | None = ds.entitySpace

        #
        # Check and/or Determine numberOfEntities to sample
        #
        selects_existing_entities = is_selector_sampler(self.params.samplerConfig)
        try:
            matching_entity_count = None
            if selects_existing_entities:
                # noinspection PyUnresolvedReferences
                matching_entity_count = (
                    await self.ds_manager.numberOfMatchingEntitiesInSource.remote()
                )
            resolution = resolve_number_entities_to_sample(
                number_entities=self.params.numberEntities,
                sampler_config=self.params.samplerConfig,
                entity_space=entity_space,
                matching_entity_count=matching_entity_count,
                sample_store_entity_count=ds.sample_store.numberOfEntities,
                filter_mode=self.params.filter.filterMode,
            )
        except Exception:
            # noinspection PyUnresolvedReferences
            self.ds_manager.unsubscribeFromUpdates.remote(subscriberName=self.actorName)
            raise

        number_entities = resolution.count
        if resolution.source is not None:
            print(
                f"'all' specified for number of entities to sample. "
                f"This is {number_entities} entities - {resolution.source.value}"
            )

        iterator = await sampler.remoteEntityIterator(
            remoteDiscoverySpace=self.ds_manager, batchsize=1
        )

        print(
            f"Running random walk for {number_entities} iterations. Sampler is {self.params.samplerConfig}"
        )

        #
        # Continuous batching:
        #
        # Below we control so each experiment requested has only one entity

        #
        # STEP ONE: Send Initial Batch
        #

        console = ray.get_actor(name="RichConsoleQueue")
        console.put.remote(
            RichConsoleProgressMessage(
                id=self.operationIdentifier(),
                label=f"({self.operationIdentifier()}) 0/{number_entities}",
                progress=0,
            )
        )
        number_experiments = len(measurement_space.experiments)
        print(f"Submitting initial batch of size {self.params.batchSize} entities")
        print(
            f"There are {number_experiments} experiments in measurement space -"
            f" therefore there can be up to {self.params.batchSize * number_experiments} experiments running concurrently"
        )
        # Create batch
        submission_tracker = EntitySubmissionTracker(
            measurement_space=measurement_space, batch_size=self.params.batchSize
        )
        self._entitiesSampled = 0
        while self._entitiesSampled < self.params.batchSize:
            try:
                passedFilter = False
                while passedFilter is False:
                    entities = await anext(iterator)
                    # We know there is only one entity as we set batch_size = 1 for all iterators
                    passedFilter = self.params.filter.applyFilter(
                        entities[0], measurement_space
                    )
            except (StopAsyncIteration, StopIteration):
                self.log.debug(
                    "Iterator raised iteration error - No more entities to add to initial batch"
                )
                print(
                    "Continuous batching: INITIAL BATCH: No entities left to add to initial batch "
                )
                break
            else:
                # Submit independent experiments for the entities
                self.log.debug(
                    f"Initial batch. Entity {self._entitiesSampled} is {entities[0].identifier}"
                )
                independent_experiments = measurement_space.independentExperiments
                for experiment in independent_experiments:
                    experiment_identifiers = measure_or_replay(
                        requestIndex=self._entitiesSampled,
                        requesterid=self.operationIdentifier(),
                        experimentReference=experiment.reference,
                        entities=entities,
                        actuators=self.actuators,
                        measurement_queue=measurement_queue,
                        memoize=self.params.singleMeasurement,
                    )
                    submission_tracker.mark_submitted(
                        entity_index=self._entitiesSampled,
                        experiment_reference=experiment.reference,
                        request_ids=experiment_identifiers,
                    )
                    print(
                        f"Submitted experiment {EXPERIMENT}{experiment}{RESET} for {ENTITY}{entities[0].identifier}{RESET}. "
                        f"Request identifier: {REQUEST}{experiment_identifiers[0]}{RESET}",
                    )

                    # This is for the number of experiments submitted in total
                    self._experimentsRequested += len(experiment_identifiers)

                    if len(experiment_identifiers) == 0:
                        self.log.warning(
                            f"No experiments submitted by actuators for entities {[e.identifier for e in entities]}. "
                            f"Will not wait"
                        )
                        print(
                            f"No experiments submitted by actuators for entity {[e.identifier for e in entities]}. "
                            f"Will not wait"
                        )

                self._entitiesSampled += 1

            print(
                "Initial batch. "
                f"Total entities sampled {self._entitiesSampled}. "
                f"Experiments available per entity {len(independent_experiments)}. "
                f"Total experiment requests generated {self._experimentsRequested}. "
            )

        # STEP TWO: Continuous batching
        #
        # 2(a) wait for measurements to complete
        # 2(b) for each completion check does it allow a dependent calculation to start
        # 2(c) if it does launch it
        # 2(d) sample a new entity when the ready queue is empty and a batch slot is free
        # 2(e) check if all experiments launched have completed.

        completed_experiments = 0  # experiments which are considered finished
        # The number of requests that have finished - it may take more than one request
        # to complete an experiment depending on retries
        finished_requests = 0
        waiting_on_requests = self._experimentsRequested > 0
        continuous_batching_queue = Queue()
        while waiting_on_requests is True and not self.criticalError:
            print(
                f"\nContinuous batching: {SUMMARY}SUMMARY{RESET}. Entities sampled and submitted: {self._entitiesSampled}. "
                f"Experiments completed: {completed_experiments} "
                f"Waiting on {self._experimentsRequested - finished_requests} active requests. "
                f"There are {len(measurement_space.dependentExperiments)} dependent experiments"
            )

            # Wait for a finished measurement request or an error
            measurement_request = await self.update_queue.get()  # type: typing.Union[MeasurementRequest | Exception]
            if isinstance(measurement_request, Exception):
                self.criticalError = True
                self.log.critical(
                    f"Received information on critical error will exit: {measurement_request}"
                )
                continue  # break back to while condition so it will exit

            print(
                f"Continuous Batching: {COMPLETE}EXPERIMENT COMPLETION{RESET}. Received finished notification for experiment "
                f"in measurement request in group {measurement_request.requestIndex}: {REQUEST}%s{RESET}"
                % (measurement_request,)
            )
            #  Only process experiments we submitted.
            if measurement_request.operation_id == self.operationIdentifier():
                finished_requests += 1

                console.put.remote(
                    RichConsoleProgressMessage(
                        id=self.operationIdentifier(),
                        label=f"({self.operationIdentifier()}) {finished_requests}/{number_entities}",
                        progress=int(100 * finished_requests / number_entities),
                    )
                )

                # Process the finished measurement
                # If there are dependent experiments they will be added to the queue here
                # If the measurement is considered completed this will return True
                # otherwise if the measurement was resubmitted due to Failure this is not considered completed
                # and False will be returned
                completed = self._processCompletedMeasurement(
                    measurement_request,
                    measurement_space,
                    continuous_batching_queue,
                    submission_tracker,
                )
                completed_experiments += completed

                # Sample the next entity when nothing is ready to submit and the
                # batch can take another entity. An entity stays in the batch
                # while it still has an experiment that can be submitted,
                # including a dependent blocked on an in-flight prerequisite.
                ready_for_next_entity = (
                    continuous_batching_queue.empty()
                    and self._entitiesSampled < number_entities
                )
                if ready_for_next_entity and submission_tracker.has_free_batch_slot():
                    # If there are no more entities to sample this does nothing
                    # This can happen if it's not possible to sample the requested number of entities
                    # due to, for example, filters removing many Entities from consideration
                    await self._sampleEntityAndAddMeasurementsToQueue(
                        continuous_batching_queue,
                        iterator,
                        measurement_space,
                        submission_tracker,
                    )
                elif ready_for_next_entity:
                    entities_awaiting_submission = (
                        submission_tracker.entities_awaiting_submission_count()
                    )
                    if entities_awaiting_submission == 1:
                        holding = "1 entity still has experiments to submit."
                    else:
                        holding = (
                            f"{entities_awaiting_submission} entities still have "
                            "experiments to submit."
                        )
                    print(f"Continuous batching: {SUMMARY}HOLD BATCH{RESET}. {holding}")

                # Get the next experiment from the continuous batching queue and submit it
                # If there are no experiment to get this does nothing
                # This will update self._experimentsRequested
                await self._getAndSubmitMeasurement(
                    completed_experiments,
                    continuous_batching_queue,
                    measurement_queue,
                    submission_tracker,
                )

            waiting_on_requests = finished_requests < self._experimentsRequested

        if len(self._retriedExperimentRequests) > 0:
            print(
                f"Summary of {len(self._retriedExperimentRequests)} retried experiments"
            )
            for key in self._retriedExperimentRequests:
                print(f"Request {key}: {self._retriedExperimentRequests[key]}")

        if not self.criticalError:
            print("All entities submitted and measurement requests complete. Exiting")
        else:
            print(
                f"Encountered critical error after submitting {self._experimentsRequested} measurements requests. "
                f"Was notified that {finished_requests} measurements had completed before error."
            )
        # noinspection PyUnresolvedReferences
        self.ds_manager.unsubscribeFromUpdates.remote(subscriberName=self.actorName)

    def _processCompletedMeasurement(
        self,
        measurement_request: MeasurementRequest,
        measurement_space: MeasurementSpace,
        continuous_batching_queue: Queue,
        submission_tracker: EntitySubmissionTracker,
    ) -> bool:
        """Queue dependents or a retry for a finished measurement request.

        Records the experiment as finished in submission_tracker, with the
        dependents it queued, when it succeeded or exhausted its retries.
        Updates ``self._retriedExperimentRequests`` for the request index. A
        failure creates or updates the retry count and, when retries are
        exhausted, sets the final status to FAILED. A success of a retried
        request sets the final status to SUCCESS.

        Args:
            measurement_request: Measurement request that finished.
            measurement_space: Experiments that may depend on the finished request.
            continuous_batching_queue: Queue that receives ready experiments.
                Each item is a dict with keys ``entities``, ``experimentReference``,
                and ``requestIndex``.
            submission_tracker: Records queued and finished experiments.

        Returns:
            True when the experiment succeeded or retries are exhausted.
        """

        if measurement_request.status == MeasurementRequestStateEnum.SUCCESS:
            completed = True

            if measurement_request.requestIndex in self._retriedExperimentRequests:
                self._retriedExperimentRequests[
                    measurement_request.requestIndex
                ].finalStatus = MeasurementRequestStateEnum.SUCCESS

            for entity in measurement_request.entities:
                self.log.debug(
                    "%s"
                    % [
                        f"{v}"
                        for v in entity.propertyValuesFromExperimentReference(
                            measurement_request.experimentReference
                        )
                    ]
                )

            # If this experiment has dependent experiments add them to the queue
            prepared_inputs = (
                prepare_dependent_experiment_input(
                    measurement_request=measurement_request,
                    measurement_space=measurement_space,
                )
                if len(measurement_space.dependentExperiments) > 0
                else []
            )
            for prepared_input in prepared_inputs:
                continuous_batching_queue.put(prepared_input._asdict())

            submission_tracker.mark_finished(
                measurement_request.requestIndex,
                measurement_request.experimentReference,
                queued_dependent_experiments=[
                    prepared_input.experimentReference
                    for prepared_input in prepared_inputs
                ],
            )
        else:
            print(
                f"Continuous Batching: {FAILED}EXPERIMENT FAILURE{RESET}. Experiment request {REQUEST}{measurement_request.requestid}{RESET} "
                f"with measurement request index {measurement_request.requestIndex} failed"
            )

            if not self._retriedExperimentRequests.get(
                measurement_request.requestIndex
            ):
                self._retriedExperimentRequests[measurement_request.requestIndex] = (
                    RequestRetry(measurementRequest=measurement_request)
                )

            retry_tracker = self._retriedExperimentRequests[
                measurement_request.requestIndex
            ]

            if retry_tracker.retries == self.params.maxRetries:
                print(
                    f"Continuous Batching: {MAXED}EXPERIMENT RETRY{RESET}. Max retries {self.params.maxRetries} "
                    f"reached for request {REQUEST}{measurement_request.requestid}{RESET}"
                )
                retry_tracker.finalStatus = MeasurementRequestStateEnum.FAILED
                # It's completed as we are not trying again
                completed = True
                submission_tracker.mark_finished(
                    measurement_request.requestIndex,
                    measurement_request.experimentReference,
                    queued_dependent_experiments=[],
                )
            else:
                retry_tracker.retries += 1
                print(
                    f"Continuous Batching: {SUMMARY}EXPERIMENT COMPLETION{RESET}. Will retry request {REQUEST}{measurement_request.requestIndex}{RESET}."
                    f" Retry attempt {self._retriedExperimentRequests[measurement_request.requestIndex].retries} "
                    f"of {self.params.maxRetries}"
                )

                completed = False
                continuous_batching_queue.put(
                    {
                        "entities": measurement_request.entities,
                        "experimentReference": measurement_request.experimentReference,
                        "requestIndex": measurement_request.requestIndex,
                    }
                )
                submission_tracker.mark_queued(
                    measurement_request.requestIndex,
                    measurement_request.experimentReference,
                )

        return completed

    async def _getAndSubmitMeasurement(
        self,
        completedExperiments: int,
        continuousBatchingQueue: Queue,
        updateQueue: "MeasurementQueue",
        submission_tracker: EntitySubmissionTracker,
    ) -> None:
        """Submit the next ready experiment, or log that the queue is empty.

        Increments ``self._experimentsRequested`` by the number of measurement
        requests created.

        Args:
            completedExperiments: Number of experiments already considered finished.
            continuousBatchingQueue: Queue of experiments ready to submit. Each
                item is a dict with keys ``entities``, ``experimentReference``,
                and ``requestIndex``.
            updateQueue: Queue passed to the actuator for measurement updates.
            submission_tracker: Records the submission, and a finish when the
                actuator creates no measurement request.
        """

        try:
            next_experiment_and_entity = continuousBatchingQueue.get(block=False)
        except Empty:
            print(
                f"Continuous batching: {SUMMARY}GET EXPERIMENT{RESET}. No new experiments in queue. "
                f"Requests made: {self._experimentsRequested}. Experiments Completed: {completedExperiments}"
            )
        else:
            experiment_reference = next_experiment_and_entity["experimentReference"]
            entities = next_experiment_and_entity["entities"]
            request_index = next_experiment_and_entity["requestIndex"]

            experiment_identifiers = measure_or_replay(
                requestIndex=request_index,
                requesterid=self.operationIdentifier(),
                experimentReference=experiment_reference,
                entities=entities,
                actuators=self.actuators,
                measurement_queue=updateQueue,
                memoize=self.params.singleMeasurement,
            )
            submission_tracker.mark_submitted(
                entity_index=request_index,
                experiment_reference=experiment_reference,
                request_ids=experiment_identifiers,
            )
            print(
                f"Continuous batching: {SUBMIT}SUBMIT EXPERIMENT{RESET}. Submitted experiment {EXPERIMENT}{experiment_reference}{RESET} "
                f"for {ENTITY}{entities[0].identifier}{RESET}. "
                f"Request identifier: {REQUEST}{experiment_identifiers[0]}{RESET}"
            )

            self._experimentsRequested += len(experiment_identifiers)

    async def _sampleEntityAndAddMeasurementsToQueue(
        self,
        continuousBatchingQueue: Queue,
        iterator: AsyncGenerator[list[Entity], None],
        measurementSpace: MeasurementSpace,
        submission_tracker: EntitySubmissionTracker,
    ) -> list[Entity]:
        """Sample one entity and queue its independent experiments.

        If the sampler is exhausted, return an empty list and leave the queue
        unchanged. Increments ``_entitiesSampled`` by the number of entities
        sampled.

        Args:
            continuousBatchingQueue: Queue that receives the independent
                experiments. Each item is a dict with keys ``entities``,
                ``experimentReference``, and ``requestIndex``.
            iterator: Iterator that yields lists of entities.
            measurementSpace: Measurement space whose independent experiments
                are queued.
            submission_tracker: Records each experiment placed on the queue.

        Returns:
            The sampled entity in a one-item list, or an empty list when none
            remain.
        """
        try:
            passedFilter = False
            while passedFilter is False:
                entities = await anext(iterator)
                # We know there is only one entity as we set batch_size = 1 for all iterators
                passedFilter = self.params.filter.applyFilter(
                    entities[0], measurementSpace=measurementSpace
                )
        except (StopAsyncIteration, StopIteration):
            self.log.debug("No entities remaining - iterator raised StopIteration")
            entities = []
        else:
            # We know the batch size is one hence the 0
            self.log.debug(
                f"Continuous batching: {SUMMARY}ADD EXPERIMENT{RESET}. "
                f"Next entity (index {self._entitiesSampled}) is {ENTITY}{entities[0].identifier}{RESET}"
            )
            independent_experiments = measurementSpace.independentExperiments
            for experiment in independent_experiments:
                self.log.debug(
                    f"Continuous batching: {SUMMARY}ADD EXPERIMENT{RESET}. adding experiment {experiment} "
                    f"for {ENTITY}{entities[0].identifier}{RESET} to queue"
                )
                continuousBatchingQueue.put(
                    {
                        "entities": entities,
                        "experimentReference": experiment.reference,
                        "requestIndex": self._entitiesSampled,
                    }
                )
                submission_tracker.mark_queued(
                    self._entitiesSampled, experiment.reference
                )

        self._entitiesSampled += len(entities)

        return entities

    def numberEntitiesSampled(self) -> int:

        return self._entitiesSampled

    def numberMeasurementsRequested(self) -> int:

        return self._experimentsRequested

    def operationIdentifier(self) -> str:

        return f"{self.__class__.operator_metadata().operatorIdentifier}-{self.runid}"

    @classmethod
    def operator_metadata(cls) -> OperatorMetadata:
        """Returns operator metadata for the random_walk explore operator.

        Returns:
            The metadata for the random_walk explore operator.
        """
        samplerConfig = BaseSamplerConfiguration(samplerType="generator")
        return OperatorMetadata(
            name="random_walk",
            version="2.1.0",
            description=cls.description(),
            configuration_model=RandomWalkParameters,
            example_configuration=RandomWalkParameters(samplerConfig=samplerConfig),
            type=DiscoveryOperationEnum.EXPLORE,
        )
