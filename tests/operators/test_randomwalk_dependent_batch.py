# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Random walk batch handling for a space with a fast experiment, a provider, and its dependent."""

import uuid
from queue import Queue

import batching_test_experiments.experiments  # noqa: F401
import sqlalchemy

import ado.modules.operators.random_walk  # noqa: F401
from ado.core.discoveryspace.samplers import sample_random_entity_from_space
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.resource import OperationExitStateEnum
from ado.core.samplestore.sql import SQLSampleStore
from ado.modules.actuators.measurement_queue import MeasurementQueue
from ado.modules.operators.collections import explore
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
from ado.modules.operators.random_walk import (
    BaseSamplerConfiguration,
    EntitySubmissionTracker,
    RandomWalk,
    RandomWalkParameters,
)
from ado.schema.experiment import Experiment
from ado.schema.observed_property import ObservedPropertyValue
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.schema.result import InvalidMeasurementResult, ValidMeasurementResult


def test_run_waits_for_the_dependent_before_sampling_the_next_entity(
    dependent_batch_space: DiscoverySpace,
) -> None:
    """The second entity is submitted only after the first entity's dependent.

    ``batching_fast`` and ``batching_provider`` finish inside ``submit``. The
    walk handles the fast completion while the provider is still submitted and
    the dependent is not yet queued. With batch size 1 that completion must
    not sample the next entity.

    Args:
        dependent_batch_space: Space whose measurement space is fast, provider, and dependent.
    """

    random_walk_fn = explore.operators["random_walk"].function
    assert random_walk_fn is not None

    output = random_walk_fn(
        dependent_batch_space,
        parameters=RandomWalkParameters(
            samplerConfig=BaseSamplerConfiguration(
                samplerType="generator",
                mode="sequential",
            ),
            numberEntities=2,
            batchSize=1,
        ),
    )

    assert output.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
    sample_store = dependent_batch_space.sample_store
    assert isinstance(sample_store, SQLSampleStore)
    # Stored timestamps lose fractional seconds, so insertion order is the
    # submission order. These experiments finish inside submit.
    request_table = sample_store._request_table
    statement = (
        sqlalchemy.select(
            request_table.c.request_index,
            request_table.c.experiment_reference,
        )
        .where(request_table.c.operation_id == output.operation.identifier)
        .order_by(request_table.c.insert_id)
    )
    with sample_store.engine.connect() as connection:
        submitted = [
            (
                row.request_index,
                row.experiment_reference.removeprefix("custom_experiments."),
            )
            for row in connection.execute(statement)
        ]
    dependent_at = submitted.index((0, "batching_dependent"))
    next_entity_at = next(
        index for index, (entity_index, _) in enumerate(submitted) if entity_index == 1
    )
    assert dependent_at < next_entity_at


def test_processed_completions_keep_the_batch_slot_until_nothing_can_be_submitted(
    dependent_batch_space: DiscoverySpace,
) -> None:
    """A completed measurement holds its entity's slot while it leaves work to submit.

    A provider success queues the dependent, a failure with retries left queues
    the retry, and both hold the slot until submitted. A provider failure with
    no retries left frees the slot, as its dependent can no longer run.

    Args:
        dependent_batch_space: Space whose measurement space is fast, provider, and dependent.
    """

    measurement_space = dependent_batch_space.measurementSpace
    experiments = {
        experiment.identifier: experiment
        for experiment in measurement_space.experiments
    }
    fast = experiments["batching_fast"]
    provider = experiments["batching_provider"]
    dependent = experiments["batching_dependent"]

    actor_name = f"random-walk-test-{uuid.uuid4().hex[:8]}"
    discovery_space_manager = DiscoverySpaceManager.options(name=actor_name).remote(
        queue=MeasurementQueue(), space=dependent_batch_space
    )
    random_walk = RandomWalk(
        operationActorName=actor_name,
        namespace=None,
        discovery_space_manager=discovery_space_manager,
        actuators={},
        params={"maxRetries": 1},
    )
    tracker = EntitySubmissionTracker(measurement_space, batch_size=1)
    ready_queue: Queue = Queue()
    entities = [
        sample_random_entity_from_space(dependent_batch_space.entitySpace)
        for _ in range(2)
    ]

    def submit(entity_index: int, experiment: Experiment) -> None:
        """Record experiment as queued and then submitted for entity_index.

        Args:
            entity_index: Index of the entity.
            experiment: The experiment submitted.
        """
        tracker.mark_queued(entity_index, experiment.reference)
        tracker.mark_submitted(entity_index, experiment.reference, ["request"])

    def complete(
        entity_index: int, experiment: Experiment, succeeded: bool
    ) -> tuple[bool, list[str]]:
        """Process a completed request of experiment for entity_index.

        Args:
            entity_index: Index of the entity.
            experiment: The experiment of the request.
            succeeded: Whether the request succeeded, measuring 1, or failed.

        Returns:
            Whether the request counts as completed, and the identifiers of
            the experiments it placed on the ready queue.
        """
        entity = entities[entity_index]
        request = MeasurementRequest(
            operation_id="test",
            requestIndex=entity_index,
            experimentReference=experiment.reference,
            entities=[entity],
            status=(
                MeasurementRequestStateEnum.SUCCESS
                if succeeded
                else MeasurementRequestStateEnum.FAILED
            ),
            measurements=(
                (
                    ValidMeasurementResult(
                        entityIdentifier=entity.identifier,
                        measurements=[
                            ObservedPropertyValue(
                                value=1, property=experiment.observedProperties[0]
                            )
                        ],
                    )
                    if succeeded
                    else InvalidMeasurementResult(
                        entityIdentifier=entity.identifier,
                        experimentReference=experiment.reference,
                        reason="failed",
                    ),
                )
            ),
        )
        completed = random_walk._processCompletedMeasurement(
            request, measurement_space, ready_queue, tracker
        )
        queued = []
        while not ready_queue.empty():
            queued.append(ready_queue.get()["experimentReference"].experimentIdentifier)
        return completed, queued

    submit(0, fast)
    submit(0, provider)
    assert complete(0, provider, succeeded=True) == (True, [dependent.identifier])
    assert not tracker.has_free_batch_slot()
    submit(0, dependent)
    assert tracker.has_free_batch_slot()

    assert complete(0, fast, succeeded=False) == (False, [fast.identifier])
    assert not tracker.has_free_batch_slot()
    submit(0, fast)
    assert complete(0, fast, succeeded=False) == (True, [])
    assert tracker.has_free_batch_slot()

    submit(1, fast)
    submit(1, provider)
    assert complete(1, provider, succeeded=False) == (False, [provider.identifier])
    submit(1, provider)
    assert not tracker.has_free_batch_slot()
    assert complete(1, provider, succeeded=False) == (True, [])
    assert tracker.has_free_batch_slot()
