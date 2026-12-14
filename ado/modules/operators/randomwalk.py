# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import asyncio
import enum
import logging
import typing
import uuid
from builtins import anext
from collections.abc import AsyncGenerator
from queue import Empty, Queue
from typing import Annotated, Literal

import pydantic
import ray

from ado.core.discoveryspace.group_samplers import (
    ExplicitEntitySpaceGroupedGridSampleGenerator,
    RandomGroupSampleSelector,
    SequentialGroupSampleSelector,
)
from ado.core.discoveryspace.samplers import (
    BaseSampler,
    ExplicitEntitySpaceGridSampleGenerator,
    GroupSampler,
    RandomSampleSelector,
    SamplerTypeEnum,
    SequentialSampleSelector,
    WalkModeEnum,
)
from ado.core.operation.config import (
    DiscoveryOperationEnum,
    GenericOperatorParameters,
    OperatorMetadata,
)
from ado.modules.module import (
    ModuleConf,
    ModuleTypeEnum,
    load_module_class_or_function,
)
from ado.modules.operators.base import Explore, measure_or_replay
from ado.modules.operators.collections import explore_operation
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
from ado.schema.entity import Entity
from ado.schema.entityspace import EntitySpaceRepresentation
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpace
from ado.schema.reference import ExperimentReference
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.utilities.environment import enable_ray_actor_coverage
from ado.utilities.logging import configure_logging
from ado.utilities.support import prepare_dependent_experiment_input

if typing.TYPE_CHECKING:
    from ado.modules.actuators.base import ActuatorBase
    from ado.modules.actuators.measurement_queue import MeasurementQueue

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


class FilterModeEnum(enum.Enum):
    noFilter = "noFilter"
    measured = "measured"
    unmeasured = "unmeasured"
    partial = "partial"


class CombinedWalkModeEnum(enum.Enum):
    """Enum for flat and grouped walk variants

    It allows specifying the combination in one field rather than having to use two fields

    Attributes:
        RANDOM: Random walk over individual entities.
        SEQUENTIAL: Sequential walk over individual entities.
        RANDOMGROUPED: Random walk over groups of entities.
        SEQUENTIALGROUPED: Sequential walk over groups of entities.
    """

    RANDOM = "random"
    SEQUENTIAL = "sequential"
    RANDOMGROUPED = "randomgrouped"
    SEQUENTIALGROUPED = "sequentialgrouped"


class EntityFilter(pydantic.BaseModel):
    filterMode: Annotated[
        FilterModeEnum, pydantic.Field(description="Filtering mode for entities")
    ] = FilterModeEnum.noFilter

    def applyFilter(
        self,
        entity: Entity,
        measurementSpace: MeasurementSpace,
    ) -> bool:

        retval = True
        if self.filterMode != FilterModeEnum.noFilter:
            measurement_count = measurementSpace.numberExperimentsApplied(entity)
            if self.filterMode == FilterModeEnum.measured:
                # Check if all experiments in measurement space have values for entity
                retval = measurement_count == len(measurementSpace.experiments)
            elif self.filterMode == FilterModeEnum.partial:
                # Check if more than one but less than all measurements
                retval = 0 < measurement_count < len(measurementSpace.experiments)
            elif self.filterMode == FilterModeEnum.unmeasured:
                retval = measurement_count == 0

        return retval


class BaseSamplerConfiguration(pydantic.BaseModel):
    """Allows specifying basic sampling options for a RandomWalk"""  # noqa: DOC601, DOC603

    samplerType: Annotated[
        Literal["selector", "generator"],
        pydantic.Field(
            description="The type of sampler to use. A generator generates entities based on the entityspace, "
            "selectors select from existing entities",
        ),
    ] = "selector"
    mode: Annotated[
        Literal["random", "sequential", "randomgrouped", "sequentialgrouped", "custom"],
        pydantic.Field(
            description="How the walk should be performed: random, sequential, groupedrandom or groupedsequential",
        ),
    ] = "random"
    grouping: Annotated[
        list[str],
        pydantic.Field(
            default_factory=list,
            description="List of variable names that need to be grouped together",
        ),
    ]
    model_config = pydantic.ConfigDict(extra="forbid")

    @pydantic.field_validator("grouping")
    def validate_mode_and_grouping(
        cls, grouping: list[str], values: "pydantic.FieldValidationInfo"
    ) -> list[str]:

        if (
            values.data.get("mode")
            in {
                CombinedWalkModeEnum.RANDOMGROUPED,
                CombinedWalkModeEnum.SEQUENTIALGROUPED,
            }
            and len(grouping) == 0
        ):
            raise ValueError(
                f"grouping {grouping} has to contain some names for the grouping "
                f"mode {values.data.get('mode')}"
            )

        return grouping

    @pydantic.field_validator("samplerType")
    def validate_sample_type(cls, samplerType: str) -> str:

        try:
            SamplerTypeEnum(samplerType)
        except ValueError as error:
            raise ValueError(
                f"Unknown sampler type  {samplerType}. "
                f"Known sampler types {[item.value for item in SamplerTypeEnum]}"
            ) from error

        return samplerType

    @pydantic.field_validator("mode")
    def validate_mode(cls, mode: str) -> str:

        try:
            CombinedWalkModeEnum(mode)
        except ValueError as error:
            raise ValueError(
                f"Unknown walk mode {mode}. Known modes {[item.value for item in CombinedWalkModeEnum]}"
            ) from error

        return mode

    def sampler_type_to_enum(self) -> SamplerTypeEnum:

        return SamplerTypeEnum(self.samplerType)

    def mode_to_enum(self) -> CombinedWalkModeEnum:

        return CombinedWalkModeEnum(self.mode)

    def sampler(self) -> BaseSampler | GroupSampler:

        match self.sampler_type_to_enum():
            case SamplerTypeEnum.SELECTOR:
                match self.mode_to_enum():
                    case CombinedWalkModeEnum.RANDOM:
                        sampler = RandomSampleSelector()
                    case CombinedWalkModeEnum.SEQUENTIAL:
                        sampler = SequentialSampleSelector()
                    case CombinedWalkModeEnum.RANDOMGROUPED:
                        sampler = RandomGroupSampleSelector(group=self.grouping)
                    case CombinedWalkModeEnum.SEQUENTIALGROUPED:
                        sampler = SequentialGroupSampleSelector(group=self.grouping)
                    case _:
                        # this can never happen, as we are validating this above
                        pass

            case SamplerTypeEnum.GENERATOR:
                match self.mode_to_enum():
                    case CombinedWalkModeEnum.RANDOMGROUPED:
                        sampler = ExplicitEntitySpaceGroupedGridSampleGenerator(
                            mode=WalkModeEnum.RANDOM, group=self.grouping
                        )
                    case CombinedWalkModeEnum.SEQUENTIALGROUPED:
                        sampler = ExplicitEntitySpaceGroupedGridSampleGenerator(
                            mode=WalkModeEnum.SEQUENTIAL, group=self.grouping
                        )
                    case CombinedWalkModeEnum.RANDOM:
                        sampler = ExplicitEntitySpaceGridSampleGenerator(
                            mode=WalkModeEnum.RANDOM
                        )
                    case CombinedWalkModeEnum.SEQUENTIAL:
                        sampler = ExplicitEntitySpaceGridSampleGenerator(
                            mode=WalkModeEnum.SEQUENTIAL
                        )
                    case _:
                        # this can never happen, as we are validating this above
                        pass
            case _:
                # this can never happen, as we are validating this above
                pass

        if not sampler:
            raise ValueError(
                f"Could not identify sampler matching {self.sampler} and mode, {self.mode}"
            )

        return sampler

    def __str__(self) -> str:

        s = f"sampler: {self.samplerType} walk mode: {self.mode}."
        if self.grouping:
            s += f" grouping: {self.grouping}"

        return s


class SamplerModuleConf(ModuleConf):
    moduleType: ModuleTypeEnum = ModuleTypeEnum.SAMPLER
    model_config = pydantic.ConfigDict(extra="forbid")


class CustomSamplerConfiguration(pydantic.BaseModel):
    """Allows using arbitrary samplers"""  # noqa: DOC601, DOC603

    module: Annotated[
        SamplerModuleConf,
        pydantic.Field(description="Describes the sampling class to use"),
    ]
    parameters: Annotated[
        pydantic.SerializeAsAny[typing.Any | None],
        pydantic.Field(description="Parameters for the sampler if any"),
    ] = None
    model_config = pydantic.ConfigDict(extra="forbid")

    def __str__(self) -> str:

        return f"custom sampler class: {self.module}. parameters: {self.parameters}"

    @pydantic.field_validator("module")
    def validate_sampler_exists(cls, module: ModuleConf) -> ModuleConf:

        if not load_module_class_or_function(module):
            raise ValueError(f"Unable to find custom sampler {module}")

        return module

    @pydantic.model_validator(mode="after")
    def validate_parameters(self) -> "CustomSamplerConfiguration":

        cls = load_module_class_or_function(self.module)
        if cls.parameters_model():
            self.parameters = cls.parameters_model().model_validate(self.parameters)
        else:
            raise ValueError(
                f"Parameters specified for {self.module} but this sampler does not have a parameter model"
            )

        return self

    def sampler(self) -> BaseSampler | GroupSampler:

        cls = load_module_class_or_function(self.module)
        if self.parameters:
            sampler: BaseSampler | GroupSampler = cls(self.parameters)
        else:
            sampler: BaseSampler | GroupSampler = cls()

        return sampler


def _is_selector_sampler(
    sampler_config: BaseSamplerConfiguration | CustomSamplerConfiguration,
) -> bool:
    """Return whether the sampler draws existing matching entities.

    Args:
        sampler_config: The sampler configuration to check.

    Returns:
        True if the sampler is a selector sampler, False otherwise.
    """

    return (
        isinstance(sampler_config, BaseSamplerConfiguration)
        and sampler_config.samplerType == "selector"
    )


class AllCountSource(enum.Enum):
    """Describes what value was used when ``all`` was requested for number of entities.

    Attributes:
        MATCHING_ENTITIES: The number of matching entities in the sample store was used.
        ENTITY_SPACE: The size of the entity space was used.
        SAMPLE_STORE: The number of entities in the sample store was used.
    """

    MATCHING_ENTITIES = "the number of matching entities in the sample store"
    ENTITY_SPACE = "the size of the entity space"
    SAMPLE_STORE = "the number of entities in the sample store"


class NumberEntitiesResolution(typing.NamedTuple):
    """Number of entities a walk will try to sample, and where an ``all`` count came from.

    Attributes:
        count: The number of entities the walk will try to sample.
        source: What the count was derived from if ``all`` was requested, otherwise None.
    """

    count: int
    source: AllCountSource | None


def resolve_number_entities_to_sample(
    number_entities: int | Literal["all"],
    sampler_config: BaseSamplerConfiguration | CustomSamplerConfiguration,
    entity_space: EntitySpaceRepresentation | None,
    matching_entity_count: int | None,
    sample_store_entity_count: int,
    filter_mode: FilterModeEnum,
) -> NumberEntitiesResolution:
    """Resolve the number of entities a walk will try to sample.

    Args:
        number_entities: Requested count, or ``all``.
        sampler_config: Sampler configuration for the walk.
        entity_space: Entity space of the discovery space, if one is defined.
        matching_entity_count: Number of sample-store entities that match the
            space. Required for a selector. ``None`` for other samplers.
        sample_store_entity_count: Number of entities in the sample store.
        filter_mode: Filter applied to sampled entities.

    Returns:
        The number of entities to sample. ``source`` describes where an ``all``
        count came from, and is ``None`` when a numeric count was requested.

    Raises:
        ValueError: If ``all`` cannot be resolved, a selector is missing
            ``matching_entity_count``, or the requested count exceeds the entity
            space size or, for an unfiltered selector, the number of matching
            entities.
    """

    if _is_selector_sampler(sampler_config) and matching_entity_count is None:
        raise ValueError("matching_entity_count is required for a selector sampler.")

    # matching_entity_count is guaranteed non-None for selectors at this point;
    # for non-selectors it is unused, so 0 is a safe sentinel.
    effective_matching = (
        matching_entity_count if matching_entity_count is not None else 0
    )

    if number_entities == "all":
        if _is_selector_sampler(sampler_config):
            resolved, source = effective_matching, AllCountSource.MATCHING_ENTITIES
        elif entity_space is None:
            resolved, source = sample_store_entity_count, AllCountSource.SAMPLE_STORE
        elif not entity_space.isDiscreteSpace:
            raise ValueError(
                "Cannot specify 'all' for number of entities to sample "
                "for a non-discrete space."
            )
        else:
            try:
                resolved = entity_space.size
            except AttributeError as error:
                raise ValueError(
                    "Cannot specify 'all' for number of entities to sample "
                    "for a space with unbounded dimensions."
                ) from error
            source = AllCountSource.ENTITY_SPACE
    else:
        resolved, source = number_entities, None

    if entity_space is not None and entity_space.isDiscreteSpace:
        try:
            size = entity_space.size
        except AttributeError:
            size = None  # unbounded discrete space — no upper-bound check
        if size is not None and size < resolved:
            raise ValueError(
                f"Requested number of entities to sample ({resolved}) is greater than "
                f"{AllCountSource.ENTITY_SPACE.value} ({size}). "
                f"Use 'all' to sample every entity."
            )
    elif entity_space is None and sample_store_entity_count < resolved:
        raise ValueError(
            f"Requested number of entities to sample ({resolved}) is greater than "
            f"{AllCountSource.SAMPLE_STORE.value} ({sample_store_entity_count}). "
            f"Use 'all' to sample every entity."
        )

    if (
        _is_selector_sampler(sampler_config)
        and filter_mode == FilterModeEnum.noFilter
        and effective_matching < resolved
    ):
        raise ValueError(
            f"Requested number of entities to sample ({resolved}) is greater than "
            f"{AllCountSource.MATCHING_ENTITIES.value} ({effective_matching}). "
            f"Use 'all' to sample every matching entity, or set a filter."
        )

    return NumberEntitiesResolution(count=resolved, source=source)


def sampler_type_discriminator(sampler_config: typing.Any) -> str:  # noqa: ANN401

    if isinstance(sampler_config, CustomSamplerConfiguration):
        return "Custom"
    if isinstance(sampler_config, BaseSamplerConfiguration):
        return "Base"
    if isinstance(sampler_config, dict):
        return "Custom" if sampler_config.get("module") else "Base"

    raise ValueError(
        f"Unable to determine sampler type for sampler config: {sampler_config}"
    )


SamplerConfig = Annotated[
    Annotated[BaseSamplerConfiguration, pydantic.Tag("Base")]
    | Annotated[CustomSamplerConfiguration, pydantic.Tag("Custom")],
    pydantic.Discriminator(sampler_type_discriminator),
]


class RandomWalkParameters(GenericOperatorParameters):
    samplerConfig: Annotated[
        SamplerConfig,
        pydantic.Field(
            default_factory=BaseSamplerConfiguration,
            description="Defines the sampler to use",
        ),
    ]
    numberEntities: Annotated[
        int | Literal["all"],
        pydantic.Field(
            description="The number of entities to sample (unfiltered), or the maximum "
            "number of entities to sample (filtered). Can also be 'all'. "
            "For a selector, 'all' is the number of matching entities in the samplestore. "
            "For a generator, 'all' is the size of a finite entity space. "
            "A finite entity space raises an error if this value is greater than its size. "
            "A selector with no filter raises an error if this value is greater than "
            "the number of matching entities.",
        ),
    ] = 1
    batchSize: Annotated[
        int,
        pydantic.Field(
            description="Maximum number of sampled entities that may still have an "
            "experiment waiting to be submitted. A new entity is sampled only when "
            "one of those entities has every remaining experiment submitted or "
            "unable to run because a prerequisite finished in failure. Independent "
            "experiments then keep about this many times the number of experiments "
            "in flight. A dependent experiment blocked on an in-flight prerequisite "
            "keeps its entity's slot, so fewer experiments may be in flight until "
            "that prerequisite finishes.",
        ),
    ] = 1
    singleMeasurement: Annotated[
        bool,
        pydantic.Field(
            description="If True reuse existing measurements for an experiment",
        ),
    ] = True
    maxRetries: Annotated[
        int,
        pydantic.Field(description="The number of times to retry failed measurements"),
    ] = 0
    filter: Annotated[
        EntityFilter,
        pydantic.Field(
            description="Filter for entities. Only entities matching filter are considered "
            "sampled and sent for measurement. Default is noFilter",
        ),
    ] = EntityFilter()

    model_config = pydantic.ConfigDict(extra="forbid")

    @pydantic.field_validator("batchSize")
    def validate_runtime_config(
        cls, value: int, values: "pydantic.FieldValidationInfo"
    ) -> int:

        if (
            values.data.get("numberEntities") != "all"
            and values.data.get("numberEntities") < value
        ):
            raise ValueError(
                f"Number of entities to sample {values.data.get('numberEntities')} "
                f"cannot be less than batch size {value}"
            )

        return value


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


class EntitySubmissionTracker:
    """Tracks which entities form the current batch.

    The tracker is created with the measurement space whose experiments are
    applied to each sampled entity, and the maximum number of entities in the
    batch. Callers identify each sampled entity by an index.

    Each experiment to be applied to an entity is unqueued, queued, submitted,
    or finished. An experiment is unqueued until it is reported with
    ``mark_queued``, ``mark_submitted``, or ``mark_finished``. A finished
    experiment will not be submitted again. ``mark_finished`` also records the
    dependent experiments that were queued because the experiment finished, and
    ``mark_queued`` returns a submitted experiment to queued.

    An unqueued experiment is abandoned when it depends on other experiments
    and each of them has either finished without listing it in
    ``queued_dependent_experiments``, or is itself abandoned. For example, if
    C needs B and B needs A, and A finishes without listing B, then B and C
    are both abandoned.

    An entity is in the batch while it has an experiment that is queued, or
    unqueued and not abandoned.

    ``entities_awaiting_submission_count`` returns the number of entities in
    the batch and ``has_free_batch_slot`` returns whether it is smaller than
    the batch size.

    Args:
        measurement_space: Experiments applied to each sampled entity.
        batch_size: Maximum number of entities in the batch.
    """

    def __init__(self, measurement_space: MeasurementSpace, batch_size: int) -> None:
        self._measurement_space = measurement_space
        self._batch_size = batch_size
        self._submitted: dict[int, set[ExperimentReference]] = {}
        self._finished: dict[int, set[ExperimentReference]] = {}
        self._queued: dict[int, set[ExperimentReference]] = {}
        self._awaiting_submission: dict[int, bool] = {}
        self._dirty: set[int] = set()

    def mark_queued(
        self, entity_index: int, experiment_reference: ExperimentReference
    ) -> None:
        """Record that an experiment for entity_index has been queued.

        If the experiment was previously recorded as being submitted
        it is moved back to queued state.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment placed on the queue.
        """

        self._start_tracking_entity(entity_index)
        self._queued[entity_index].add(experiment_reference)
        self._submitted[entity_index].discard(experiment_reference)
        self._dirty.add(entity_index)

    def _note_submitted(
        self, entity_index: int, experiment_reference: ExperimentReference
    ) -> None:
        """Record that an experiment for entity_entity was submitted for execution.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment that was submitted.
        """

        self._start_tracking_entity(entity_index)
        self._submitted[entity_index].add(experiment_reference)
        self._queued[entity_index].discard(experiment_reference)
        self._dirty.add(entity_index)

    def mark_finished(
        self,
        entity_index: int,
        experiment_reference: ExperimentReference,
        queued_dependent_experiments: list[ExperimentReference],
    ) -> None:
        """Record that an experiment for entity_index has finished.

        Each experiment in queued_dependent_experiments is recorded as queued
        for entity_index, as with ``mark_queued``.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment that succeeded, exhausted retries, or
                created no measurement request.
            queued_dependent_experiments: Dependent experiments queued because
                experiment_reference finished.
        """

        self._start_tracking_entity(entity_index)
        self._finished[entity_index].add(experiment_reference)
        for dependent_reference in queued_dependent_experiments:
            self.mark_queued(entity_index, dependent_reference)
        self._dirty.add(entity_index)

    def mark_submitted(
        self,
        entity_index: int,
        experiment_reference: ExperimentReference,
        request_ids: list[str],
    ) -> None:
        """Record an experiment for entity_index has been submitted for execution.

        If the submission has no request_id it is assumed the experiment failed at
        submission time and it is also marked as finished with no queued
        dependent experiments.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment passed to the actuator.
            request_ids: Identifiers of the measurement requests that were created.
        """

        self._note_submitted(entity_index, experiment_reference)
        if len(request_ids) == 0:
            self.mark_finished(
                entity_index, experiment_reference, queued_dependent_experiments=[]
            )

    def entities_awaiting_submission_count(self) -> int:
        """Return how many tracked entities are in the batch.

        Recomputes that status only for entities whose queued, submitted, or
        finished experiments changed since the last count.

        Returns:
            The number of entities with an experiment that is queued, or
            unqueued and not abandoned.
        """

        for entity_index in self._dirty:
            submitted = self._submitted[entity_index]
            queued = self._queued[entity_index]
            awaiting_submission = False
            for experiment in self._measurement_space.experiments:
                if experiment.reference in submitted:
                    continue
                if experiment.reference in queued or not self._is_abandoned(
                    entity_index, experiment
                ):
                    awaiting_submission = True
                    break
            self._awaiting_submission[entity_index] = awaiting_submission
        self._dirty.clear()
        return sum(self._awaiting_submission.values())

    def has_free_batch_slot(self) -> bool:
        """Return whether the batch can take another entity.

        Returns:
            True when fewer entities than the batch size are in the batch.
        """

        return self.entities_awaiting_submission_count() < self._batch_size

    def _start_tracking_entity(self, entity_index: int) -> None:
        """Start tracking an entity.

        The first call creates the queued, submitted, and finished sets for
        entity_index. Later calls keep those sets.

        Args:
            entity_index: Index of the sampled entity.
        """

        self._submitted.setdefault(entity_index, set())
        self._finished.setdefault(entity_index, set())
        self._queued.setdefault(entity_index, set())

    def _is_abandoned(
        self,
        entity_index: int,
        experiment: Experiment,
        seen: frozenset[ExperimentReference] | None = None,
    ) -> bool:
        """Return whether an unqueued experiment is abandoned for entity_index.

        Args:
            entity_index: Index of the sampled entity.
            experiment: Experiment that is not queued or submitted.
            seen: Experiments already being resolved.

        Returns:
            True when experiment depends on other experiments and each of them
            has either finished without listing it in
            ``queued_dependent_experiments``, or is itself abandoned.
        """

        if seen is None:
            seen = frozenset()
        if experiment.reference in seen:
            return True

        required_references = experiment.references_of_required_input_experiments
        if len(required_references) == 0:
            return False

        visiting = seen | {experiment.reference}
        finished = self._finished[entity_index]
        submitted = self._submitted[entity_index]
        queued = self._queued[entity_index]
        for required_reference in required_references:
            providers = [
                candidate
                for candidate in self._measurement_space.experiments
                if candidate.actuatorIdentifier == required_reference.actuatorIdentifier
                and candidate.identifier == required_reference.experimentIdentifier
            ]
            for provider in providers:
                if provider.reference in finished:
                    continue
                if (
                    provider.reference in submitted
                    or provider.reference in queued
                    or not self._is_abandoned(entity_index, provider, visiting)
                ):
                    return False
        return True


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
        selects_existing_entities = _is_selector_sampler(self.params.samplerConfig)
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
