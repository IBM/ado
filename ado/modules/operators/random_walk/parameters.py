# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Parameters of the random_walk operator."""

import enum
from typing import Annotated, Literal

import pydantic

from ado.core.operation.config import (
    GenericOperatorParameters,
)
from ado.modules.operators.random_walk.sampler import (
    BaseSamplerConfiguration,
    SamplerConfig,
)
from ado.schema.entity import Entity
from ado.schema.measurementspace import MeasurementSpace


class FilterModeEnum(enum.Enum):
    noFilter = "noFilter"
    measured = "measured"
    unmeasured = "unmeasured"
    partial = "partial"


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
            "experiments then keep about batchSize times the number of experiments "
            "in the measurement space in flight. A dependent experiment blocked on "
            "an in-flight prerequisite keeps its entity's slot, so fewer experiments "
            "may be in flight until that prerequisite finishes.",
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
