# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Sampler configuration models for the random_walk operator."""

import enum
import typing
from typing import Annotated, Literal

import pydantic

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
from ado.modules.module import (
    ModuleConf,
    ModuleTypeEnum,
    load_module_class_or_function,
)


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

    @property
    def selects_existing_entities(self) -> bool:
        """Whether the sampler draws from entities already in the sample store.

        Returns:
            True if samplerType is "selector", False if it is "generator".
        """

        return self.samplerType == "selector"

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

    @property
    def selects_existing_entities(self) -> bool:
        """Whether the sampler draws from entities already in the sample store.

        Returns:
            False for every custom sampler configuration.
        """

        return False

    def sampler(self) -> BaseSampler | GroupSampler:

        cls = load_module_class_or_function(self.module)
        if self.parameters:
            sampler: BaseSampler | GroupSampler = cls(self.parameters)
        else:
            sampler: BaseSampler | GroupSampler = cls()

        return sampler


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
