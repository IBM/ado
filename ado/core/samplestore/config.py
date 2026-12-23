# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import typing
from typing import Annotated

import pydantic
from pydantic import ConfigDict

import ado.utilities.location
from ado.core.metadata import ConfigurationMetadata
from ado.core.samplestore.registry import (
    AmbiguousSampleStoreError,
    SampleStoreRegistry,
    UnknownSampleStoreError,
)
from ado.modules.module import ModuleTypeEnum
from ado.utilities.pydantic import Defaultable

if typing.TYPE_CHECKING:
    from ado.utilities.location import (
        SQLiteStoreConfiguration,
        SQLStoreConfiguration,
    )

_LEGACY_SAMPLE_STORE_MODULE_KEYS = (
    "moduleName",
    "modulePath",
    "moduleFunction",
)

_SAMPLE_STORE_MIGRATION_URL = (
    "https://ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/"
    "#removed-samplestore-modulename-and-modulepath"
)


class SampleStoreModuleConf(pydantic.BaseModel):
    """Identifies a SampleStore class registered with ado."""  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")

    moduleType: Annotated[ModuleTypeEnum, pydantic.Field()] = (
        ModuleTypeEnum.SAMPLE_STORE
    )
    moduleClass: Annotated[
        Defaultable[str],
        pydantic.Field(
            description="The class name of a registered SampleStore. Built-in "
            "names are SQLSampleStore and CSVSampleStore; installed plugins "
            "may register additional names."
        ),
    ] = "SQLSampleStore"

    @pydantic.model_validator(mode="before")
    @classmethod
    def upgrade_legacy_module_format(cls, data: object) -> object:
        """Upgrade or reject the legacy ``moduleName``/``modulePath`` format.

        Legacy fields are removed when ``moduleClass`` resolves to a registered
        sample store, and a deprecation callout is printed. If the class is
        unknown or claimed by multiple classes, the fields are rejected with
        the same callout.

        Args:
            data: The raw input data for the model.

        Returns:
            The input data without the legacy fields when they can be
            auto-upgraded, otherwise the input unchanged.

        Raises:
            ValueError: If legacy fields are present and ``moduleClass`` does
                not resolve to a single registered sample store.
        """
        if not isinstance(data, dict):
            return data

        legacy_keys = [key for key in _LEGACY_SAMPLE_STORE_MODULE_KEYS if key in data]
        if not legacy_keys:
            return data

        from ado.core.resources import (
            CoreResourceKinds,
            warn_deprecated_resource_model_in_use,
        )

        module_class = data.get("moduleClass") or "SQLSampleStore"
        try:
            SampleStoreRegistry.global_registry().sample_store_for_name(module_class)
        except (UnknownSampleStoreError, AmbiguousSampleStoreError):
            resolves = False
        else:
            resolves = True

        warn_deprecated_resource_model_in_use(
            affected_resource=CoreResourceKinds.SAMPLESTORE,
            deprecated_from_ado_version="2.0.0",
            removed_from_ado_version="3.0.0",
            deprecated_fields=legacy_keys,
            latest_format_documentation_url=_SAMPLE_STORE_MIGRATION_URL,
            auto_upgraded=resolves,
        )

        if not resolves:
            raise ValueError(
                f"SampleStore 'module' fields {legacy_keys} are no longer "
                f"supported. The moduleClass {module_class!r} must be registered by "
                "exactly one class; install the plugin that provides it or use "
                "a built-in sample store."
            )

        return {key: value for key, value in data.items() if key not in legacy_keys}

    @pydantic.model_validator(mode="after")
    def validate_module_class_is_registered(self) -> "SampleStoreModuleConf":
        """Validate that ``moduleClass`` is registered by exactly one class.

        An unknown class name raises :class:`UnknownSampleStoreError`; a name
        claimed by multiple plugin classes raises
        :class:`AmbiguousSampleStoreError`.

        Returns:
            The validated instance.
        """
        SampleStoreRegistry.global_registry().sample_store_for_name(self.moduleClass)
        return self


class SampleStoreSpecification(pydantic.BaseModel):
    """Model representing a SampleStore"""  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")

    module: Annotated[
        SampleStoreModuleConf,
        pydantic.Field(description="The SampleStore class to use"),
    ]
    parameters: Annotated[
        dict,
        pydantic.Field(
            default_factory=dict,
            description="SampleStore specific parameters that configure its behaviour ",
        ),
    ]

    # Note: type is Any as using ResourceLocation causes the serialisation
    # to use ResourceLocation for some reason (pydantic 2.8)
    storageLocation: Annotated[
        typing.Any | None,
        pydantic.Field(
            description="Defines where the SampleStore is stored. Must be compatible with module and "
            "be and an instance of ResourceLocation or a subclass "
            "Optional: if not provided the user of the class can later add it",
        ),
    ] = None

    @pydantic.field_validator("storageLocation", mode="after")
    @classmethod
    def check_is_resource_location_subclass(
        cls,
        storageLocation: typing.Any | None,  # noqa: ANN401
    ) -> typing.Any | None:  # noqa: ANN401
        if storageLocation is not None and not isinstance(
            storageLocation, ado.utilities.location.ResourceLocation
        ):
            raise ValueError(
                "The storageLocation field must be a ResourceLocation subclass"
            )

        return storageLocation

    @pydantic.field_validator("parameters", mode="after")
    @classmethod
    def check_parameters_valid_for_sample_store_module(
        cls, parameters: dict, context: pydantic.ValidationInfo
    ) -> dict:
        """Validate parameters with the SampleStore class registered under ``module.moduleClass``.

        Args:
            parameters: The sample-store-specific parameters to validate.
            context: Pydantic validation info providing the sibling ``module``.

        Returns:
            The validated parameters as a dict.
        """
        module = context.data.get("module")
        if not module:
            return parameters

        sample_store_class = (
            SampleStoreRegistry.global_registry().sample_store_for_name(
                module.moduleClass
            )
        )
        validated_parameters = sample_store_class.validate_parameters(
            parameters=parameters
        )
        # Convert Pydantic model back to dict for serialization
        if isinstance(validated_parameters, pydantic.BaseModel):
            return validated_parameters.model_dump()
        return validated_parameters

    @pydantic.field_validator("storageLocation", mode="before")
    @classmethod
    def set_correct_resource_location_class_for_sample_store_module(
        cls, storageLocation: dict, context: pydantic.ValidationInfo
    ) -> "SQLiteStoreConfiguration | SQLStoreConfiguration | None":
        """Convert a storage location dict to the sample store's location type.

        Args:
            storageLocation: The raw storage location value.
            context: Pydantic validation info providing the sibling ``module``.

        Returns:
            The validated storage location, or None when no module is available.
        """
        # Only do this if storageLocation is not None
        # Note: The default is None, in which case if storageLocation is not explicitly give
        # this method  is not called
        # However if None is passed explicitly, which would happen on a load of a module which had the "none" default
        # this method will be called
        if storageLocation is not None:
            module = context.data.get("module")
            if not module:
                return None

            sample_store_class = (
                SampleStoreRegistry.global_registry().sample_store_for_name(
                    module.moduleClass
                )
            )
            storageLocationClass = sample_store_class.storage_location_class()
            # 24/04/2025 AP:
            # We use a pydantic.RootModel to support storageLocationClass being
            # a Union of multiple classes. Pydantic will validate them and the
            # root element will be the pydantic.BaseModel that passed the validation.
            rm = pydantic.RootModel[storageLocationClass]
            return rm.model_validate(storageLocation).root
        return storageLocation


class SampleStoreReference(SampleStoreSpecification):
    model_config = ConfigDict(extra="forbid")

    identifier: Annotated[
        str | None,
        pydantic.Field(
            description="The identifier of the sample store. "
            "Required if this information is not specified in the storageLocation",
        ),
    ] = None


class SampleStoreConfiguration(pydantic.BaseModel):
    """Object for configuring creation of a SampleStore"""  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")

    specification: Annotated[
        SampleStoreSpecification,
        pydantic.Field(description="The specification of the sample store"),
    ]
    copyFrom: Annotated[
        list[SampleStoreReference],
        pydantic.Field(
            default_factory=list,
            description="List of additional sample stores whose data is used to initialise the main sample store",
        ),
    ]
    metadata: Annotated[
        ConfigurationMetadata,
        pydantic.Field(
            description="Metadata about the configuration including optional name, description, "
            "labels for filtering, and any additional custom fields"
        ),
    ] = ConfigurationMetadata()

    @pydantic.field_validator("specification")
    def check_sample_store_specification_class_is_active(
        cls, value: SampleStoreSpecification
    ) -> SampleStoreSpecification:
        """Validate that the specification's sample store class is active.

        Args:
            value: The sample store specification to validate.

        Returns:
            The validated specification.

        Raises:
            ValueError: If the sample store class is not an ActiveSampleStore.
        """
        import ado.core.samplestore.base

        sample_store_class = (
            SampleStoreRegistry.global_registry().sample_store_for_name(
                value.module.moduleClass
            )
        )

        if not issubclass(
            sample_store_class, ado.core.samplestore.base.ActiveSampleStore
        ):
            raise ValueError(
                f"SampleStore module {sample_store_class} is not an ActiveSampleStore"
            )

        return value
