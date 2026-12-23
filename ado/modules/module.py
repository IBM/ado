# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import enum
import importlib
import logging
import typing
from typing import Annotated

import pydantic
from pydantic import ConfigDict

moduleLog = logging.getLogger("module")


class ModuleTypeEnum(enum.Enum):
    ACTUATOR = "actuator"
    SAMPLE_STORE = "sample_store"
    GENERIC = "generic"
    SAMPLER = "sampler"
    EXPERIMENT = "experiment"


class ModuleConf(pydantic.BaseModel):
    """Represents a dynamically loadable python resource"""  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")

    moduleType: Annotated[
        ModuleTypeEnum,
        pydantic.Field(description="The type of resource the module contains"),
    ]
    moduleName: Annotated[
        str | None,
        pydantic.Field(
            validate_default=True,
            description="The name or module path of the python module "
            "with the resource. If None a guess will be made based on the type",
        ),
    ] = None
    moduleClass: Annotated[
        str | None,
        pydantic.Field(
            validate_default=True,
            description="A class in the module that provides the resource. "
            "Some module may not supply resources in a class. "
            "If None a guess will be made based on moduleType",
        ),
    ] = None
    moduleFunction: Annotated[
        str | None,
        pydantic.Field(
            validate_default=True,
            description="The function for the function actuators.",
        ),
    ] = None

    @classmethod
    def _warn_legacy_module_name(cls, old_name: str, new_name: str) -> None:
        """Emit a deprecation warning when a legacy orchestrator.* moduleName is rewritten.

        Subclasses should override this to emit a resource-specific rich
        callout via warn_deprecated_resource_model_in_use. The base
        implementation falls back to a plain log warning.

        Args:
            old_name: The legacy module name that was rewritten.
            new_name: The module name that replaced the legacy name.
        """
        moduleLog.warning(
            "Legacy moduleName %r has been auto-rewritten to %r. "
            "Update your resource to use the new name. "
            "See https://ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/"
            "#renamed-python-import-package-orchestrator-ado",
            old_name,
            new_name,
        )

    @pydantic.model_validator(mode="before")
    @classmethod
    def strip_legacy_module_path(cls, data: object) -> object:
        """Remove the unsupported legacy ``modulePath`` key from input.

        Resources stored before ``modulePath`` was removed serialise it, so it
        is accepted and ignored rather than rejected by ``extra="forbid"``.
        A warning is logged when the key is present.

        Args:
            data: The raw input data for the model.

        Returns:
            The input data without the legacy ``modulePath`` key.
        """
        if isinstance(data, dict) and "modulePath" in data:
            data = {key: value for key, value in data.items() if key != "modulePath"}
            moduleLog.warning(
                "The modulePath field is no longer supported and was ignored. "
                "Remove it from your resource. If this is a stored resource, "
                "run the appropriate ado upgrade command to update it. "
                "See https://ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/"
                "#removed-modulepath-in-module-configurations",
            )
        return data

    @pydantic.field_validator("moduleName", mode="before")
    @classmethod
    def migrate_orchestrator_module_name(cls, value: str | None) -> str | None:
        """Rewrite legacy 'orchestrator.*' module names to 'ado.*'.

        Resources stored before the orchestrator→ado rename (commit 5687809)
        have moduleName values prefixed with 'orchestrator.'. This validator
        transparently rewrites them so existing stored resources remain usable.

        Args:
            value: The module name to migrate.

        Returns:
            The module name with a legacy 'orchestrator.' prefix rewritten to
            'ado.', or the original value if it needs no rewriting.

        """
        if isinstance(value, str) and value.startswith("orchestrator."):
            rewritten = "ado." + value[len("orchestrator.") :]
            cls._warn_legacy_module_name(value, rewritten)
            return rewritten
        return value

    @pydantic.field_validator("moduleName")
    def set_default_module_name_for_type(
        cls, value: str | None, values: "pydantic.FieldValidationInfo"
    ) -> str | None:

        if value is None:
            if values.data.get("moduleType") == ModuleTypeEnum.ACTUATOR:
                value = "ado.modules.actuators.base"
            elif values.data.get("moduleType") == ModuleTypeEnum.SAMPLE_STORE:
                value = "ado.core.samplestore.sql"

        return value

    @pydantic.field_validator("moduleClass")
    def set_default_class_for_type(
        cls, value: str | None, values: "pydantic.FieldValidationInfo"
    ) -> str | None:

        if (
            value is None
            and values.data.get("moduleType") == ModuleTypeEnum.SAMPLE_STORE
        ):
            value = "SQLSampleStore"

        return value

    def __str__(self) -> str:

        description = f"{self.moduleType}:"
        if self.moduleClass:
            description += f" Class: {self.moduleClass}"
        if self.moduleName:
            description += f" Module: {self.moduleName}"

        return description


def load_module_class_or_function(conf: ModuleConf) -> type | typing.Callable:
    """Loads a module and returns the class or function

    Params:
        conf: A ModuleConf

    The module named by conf is imported and the class (moduleClass) or
    function (moduleFunction) it provides is returned.

    Returns:
        The module class or function

    Raises:
        ValueError: If no class or function matching conf can be loaded.
        ModuleNotFoundError: If the module exists but a module it imports is
            missing.
    """  # noqa: DOC503

    attribute = conf.moduleClass or conf.moduleFunction
    try:
        module = importlib.import_module(conf.moduleName)
        retval = getattr(module, attribute)
    except ModuleNotFoundError as error:
        # Only the module itself (or one of its parent packages) being absent
        # means the class or function cannot be loaded. A dependency missing
        # from an existing module must surface as-is.
        if conf.moduleName == error.name or conf.moduleName.startswith(
            f"{error.name}."
        ):
            raise ValueError(f"Unable to load class or function from {conf}") from error
        raise
    except AttributeError as error:
        raise ValueError(f"Unable to load class or function from {conf}") from error

    return retval
