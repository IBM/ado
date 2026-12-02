# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import enum
import importlib.metadata
import typing
from typing import Annotated, Self

import pydantic
from pydantic import ConfigDict

from ado.core.actuatorconfiguration.config import ActuatorConfiguration
from ado.core.discoveryspace.config import (
    DiscoverySpaceConfiguration,
)
from ado.core.metadata import ConfigurationMetadata, PackageProvenance
from ado.core.resources import (
    ADOResourcePropertyDescriptor,
    ADOResourceReference,
    CoreResourceKinds,
)
from ado.metastore.project import ProjectContext
from ado.schema.measurementspace import MeasurementSpaceConfiguration
from ado.utilities.lists import as_list
from ado.utilities.pydantic import StrictSemVerStr, ignore_plugin_validation

if typing.TYPE_CHECKING:
    import ado.modules.operators.base
    from ado.metastore.sqlstore import SQLResourceStore


class DiscoveryOperationEnum(enum.Enum):
    CHARACTERIZE = "characterize"
    EXPLORE = "explore"
    COMPARE = "compare"
    MODIFY = "modify"
    STUDY = "study"
    FUSE = "fuse"
    LEARN = "learn"
    QUERY = "query"
    EXPORT = "export"
    SCRIPT = "script"
    SUMMARIZE = "summarize"

    @classmethod
    def _missing_(cls, value: object) -> "DiscoveryOperationEnum | None":
        """Accept the legacy 'search' value and redirect it to EXPLORE.

        Args:
            value: The value that is not a member of the enumeration.

        Returns:
            DiscoveryOperationEnum.EXPLORE if the value is "search", otherwise None.
        """
        if value == "search":
            return cls.EXPLORE
        return None


# Keys of the legacy ``module`` format (``moduleName``/``moduleClass``).
_LEGACY_MODULE_KEYS = (
    "moduleName",
    "moduleClass",
    "modulePath",
    "moduleType",
    "moduleFunction",
)

# Legacy (``moduleName``, ``moduleClass``) pairs that are auto-upgraded, mapped
# to the name of the explore operator that replaces them.
_AUTO_UPGRADED_LEGACY_OPERATORS = {
    ("ado.modules.operators.randomwalk", "RandomWalk"): "random_walk",
    ("ado_ray_tune.operator", "RayTune"): "ray_tune",
}


def upgrade_legacy_operator_module(module: dict) -> dict | None:
    """Converts a legacy ``moduleName``/``moduleClass`` module to an operator reference.

    Only the built-in RandomWalk and RayTune operators are converted. A
    ``moduleName`` starting with ``orchestrator.`` is treated as starting with
    ``ado.``. The default values of the other legacy keys
    (``moduleType: operation``, ``modulePath: .``, ``moduleFunction: None``)
    are accepted.

    Args:
        module: The raw value of the operation ``module`` field.

    Returns:
        The equivalent ``operatorName``/``operationType`` mapping, or None if
        ``module`` is not a legacy format that can be auto-upgraded.
    """
    module_name = module.get("moduleName")
    if not isinstance(module_name, str):
        return None
    if module_name.startswith("orchestrator."):
        module_name = "ado." + module_name[len("orchestrator.") :]

    operator_name = _AUTO_UPGRADED_LEGACY_OPERATORS.get(
        (module_name, module.get("moduleClass"))
    )
    default_values = {
        "moduleType": "operation",
        "modulePath": ".",
        "moduleFunction": None,
    }
    only_default_values_besides_name_and_class = set(module) <= set(
        _LEGACY_MODULE_KEYS
    ) and all(
        module[key] in (default, None)
        for key, default in default_values.items()
        if key in module
    )
    if operator_name is None or not only_default_values_besides_name_and_class:
        return None

    return {
        "operatorName": operator_name,
        "operationType": DiscoveryOperationEnum.EXPLORE.value,
    }


# Parameter name required by function operators created before multi-input
# operators existed: ``discoverySpace: DiscoverySpace``.
_REQUIRED_INPUT_PROPERTY_FOR_ORIGINAL_FUNCTION_OPERATORS = (
    ADOResourcePropertyDescriptor(
        identifier="discoverySpace",
        kind=CoreResourceKinds.DISCOVERYSPACE,
    )
)


class GenericOperatorParameters(pydantic.BaseModel):
    """Base class for operator parameter (configuration) models.

    Operator-specific parameter classes should subclass this. Schemas are
    closed: unknown fields are rejected (``extra="forbid"``).
    """  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")


def get_actuator_configurations(
    actuator_configuration_identifiers: list[str],
    metastore: "SQLResourceStore",
) -> list[ActuatorConfiguration]:
    """Retrieves and validates actuator configurations from the metastore for use.

    Fetches ActuatorConfiguration resources from the metastore using the provided
    identifiers, validates parameters against actuator plugins, and checks that
    each actuator has at most one configuration. A missing identifier raises
    ``ResourceDoesNotExistError`` and a failed plugin validation raises
    ``ValueError``. This is the use-path fetch;
    ``ado get`` and ``getResource`` do not call this function.

    Args:
        actuator_configuration_identifiers: List of identifiers for actuator
            configuration resources to retrieve.
        metastore: Metastore to read from.

    Returns:
        List of ActuatorConfiguration instances validated for use.

    Raises:
        ValueError: If more than one ActuatorConfiguration references the same
            actuator.
    """

    actuator_configurations = [
        metastore.getResource(
            identifier=identifier,
            kind=CoreResourceKinds.ACTUATORCONFIGURATION,
            raise_error_if_no_resource=True,
            ignore_plugin_validation=False,
        ).config
        for identifier in actuator_configuration_identifiers
    ]

    actuator_identifiers = {conf.actuatorIdentifier for conf in actuator_configurations}
    if len(actuator_identifiers) != len(actuator_configuration_identifiers):
        raise ValueError("Only one ActuatorConfiguration is permitted per Actuator")

    return actuator_configurations


def validate_actuator_configurations_against_space_configuration(
    actuator_configurations: list[ActuatorConfiguration],
    discovery_space_configuration: DiscoverySpaceConfiguration,
) -> None:
    """Validates that actuator configurations are compatible with a discovery space

    Checks that all actuators referenced in the actuator configurations are used
    in the experiments defined in the discovery space configuration.

    Params:
        actuator_configurations: List of actuator configurations to validate
        discovery_space_configuration: The discovery space configuration to validate against


    Raises:
        ValueError: If any actuator identifier in actuator_configurations does not
            appear in the experiments of the discovery space
    """
    actuator_identifiers = {conf.actuatorIdentifier for conf in actuator_configurations}

    # Check the actuators configurations refer to actuators used in the MeasurementSpace
    # The experiment identifiers are in two different locations
    if isinstance(
        discovery_space_configuration.experiments, MeasurementSpaceConfiguration
    ):
        experiment_actuator_identifiers = {
            experiment.actuatorIdentifier
            for experiment in discovery_space_configuration.experiments.experiments
        }
    else:
        experiment_actuator_identifiers = {
            experiment.actuatorIdentifier
            for experiment in discovery_space_configuration.experiments
        }

    if not experiment_actuator_identifiers.issuperset(actuator_identifiers):
        raise ValueError(
            f"Actuator Identifiers {actuator_identifiers} must appear in the experiments of its space"
        )


def validate_actuator_configuration_ids_against_space_ids(
    actuator_configuration_identifiers: list[str],
    space_identifiers: list[str],
    project_context: ProjectContext,
) -> list[ActuatorConfiguration]:
    """Validates actuator configuration identifiers against space identifiers

    Retrieves actuator configurations and space configurations from the metastore,
    then validates that all actuator configurations are compatible with all specified
    discovery spaces.

    Params:
        actuator_configuration_identifiers: List of actuator configuration resource
            identifiers to validate
        space_identifiers: List of discovery space resource identifiers to validate against
        project_context: Project context for connecting to the metastore

    Returns:
        List of ActuatorConfiguration instances that were validated
    """
    import ado.metastore.sqlstore

    sql = ado.metastore.sqlstore.SQLResourceStore(project_context=project_context)
    space_configurations: list[DiscoverySpaceConfiguration] = [
        sql.getResource(
            identifier=identifier,
            kind=CoreResourceKinds.DISCOVERYSPACE,
            raise_error_if_no_resource=True,
        ).config
        for identifier in space_identifiers
    ]

    actuator_configurations = get_actuator_configurations(
        actuator_configuration_identifiers=actuator_configuration_identifiers,
        metastore=sql,
    )

    for config in space_configurations:
        validate_actuator_configurations_against_space_configuration(
            actuator_configurations=actuator_configurations,
            discovery_space_configuration=config,
        )

    return actuator_configurations


class OperatorMetadata(pydantic.BaseModel):
    """Registry metadata for a registered operator.

    Attributes:
        name: Canonical name the operator is registered under.
        function: The callable implementing the operator. ``None`` when returned
            by ``operator_metadata()`` before the decorator injects it.
        version: Versioning information for this operator (strict SemVer
            MAJOR.MINOR.PATCH).
        description: Human-readable description of the operator.
        configuration_model: Pydantic model class used to validate operation
            parameters.
        example_configuration: Default instance of the configuration model.
        cls: For explore operators, the unwrapped Python class implementing the
            operator. ``None`` for function-only operators.
        type: The discovery operation type this operator belongs to.
        provenance: Python distribution that provides this operator, resolved
            from the installed environment at registration time. ``None`` when
            the operator module is not installed as a distribution package.
        required_resource_inputs: Ordered list describing each operator
            parameter whose type is an ADO resource. Empty until operator
            registration records the signature. Empty metadata is treated as a
            single discoverySpace input.
        requiresRay: Whether running this operator requires a Ray cluster.
            Explore operators always require Ray. Non-explore operators default
            to ``False`` and may opt in when they use Ray APIs.
    """

    name: Annotated[
        str,
        pydantic.Field(description="Canonical name the operator is registered under."),
    ]
    function: Annotated[
        typing.Callable | None,
        pydantic.Field(
            description=(
                "The callable implementing the operator. None when returned by "
                "operator_metadata() before the decorator injects it."
            ),
        ),
    ] = None
    version: Annotated[
        StrictSemVerStr,
        pydantic.Field(
            description=(
                "Versioning information for this operator (strict SemVer "
                "MAJOR.MINOR.PATCH)."
            ),
        ),
    ] = "0.1.0"

    description: Annotated[
        str | None,
        pydantic.Field(
            description="Human-readable description of the operator.",
        ),
    ] = None
    configuration_model: Annotated[
        type[GenericOperatorParameters],
        pydantic.Field(
            description="Pydantic model class used to validate operation parameters.",
        ),
    ]
    example_configuration: Annotated[
        GenericOperatorParameters,
        pydantic.Field(
            description="Default instance of the configuration model.",
        ),
    ]
    cls: Annotated[
        type | None,
        pydantic.Field(
            description=(
                "For explore operators: the unwrapped Python class implementing the "
                "operator. None for function-only operators. The concrete "
                "modules/operators layer enforces that this is a DiscoveryOperationBase "
                "subclass; config.py treats it as an opaque type to stay decoupled."
            ),
        ),
    ] = None
    type: Annotated[
        DiscoveryOperationEnum,
        pydantic.Field(
            description="The discovery operation type this operator belongs to."
        ),
    ]
    provenance: Annotated[
        PackageProvenance | None,
        pydantic.Field(
            default=None,
            description=(
                "Python distribution that provides this operator, resolved from the "
                "installed environment at registration time. None when the operator "
                "module is not installed as a distribution package."
            ),
        ),
    ]
    required_resource_inputs: Annotated[
        tuple[ADOResourcePropertyDescriptor, ...],
        pydantic.Field(
            default_factory=tuple,
            description=(
                "Ordered list describing each operator parameter whose type is an "
                "ADO resource. Empty until operator registration records the "
                "signature. Empty metadata is treated as a single "
                "discoverySpace input."
            ),
        ),
    ]
    requiresRay: Annotated[
        bool,
        pydantic.Field(
            description=(
                "Whether running this operator requires a Ray cluster. Explore "
                "operators always require Ray. Non-explore operators default to "
                "False and may opt in when they use Ray APIs."
            ),
        ),
    ] = False

    @property
    def operatorIdentifier(self) -> str:
        """Canonical identifier for this operator: ``{name}@{version}``."""
        return f"{self.name}@{self.version}"

    @property
    def reference(self) -> "OperatorReference":
        """Return an :class:`OperatorReference` for this operator."""
        return OperatorReference(
            operatorName=self.name,
            operationType=self.type,
            operatorVersion=self.version,
        )


class OperatorReference(pydantic.BaseModel):
    """Identifies a registered operator by name and operation type.

    A lightweight reference used to look up an operator from the registry and
    dispatch to its callable.  Paired with :class:`OperatorMetadata`, which
    holds the full operator metadata stored in the registry.

    Attributes:
        operationType: The type of the operation.
        operatorName: The name of the operator.
        operatorVersion: Versioning information of the referenced operator
            (strict SemVer MAJOR.MINOR.PATCH). When omitted at creation time,
            resolved from the operator registry and pinned on the stored
            resource.
    """  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")
    operationType: Annotated[
        DiscoveryOperationEnum, pydantic.Field(description="The type of the operation")
    ]
    operatorName: Annotated[str, pydantic.Field(description="The name of the operator")]
    operatorVersion: Annotated[
        StrictSemVerStr | None,
        pydantic.Field(
            description=(
                "Versioning information of the referenced operator (strict SemVer "
                "MAJOR.MINOR.PATCH). When omitted at creation time, resolved from "
                "the operator registry and pinned on the stored resource."
            ),
        ),
    ] = None

    def validateOperatorExists(self) -> bool:

        # Note: this is not implemented as a pydantic validator to avoid a
        # recursive import of agents.operations
        # This happens if an operator registers  a default operation configuration which instantiates this class
        # because the registrations happen on import of each operator

        from ado.modules.operators.collections import operationCollectionMap

        if self.operationType not in operationCollectionMap:
            raise ValueError(f"Unknown operation type {self.operationType}")

        if (
            self.operatorName
            not in operationCollectionMap[self.operationType].operators
        ):
            raise ValueError(
                f"Operator {self.operatorName} had no functions of type {self.operationType}"
            )

        return True

    def operationFunction(
        self,
    ) -> "typing.Callable[..., ado.modules.operators.base.OperationOutput]":

        import ado.modules.operators.collections

        collection = ado.modules.operators.collections.operationCollectionMap[
            self.operationType
        ]

        operator = collection.operators.get(self.operatorName)
        return operator.function if operator else None

    @property
    def operatorIdentifier(self) -> str:
        """Canonical identifier for this operator reference.

        Returns:
            ``"{operatorName}@{version}"`` using the pinned ``operatorVersion``
            when set, otherwise the version from the operator registry, or
            ``"{operatorName}@None"`` if the operator is not registered.
        """
        if self.operatorVersion is not None:
            return f"{self.operatorName}@{self.operatorVersion}"

        from ado.modules.operators.collections import (
            operator_metadata_for_reference,
        )

        try:
            metadata = operator_metadata_for_reference(self)
        except ValueError:
            return f"{self.operatorName}@None"
        return metadata.operatorIdentifier


class ScriptOperatorConf(pydantic.BaseModel):
    """Identifies an inline script or custom operator not registered in any collection.

    Attributes:
        name: Human-readable script name.
        version: The version of the script.
        operationType: Semantic operation type (e.g. explore, characterize).
            Script provenance is recorded separately via operation metadata
            labels.
    """  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, pydantic.Field(description="Human-readable script name")]
    version: Annotated[str, pydantic.Field()] = "0.1.0"
    operationType: Annotated[
        DiscoveryOperationEnum,
        pydantic.Field(
            description=(
                "Semantic operation type (e.g. explore, characterize). "
                "Script provenance is recorded separately via operation metadata labels."
            ),
        ),
    ] = DiscoveryOperationEnum.EXPLORE

    @property
    def operatorIdentifier(self) -> str:
        """Return the canonical script operator identifier."""
        return f"script-{self.name}-{self.version}"


# ---------------------------------------------------------------------------
# Backwards-compatibility alias — use OperatorReference in new code
# ---------------------------------------------------------------------------


class OperatorFunctionConf(OperatorReference):
    """Deprecated alias for :class:`OperatorReference`.

    .. deprecated::
        ``OperatorFunctionConf`` has been renamed to :class:`OperatorReference`.
        Update imports and instantiation sites to use ``OperatorReference``
        directly.
    """

    @pydantic.model_validator(mode="wrap")
    @classmethod
    def _warn_deprecated(
        cls, value: object, handler: pydantic.ValidatorFunctionWrapHandler
    ) -> "OperatorFunctionConf":
        """Emit a deprecation warning whenever OperatorFunctionConf is instantiated.

        Args:
            value: The raw input value passed to the model.
            handler: The pydantic validation handler.

        Returns:
            The validated model instance.
        """
        import warnings

        warnings.warn(
            "OperatorFunctionConf has been renamed to OperatorReference. "
            "Update your import to use OperatorReference instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return handler(value)


class DiscoveryOperationConfiguration(pydantic.BaseModel):
    """Configuration for an operation agent

    Attributes:
        module: The registered operator or script providing the discovery
            operation.
        parameters: The parameters for the operation. Operation provider
            dependent.
    """  # noqa: DOC601, DOC603

    model_config = ConfigDict(extra="forbid")

    module: Annotated[
        OperatorReference | ScriptOperatorConf,
        pydantic.Field(
            description="The registered operator or script providing the discovery operation"
        ),
    ]
    parameters: Annotated[
        typing.Any,
        pydantic.Field(
            default_factory=dict,
            description="The parameters for the operation. Operation provider dependent",
        ),
    ]

    @pydantic.field_validator("module", mode="before")
    @classmethod
    def upgrade_legacy_module_format(cls, module: object) -> object:
        """Upgrades or rejects the legacy ``moduleName``/``moduleClass`` format.

        The built-in RandomWalk and RayTune operators are upgraded to an
        operator reference. Any other legacy module is rejected. A deprecation
        callout is printed in both cases.

        Args:
            module: The raw value of the ``module`` field.

        Returns:
            The upgraded operator reference if ``module`` is an upgradable
            legacy module, otherwise the unmodified value.

        Raises:
            ValueError: If ``module`` uses the legacy format and cannot be
                upgraded.
        """
        if not isinstance(module, dict):
            return module

        legacy_keys = [key for key in _LEGACY_MODULE_KEYS if key in module]
        if not legacy_keys:
            return module

        from ado.core.resources import (
            CoreResourceKinds,
            warn_deprecated_resource_model_in_use,
        )

        upgraded_module = upgrade_legacy_operator_module(module)
        warn_deprecated_resource_model_in_use(
            affected_resource=CoreResourceKinds.OPERATION,
            deprecated_from_ado_version="2.0.0",
            removed_from_ado_version="3.0.0",
            deprecated_fields=legacy_keys,
            latest_format_documentation_url=(
                "https://ibm.github.io/ado/latest/user-guide/advanced/migration-ado-1x-to-2x/"
                "#removed-operation-module-fields-modulename-and-moduleclass"
            ),
            auto_upgraded=upgraded_module is not None,
        )
        if upgraded_module is not None:
            return upgraded_module

        raise ValueError(
            f"Operation 'module' fields {legacy_keys} are no longer supported. "
            "Reference the operator with 'operatorName' and 'operationType' "
            "(or a script with 'name')."
        )

    @pydantic.model_validator(mode="after")
    def validate_and_downcast_parameters(self, info: pydantic.ValidationInfo) -> Self:
        """Validates and downcasts operation parameters.

        For OperatorReference modules, resolves the reference (pinning its
        ``operatorVersion``) and validates parameters against the operator's
        configuration model. For ScriptOperatorConf modules, parameters are
        reset to an empty dictionary.

        Args:
            info: Pydantic validation info for the current validation step.

        Returns:
            Self: The validated instance with downcast parameters.
        """
        if ignore_plugin_validation(info):
            return self

        if isinstance(self.module, ScriptOperatorConf):
            self.parameters = {}
        else:
            from ado.modules.operators.collections import (
                operator_metadata_for_reference,
                resolve_operator_reference,
            )

            self.module = resolve_operator_reference(self.module)
            operator_metadata = operator_metadata_for_reference(self.module)
            self.parameters = operator_metadata.configuration_model.model_validate(
                self.parameters
            )

        return self


class DiscoveryOperationResourceConfiguration(pydantic.BaseModel):
    """Pydantic model used to define an operation

    Attributes:
        operation: The configuration of the discovery operation.
        metadata: Metadata about the configuration including optional name,
            description, labels for filtering, and any additional custom fields.
        actuatorConfigurationIdentifiers: Identifiers of the actuator
            configuration resources used by the operation.
        inputs: Details the resources in the metastore that will be passed as
            values to the given operator parameters. A value is a single resource
            reference, or a list of references when the operator parameter is a
            list.
    """  # noqa: DOC601, DOC603

    operation: DiscoveryOperationConfiguration
    metadata: Annotated[
        ConfigurationMetadata,
        pydantic.Field(
            description="Metadata about the configuration including optional name, description, "
            "labels for filtering, and any additional custom fields"
        ),
    ] = ConfigurationMetadata()
    actuatorConfigurationIdentifiers: Annotated[
        list[str], pydantic.Field(default_factory=list)
    ]
    inputs: Annotated[
        dict[str, ADOResourceReference | list[ADOResourceReference]],
        pydantic.Field(
            default_factory=dict,
            description=(
                "Details the resources in the metastore that will be passed as "
                "values to the given operator parameters. A value is a single "
                "resource reference, or a list of references when the operator "
                "parameter is a list."
            ),
        ),
    ]
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "version": importlib.metadata.version(distribution_name="ado-core")
        },
    )

    @pydantic.computed_field  # type: ignore[prop-decorator]
    @property
    def spaces(self) -> list[str]:
        """Derived list of discoveryspace identifiers from ``inputs``.

        Returns all input identifiers whose ``kind`` is
        :attr:`~ado.core.resources.CoreResourceKinds.DISCOVERYSPACE`. When
        ``kind`` is ``None`` (for example during dry-run with plugin validation
        disabled), falls back to checking the identifier prefix ``"space-"``.

        Returns:
            List of discoveryspace resource identifiers in insertion order.
        """
        return [
            reference.identifier
            for entry in self.inputs.values()
            for reference in as_list(entry)
            if reference.kind == CoreResourceKinds.DISCOVERYSPACE
            or (reference.kind is None and reference.identifier.startswith("space-"))
        ]

    @pydantic.model_validator(mode="before")
    @classmethod
    def upgrade_legacy_spaces(cls, data: object) -> object:
        """Upgrade legacy ``spaces:`` YAML to the new ``inputs:`` format.

        Strips the ``spaces`` key from raw input data before pydantic
        validates it and converts the first space identifier to an ``inputs``
        entry using the conventional name ``"discoverySpace"``.

        Rules applied:

        1. ``spaces`` present, ``inputs`` absent: convert the first space to
           ``inputs: {discoverySpace: {identifier: <id>}}``.
        2. ``spaces`` present, ``inputs`` also present: discard ``spaces``.
        3. ``spaces`` absent: no-op.

        Args:
            data: Raw model input data.

        Returns:
            Possibly modified data dict.
        """
        if not isinstance(data, dict):
            return data
        if "spaces" not in data:
            return data

        data = dict(data)
        # Remove spaces: a computed field cannot also be supplied under extra="forbid".
        spaces = data.pop("spaces")
        if "inputs" not in data:
            from ado.core.resources import (
                CoreResourceKinds,
                warn_deprecated_resource_model_in_use,
            )

            warn_deprecated_resource_model_in_use(
                affected_resource=CoreResourceKinds.OPERATION,
                deprecated_from_ado_version="2.3.0",
                removed_from_ado_version="3.0.0",
                deprecated_fields="spaces",
                latest_format_documentation_url=(
                    "https://ibm.github.io/ado/latest/resources/operation/"
                ),
            )
            if spaces:
                data["inputs"] = {"discoverySpace": {"identifier": spaces[0]}}
        return data

    def requires_ray(self) -> bool:
        """Return whether Ray must be initialized before running this operation.

        Registered :class:`OperatorReference` operators declare this via
        :attr:`OperatorMetadata.requiresRay`. :class:`ScriptOperatorConf`
        modules always require Ray.

        Returns:
            True when Ray should be initialized before running the operator.

        Raises:
            TypeError: If ``operation.module`` is not an
                :class:`OperatorReference` or :class:`ScriptOperatorConf`.
        """
        module = self.operation.module
        if isinstance(module, OperatorReference):
            from ado.modules.operators.collections import (
                operator_metadata_for_reference,
            )

            return operator_metadata_for_reference(module).requiresRay
        if isinstance(module, ScriptOperatorConf):
            return True
        raise TypeError(
            f"Unexpected operation.module type {type(module).__name__}: "
            "expected OperatorReference or ScriptOperatorConf"
        )

    def _validate_script_operator_inputs(self) -> None:
        """Check that a script operator has exactly one discoveryspace input.

        The input's ``kind`` must be set and equal
        :attr:`~ado.core.resources.CoreResourceKinds.DISCOVERYSPACE`.

        Raises:
            ValueError: If ``inputs`` is empty, has more than one entry, an
                entry is a list, or an entry's kind is missing or is not a
                discoveryspace.
        """
        if not self.inputs:
            raise ValueError(
                "ScriptOperatorConf operations require exactly one input "
                "(the discovery space); 'inputs' is empty."
            )
        if len(self.inputs) > 1:
            raise ValueError(
                "ScriptOperatorConf operations support exactly one input "
                f"(the discovery space); found: {list(self.inputs)}."
            )
        for name, entry in self.inputs.items():
            if isinstance(entry, list):
                raise ValueError(
                    f"Input '{name}' is a list; ScriptOperatorConf operations "
                    "support exactly one discoveryspace input."
                )
            if entry.kind is None:
                raise ValueError(
                    f"Input '{name}' has no kind. ScriptOperatorConf "
                    "operations must be created via "
                    "DiscoverySpace.operation_context(), which always "
                    "provides an explicit kind."
                )
            if entry.kind != CoreResourceKinds.DISCOVERYSPACE:
                raise ValueError(
                    f"Input '{name}' has kind {entry.kind.value!r}; "
                    "ScriptOperatorConf only supports discoveryspace inputs."
                )

    @pydantic.model_validator(mode="after")
    def validate_inputs(self, info: pydantic.ValidationInfo) -> Self:
        """Validate and populate ``kind`` on all input entries.

        For :class:`OperatorReference` operators, loads the operator's
        ``required_resource_inputs`` and:

        * fills ``kind=None`` entries from the descriptor map,
        * checks every entry's (explicit or filled) kind matches the
          descriptor's declared kind,
        * coerces a single reference to a one-element list for ``isList``
          parameters and rejects empty lists or lists for scalar parameters,
          and
        * checks all required inputs are present (``inputs`` must be
          non-empty).

        For :class:`ScriptOperatorConf` operators:

        * exactly one input is expected,
        * ``kind`` must be explicitly set, and
        * ``kind`` must be :attr:`~ado.core.resources.CoreResourceKinds.DISCOVERYSPACE`.

        Skipped when plugin validation is disabled via
        :func:`~ado.utilities.pydantic.ignore_plugin_validation`.

        Args:
            info: Pydantic validation info carrying optional context.

        Returns:
            self after validation and kind population.

        Raises:
            ValueError: If ``inputs`` is empty, an input name is undeclared, a
                list is given for a scalar parameter, a list parameter is
                empty, a kind mismatches its binding, a required input is
                missing, or a script input is a list or has a missing or wrong
                kind.
        """
        if ignore_plugin_validation(info):
            return self

        module = self.operation.module

        if isinstance(module, ScriptOperatorConf):
            self._validate_script_operator_inputs()
            return self

        from ado.modules.operators.collections import (
            operator_metadata_for_reference,
        )

        operator_metadata = operator_metadata_for_reference(module)

        # Empty when registration has not recorded resource inputs yet.
        # Existing operators use the name discoverySpace.
        required_resource_inputs = operator_metadata.required_resource_inputs or (
            _REQUIRED_INPUT_PROPERTY_FOR_ORIGINAL_FUNCTION_OPERATORS,
        )
        descriptor_by_identifier = {
            descriptor.identifier: descriptor for descriptor in required_resource_inputs
        }

        if not self.inputs:
            required_names = [
                descriptor.identifier for descriptor in required_resource_inputs
            ]
            raise ValueError(
                "Operation 'inputs' must not be empty. Required input(s): "
                f"{required_names}."
            )

        for name, entry in list(self.inputs.items()):
            descriptor = descriptor_by_identifier.get(name)
            if descriptor is None:
                raise ValueError(
                    f"Input '{name}' is not declared in the operator's "
                    "required_resource_inputs."
                )

            if isinstance(entry, list) and not descriptor.isList:
                raise ValueError(
                    f"Input '{name}' is a list but the operator "
                    "parameter is a scalar resource."
                )

            references = as_list(entry)
            if descriptor.isList:
                if not references:
                    raise ValueError(
                        f"Input '{name}' is empty; list resource inputs "
                        "must contain at least one reference."
                    )
                # Normalise a single reference to a one-element list
                self.inputs[name] = references

            for reference in references:
                if reference.kind is None:
                    reference.kind = descriptor.kind
                elif reference.kind != descriptor.kind:
                    raise ValueError(
                        f"Input '{name}' declares kind "
                        f"{reference.kind.value!r} but the operator input "
                        f"expects {descriptor.kind.value!r}."
                    )

        for descriptor in required_resource_inputs:
            if descriptor.identifier not in self.inputs:
                raise ValueError(
                    f"Required input '{descriptor.identifier}' "
                    f"(kind={descriptor.kind.value}) "
                    "is missing from the operation's 'inputs' field."
                )

        return self

    def get_actuatorconfigurations(
        self, project_context: ProjectContext
    ) -> list[ActuatorConfiguration]:
        """Gets the actuator configuration resources referenced by actuatorConfigurationIdentifiers from the metastore if any

        Params:
            project_context: Information for connection to the metastore

        Returns:
            A list of ActuatorConfigurationResource instance. The list will be empty if
            there are no actuatorConfigurationIdentifiers.

        A ValueError is raised if there is more than one ActuatorConfigurationResource referencing the same actuator.
        A ResourceDoesNotExistError is raised if any actuator configuration identifier cannot be found in the project.
        """

        if not self.actuatorConfigurationIdentifiers:
            return []

        import ado.metastore.sqlstore

        return get_actuator_configurations(
            actuator_configuration_identifiers=self.actuatorConfigurationIdentifiers,
            metastore=ado.metastore.sqlstore.SQLResourceStore(
                project_context=project_context
            ),
        )

    def validate_actuatorconfigurations(
        self, project_context: ProjectContext
    ) -> list[ActuatorConfiguration]:
        """Gets and valdidates the actuator configuration resources referenced by actuatorConfigurationIdentifiers from the metastore if any

        This also requires getting the configuration of the discovery space

        Params:
            project_context: Information for connection to the metastore

        Returns:
            A list of ActuatorConfigurationResource instance. The list will be empty if
            there are no actuatorConfigurationIdentifiers.


        Raises: ValueError if more than one ActuatorConfigurationResource references the same actuator
        """

        return validate_actuator_configuration_ids_against_space_ids(
            actuator_configuration_identifiers=self.actuatorConfigurationIdentifiers,
            space_identifiers=self.spaces,
            project_context=project_context,
        )


class FunctionOperationInfo(pydantic.BaseModel):
    """Class for providing information to operator functions

    Attributes:
        metadata: Metadata about the configuration including optional name,
            description, labels for filtering, and any additional custom fields.
        actuatorConfigurationIdentifiers: Identifiers of the actuator
            configuration resources used by the operation.
        ray_namespace: The namespace the operation should create ray
            workers/actors in.
        projectContext: Project this operation runs in.
    """

    metadata: Annotated[
        ConfigurationMetadata,
        pydantic.Field(
            description="Metadata about the configuration including optional name, description, "
            "labels for filtering, and any additional custom fields"
        ),
    ] = ConfigurationMetadata()
    actuatorConfigurationIdentifiers: Annotated[
        list[str], pydantic.Field(default_factory=list)
    ]
    ray_namespace: Annotated[
        str | None,
        pydantic.Field(
            description="The namespace the operation should create ray workers/actors in"
        ),
    ] = None
    projectContext: Annotated[
        ProjectContext | None,
        pydantic.Field(
            description="Project this operation runs in.",
            exclude=True,
        ),
    ] = None
