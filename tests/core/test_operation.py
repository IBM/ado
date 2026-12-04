# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import datetime as dt

import pydantic
import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core.operation.config import (
    DiscoveryOperationConfiguration,
    DiscoveryOperationEnum,
    DiscoveryOperationResourceConfiguration,
    OperatorReference,
    ScriptOperatorConf,
    upgrade_legacy_operator_module,
)
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResource,
    OperationResourceEventEnum,
    OperationResourceStatus,
)
from ado.core.resources import (
    ADOResourceEventEnum,
    ADOResourceReference,
    CoreResourceKinds,
)
from ado.modules.operators.collections import operator_metadata_for_reference


def test_discovery_operation_enum_legacy_search_redirects_to_explore() -> None:
    """Legacy 'search' value is accepted and redirected to EXPLORE via _missing_."""
    assert DiscoveryOperationEnum("search") is DiscoveryOperationEnum.EXPLORE


@pytest.fixture
def operation_result() -> dict:

    # Return the default
    return {}


@pytest.fixture
def operation_resource(
    operation_configuration: DiscoveryOperationResourceConfiguration,
) -> OperationResource:

    # This auto-generates the operation identifier
    return OperationResource(
        operatorIdentifier="test_operator",
        operationType=DiscoveryOperationEnum.EXPLORE,
        config=operation_configuration,
    )


def test_operation_resource(operation_resource: OperationResource) -> None:

    assert operation_resource.operatorIdentifier is not None
    assert operation_resource.operatorIdentifier == "test_operator"
    assert operation_resource.identifier is not None
    x = operation_resource.identifier.split("-")
    assert "-".join(x[:2]) == "operation-test_operator"

    assert operation_resource.kind == CoreResourceKinds.OPERATION
    assert operation_resource.identifier.split("-")[0] == "operation"
    assert (
        len(operation_resource.identifier)
        == len("operation") + len("test_operator") + 2 + 8
    )
    assert operation_resource.created < dt.datetime.now(dt.UTC)
    assert isinstance(operation_resource.metadata, dict)
    assert operation_resource.config is not None
    assert isinstance(
        operation_resource.config, DiscoveryOperationResourceConfiguration
    )
    assert operation_resource.config.operation.parameters is not None
    assert len(operation_resource.status) == 1


def test_operation_resource_event_status() -> None:
    """Test we can set additional event status for operation resources"""

    # Check we can create a resource with generic field
    status = OperationResourceStatus(event=ADOResourceEventEnum.UPDATED)
    assert status.event == ADOResourceEventEnum.UPDATED
    assert status.recorded_at
    assert not status.exit_state

    # Check we can create a resource with operation field
    status = OperationResourceStatus(event=OperationResourceEventEnum.STARTED)
    assert status.event == OperationResourceEventEnum.STARTED
    assert status.recorded_at
    assert not status.exit_state
    dump = status.model_dump()

    # check deser
    deser = OperationResourceStatus.model_validate(dump)
    assert deser.event == OperationResourceEventEnum.STARTED


def test_operation_resource_exit_state() -> None:
    """Test we can set additional event status for operation resources"""

    # Check we can create an event+exit status for operation
    status = OperationResourceStatus(
        event=OperationResourceEventEnum.FINISHED,
        exit_state=OperationExitStateEnum.FAIL,
    )
    assert status.event == OperationResourceEventEnum.FINISHED
    assert status.recorded_at
    assert status.exit_state == OperationExitStateEnum.FAIL

    # Check dumping with exit_state dumps exit_state
    dump = status.model_dump()
    assert dump.get("event")
    assert dump.get("exit_state")

    # Check deser
    deser = OperationResourceStatus.model_validate(dump)
    assert deser.event == status.event
    assert deser.recorded_at == status.recorded_at
    assert deser.exit_state == status.exit_state

    # Check we can not create an exit-code status without also setting a FINISHED event
    with pytest.raises(pydantic.ValidationError):
        OperationResourceStatus(exit_state=OperationExitStateEnum.FAIL)

    # Check we can not create an exit-code status without also setting a FINISHED event
    with pytest.raises(pydantic.ValidationError):
        OperationResourceStatus(
            event=OperationResourceEventEnum.STARTED,
            exit_state=OperationExitStateEnum.FAIL,
        )

    # Check we can create a resource with operation field
    status = OperationResourceStatus(event=OperationResourceEventEnum.STARTED)
    assert status.event == OperationResourceEventEnum.STARTED
    assert status.recorded_at


def test_operation_config_file_valid(valid_operation_config_file: str) -> None:

    with open(valid_operation_config_file) as f:
        content = f.read()

    op_cfg = DiscoveryOperationResourceConfiguration.model_validate(
        yaml.load(content, Loader=SafeLoader)
    )

    module = op_cfg.operation.module
    assert isinstance(module, OperatorReference | ScriptOperatorConf)
    if isinstance(module, OperatorReference):
        metadata = operator_metadata_for_reference(module)
        metadata.configuration_model.model_validate(op_cfg.operation.parameters)


def test_set_manual_operation_identifier(
    operation_configuration: DiscoveryOperationResourceConfiguration,
) -> None:

    test = OperationResource(
        operatorIdentifier="test",
        identifier="test-xxxdd3",
        operationType=DiscoveryOperationEnum.CHARACTERIZE,
        config=operation_configuration,
    )
    assert test.identifier == "test-xxxdd3"


def test_legacy_spaces_populate_discovery_space_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legacy spaces list becomes the discoverySpace input, with kind filled in.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment.
    """
    from ado.core.operation.config import OperatorReference

    warned: list[str] = []

    def _record_warning(**kwargs: object) -> None:
        warned.append(str(kwargs.get("deprecated_fields")))

    monkeypatch.setattr(
        "ado.core.resources.warn_deprecated_resource_model_in_use",
        _record_warning,
    )

    configuration = DiscoveryOperationResourceConfiguration(
        spaces=["space-test123"],
        operation=DiscoveryOperationConfiguration(
            module=OperatorReference(
                operatorName="random_walk",
                operationType=DiscoveryOperationEnum.EXPLORE,
            ),
            parameters={"numberEntities": 1, "batchSize": 1},
        ),
    )
    assert warned == ["spaces"]
    assert configuration.spaces == ["space-test123"]
    assert configuration.inputs["discoverySpace"].identifier == "space-test123"
    assert (
        configuration.inputs["discoverySpace"].kind == CoreResourceKinds.DISCOVERYSPACE
    )


def test_legacy_spaces_with_inputs_present_does_not_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redundant ``spaces`` alongside ``inputs`` is stripped without a deprecation warning.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment.
    """
    warned: list[str] = []

    def _record_warning(**kwargs: object) -> None:
        warned.append(str(kwargs.get("deprecated_fields")))

    monkeypatch.setattr(
        "ado.core.resources.warn_deprecated_resource_model_in_use",
        _record_warning,
    )

    configuration = DiscoveryOperationResourceConfiguration.model_validate(
        {
            "spaces": ["space-test123"],
            "inputs": {
                "discoverySpace": {
                    "identifier": "space-test123",
                    "kind": CoreResourceKinds.DISCOVERYSPACE,
                }
            },
            "operation": {
                "module": {
                    "operatorName": "random_walk",
                    "operationType": DiscoveryOperationEnum.EXPLORE.value,
                },
                "parameters": {"numberEntities": 1, "batchSize": 1},
            },
        }
    )
    assert warned == []
    assert configuration.spaces == ["space-test123"]


@pytest.mark.parametrize(
    "legacy_module",
    [
        {
            "moduleName": "ado.modules.operators.randomwalk",
            "moduleClass": "RandomWalk",
        },
        {
            "moduleName": "orchestrator.modules.operators.randomwalk",
            "moduleClass": "RandomWalk",
        },
        {
            "moduleName": "ado.modules.operators.randomwalk",
            "moduleClass": "RandomWalk",
            "modulePath": ".",
            "moduleType": "operation",
            "moduleFunction": None,
        },
    ],
)
def test_legacy_random_walk_module_is_upgraded_with_callout(
    legacy_module: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legacy RandomWalk module is upgraded to an operator reference and called out.

    Args:
        legacy_module: Legacy module specification used in the operation configuration.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    configuration = DiscoveryOperationConfiguration.model_validate(
        {
            "module": legacy_module,
            "parameters": {"numberEntities": 1, "batchSize": 1},
        }
    )

    assert isinstance(configuration.module, OperatorReference)
    assert configuration.module.operatorName == "random_walk"
    assert configuration.module.operationType == DiscoveryOperationEnum.EXPLORE

    stderr = " ".join(capsys.readouterr().err.split())
    assert "WARN" in stderr
    assert "auto-upgraded" in stderr
    assert "ado upgrade operations" in stderr


def test_legacy_ray_tune_module_is_upgraded_to_operator_reference() -> None:
    """A legacy RayTune module maps to the ray_tune explore operator."""
    assert upgrade_legacy_operator_module(
        {"moduleName": "ado_ray_tune.operator", "moduleClass": "RayTune"}
    ) == {"operatorName": "ray_tune", "operationType": "explore"}


@pytest.mark.parametrize(
    "legacy_module",
    [
        {"moduleName": "my_package.operators", "moduleClass": "MyOperator"},
        {"moduleClass": "RandomWalk"},
        {"moduleName": 5, "moduleClass": "RandomWalk"},
        {
            "moduleName": "ado.modules.operators.randomwalk",
            "moduleClass": "RandomWalk",
            "modulePath": "/some/path",
        },
        {
            "moduleName": "ado.modules.operators.randomwalk",
            "moduleClass": "RandomWalk",
            "operatorName": "random_walk",
        },
    ],
)
def test_legacy_operator_module_is_rejected_with_callout(
    legacy_module: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legacy moduleName/moduleClass module that cannot be upgraded fails validation.

    Args:
        legacy_module: Legacy module specification used in the operation configuration.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    with pytest.raises(pydantic.ValidationError, match="operatorName") as error:
        DiscoveryOperationConfiguration.model_validate({"module": legacy_module})
    assert "operationType" in str(error.value)

    stderr = " ".join(capsys.readouterr().err.split())
    assert "WARN" in stderr
    assert "rejected" in stderr
    assert "ado upgrade" not in stderr
    assert "migration-ado-1x-to-2x" in stderr


def test_operation_module_is_required() -> None:
    """An operation configuration without a module fails validation."""
    with pytest.raises(pydantic.ValidationError, match="module"):
        DiscoveryOperationConfiguration.model_validate({"parameters": {}})


def test_operator_reference_operation_round_trip(
    random_walk_operation_configuration: DiscoveryOperationConfiguration,
) -> None:
    """An OperatorReference operation survives create -> dump -> create from dump.

    Args:
        random_walk_operation_configuration: Random walk operation configuration fixture.
    """
    configuration = DiscoveryOperationResourceConfiguration(
        operation=random_walk_operation_configuration,
        inputs={
            "discoverySpace": ADOResourceReference(
                identifier="space-test123",
                kind=CoreResourceKinds.DISCOVERYSPACE,
            )
        },
    )

    restored = DiscoveryOperationResourceConfiguration.model_validate(
        configuration.model_dump()
    )

    assert isinstance(restored.operation.module, OperatorReference)
    assert restored.operation.module.operatorName == "random_walk"
    assert restored.operation.module.operationType == DiscoveryOperationEnum.EXPLORE
    assert restored.operation.parameters == configuration.operation.parameters


def test_setting_space_id(
    random_walk_operation_configuration: DiscoveryOperationConfiguration,
) -> None:

    # Test setting empty spaces raises an error
    with pytest.raises(pydantic.ValidationError):
        DiscoveryOperationResourceConfiguration(
            spaces=[], operation=random_walk_operation_configuration
        )

    # Test setting no space raises an error
    with pytest.raises(pydantic.ValidationError):
        DiscoveryOperationResourceConfiguration(
            operation=random_walk_operation_configuration
        )


def test_add_operation_result(
    operation_resource: OperationResource, operation_result: dict
) -> None:

    pass


def test_script_operator_conf_round_trip() -> None:
    """ScriptOperatorConf serialises and validates through operation configuration."""
    script_module = ScriptOperatorConf(
        name="grid-sweep",
        version="1.0.0",
        operationType=DiscoveryOperationEnum.EXPLORE,
    )
    assert script_module.operationType == DiscoveryOperationEnum.EXPLORE
    assert script_module.operatorIdentifier == "script-grid-sweep-1.0.0"

    operation_configuration = DiscoveryOperationConfiguration(
        module=script_module,
        parameters={"ignored": "value"},
    )
    assert operation_configuration.parameters == {}

    resource_configuration = DiscoveryOperationResourceConfiguration(
        operation=operation_configuration,
        inputs={
            "discoverySpace": ADOResourceReference(
                identifier="space-test123",
                kind=CoreResourceKinds.DISCOVERYSPACE,
            )
        },
    )

    dumped = resource_configuration.model_dump()
    restored = DiscoveryOperationResourceConfiguration.model_validate(dumped)
    assert isinstance(restored.operation.module, ScriptOperatorConf)
    assert restored.operation.module.name == "grid-sweep"
    assert restored.operation.module.version == "1.0.0"
    assert restored.operation.module.operationType == DiscoveryOperationEnum.EXPLORE
    assert restored.operation.parameters == {}


def test_script_operation_resource_identifier() -> None:
    """OperationResource built from ScriptOperatorConf uses script operator id."""
    script_module = ScriptOperatorConf(
        name="inline-script",
        operationType=DiscoveryOperationEnum.CHARACTERIZE,
    )
    operation_configuration = DiscoveryOperationResourceConfiguration(
        operation=DiscoveryOperationConfiguration(module=script_module),
        inputs={
            "discoverySpace": ADOResourceReference(
                identifier="space-test123",
                kind=CoreResourceKinds.DISCOVERYSPACE,
            )
        },
    )
    operation = OperationResource(
        operationType=script_module.operationType,
        operatorIdentifier=script_module.operatorIdentifier,
        config=operation_configuration,
    )

    assert operation.operationType == DiscoveryOperationEnum.CHARACTERIZE
    assert operation.operatorIdentifier == "script-inline-script-0.1.0"
    assert operation.identifier.startswith("operation-script-inline-script-0.1.0-")


def test_script_operator_conf_rejects_list_input() -> None:
    """A script operation accepts exactly one discoveryspace, not a list of them."""
    with pytest.raises(pydantic.ValidationError, match="is a list"):
        DiscoveryOperationResourceConfiguration(
            operation=DiscoveryOperationConfiguration(
                module=ScriptOperatorConf(
                    name="inline-script",
                    operationType=DiscoveryOperationEnum.CHARACTERIZE,
                )
            ),
            inputs={
                "discoverySpace": [
                    ADOResourceReference(
                        identifier="space-test123",
                        kind=CoreResourceKinds.DISCOVERYSPACE,
                    )
                ]
            },
        )


def test_operation_resource_wrong_kind_raises_validation_error(
    operation_resource: OperationResource,
) -> None:
    """OperationResource rejects a kind value other than OPERATION.

    Args:
        operation_resource: Operation resource whose serialised form is given an invalid kind.
    """
    data = operation_resource.model_dump()
    data["kind"] = CoreResourceKinds.DISCOVERYSPACE
    with pytest.raises(pydantic.ValidationError):
        OperationResource.model_validate(data)
