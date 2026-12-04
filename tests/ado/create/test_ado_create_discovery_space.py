# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
from collections.abc import Callable

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]
from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.resources import CoreResourceKinds
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.metastore.sqlstore import SQLResourceStore
from ado.modules.actuators.registry import ActuatorRegistry
from ado.utilities.output import pydantic_model_as_yaml
from tests.conftest import requires_sqlite_3_38


@pytest.mark.parametrize(
    "space_configuration_file",
    [
        "examples/optimization_test_functions/space.yaml",
        "examples/titration/example_yamls/space_titration.yaml",
    ],
)
def test_create_discovery_space_dry_run_success(
    tmp_path: pathlib.Path, space_configuration_file: str
) -> None:
    """Check that a valid space passes a dry-run creation.

    Args:
        tmp_path: Temporary directory provided by pytest.
        space_configuration_file: Path to the space YAML to validate.
    """
    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "The configuration passed is valid!\n"
    )
    assert result.output == expected_output


def test_create_discovery_space_dry_run_failure(tmp_path: pathlib.Path) -> None:
    space_configuration_file = pathlib.Path(
        "examples/ml-multi-cloud/ml_multicloud_space.yaml"
    )
    invalid_space_configuration_file = tmp_path / "invalid_space.yaml"
    invalid_space_configuration_file.write_text(
        space_configuration_file.read_text() + "\nnonexistent-key: hello"
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            invalid_space_configuration_file,
            "--dry-run",
        ],
    )
    assert result.exit_code == 1
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "ERROR:  The space configuration provided was not valid:\n"
    )
    assert result.output.startswith(expected_output)


def test_create_discovery_space_fail_no_sample_store(tmp_path: pathlib.Path) -> None:
    space_configuration_file = "examples/ml-multi-cloud/ml_multicloud_space.yaml"

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--set",
            "sampleStoreIdentifier=d976ee",
        ],
    )

    assert result.exit_code == 1, result.output
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "ERROR:  The database does not contain a resource with id d976ee and kind samplestore.\n"
        "HINT:   Your active context is local - are you sure it's the correct one?\n"
        "        You can change it with ado context\n"
    )
    assert result.output == expected_output


def test_create_discovery_space_fail_with_default_sample_store_with_replay_actuator(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reset the global registry so no replay catalog extensions from other tests
    # (running in the same worker process) are present. Without this, a prior test
    # that loads the replay catalog would cause this test to succeed when it should fail.
    monkeypatch.setattr(ActuatorRegistry, "gRegistry", None)

    space_configuration_file = pathlib.Path(
        "examples/ml-multi-cloud/ml_multicloud_space.yaml"
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--with",
            "store=default",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "The default sample store was requested to be used." in result.output
    assert "replay.benchmark_performance" in result.output
    assert "The following experiment was not found:" in result.output


def test_create_discovery_space_success(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    space_configuration_file = tmp_path / "space_configuration.yaml"
    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(
            pathlib.Path(
                "examples/ml-multi-cloud/ml_multicloud_space.yaml"
            ).read_text(),
            Loader=SafeLoader,
        )
    )
    space_configuration.sampleStoreIdentifier = ml_multi_cloud_sample_store.identifier
    space_configuration_file.write_text(pydantic_model_as_yaml(space_configuration))

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
        ],
    )

    assert result.exit_code == 0, result.output
    expected_output = "Success! Created space with identifier"
    assert expected_output in result.output
    assert result.output.strip().endswith(ml_multi_cloud_sample_store.identifier)


def test_create_discovery_space_success_new_sample_store(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
    space_configuration_file = pathlib.Path(
        "plugins/actuators/example_actuator/yamls/discoveryspace.yaml"
    )
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--new-sample-store",
        ],
    )
    assert result.exit_code == 0
    expected_output = (
        "INFO:   A new sample store was requested.\n"
        "        Sample store default referenced in the space definition will be ignored.\n"
        "Success! Created space with identifier:"
    )
    assert result.output.startswith(expected_output)


@requires_sqlite_3_38
def test_create_discovery_space_success_with_latest_samplestore(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
    space_configuration_file = pathlib.Path(
        "plugins/actuators/example_actuator/yamls/discoveryspace.yaml"
    )
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "--new-sample-store",
        ],
    )
    assert result.exit_code == 0

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--use-latest",
            "samplestore",
        ],
    )
    assert result.exit_code == 0
    expected_output = (
        "INFO:   The latest sample store was requested to be reused.\n"
        "        Sample Stores referenced in the space definition will be ignored and replaced with"
    )
    assert result.output.startswith(expected_output)


def test_create_discovery_space_dry_run_with_sample_store_file(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    ml_multi_cloud_sample_store_configuration_file: pathlib.Path,
    sql_store: SQLResourceStore,
) -> None:
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    space_configuration_file = pathlib.Path(
        "examples/optimization_test_functions/space.yaml"
    )

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            str(space_configuration_file),
            "--with",
            f"store={ml_multi_cloud_sample_store_configuration_file}",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    sample_stores = sql_store.getResourceIdentifiersOfKind(
        kind=CoreResourceKinds.SAMPLESTORE
    )
    assert sample_stores.empty


def test_create_discovery_space_dry_run_new_sample_store(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    sql_store: SQLResourceStore,
) -> None:
    space_configuration_file = pathlib.Path(
        "plugins/actuators/example_actuator/yamls/discoveryspace.yaml"
    )
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            str(space_configuration_file),
            "--new-sample-store",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    sample_stores = sql_store.getResourceIdentifiersOfKind(
        kind=CoreResourceKinds.SAMPLESTORE
    )
    assert sample_stores.empty


def test_create_discovery_space_fail_new_sample_store_with_replay(
    tmp_path: pathlib.Path,
) -> None:
    space_configuration_file = pathlib.Path(
        "examples/ml-multi-cloud/ml_multicloud_space.yaml"
    )
    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--new-sample-store",
        ],
    )

    assert result.exit_code == 1, result.output
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "ERROR:  You cannot use --new-sample-store with a space that uses the replay actuator.\n"
        "HINT:   Provide a sampleStoreIdentifier in the space configuration.\n"
    )
    assert result.output == expected_output


def test_create_discovery_space_success_set_sample_store(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    space_configuration_file = pathlib.Path(
        "examples/ml-multi-cloud/ml_multicloud_space.yaml"
    )

    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--set",
            f'sampleStoreIdentifier="{ml_multi_cloud_sample_store.identifier}"',
        ],
    )

    assert result.exit_code == 0, result.output
    expected_output = "Success! Created space with identifier"
    assert expected_output in result.output
    assert result.output.strip().endswith(ml_multi_cloud_sample_store.identifier)


def test_create_discovery_space_success_with_sample_store_from_file_with_replay_actuator(
    tmp_path: pathlib.Path,
    ml_multi_cloud_sample_store_configuration_file: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    space_configuration_file = pathlib.Path(
        "examples/ml-multi-cloud/ml_multicloud_space.yaml"
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "space",
            "-f",
            space_configuration_file,
            "--with",
            f"store={ml_multi_cloud_sample_store_configuration_file}",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Success! Created sample store with identifier" in result.output
    assert "Success! Created space with identifier" in result.output
