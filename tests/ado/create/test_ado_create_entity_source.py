# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
from collections.abc import Callable

from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.core.samplestore.config import (
    SampleStoreConfiguration,
    SampleStoreModuleConf,
    SampleStoreSpecification,
)
from ado.metastore.project import ProjectContext
from ado.utilities.output import pydantic_model_as_yaml
from tests.fixtures.shared_mysql_instance import MySqlConnectionDetails


def test_create_sample_store_dry_run_success(
    tmp_path: pathlib.Path,
    ml_multi_cloud_sample_store_configuration_file: pathlib.Path,
) -> None:
    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "-f",
            ml_multi_cloud_sample_store_configuration_file,
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "The configuration passed is valid!\n"
    )
    assert result.output == expected_output


def test_create_sample_store_dry_run_name_only_sql(
    tmp_path: pathlib.Path,
) -> None:
    """A name-only SQLSampleStore YAML passes a create dry-run.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    sample_store_file = tmp_path / "name_only_sample_store.yaml"
    sample_store_file.write_text(
        pydantic_model_as_yaml(
            SampleStoreConfiguration(
                specification=SampleStoreSpecification(
                    module=SampleStoreModuleConf(moduleClass="SQLSampleStore")
                )
            )
        )
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "-f",
            sample_store_file,
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "The configuration passed is valid!" in result.output


def test_create_sample_store_dry_run_failure(
    tmp_path: pathlib.Path, ml_multi_cloud_sample_store_configuration_file: pathlib.Path
) -> None:

    invalid_sample_store_configuration_file = tmp_path / "invalid_sample_store.yaml"
    invalid_sample_store_configuration_file.write_text(
        ml_multi_cloud_sample_store_configuration_file.read_text()
        + "\nnonexistent-key: hello"
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "-f",
            invalid_sample_store_configuration_file,
            "--dry-run",
        ],
    )

    assert result.exit_code == 1
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\n"
        "ERROR:  The sample store configuration provided was not valid:\n"
    )
    assert result.output.startswith(expected_output)


def test_create_sample_store_success(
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
    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "-f",
            ml_multi_cloud_sample_store_configuration_file,
        ],
    )

    assert result.exit_code == 0, result.output
    expected_output = "Success! Created sample store with identifier"
    assert result.output.startswith(expected_output)


def test_create_sample_store_success_new_sample_store(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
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

    assert result.exit_code == 0, result.output
    expected_output = (
        "INFO:   A new SQLSampleStore was requested.\n"
        "Success! Created sample store with identifier"
    )
    assert result.output.startswith(expected_output)


def test_create_sample_store_failure_because_hardcoded_storage_location(
    tmp_path: pathlib.Path,
    mysql_test_instance: MySqlConnectionDetails,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    ado_sql_sample_store_with_storagelocation: SampleStoreConfiguration,
) -> None:

    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    sample_store_file = tmp_path / "temp_es.yaml"
    sample_store_file.write_text(
        pydantic_model_as_yaml(ado_sql_sample_store_with_storagelocation)
    )
    result = runner.invoke(
        ado,
        [
            "create",
            "samplestore",
            "-f",
            sample_store_file,
        ],
    )
    assert result.exit_code == 1
    expected_output = (
        "ERROR:  The storageLocation section must be empty when creating sample stores. "
        "It will be set automatically based on the context information.\n"
        "HINT:   Remove the storageLocation field and retry.\n"
    )
    assert result.output == expected_output
