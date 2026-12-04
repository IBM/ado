# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the --max-hops flag in the ado show related command."""

import pathlib
from collections.abc import Callable

from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.core import (
    DiscoverySpaceResource,
    OperationResource,
    SampleStoreResource,
)
from ado.metastore.project import ProjectContext
from ado.metastore.sql.utils import _MAX_HIERARCHY_HOPS
from ado.metastore.sqlstore import SQLResourceStore
from tests.conftest import requires_sqlite_3_38


@requires_sqlite_3_38
def test_show_related_max_hops_default_excludes_grandparent(
    tmp_path: pathlib.Path,
    sql_store_with_resources_preloaded: SQLResourceStore,
    valid_ado_project_context: ProjectContext,
    discovery_space_resource: DiscoverySpaceResource,
    operation_resource: OperationResource,
    sample_store_resource: SampleStoreResource,
    create_active_ado_context: Callable,
) -> None:
    """Without --max-hops the default of 1 hop is used (samplestore not visible from operation).

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        sql_store_with_resources_preloaded: Fixture providing a SQL resource store preloaded with resources.
        valid_ado_project_context: Fixture providing a valid project context.
        discovery_space_resource: Fixture providing a discovery space resource.
        operation_resource: Fixture providing an operation resource.
        sample_store_resource: Fixture providing a sample store resource.
        create_active_ado_context: Fixture that creates and activates an ado context for the project context.
    """
    runner = CliRunner()
    create_active_ado_context(
        runner=runner,
        path=tmp_path,
        project_context=valid_ado_project_context,
    )

    result = runner.invoke(
        ado,
        [
            "show",
            "related",
            "operation",
            operation_resource.identifier,
        ],
    )

    assert result.exit_code == 0
    assert discovery_space_resource.identifier in result.output
    # samplestore is 2 hops away; must be absent with the default of 1 hop
    assert sample_store_resource.identifier not in result.output


@requires_sqlite_3_38
def test_show_related_max_hops_1_excludes_grandparent(
    tmp_path: pathlib.Path,
    sql_store_with_resources_preloaded: SQLResourceStore,
    valid_ado_project_context: ProjectContext,
    discovery_space_resource: DiscoverySpaceResource,
    operation_resource: OperationResource,
    sample_store_resource: SampleStoreResource,
    create_active_ado_context: Callable,
) -> None:
    """--max-hops 1 from an operation returns only the direct parent (discoveryspace).

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        sql_store_with_resources_preloaded: Fixture providing a SQL resource store preloaded with resources.
        valid_ado_project_context: Fixture providing a valid project context.
        discovery_space_resource: Fixture providing a discovery space resource.
        operation_resource: Fixture providing an operation resource.
        sample_store_resource: Fixture providing a sample store resource.
        create_active_ado_context: Fixture that creates and activates an ado context for the project context.
    """
    runner = CliRunner()
    create_active_ado_context(
        runner=runner,
        path=tmp_path,
        project_context=valid_ado_project_context,
    )

    result = runner.invoke(
        ado,
        [
            "show",
            "related",
            "operation",
            operation_resource.identifier,
            "--max-hops",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert discovery_space_resource.identifier in result.output
    # samplestore is 2 hops away; must be absent
    assert sample_store_resource.identifier not in result.output


@requires_sqlite_3_38
def test_show_related_max_hops_2_includes_grandparent(
    tmp_path: pathlib.Path,
    sql_store_with_resources_preloaded: SQLResourceStore,
    valid_ado_project_context: ProjectContext,
    discovery_space_resource: DiscoverySpaceResource,
    operation_resource: OperationResource,
    sample_store_resource: SampleStoreResource,
    create_active_ado_context: Callable,
) -> None:
    """--max-hops 2 from an operation returns both discoveryspace and samplestore.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        sql_store_with_resources_preloaded: Fixture providing a SQL resource store preloaded with resources.
        valid_ado_project_context: Fixture providing a valid project context.
        discovery_space_resource: Fixture providing a discovery space resource.
        operation_resource: Fixture providing an operation resource.
        sample_store_resource: Fixture providing a sample store resource.
        create_active_ado_context: Fixture that creates and activates an ado context for the project context.
    """
    runner = CliRunner()
    create_active_ado_context(
        runner=runner,
        path=tmp_path,
        project_context=valid_ado_project_context,
    )

    result = runner.invoke(
        ado,
        [
            "show",
            "related",
            "operation",
            operation_resource.identifier,
            "--max-hops",
            "2",
        ],
    )

    assert result.exit_code == 0
    assert discovery_space_resource.identifier in result.output
    assert sample_store_resource.identifier in result.output


@requires_sqlite_3_38
def test_show_related_max_hops_zero_is_rejected(
    tmp_path: pathlib.Path,
    sql_store_with_resources_preloaded: SQLResourceStore,
    valid_ado_project_context: ProjectContext,
    operation_resource: OperationResource,
    create_active_ado_context: Callable,
) -> None:
    """--max-hops 0 must be rejected (minimum valid value is 1).

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        sql_store_with_resources_preloaded: Fixture providing a SQL resource store preloaded with resources.
        valid_ado_project_context: Fixture providing a valid project context.
        operation_resource: Fixture providing an operation resource.
        create_active_ado_context: Fixture that creates and activates an ado context for the project context.
    """
    runner = CliRunner()
    create_active_ado_context(
        runner=runner,
        path=tmp_path,
        project_context=valid_ado_project_context,
    )

    result = runner.invoke(
        ado,
        [
            "show",
            "related",
            "operation",
            operation_resource.identifier,
            "--max-hops",
            "0",
        ],
    )

    assert result.exit_code != 0


@requires_sqlite_3_38
def test_show_related_max_hops_above_maximum_is_rejected(
    tmp_path: pathlib.Path,
    sql_store_with_resources_preloaded: SQLResourceStore,
    valid_ado_project_context: ProjectContext,
    operation_resource: OperationResource,
    create_active_ado_context: Callable,
) -> None:
    """--max-hops values above _MAX_HIERARCHY_HOPS must be rejected.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        sql_store_with_resources_preloaded: Fixture providing a SQL resource store preloaded with resources.
        valid_ado_project_context: Fixture providing a valid project context.
        operation_resource: Fixture providing an operation resource.
        create_active_ado_context: Fixture that creates and activates an ado context for the project context.
    """
    runner = CliRunner()
    create_active_ado_context(
        runner=runner,
        path=tmp_path,
        project_context=valid_ado_project_context,
    )

    result = runner.invoke(
        ado,
        [
            "show",
            "related",
            "operation",
            operation_resource.identifier,
            "--max-hops",
            str(_MAX_HIERARCHY_HOPS + 1),
        ],
    )

    assert result.exit_code != 0
