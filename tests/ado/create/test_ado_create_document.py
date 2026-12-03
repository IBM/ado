# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
from collections.abc import Callable

import yaml

try:
    from yaml import CSafeDumper as SafeDumper
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeDumper, SafeLoader  # type: ignore[assignment]
from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.core import DataContainerResource
from ado.core.datacontainer.resource import DataContainer
from ado.core.document.config import DocumentConfiguration, RelatedResource
from ado.core.document.resource import DocumentResource
from ado.core.resources import CoreResourceKinds
from ado.metastore.project import ProjectContext
from ado.metastore.sqlstore import SQLResourceStore


def test_create_document_dry_run_success(tmp_path: pathlib.Path) -> None:
    """Dry-run validates a document configuration without persisting it.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    document_file = "tests/fixtures/document.yaml"
    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            document_file,
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "The configuration passed is valid!" in result.output


def test_create_document_dry_run_failure(tmp_path: pathlib.Path) -> None:
    """Dry-run rejects an invalid document configuration.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    document_file = pathlib.Path("tests/fixtures/document.yaml")
    invalid_document_file = tmp_path / "invalid.yaml"
    document_configuration = yaml.load(document_file.read_text(), Loader=SafeLoader)
    del document_configuration["content"]
    invalid_document_file.write_text(
        yaml.dump(document_configuration, Dumper=SafeDumper)
    )

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            invalid_document_file,
            "--dry-run",
        ],
    )
    assert result.exit_code == 1
    assert "The document provided was not valid:" in result.output


def test_create_document(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
    """Create persists a document resource with no related resources.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_project_context: Project context the test runs against.
        create_active_ado_context: Factory that creates an ado context from a project
            context and makes it active for a CLI runner.
    """
    document_file = tmp_path / "document.json"
    document_file.write_text(
        DocumentConfiguration(
            content="# Report\n\nBody.\n",
            metadata={"name": "Create test report"},
        ).model_dump_json()
    )
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            str(document_file),
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.output.startswith("Success! Created document with identifier")


def test_create_document_with_parent_relationship(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    sql_store: SQLResourceStore,
) -> None:
    """Create writes a parent→document edge for role parent.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_project_context: Project context the test runs against.
        create_active_ado_context: Factory that creates an ado context from a project
            context and makes it active for a CLI runner.
        sql_store: SQL resource store of the project context.
    """
    parent = DataContainerResource(config=DataContainer(data={"key": "parent"}))
    parent.identifier = "dc-document-parent"
    sql_store.addResource(parent)

    document_file = tmp_path / "document_parent.json"
    document_file.write_text(
        DocumentConfiguration(
            content="# Report\n",
            metadata={"name": "Parent link report"},
            relatedResources=[
                RelatedResource(id=parent.identifier, role="parent"),
            ],
        ).model_dump_json()
    )

    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            str(document_file),
        ],
    )
    assert result.exit_code == 0, result.output

    document_id = result.output.strip().rsplit(maxsplit=1)[-1]
    parents = sql_store.getRelatedSubjectResourceIdentifiers(identifier=document_id)
    assert parent.identifier in set(parents["IDENTIFIER"])


def test_create_document_with_child_relationship(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    sql_store: SQLResourceStore,
) -> None:
    """Create writes a document→child edge for role child.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_project_context: Project context the test runs against.
        create_active_ado_context: Factory that creates an ado context from a project
            context and makes it active for a CLI runner.
        sql_store: SQL resource store of the project context.
    """
    child = DataContainerResource(config=DataContainer(data={"key": "child"}))
    child.identifier = "dc-document-child"
    sql_store.addResource(child)

    document_file = tmp_path / "document_child.json"
    document_file.write_text(
        DocumentConfiguration(
            content="# Report\n",
            metadata={"name": "Child link report"},
            relatedResources=[
                RelatedResource(id=child.identifier, role="child"),
            ],
        ).model_dump_json()
    )

    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            str(document_file),
        ],
    )
    assert result.exit_code == 0, result.output

    document_id = result.output.strip().rsplit(maxsplit=1)[-1]
    children = sql_store.getRelatedObjectResourceIdentifiers(identifier=document_id)
    assert child.identifier in set(children["IDENTIFIER"])


def test_create_document_unknown_related_resource(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    sql_store: SQLResourceStore,
) -> None:
    """Create fails when a related resource id does not exist.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_project_context: Project context the test runs against.
        create_active_ado_context: Factory that creates an ado context from a project
            context and makes it active for a CLI runner.
        sql_store: SQL resource store of the project context.
    """
    document_file = tmp_path / "document_missing.json"
    document_file.write_text(
        DocumentConfiguration(
            content="# Report\n",
            metadata={"name": "Missing related"},
            relatedResources=[
                RelatedResource(id="i-do-not-exist", role="parent"),
            ],
        ).model_dump_json()
    )

    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "create",
            "document",
            "-f",
            str(document_file),
        ],
    )
    assert result.exit_code == 1
    assert "Unknown related resource identifier" in result.output
    documents = sql_store.getResourceIdentifiersOfKind(kind=CoreResourceKinds.DOCUMENT)
    assert documents.empty


def test_get_document_config_round_trip(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
    sql_store: SQLResourceStore,
) -> None:
    """Get document -o config returns the stored configuration.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_project_context: Project context the test runs against.
        create_active_ado_context: Factory that creates an ado context from a project
            context and makes it active for a CLI runner.
        sql_store: SQL resource store of the project context.
    """
    config = DocumentConfiguration.model_validate(
        yaml.load(
            pathlib.Path("tests/fixtures/document.yaml").read_text(), Loader=SafeLoader
        )
    )
    resource = DocumentResource(config=config)
    sql_store.addResource(resource)

    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "get",
            "document",
            resource.identifier,
            "-o",
            "config",
        ],
    )

    assert result.exit_code == 0
    restored = DocumentConfiguration.model_validate(
        yaml.load(result.output, Loader=SafeLoader)
    )
    assert restored.content == config.content
    assert restored.relatedResources == [
        RelatedResource(id="operation-test-12345678", role="parent"),
    ]
