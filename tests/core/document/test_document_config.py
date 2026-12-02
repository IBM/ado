# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib

import pydantic
import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core.document.config import (
    DocumentConfiguration,
    RelatedResource,
    StudyDocumentMetadata,
)
from ado.core.metadata import ConfigurationMetadata
from ado.utilities.output import pydantic_model_as_yaml


def test_document_configuration_requires_content() -> None:
    """DocumentConfiguration requires content."""
    with pytest.raises(pydantic.ValidationError):
        DocumentConfiguration.model_validate({})


def test_document_configuration_default_content_type() -> None:
    """DocumentConfiguration defaults contentType to markdown."""
    config = DocumentConfiguration(content="Example report")
    assert config.contentType == "markdown"


def test_document_configuration_round_trip_yaml() -> None:
    """DocumentConfiguration round-trips through YAML."""
    config = DocumentConfiguration(
        content="# Report\n\nBody text",
        contentType="markdown",
        relatedResources=[
            RelatedResource(id="operation-abc-12345678", role="parent"),
        ],
        metadata={"name": "Test report"},
    )
    yaml_text = pydantic_model_as_yaml(config)
    restored = DocumentConfiguration.model_validate(
        yaml.load(yaml_text, Loader=SafeLoader)
    )
    assert restored == config


def test_document_configuration_html_round_trip_yaml() -> None:
    """DocumentConfiguration with HTML contentType round-trips through YAML."""
    config = DocumentConfiguration(
        content="<html><body><h1>Report</h1></body></html>",
        contentType="html",
        relatedResources=[
            RelatedResource(id="operation-abc-12345678", role="parent"),
        ],
        metadata={"name": "HTML report"},
    )
    yaml_text = pydantic_model_as_yaml(config)
    restored = DocumentConfiguration.model_validate(
        yaml.load(yaml_text, Loader=SafeLoader)
    )
    assert restored == config
    assert restored.contentType == "html"


def test_document_configuration_from_fixture(
    document_configuration_file: pathlib.Path,
) -> None:
    """Document fixture validates as DocumentConfiguration.

    Args:
        document_configuration_file: Path to a document configuration YAML file.
    """
    config = DocumentConfiguration.model_validate(
        yaml.load(document_configuration_file.read_text(), Loader=SafeLoader)
    )
    assert config.content.startswith("# Operation report")
    assert config.relatedResources == [
        RelatedResource(id="operation-test-12345678", role="parent"),
    ]
    assert config.contentType == "markdown"


def test_document_configuration_from_html_fixture(
    document_html_configuration_file: pathlib.Path,
) -> None:
    """HTML document fixture validates as DocumentConfiguration.

    Args:
        document_html_configuration_file: Path to a document configuration YAML file with HTML content.
    """
    config = DocumentConfiguration.model_validate(
        yaml.load(document_html_configuration_file.read_text(), Loader=SafeLoader)
    )
    assert config.contentType == "html"
    assert "<h1>Operation report</h1>" in config.content


def test_document_configuration_rich_markdown() -> None:
    """__rich__ includes metadata and renders markdown content."""
    from rich.console import Console

    config = DocumentConfiguration(
        content="# Report\n\nBody",
        relatedResources=[
            RelatedResource(id="operation-abc-12345678", role="parent"),
        ],
        metadata={
            "name": "Test report",
            "description": "A description",
            "todo": ["Run baseline", "Analyse results"],
        },
    )
    console = Console()
    with console.capture() as capture:
        console.print(config)
    output = capture.get()
    assert "Test report" in output
    assert "A description" in output
    assert "operation-abc-12345678 (parent)" in output
    assert "Report" in output
    assert "# Report" not in output
    assert "Body" in output
    assert "Todo:" in output
    assert "Run baseline" in output
    assert "Analyse results" in output


def test_document_metadata_without_todo_is_configuration_metadata() -> None:
    """Metadata without todo uses ConfigurationMetadata and keeps extra entries."""
    config = DocumentConfiguration(
        content="Body", metadata={"name": "Report", "owner": "alice"}
    )
    assert type(config.metadata) is ConfigurationMetadata
    assert config.metadata.model_extra == {"owner": "alice"}
    restored = DocumentConfiguration.model_validate(
        yaml.load(pydantic_model_as_yaml(config), Loader=SafeLoader)
    )
    assert restored == config


def test_study_document_metadata_round_trip_yaml() -> None:
    """Metadata with todo uses StudyDocumentMetadata, keeps extras, and round-trips."""
    config = DocumentConfiguration(
        content="Body",
        metadata={"name": "study-x", "todo": ["Run baseline"], "owner": "alice"},
    )
    assert isinstance(config.metadata, StudyDocumentMetadata)
    assert config.metadata.todo == ["Run baseline"]
    assert config.metadata.model_extra == {"owner": "alice"}
    restored = DocumentConfiguration.model_validate(
        yaml.load(pydantic_model_as_yaml(config), Loader=SafeLoader)
    )
    assert restored == config
    assert isinstance(restored.metadata, StudyDocumentMetadata)


def test_document_configuration_rich_html() -> None:
    """__rich__ includes metadata and prints HTML source for html content."""
    from rich.console import Console

    html_body = "<html><body><h1>Report</h1></body></html>"
    config = DocumentConfiguration(
        content=html_body,
        contentType="html",
        metadata={"name": "HTML report"},
    )
    console = Console()
    with console.capture() as capture:
        console.print(config)
    output = capture.get()
    assert "HTML report" in output
    assert html_body in output


def test_study_document_template_asset_validates(agents_dir: pathlib.Path) -> None:
    """The study document template asset validates as a DocumentConfiguration.

    Args:
        agents_dir: Path to the repository's agents directory.
    """
    template_path = (
        agents_dir
        / "skills/ado-create-study-document/assets/study-document-template.yaml"
    )
    data = yaml.load(template_path.read_text(), Loader=SafeLoader)
    config = DocumentConfiguration.model_validate(data)
    assert isinstance(config.metadata, StudyDocumentMetadata)
    assert config.metadata.name == "study-cplex-mip"


def test_resource_yaml_document_template_asset_validates(
    agents_dir: pathlib.Path,
) -> None:
    """The document template asset validates as a DocumentConfiguration.

    Args:
        agents_dir: Path to the repository's agents directory.
    """
    template_path = (
        agents_dir / "skills/ado-create-resource-yaml/assets/document-template.yaml"
    )
    data = yaml.load(template_path.read_text(), Loader=SafeLoader)
    config = DocumentConfiguration.model_validate(data)
    assert config.contentType == "markdown"
    assert len(config.relatedResources) == 1
