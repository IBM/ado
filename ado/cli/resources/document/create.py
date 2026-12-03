# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pydantic
import typer
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from rich.status import Status

from ado.cli.models.parameters import AdoCreateCommandParameters
from ado.cli.utils.generic.wrappers import get_sql_store
from ado.cli.utils.output.prints import (
    ADO_CREATE_DRY_RUN_CONFIG_VALID,
    ADO_SPINNER_SAVING_TO_DB,
    ERROR,
    SUCCESS,
    console_print,
    magenta,
)
from ado.cli.utils.pydantic.updaters import override_values_in_pydantic_model
from ado.core.document.config import DocumentConfiguration
from ado.core.document.resource import DocumentResource
from ado.metastore.base import ResourcesDoNotExistError


def create_document(parameters: AdoCreateCommandParameters) -> str | None:
    """Create a document resource from a YAML configuration file.

    Args:
        parameters: The parameters of the create command, including the configuration
            file.

    Returns:
        The identifier of the created document, or None if this is a dry run.

    Raises:
        typer.Exit: If the configuration is invalid or related resources do not exist.
    """
    try:
        document_configuration = DocumentConfiguration.model_validate(
            yaml.load(
                parameters.resource_configuration_file.read_text(), Loader=SafeLoader
            )
        )
    except pydantic.ValidationError as error:
        console_print(
            f"{ERROR}The document provided was not valid:",
            stderr=True,
        )
        console_print(error, stderr=True, use_markup=False)
        raise typer.Exit(1) from error

    if parameters.override_values:
        document_configuration = override_values_in_pydantic_model(
            model=document_configuration,
            override_values=parameters.override_values,
        )

    if parameters.dry_run:
        console_print(ADO_CREATE_DRY_RUN_CONFIG_VALID, stderr=True)
        return None

    resource_to_be_created = DocumentResource(config=document_configuration)

    sql = get_sql_store(project_context=parameters.ado_configuration.project_context)

    if document_configuration.relatedResources:
        related_ids = [r.id for r in document_configuration.relatedResources]
        try:
            sql.has_resources_with_identifiers(related_ids, raise_if_missing=True)
        except ResourcesDoNotExistError as e:
            console_print(
                f"{ERROR}Unknown related resource identifier(s): "
                f"{', '.join(sorted(e.missing_ids))}",
                stderr=True,
            )
            raise typer.Exit(1) from e

    with Status(ADO_SPINNER_SAVING_TO_DB):
        sql.addResource(resource_to_be_created)
        # add relationships to db
        for related in document_configuration.relatedResources:
            if related.role == "parent":
                sql.addRelationship(
                    subjectIdentifier=related.id,
                    objectIdentifier=resource_to_be_created.identifier,
                )
            else:
                sql.addRelationship(
                    subjectIdentifier=resource_to_be_created.identifier,
                    objectIdentifier=related.id,
                )

    console_print(
        f"{SUCCESS}Created document with identifier "
        f"{magenta(resource_to_be_created.identifier)}",
        stderr=True,
    )

    return resource_to_be_created.identifier
