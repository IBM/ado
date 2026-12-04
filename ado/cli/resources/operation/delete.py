# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from rich.status import Status

from ado.cli.models.parameters import AdoDeleteCommandParameters
from ado.cli.utils.generic.wrappers import (
    get_sql_store,
)
from ado.cli.utils.output.prints import (
    ADO_SPINNER_DELETING_FROM_DB,
    ADO_SPINNER_QUERYING_DB,
)
from ado.core.resources import CoreResourceKinds
from ado.metastore.base import (
    ResourceDoesNotExistError,
    ResourceHasChildrenError,
)


def delete_operation(parameters: AdoDeleteCommandParameters) -> None:
    """Delete a single operation.

    Args:
        parameters: Delete command parameters containing the operation id and options.

    Raises:
        ResourceDoesNotExistError: If the operation does not exist.
        ResourceHasChildrenError: If the operation has non-DataContainer dependent resources.
        Exception: Any error raised while deleting from the database is
            re-raised. This includes NotSupportedOnSQLiteError if the
            running-operations check is not supported on SQLite,
            RunningOperationsPreventingDeletionError if running operations are
            using the same sample store, and DeleteFromDatabaseError.
    """
    resource_id = parameters.resource_ids[0]

    sql = get_sql_store(project_context=parameters.ado_configuration.project_context)
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        if not sql.containsResourceWithIdentifier(
            identifier=resource_id,
            kind=CoreResourceKinds.OPERATION,
        ):
            raise ResourceDoesNotExistError(
                resource_id=resource_id, kind=CoreResourceKinds.OPERATION
            )

        children_resources = sql.getRelatedObjectResourceIdentifiers(
            identifier=resource_id
        )
        # DataContainer children are handled atomically inside the metastore
        # transaction; only block on non-DataContainer children here.
        non_data_container_children = children_resources[
            children_resources["TYPE"] != CoreResourceKinds.DATACONTAINER.value
        ]
        if not non_data_container_children.empty:
            status.stop()
            raise ResourceHasChildrenError(
                resource_id=resource_id,
                kind=CoreResourceKinds.OPERATION,
                children_resources=non_data_container_children,
            )

        status.update(ADO_SPINNER_DELETING_FROM_DB)
        try:
            sql.delete_operation(
                identifier=resource_id,
                ignore_running_operations=parameters.force,
            )
        except Exception:
            status.stop()
            raise
