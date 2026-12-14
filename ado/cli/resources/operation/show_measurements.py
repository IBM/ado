# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from rich.status import Status

from ado.cli.models.parameters import AdoShowMeasurementsCommandParameters
from ado.cli.utils.generic.wrappers import get_sql_store
from ado.cli.utils.output.dataframes import df_to_output
from ado.cli.utils.output.prints import (
    ADO_SPINNER_QUERYING_DB,
    INFO,
    console_print,
    magenta,
)
from ado.cli.utils.resources.experiments import parse_cli_from_experiment
from ado.cli.utils.resources.properties import add_properties_to_dataframe
from ado.core.discoveryspace.space import DiscoverySpace
from ado.metastore.base import (
    NoRelatedResourcesError,
    ResourceDoesNotExistError,
)


def show_operation_measurements(
    parameters: AdoShowMeasurementsCommandParameters,
) -> None:
    """Show measurements for all entities in an operation.

    Args:
        parameters: The command parameters including the operation identifier,
            output format, property format, and optional filters.

    Raises:
        NoRelatedResourcesError: If the operation is not related to any space.
        ResourceDoesNotExistError: If the operation resource does not exist.
    """
    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )

    with Status(ADO_SPINNER_QUERYING_DB) as status:
        try:
            space = DiscoverySpace.from_operation_id(
                operation_id=parameters.resource_id,
                project_context=parameters.ado_configuration.project_context,
                metadata_store=sql_store,
            )
        except (ResourceDoesNotExistError, NoRelatedResourcesError):
            status.stop()
            raise

        status.update("Fetching measurements")
        output_df = space.complete_measurement_request_with_results_timeseries(
            operation_id=parameters.resource_id,
            output_format=parameters.measurements_property_format.value,
            limit_to_properties=parameters.properties,
            aggregation_method=parameters.aggregation_method,
        )

    if parameters.from_experiment is not None and not output_df.empty:
        requested_experiment_references = parse_cli_from_experiment(
            from_experiment=parameters.from_experiment,
        )
        entity_identifiers_matching_experiments = {
            e.identifier
            for e in space.sampledEntities()
            if len(e.observedPropertyValues) > 0
            and any(
                r in e.experimentReferences for r in requested_experiment_references
            )
        }
        output_df = output_df[
            output_df["identifier"].isin(entity_identifiers_matching_experiments)
        ]

        if output_df.empty:
            console_print(
                f"{INFO}No entities with measurements from experiments "
                f"{magenta(', '.join(r.fully_qualified_parameterized_experiment_identifier for r in requested_experiment_references))} "
                f"were found in [i]operation {magenta(parameters.resource_id)}[/i].",
                stderr=True,
            )
            return

    if parameters.include_properties is not None and not output_df.empty:
        constitutive_property_identifiers = [
            constitutive_property.identifier
            for constitutive_property in space.entitySpace.constitutiveProperties
        ]
        output_df = add_properties_to_dataframe(
            df=output_df,
            include_properties=parameters.include_properties,
            experiments=space.measurementSpace.experiments,
            constitutive_property_identifiers=constitutive_property_identifiers,
        )

    df_to_output(
        df=output_df,
        output_format=parameters.measurements_output_format.value,
        output_file=parameters.output_file,
        no_trunc=parameters.no_trunc,
    )
