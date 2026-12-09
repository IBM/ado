# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import pathlib
import typing

import pydantic
import typer
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from rich.status import Status

from ado.cli.models.parameters import AdoGetCommandParameters
from ado.cli.models.types import (
    AdoGetSupportedOutputFormats,
)
from ado.cli.utils.generic.wrappers import get_sql_store
from ado.cli.utils.output.prints import (
    ADO_SPINNER_GETTING_OUTPUT_READY,
    ADO_SPINNER_QUERYING_DB,
    ERROR,
    console_print,
)
from ado.cli.utils.queries.parser import prepare_query_filters_for_db
from ado.cli.utils.resources.formatters import (
    build_resource_listing_dataframe,
    format_default_ado_get_multiple_resources,
    time_since_timestamp,
    timedelta_to_string,
)
from ado.core import DiscoverySpaceResource
from ado.core.discoveryspace.config import (
    DiscoverySpaceConfiguration,
    SpaceHierarchy,
)
from ado.core.resources import CoreResourceKinds
from ado.schema.entityspace import EntitySpaceRepresentation
from ado.schema.point import SpacePoint

if typing.TYPE_CHECKING:
    import pandas as pd


def get_discovery_space(parameters: AdoGetCommandParameters) -> None:
    """Retrieve discovery spaces and print them in the requested output format.

    The retrieval mode depends on the parameters:

    - If ``matching_point`` is set, lists the spaces that contain that point.
    - Else if ``matching_space`` is set, lists the spaces that match the given
      space configuration file or existing space identifier.
    - Otherwise, lists or fetches discovery spaces using the standard
      resource handler.

    Args:
        parameters: The parameters of the ``ado get`` command.
    """

    if parameters.matching_point:
        from ado.cli.utils.resources.handlers import handle_ado_get

        matching_spaces = _find_spaces_matching_point(parameters)

        # For TABLE and CSV formats, use DataFrame
        if parameters.output_format in {
            AdoGetSupportedOutputFormats.TABLE,
            AdoGetSupportedOutputFormats.CSV,
        }:
            output_df = format_default_ado_get_multiple_resources(
                resources=build_resource_listing_dataframe(
                    resources={space.identifier: space for space in matching_spaces},
                    resource_kind=CoreResourceKinds.DISCOVERYSPACE,
                    sort_by_age_descending=True,
                ),
                resource_kind=CoreResourceKinds.DISCOVERYSPACE,
            )
            handle_ado_get(
                parameters=parameters,
                dataframe=output_df,
                resource_type=CoreResourceKinds.DISCOVERYSPACE,
            )
        else:
            # For structured formats, use resources
            handle_ado_get(
                parameters=parameters,
                resources=matching_spaces,
                resource_type=CoreResourceKinds.DISCOVERYSPACE,
            )

        return

    if parameters.matching_space:
        from ado.cli.utils.resources.handlers import handle_ado_get

        matching_spaces = _find_spaces_matching_space(parameters)
        # Use DataFrame for rendering
        handle_ado_get(
            parameters=parameters,
            dataframe=matching_spaces,
            resource_type=CoreResourceKinds.DISCOVERYSPACE,
        )
        return

    # Standard case: use unified handler with resource_type
    from ado.cli.utils.resources.handlers import handle_ado_get

    handle_ado_get(
        parameters=parameters, resource_type=CoreResourceKinds.DISCOVERYSPACE
    )


def _find_spaces_matching_point(
    parameters: AdoGetCommandParameters,
) -> list[DiscoverySpaceResource]:

    if (
        not parameters.matching_point.exists()
        or not parameters.matching_point.is_file()
    ):
        console_print(
            f"{ERROR}{parameters.matching_point.resolve()} does not exist or is not a file.",
            stderr=True,
        )
        raise typer.Exit(1)

    try:
        target_point = SpacePoint.model_validate(
            yaml.load(parameters.matching_point.read_text(), Loader=SafeLoader)
        )
    except pydantic.ValidationError:
        raise

    experiment_selectors = []
    for reference in target_point.experiments or []:
        experiment_selectors.extend(
            prepare_query_filters_for_db(
                {
                    "config.experiments": {
                        "experiments": {"identifier": reference.experimentIdentifier}
                    }
                }
            )
        )

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )

    with Status(ADO_SPINNER_QUERYING_DB):
        spaces_matching_experiments: list[DiscoverySpaceResource] = list(
            sql_store.getResourcesOfKind(
                kind=CoreResourceKinds.DISCOVERYSPACE.value,
                field_selectors=experiment_selectors,
            ).values()
        )

    return [
        space
        for space in spaces_matching_experiments
        if EntitySpaceRepresentation(space.config.entitySpace).isPointInSpace(
            point=target_point.entity, allow_partial_matches=True
        )
    ]


def _find_spaces_matching_space(
    parameters: AdoGetCommandParameters,
) -> "pd.DataFrame":
    """Find the discovery spaces that match a reference space.

    The reference space is read from ``parameters.matching_space``, which is
    either a path to a space configuration YAML file or the identifier of an
    existing discovery space in the metastore. Candidate spaces are
    pre-filtered on the reference space's experiment identifiers, then
    compared to it on entity space and measurement space. Spaces whose entity
    space or base experiments are undefined or disjoint are excluded.

    Args:
        parameters: The parameters of the ``ado get`` command. The
            ``matching_space`` and ``show_details`` fields are used.

    Returns:
        A DataFrame with one row per matching space, sorted by age
        descending. It is empty if no spaces match. Unless
        ``parameters.show_details`` is set, only the default columns are
        included.

    Raises:
        typer.Exit: If the space configuration file is not valid.
    """

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )

    if isinstance(parameters.matching_space, pathlib.Path):
        with Status("Validating input") as spinner:
            try:
                space_configuration = DiscoverySpaceConfiguration.model_validate(
                    yaml.load(parameters.matching_space.read_text(), Loader=SafeLoader)
                )
            except pydantic.ValidationError as error:
                spinner.stop()
                console_print(
                    f"{ERROR}The space configuration provided was not valid:\n{error}",
                    stderr=True,
                )
                raise typer.Exit(1) from error
    else:
        with Status(ADO_SPINNER_QUERYING_DB):
            space_resource: DiscoverySpaceResource = sql_store.getResource(
                identifier=parameters.matching_space,
                kind=CoreResourceKinds.DISCOVERYSPACE,
                raise_error_if_no_resource=True,
            )
            space_configuration = space_resource.config

    # Pre-filtering on experiment identifiers allows us to check less things by hand
    target_base_experiment_identifiers = {
        experiment.experimentIdentifier
        for experiment in (
            space_configuration.convert_experiments_to_reference_list().experiments
            or []
        )
    }
    with Status("Preparing query") as spinner:
        matching_spaces_by_id: dict[str, DiscoverySpaceResource] = {}
        for identifier in target_base_experiment_identifiers:
            for query_filter in [
                {"config.experiments": {"experiments": {"identifier": identifier}}},
                {"config.experiments": {"experimentIdentifier": identifier}},
            ]:
                selectors = prepare_query_filters_for_db(query_filter)
                spinner.update(ADO_SPINNER_QUERYING_DB)
                spaces = sql_store.getResourcesOfKind(
                    kind=CoreResourceKinds.DISCOVERYSPACE.value,
                    field_selectors=selectors,
                )
                matching_spaces_by_id.update(spaces)

        spaces_matching_experiments = list(matching_spaces_by_id.values())

        spinner.update(ADO_SPINNER_GETTING_OUTPUT_READY)
        import pandas as pd

        result_rows = []
        for space_resource in spaces_matching_experiments:
            entity_space_match = space_resource.config.compare_entity_space(
                reference_space=space_configuration,
            )
            if entity_space_match in {
                SpaceHierarchy.UNDEFINED,
                SpaceHierarchy.DISJOINT,
            }:
                continue

            measurement_space_comparison = (
                space_resource.config.compare_measurement_space(
                    reference_space=space_configuration,
                )
            )
            if measurement_space_comparison.base_experiment_match in {
                SpaceHierarchy.UNDEFINED,
                SpaceHierarchy.DISJOINT,
            }:
                continue

            result_rows.append(
                {
                    "IDENTIFIER": space_resource.identifier,
                    "NAME": space_resource.config.metadata.name,
                    "DESCRIPTION": space_resource.config.metadata.labels,
                    "AGE": time_since_timestamp(space_resource.created),
                    "ENTITY_SPACE_MATCH": entity_space_match.value,
                    "BASE_EXPERIMENT_MATCH": measurement_space_comparison.base_experiment_match.value,
                    "VERSION_MATCH": (
                        measurement_space_comparison.version_match.value
                        if measurement_space_comparison.version_match
                        else None
                    ),
                    "PARAMETERIZATION_MATCH": (
                        measurement_space_comparison.parameterization_match.value
                        if measurement_space_comparison.parameterization_match
                        else None
                    ),
                }
            )

        result_df = pd.DataFrame(result_rows)

    if result_df.empty:
        return result_df

    result_df = result_df.sort_values(by="AGE", ascending=False)
    result_df = result_df.reset_index(drop=True)
    result_df["AGE"] = result_df["AGE"].apply(
        lambda age: timedelta_to_string(age.total_seconds())
    )

    default_columns = [
        "IDENTIFIER",
        "NAME",
        "AGE",
        "ENTITY_SPACE_MATCH",
        "BASE_EXPERIMENT_MATCH",
        "VERSION_MATCH",
        "PARAMETERIZATION_MATCH",
    ]

    return result_df if parameters.show_details else result_df[default_columns]
