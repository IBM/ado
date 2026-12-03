# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import logging
import pathlib
import typing

import pydantic
import rich.rule
import typer
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from rich.console import RenderableType
from rich.status import Status

from ado.cli.models.types import (
    AdoEditSupportedEditors,
    AdoGetSupportedOutputFormats,
    AdoShowTraceSupportedOutputFormats,
)
from ado.cli.utils.generic.wrappers import get_sql_store
from ado.cli.utils.output.dataframes import df_to_output
from ado.cli.utils.output.prints import (
    ADO_GET_CONFIG_ONLY_WHEN_SINGLE_RESOURCE,
    ADO_INFO_EMPTY_DATAFRAME,
    ADO_SPINNER_GETTING_OUTPUT_READY,
    ADO_SPINNER_QUERYING_DB,
    ADO_SPINNER_SAVING_TO_DB,
    ERROR,
    INFO,
    SUCCESS,
    console_print,
    cyan,
)
from ado.cli.utils.resources.formatters import (
    format_ado_get_stats_for_datacontainers,
    format_ado_get_stats_for_operations,
    format_ado_get_stats_for_samplestores,
    format_ado_get_stats_for_spaces,
    format_default_ado_get_multiple_resources,
    format_default_ado_get_single_resource,
    format_discovery_space_properties,
    format_resource_for_ado_get_custom_format,
)
from ado.core import DiscoverySpaceResource
from ado.core.metadata import ConfigurationMetadata
from ado.metastore.base import ResourceDoesNotExistError
from ado.utilities.output import pydantic_model_as_yaml
from ado.utilities.rich import dataframe_to_rich_table

logger = logging.getLogger(__name__)

if typing.TYPE_CHECKING:
    import pandas as pd

    from ado.cli.models.parameters import (
        AdoGetCommandParameters,
        AdoShowTraceCommandParameters,
        AdoUpgradeCommandParameters,
    )
    from ado.core import ADOResource, CoreResourceKinds
    from ado.metastore.project import ProjectContext
    from ado.metastore.sqlstore import SQLResourceStore


def resolve_related_to_identifiers(
    source_kind: "CoreResourceKinds",
    source_id: str,
    requested_kind: "CoreResourceKinds",
    sql_store: "SQLResourceStore",
) -> set[str]:
    """Return the set of *requested_kind* resource identifiers related to *source_id*.

    Traverses the full resource relationship graph in both directions, so multi-hop
    relationships (e.g. operations related to a store via a space) are included.

    Args:
        source_kind: The kind of the source resource.
        source_id: The identifier of the source resource.
        requested_kind: The kind of resources to return.
        sql_store: The SQL store to query.

    Returns:
        A (possibly empty) set of identifiers of *requested_kind* resources
        related to *source_id*.

    Raises:
        ResourceDoesNotExistError: When the source resource does not exist.
    """
    if not sql_store.containsResourceWithIdentifier(
        identifier=source_id, kind=source_kind
    ):
        raise ResourceDoesNotExistError(resource_id=source_id, kind=source_kind)

    related = sql_store.get_resources_by_relationship(
        kind=source_kind,
        identifier=source_id,
        relationship="both",
        identifiers_only=True,
    )
    return related.get(requested_kind, set())


def _render_dataframe_table_output(
    df: "pd.DataFrame", parameters: "AdoGetCommandParameters"
) -> None:
    """Render a DataFrame as a rich table or print the empty-data message.

    Args:
        df: The DataFrame to render.
        parameters: The parameters of the get command, including the output file and
            truncation options.
    """
    import rich.box

    if df.empty:
        console_print(ADO_INFO_EMPTY_DATAFRAME, stderr=True)
        return

    if parameters.output_file:
        do_not_truncate = True
    else:
        do_not_truncate = (
            ["IDENTIFIER"] if not parameters.no_trunc else parameters.no_trunc
        )

    table = dataframe_to_rich_table(
        df,
        box=rich.box.SQUARE,
        show_index=True,
        show_edge=True,
        do_not_truncate_columns=do_not_truncate,
    )
    _write_or_print_output(table, parameters.output_file)


def _render_dataframe_csv_output(
    df: "pd.DataFrame", parameters: "AdoGetCommandParameters"
) -> None:
    """Render a DataFrame as CSV or print the empty-data message to stderr.

    Args:
        df: DataFrame to render.
        parameters: Command parameters; uses output_file to determine the
            output destination.
    """
    if df.empty:
        console_print(ADO_INFO_EMPTY_DATAFRAME, stderr=True)
        return

    _write_or_print_output(df.to_csv(index=False), parameters.output_file, raw=True)


def _build_dataframe_from_resources(
    parameters: "AdoGetCommandParameters",
    resources: "list[ADOResource] | ADOResource",
    fill_nan_with: str | None = None,
) -> "pd.DataFrame":
    """Build a DataFrame from one or more pre-fetched resources.

    Args:
        parameters: The parameters of the get command, including the output options.
        resources: The resource or resources to build the DataFrame from.
        fill_nan_with: The value that replaces NaN values, or None to keep them.

    Returns:
        A DataFrame with one row per resource, including any requested
        discovery space property columns; empty if no resources are given.
        NaN values are replaced when ``fill_nan_with`` is provided.
    """
    import pandas as pd

    resource_list = resources if isinstance(resources, list) else [resources]
    if not resource_list:
        return pd.DataFrame()
    rows = []
    for resource in resource_list:
        row = format_default_ado_get_single_resource(
            resource=resource, show_details=parameters.show_details
        )
        if parameters.include_properties and isinstance(
            resource, DiscoverySpaceResource
        ):
            for identifier, value in format_discovery_space_properties(
                resource,
                parameters.include_properties,
                parameters.no_trunc,
            ).items():
                row[identifier] = value
        rows.append(row)
    df = pd.concat(rows, ignore_index=True)
    if fill_nan_with is not None:
        df = df.fillna(fill_nan_with)
    return df


def _build_table_output_dataframe(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    dataframe: "pd.DataFrame | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> "pd.DataFrame":
    """Build the DataFrame used by table-like get output formats.

    Args:
        parameters: The parameters of the get command, including the resource
            identifier.
        resource_type: The kind of the resources to query from the metastore.
        dataframe: A pre-built DataFrame to return as is.
        resources: Pre-fetched resources to build the DataFrame from.

    Returns:
        The provided dataframe if given, otherwise a DataFrame built from the
        provided resources or from the resources queried from the metastore.

    Raises:
        ResourceDoesNotExistError: If the specified resource does not exist.
        typer.Exit: If resource_type is None when dataframe and resources are None.
    """
    if dataframe is not None:
        return dataframe

    if resources is not None:
        return _build_dataframe_from_resources(parameters, resources)

    if resource_type is None:
        console_print(
            f"{ERROR}resource_type must be provided when dataframe and resources are None",
            stderr=True,
        )
        raise typer.Exit(1)

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        if not parameters.resource_id:
            resources_df = sql_store.getResourceIdentifiersOfKind(
                kind=resource_type.value,
                field_selectors=parameters.field_selectors,
                details=parameters.show_details,
            )

            if parameters.related_to is not None:
                source_kind, source_id = parameters.related_to
                related_ids = resolve_related_to_identifiers(
                    source_kind=source_kind,
                    source_id=source_id,
                    requested_kind=resource_type,
                    sql_store=sql_store,
                )
                resources_df = resources_df[
                    resources_df["IDENTIFIER"].isin(related_ids)
                ].reset_index(drop=True)

            if (
                parameters.include_properties
                and resource_type.value == "discoveryspace"
            ):
                fetched = list(
                    sql_store.getResources(resources_df["IDENTIFIER"].tolist()).values()
                )
                status.update(ADO_SPINNER_GETTING_OUTPUT_READY)
                return _build_dataframe_from_resources(
                    parameters, fetched, fill_nan_with="-"
                )

            status.update(ADO_SPINNER_GETTING_OUTPUT_READY)
            return format_default_ado_get_multiple_resources(
                resources=resources_df,
                resource_kind=resource_type,
            )

        resource = sql_store.getResource(
            identifier=parameters.resource_id, kind=resource_type
        )

        if not resource:
            status.stop()
            raise ResourceDoesNotExistError(
                resource_id=parameters.resource_id, kind=resource_type
            )

        return _build_dataframe_from_resources(parameters, resource)


def handle_ado_get(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None" = None,
    dataframe: "pd.DataFrame | None" = None,
    resources: "list[ADOResource] | ADOResource | None" = None,
) -> None:
    """
    Unified handler for all ado get commands.

    Delegates to format-specific handlers that fetch data efficiently.

    Args:
        parameters: Command parameters including output format and filters
        resource_type: Type of resource to fetch (for DB queries)
        dataframe: Pre-built DataFrame (for custom data sources)
        resources: Pre-fetched resources (for custom filtering)

    Raises:
        NotImplementedError: If the requested output format is not supported.
    """
    match parameters.output_format:
        case AdoGetSupportedOutputFormats.NAME:
            _handle_name_format(parameters, resource_type, dataframe, resources)
        case AdoGetSupportedOutputFormats.TABLE:
            _handle_table_format(parameters, resource_type, dataframe, resources)
        case AdoGetSupportedOutputFormats.CSV:
            _handle_csv_format(parameters, resource_type, dataframe, resources)
        case AdoGetSupportedOutputFormats.RAW:
            _handle_raw_format(parameters, resource_type)
        case (
            AdoGetSupportedOutputFormats.YAML
            | AdoGetSupportedOutputFormats.JSON
            | AdoGetSupportedOutputFormats.CONFIG
        ):
            _handle_structured_formats(parameters, resource_type, resources)
        case _:
            raise NotImplementedError(
                f"Output format {parameters.output_format} is not implemented"
            )


def _handle_name_format(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    dataframe: "pd.DataFrame | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> None:
    """
    Handle NAME output format - output identifiers only (most efficient).

    Args:
        parameters: The parameters of the get command; supplies the output file and
            the identifier column override.
        resource_type: The kind of the resources being output.
        dataframe: A dataframe holding the resources. When provided, identifiers
            are read from its identifier column.
        resources: The resources to output. Used when no dataframe is provided.

    Raises:
        ValueError: If an identifier column (either "IDENTIFIER" or the value of
            parameters.no_trunc if it's a list with a single element) is not found
            in the provided dataframe.
        typer.Exit: With code 1 if no dataframe or resources are provided and
            ``resource_type`` is None.
        ResourceDoesNotExistError: If ``parameters.resource_id`` does not exist
            in the metastore.
    """

    # If dataframe provided, extract identifier column
    if dataframe is not None:
        if dataframe.empty:
            console_print(ADO_INFO_EMPTY_DATAFRAME, stderr=True)
            return

        identifier_column = (
            parameters.no_trunc[0]
            if isinstance(parameters.no_trunc, list) and len(parameters.no_trunc) == 1
            else "IDENTIFIER"
        )
        if identifier_column not in dataframe.columns:
            raise ValueError(
                f"Identifier column '{identifier_column}' not found in dataframe. "
                f"Available columns: {', '.join(dataframe.columns)}"
            )
        output = "\n".join(
            str(identifier) for identifier in dataframe[identifier_column]
        )
        _write_or_print_output(output, parameters.output_file)
        return

    # If resources provided, extract identifiers
    if resources is not None:
        if isinstance(resources, list):
            output = "\n".join(resource.identifier for resource in resources)
        else:
            output = resources.identifier
        _write_or_print_output(output, parameters.output_file)
        return

    # Otherwise use efficient DB query
    if resource_type is None:
        console_print(
            f"{ERROR}resource_type must be provided when dataframe and resources are None",
            stderr=True,
        )
        raise typer.Exit(1)

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        if parameters.resource_id:
            # Single resource: verify it exists and output its identifier
            if not sql_store.containsResourceWithIdentifier(
                identifier=parameters.resource_id, kind=resource_type
            ):
                status.stop()
                raise ResourceDoesNotExistError(
                    resource_id=parameters.resource_id, kind=resource_type
                )
            status.stop()
            _write_or_print_output(parameters.resource_id, parameters.output_file)
        else:
            # Multiple resources: use efficient getResourceIdentifiersOfKind
            identifiers_df = sql_store.getResourceIdentifiersOfKind(
                kind=resource_type.value,
                field_selectors=parameters.field_selectors,
                details=False,
            )

            if parameters.related_to is not None:
                source_kind, source_id = parameters.related_to
                related_ids = resolve_related_to_identifiers(
                    source_kind=source_kind,
                    source_id=source_id,
                    requested_kind=resource_type,
                    sql_store=sql_store,
                )
                identifiers_df = identifiers_df[
                    identifiers_df["IDENTIFIER"].isin(related_ids)
                ].reset_index(drop=True)

            status.stop()
            if identifiers_df.empty:
                console_print(ADO_INFO_EMPTY_DATAFRAME, stderr=True)
                return
            # Output one identifier per line
            output = "\n".join(
                str(identifier) for identifier in identifiers_df["IDENTIFIER"]
            )
            _write_or_print_output(output, parameters.output_file)


def _build_output_dataframe_with_stats(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    dataframe: "pd.DataFrame | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> "pd.DataFrame":
    """Build the DataFrame for table-like output formats.

    Args:
        parameters: Command parameters, including show_stats and filter options.
        resource_type: Type of resource being listed; required when dataframe
            and resources are both None.
        dataframe: Pre-built DataFrame to use directly, if provided.
        resources: Pre-fetched resources to build a DataFrame from, if provided.

    Returns:
        DataFrame with base columns and, when show_stats is set, additional
        statistics columns appended.
    """
    output_df = _build_table_output_dataframe(
        parameters=parameters,
        resource_type=resource_type,
        dataframe=dataframe,
        resources=resources,
    )
    if parameters.show_stats:
        output_df = _add_stats_columns(
            base_df=output_df,
            parameters=parameters,
            resource_type=resource_type,
        )
    return output_df


def _handle_table_format(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    dataframe: "pd.DataFrame | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> None:
    """Handle TABLE output format - render DataFrame as table.

    Args:
        parameters: The parameters of the get command, including the output options.
        resource_type: The kind of the resources to output.
        dataframe: A pre-built DataFrame to render.
        resources: Pre-fetched resources to render.
    """
    output_df = _build_output_dataframe_with_stats(
        parameters=parameters,
        resource_type=resource_type,
        dataframe=dataframe,
        resources=resources,
    )
    return _render_dataframe_table_output(output_df, parameters)


def _handle_csv_format(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    dataframe: "pd.DataFrame | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> None:
    """Handle CSV output format - render the table DataFrame as CSV.

    Args:
        parameters: The parameters of the get command, including the output options.
        resource_type: The kind of the resources to output.
        dataframe: A pre-built DataFrame to render.
        resources: Pre-fetched resources to render.
    """
    output_df = _build_output_dataframe_with_stats(
        parameters=parameters,
        resource_type=resource_type,
        dataframe=dataframe,
        resources=resources,
    )
    return _render_dataframe_csv_output(output_df, parameters)


def _add_stats_columns(
    base_df: "pd.DataFrame",
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
) -> "pd.DataFrame":
    """Add measurement/space/store/container statistics columns to the base table DataFrame.

    Supported for:
    - operations (columns: TOTAL_MEASUREMENTS, SUCCESSFUL_MEASUREMENTS, FAILED_MEASUREMENTS,
      SAMPLED_ENTITIES — entities with at least one measurement, whether
      successful, failed, or both)
    - discovery spaces (columns: EXPERIMENTS, OPERATIONS, EXPLORE_OPS,
      SAMPLED_ENTITIES)
    - sample stores (columns: ENTITIES, RESULTS, EXPERIMENTS)
    - data containers (columns: TABLES, LOCATIONS, KEY_VALUES, DATA_BYTES)

    For any other resource type the handler prints an error message and exits
    with code 1.

    Args:
        base_df: The DataFrame to add the statistics columns to.
        parameters: The parameters of the get command, including the output options.
        resource_type: The kind of the resources in the DataFrame.

    Returns:
        The base DataFrame with the statistics columns added, or the base
        DataFrame unchanged if it is empty.

    Raises:
        typer.Exit: If resource_type is not supported for statistics.
    """
    from ado.core import CoreResourceKinds

    _SUPPORTED = {
        CoreResourceKinds.OPERATION,
        CoreResourceKinds.DISCOVERYSPACE,
        CoreResourceKinds.SAMPLESTORE,
        CoreResourceKinds.DATACONTAINER,
    }
    if resource_type not in _SUPPORTED:
        console_print(
            f"{ERROR}The '--stats' flag is only supported for operations, "
            f"discovery spaces, sample stores, and data containers.",
            stderr=True,
        )
        raise typer.Exit(1)

    if base_df.empty:
        return base_df

    # Add stats columns.
    sql_store_for_stats = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )
    with Status(ADO_SPINNER_GETTING_OUTPUT_READY) as status:
        if resource_type == CoreResourceKinds.DISCOVERYSPACE:
            output_df = format_ado_get_stats_for_spaces(
                base_df,
                sql_store_for_stats,
                spinner=status,
            )
        elif resource_type == CoreResourceKinds.SAMPLESTORE:
            output_df = format_ado_get_stats_for_samplestores(
                base_df,
                sql_store_for_stats,
                spinner=status,
            )
        elif resource_type == CoreResourceKinds.DATACONTAINER:
            output_df = format_ado_get_stats_for_datacontainers(
                base_df,
                sql_store_for_stats,
                spinner=status,
            )
        else:
            output_df = format_ado_get_stats_for_operations(
                base_df,
                sql_store_for_stats,
                spinner=status,
            )

    return output_df


def _inject_stats_into_resources(
    resources: "list[ADOResource] | ADOResource",
    resource_type: "CoreResourceKinds | None",
    parameters: "AdoGetCommandParameters",
) -> None:
    """Set ``metadata['stats']`` on each of the given resources.

    The statistics are computed in a single bulk query. Their keys are the
    lower-cased statistics column names (e.g. ``total_measurements``).

    Args:
        resources: A resource or a list of resources to add statistics to.
        resource_type: The kind of the resources. For kinds without statistics
            an error is printed and the command exits with code 1.
        parameters: Command parameters, used to locate the metastore.
    """
    import pandas as pd

    resource_list = resources if isinstance(resources, list) else [resources]

    stats_df = _add_stats_columns(
        base_df=pd.DataFrame({"IDENTIFIER": [r.identifier for r in resource_list]}),
        parameters=parameters,
        resource_type=resource_type,
    )
    stats = stats_df.drop(columns="IDENTIFIER").rename(columns=str.lower)
    for resource, resource_stats in zip(
        resource_list, stats.to_dict(orient="records"), strict=True
    ):
        resource.metadata["stats"] = resource_stats


def _handle_raw_format(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
) -> None:
    """Handle RAW output format - output raw dict representation.

    Args:
        parameters: The parameters of the get command, including the resource identifier
            and output file.
        resource_type: The kind of the resource to output.

    Raises:
        typer.Exit: If resource_id or resource_type is not provided.
    """
    if not parameters.resource_id:
        console_print(
            f"{ERROR}Raw output mode is available only when specifying a resource_id",
            stderr=True,
        )
        raise typer.Exit(1)

    if resource_type is None:
        console_print(
            f"{ERROR}resource_type must be provided for RAW format",
            stderr=True,
        )
        raise typer.Exit(1)

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )
    with Status(ADO_SPINNER_QUERYING_DB):
        resources = sql_store.getResourceRaw(parameters.resource_id)

    output_content = format_resource_for_ado_get_custom_format(
        to_print=resources, parameters=parameters
    )

    _write_or_print_output(output_content, parameters.output_file)


def _handle_structured_formats(
    parameters: "AdoGetCommandParameters",
    resource_type: "CoreResourceKinds | None",
    resources: "list[ADOResource] | ADOResource | None",
) -> None:
    """Handle YAML, JSON, CONFIG formats.

    Args:
        parameters: The parameters of the get command, including the output format and
            options.
        resource_type: The kind of the resources to output.
        resources: Pre-fetched resources to output.

    Raises:
        ResourceDoesNotExistError: If the specified resource does not exist.
        typer.Exit: If format requirements are not met or resource_type is None.
    """
    # Validate CONFIG format requirements
    if (
        parameters.output_format == AdoGetSupportedOutputFormats.CONFIG
        and not parameters.resource_id
        and resources is None
    ):
        console_print(f"{ERROR}{ADO_GET_CONFIG_ONLY_WHEN_SINGLE_RESOURCE}", stderr=True)
        raise typer.Exit(1)

    # If resources provided, use them
    if resources is not None:
        if parameters.show_stats:
            _inject_stats_into_resources(
                resources=resources,
                resource_type=resource_type,
                parameters=parameters,
            )
        output_content = format_resource_for_ado_get_custom_format(
            to_print=resources, parameters=parameters
        )
        _write_or_print_output(output_content, parameters.output_file)
        return

    # Otherwise fetch from DB
    if resource_type is None:
        console_print(
            f"{ERROR}resource_type must be provided when resources are None",
            stderr=True,
        )
        raise typer.Exit(1)

    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        if parameters.resource_id:
            fetched_resources = sql_store.getResource(
                identifier=parameters.resource_id, kind=resource_type
            )
            if not fetched_resources:
                status.stop()
                raise ResourceDoesNotExistError(
                    resource_id=parameters.resource_id, kind=resource_type
                )
        else:
            all_resources = sql_store.getResourcesOfKind(
                kind=resource_type.value,
                field_selectors=parameters.field_selectors,
            )
            if parameters.related_to is not None:
                source_kind, source_id = parameters.related_to
                related_ids = resolve_related_to_identifiers(
                    source_kind=source_kind,
                    source_id=source_id,
                    requested_kind=resource_type,
                    sql_store=sql_store,
                )
                fetched_resources = [
                    r for rid, r in all_resources.items() if rid in related_ids
                ]
            else:
                fetched_resources = list(all_resources.values())

    if parameters.show_stats:
        _inject_stats_into_resources(
            resources=fetched_resources,
            resource_type=resource_type,
            parameters=parameters,
        )

    output_content = format_resource_for_ado_get_custom_format(
        to_print=fetched_resources, parameters=parameters
    )

    _write_or_print_output(output_content, parameters.output_file)


def _write_or_print_output(
    content: str | RenderableType,
    output_file: pathlib.Path | None,
    raw: bool = False,
) -> None:
    """Helper to write to file or print to console.

    Args:
        content: String content or rich renderable to output
        output_file: Optional file path. If provided, content is written to file.
        raw: If True, string content is written verbatim to stdout, bypassing
            rich processing (markup, highlighting, trailing newline).
    """
    import sys

    if output_file:
        # Convert to string if it's a rich renderable
        if not isinstance(content, str):
            from ado.utilities.rich import render_to_string

            content = render_to_string(content, auto_width=True)
        output_file.write_text(content)
        console_print(f"{SUCCESS}Output written to {output_file}", stderr=True)
    elif raw:
        sys.stdout.write(str(content))
        sys.stdout.flush()
    else:
        console_print(content)


def print_related_resources(
    resource_id: str,
    resource_type: "CoreResourceKinds",
    sql: "SQLResourceStore",
    hide_banner: bool = False,
    max_hops: int | None = None,
) -> None:
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        if not sql.containsResourceWithIdentifier(identifier=resource_id):
            status.stop()
            raise ResourceDoesNotExistError(resource_id=resource_id, kind=resource_type)

        status.update("Finding related resources")
        related_resources = sql.get_resources_by_relationship(
            kind=resource_type,
            identifier=resource_id,
            max_hops=max_hops,
            identifiers_only=True,
        )

    if not related_resources:
        console_print("There are no related resources", stderr=True)
        return

    if not hide_banner:
        console_print(rich.rule.Rule(title="RELATED RESOURCES"))

    for kind, identifiers in sorted(
        related_resources.items(), key=lambda kv: kv[0].value
    ):
        console_print(cyan(kind.value))
        for identifier in identifiers:
            console_print(f"  - {identifier}")


def strategic_merge_configuration_metadata(
    base: dict[str, typing.Any], patch: dict[str, typing.Any]
) -> dict[str, typing.Any]:
    """
    Strategic merge for metadata dicts: ``labels`` is merged; other top-level
    keys are replaced via ``dict.update`` (oc/kubectl style).

    Args:
        base: The metadata dictionary to merge into.
        patch: The metadata dictionary whose entries are applied to the base.

    Returns:
        A new dict with the patch applied to the base; inputs are not modified.
    """
    merged = dict(base)
    overrides = dict(patch)
    if "labels" in overrides:
        new_labels = overrides.pop("labels")
        old_labels = merged.get("labels", {})
        if new_labels is None:
            merged["labels"] = None
        elif old_labels is None:
            merged["labels"] = new_labels
        else:
            merged["labels"] = old_labels | new_labels

    return merged | overrides


def apply_patch_to_resources(
    resource_ids: list[str],
    resource_type: "CoreResourceKinds",
    project_context: "ProjectContext",
    metadata_patch: str | None,
    metadata_path: pathlib.Path | None,
) -> None:
    """Apply a metadata patch to one or more resources.

    Args:
        resource_ids: IDs of the resources to patch.
        resource_type: Kind of each resource.
        project_context: Active project context used to obtain the SQL store.
        metadata_patch: Inline YAML/JSON patch string; mutually exclusive with
            ``metadata_path``.
        metadata_path: Path to a YAML/JSON patch file; mutually exclusive with
            ``metadata_patch``.

    Raises:
        typer.Exit: With code 1 if the patch YAML is invalid or any resulting
            metadata fails validation.
    """
    try:
        raw = yaml.load(
            metadata_patch if metadata_patch is not None else metadata_path.read_text(),  # type: ignore[union-attr]
            Loader=SafeLoader,
        )
        if raw is not None and not isinstance(raw, dict):
            console_print(
                f"{ERROR}The provided metadata must be a YAML/JSON object "
                f"(mapping), not {type(raw).__name__}.",
                stderr=True,
            )
            raise typer.Exit(1)
        _ = ConfigurationMetadata.model_validate(raw)
    except (OSError, yaml.YAMLError, ValueError) as e:
        console_print(
            f"{ERROR}The provided metadata was invalid: {e}",
            stderr=True,
        )
        raise typer.Exit(1) from e

    patch_dict: dict = {} if raw is None else raw

    sql = get_sql_store(project_context=project_context)

    with Status(ADO_SPINNER_QUERYING_DB):
        sql.has_resources_with_identifiers(
            resources=resource_ids, kind=resource_type, raise_if_missing=True
        )
        resources = sql.getResources(identifiers=resource_ids)

    patched = []
    errors: list[str] = []
    for resource in resources.values():
        new_metadata = strategic_merge_configuration_metadata(
            base=resource.config.metadata.model_dump(),  # type: ignore[union-attr]
            patch=patch_dict,
        )
        try:
            resource.config.metadata = ConfigurationMetadata.model_validate(  # type: ignore[union-attr]
                new_metadata
            )
            patched.append(resource)
        except pydantic.ValidationError as e:
            errors.append(
                f"{resource.identifier}: {e}"  # type: ignore[union-attr]
            )

    if errors:
        for msg in errors:
            console_print(
                f"{ERROR}The updated metadata was invalid: {msg}", stderr=True
            )
        console_print(f"{INFO}No changes were made.", stderr=True)
        raise typer.Exit(1)

    with Status(ADO_SPINNER_SAVING_TO_DB):
        sql.update_resources(patched)

    console_print(SUCCESS, stderr=True)


def interactively_edit_resource_metadata(
    resource_id: str,
    resource_type: "CoreResourceKinds",
    project_context: "ProjectContext",
    editor: AdoEditSupportedEditors,
) -> None:
    """Open an editor to interactively edit metadata for a single resource.

    Args:
        resource_id: ID of the resource to edit.
        resource_type: Kind of the resource.
        project_context: Active project context used to obtain the SQL store.
        editor: Editor to launch.

    Raises:
        ResourceDoesNotExistError: If the resource is not found.
        typer.Exit: With code 1 on any validation or editor error.
    """
    import subprocess  # noqa: S404
    import tempfile

    import ado.cli.utils.pydantic.serializers

    sql = get_sql_store(project_context=project_context)
    with Status(ADO_SPINNER_QUERYING_DB) as status:
        resource = sql.getResource(identifier=resource_id, kind=resource_type)
        if not resource:
            status.stop()
            raise ResourceDoesNotExistError(resource_id=resource_id, kind=resource_type)

    with tempfile.TemporaryDirectory() as d:
        file = pathlib.Path(d) / pathlib.Path("tmp_metadata.yaml")
        ado.cli.utils.pydantic.serializers.serialise_pydantic_model(
            model=resource.config.metadata,
            output_path=file,
            suppress_success_message=True,
        )

        try:
            subprocess.run([editor.value, file], check=True)  # noqa: S603
        except subprocess.CalledProcessError as e:
            console_print(f"{ERROR}The editor exited with an error: {e}", stderr=True)
            raise typer.Exit(1) from e

        new_metadata = yaml.load(file.read_text(), Loader=SafeLoader)

    try:
        resource.config.metadata = ConfigurationMetadata.model_validate(new_metadata)
    except pydantic.ValidationError as e:
        console_print(f"{ERROR}The updated metadata was invalid: {e}", stderr=True)
        raise typer.Exit(1) from e
    with Status(ADO_SPINNER_SAVING_TO_DB):
        sql.updateResource(resource)

    console_print(SUCCESS, stderr=True)


def handle_ado_upgrade(
    parameters: "AdoUpgradeCommandParameters",
    resource_type: "CoreResourceKinds",
) -> None:
    """Upgrade resources of the given type.

    Args:
        parameters: Command parameters
        resource_type: The type of resource to upgrade
    """
    sql_store = get_sql_store(
        project_context=parameters.ado_configuration.project_context
    )

    with Status(ADO_SPINNER_QUERYING_DB) as status:
        resources = sql_store.getResourcesOfKind(
            kind=resource_type.value, ignore_validation_errors=False
        )

        status.update(ADO_SPINNER_SAVING_TO_DB)
        sql_store.update_resources(list(resources.values()))

    console_print(SUCCESS)


def render_trace_output(
    measurement_requests: list,
    parameters: "AdoShowTraceCommandParameters",
    *,
    include_operation_id: bool = False,
    operation_space_map: dict[str, str] | None = None,
) -> None:
    """Render measurement trace data to the configured output format.

    This is the shared rendering step used by all ``show trace`` handlers.
    It handles YAML serialisation, DataFrame construction, column reordering,
    column hiding, and final output.

    Args:
        measurement_requests: The fetched measurement requests (already filtered).
        parameters: The ``AdoShowTraceCommandParameters`` carrying output format,
            hide_fields, no_trunc, output_file, and unroll_entities settings.
        include_operation_id: When True, each row is stamped with the request's
            own operation ID (read from ``request.operation_id``).
        operation_space_map: When not None, a mapping from operation ID to space ID.
            Each row is stamped with the space ID for its operation.
    """
    import pandas as pd

    from ado.cli.resources.trace_common import (
        REQUEST_COLUMN,
        REQUEST_COLUMNS_MOVE_TO_END,
        RESULT_COLUMN,
        RESULT_COLUMNS_MOVE_TO_END,
        build_request_level_rows,
        build_result_level_rows,
    )
    from ado.utilities.pandas import reorder_dataframe_columns

    # YAML path: serialise the raw pydantic objects and return early
    if parameters.output_format == AdoShowTraceSupportedOutputFormats.YAML:
        yaml_output = pydantic_model_as_yaml(measurement_requests)  # type: ignore[arg-type]
        if parameters.output_file:
            parameters.output_file.write_text(yaml_output)
        else:
            console_print(yaml_output)
        return

    # Build rows for the chosen view mode
    if parameters.unroll_entities:
        rows = build_result_level_rows(
            measurement_requests,
            include_operation_id=include_operation_id,
            operation_space_map=operation_space_map,
        )
        move_to_end = RESULT_COLUMNS_MOVE_TO_END
        id_col = RESULT_COLUMN.REQUEST_ID.value
        space_id_col = RESULT_COLUMN.SPACE_ID.value
        op_id_col = RESULT_COLUMN.OPERATION_ID.value
    else:
        rows = build_request_level_rows(
            measurement_requests,
            include_operation_id=include_operation_id,
            operation_space_map=operation_space_map,
        )
        move_to_end = REQUEST_COLUMNS_MOVE_TO_END
        id_col = REQUEST_COLUMN.REQUEST_ID.value
        space_id_col = REQUEST_COLUMN.SPACE_ID.value
        op_id_col = REQUEST_COLUMN.OPERATION_ID.value

    # Build move_to_start: Request ID always first, then Space ID and
    # Operation ID when present (space before operation).
    move_to_start = [id_col]
    if operation_space_map is not None:
        move_to_start.append(space_id_col)
    if include_operation_id:
        move_to_start.append(op_id_col)

    df = pd.DataFrame(rows)

    df = reorder_dataframe_columns(
        df=df,
        move_to_start=move_to_start,
        move_to_end=move_to_end,
    )

    if parameters.hide_fields:
        df = df.drop(parameters.hide_fields, axis="columns", errors="ignore")

    df_to_output(
        df=df,
        output_format=parameters.output_format.value,
        output_file=parameters.output_file,
        no_trunc=parameters.no_trunc,
    )
