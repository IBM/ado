# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
import typing
from typing import Annotated

import typer

from ado.cli.models.parameters import AdoShowStatsCommandParameters
from ado.cli.models.types import (
    AdoShowStatsSupportedOutputFormats,
    AdoShowStatsSupportedResourceTypes,
)
from ado.cli.resources.data_container.show_stats import show_datacontainer_stats
from ado.cli.resources.discovery_space.show_stats import (
    show_discovery_space_stats,
)
from ado.cli.resources.operation.show_stats import show_operation_stats
from ado.cli.resources.sample_store.show_stats import show_samplestore_stats
from ado.cli.utils.input.parsers import (
    enum_choice_with_plural_parser,
    parse_key_value_pairs,
)
from ado.cli.utils.output.prints import (
    ERROR,
    console_print,
)
from ado.cli.utils.queries.parser import (
    prepare_query_filters_for_db,
)

if typing.TYPE_CHECKING:
    from ado.cli.core.config import AdoConfiguration


SHOW_STATS_FOR_RESOURCES_HELP = """
Show full in-depth statistics for one or more resources.

Examples:

# Show stats for all operations
ado show stats operation

# Show stats for a specific discovery space
ado show stats discoveryspace <space-id>

# Show stats for the latest operation as JSON
ado show stats operation --use-latest -o json

# Show stats for samplestores matching a label
ado show stats samplestore -l key=value
"""


def show_stats_for_resources(
    ctx: typer.Context,
    resource_type: Annotated[
        AdoShowStatsSupportedResourceTypes,
        typer.Argument(
            ...,
            help="The kind of the resource to show full statistics for.",
            show_default=False,
            parser=enum_choice_with_plural_parser(AdoShowStatsSupportedResourceTypes),
            metavar=f"[{'|'.join(m.value for m in AdoShowStatsSupportedResourceTypes)}]",
        ),
    ],
    ids: Annotated[
        list[str] | None,
        typer.Argument(
            ...,
            help="The ids of the resources to show statistics for.",
            show_default=False,
        ),
    ] = None,
    use_latest: Annotated[
        bool,
        typer.Option(
            "--use-latest",
            help="Show stats for the latest identifier of the selected resource type. "
            "Ignored if resource identifiers are also specified.",
            show_default=False,
        ),
    ] = False,
    filters: Annotated[
        list[str] | None,
        typer.Option(
            "--filter",
            "-q",
            help="""
            Filter results by values contained in the resources. Will return all resources that match
            the input. Can be specified multiple times to ensure all filters are matched.

            Inputs must be specified in the form of key=value, where key is a path in the resource
            and value is a JSON document.

            Please refer to the documentation provided for more information and examples:
            https://ibm.github.io/ado/latest/cli-reference/#searching-and-filtering
            """,
            show_default=False,
        ),
    ] = None,
    labels: Annotated[
        list[str] | None,
        typer.Option(
            "--label",
            "-l",
            help="""
            Filter results by labels contained in the resources' metadata.
            Can be specified multiple times.

            Labels need to be specified in the form of key=value.
            """,
            show_default=False,
        ),
    ] = None,
    output_format: Annotated[
        AdoShowStatsSupportedOutputFormats,
        typer.Option(
            "--output",
            "-o",
            help="The format in which to output the statistics. "
            "Options: table (rich console table), md-table (markdown table), "
            "csv (CSV format), json (JSON), yaml (YAML).",
        ),
    ] = AdoShowStatsSupportedOutputFormats.TABLE.value,
    output_file: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--output-file",
            help="Write output to the specified file instead of stdout.",
            file_okay=True,
            dir_okay=False,
            writable=True,
            resolve_path=True,
            show_default=False,
        ),
    ] = None,
    show_details: Annotated[
        bool,
        typer.Option(
            "--details",
            help="Output additional information on each object, such as names and descriptions.",
            show_default=True,
        ),
    ] = False,
    render_output: Annotated[
        bool,
        typer.Option(
            "--render",
            help="Render the output in the console. Only supported for markdown table output.",
        ),
    ] = False,
) -> None:
    """Show full in-depth statistics for one or more resources.

    Args:
        ctx: The Typer context; its ``obj`` holds the ado configuration.
        resource_type: The kind of the resource to show full statistics for.
        ids: The ids of the resources to show statistics for.
        use_latest: Show stats for the latest identifier of the selected resource
            type. Ignored if resource identifiers are also specified.
        filters: Filter results by values contained in the resources. Will return
            all resources that match the input. Can be specified multiple times to
            ensure all filters are matched. Inputs must be specified in the form of
            key=value, where key is a path in the resource and value is a JSON
            document. Please refer to the documentation provided for more
            information and examples:
            https://ibm.github.io/ado/latest/cli-reference/#searching-and-filtering.
        labels: Filter results by labels contained in the resources' metadata. Can
            be specified multiple times. Labels need to be specified in the form of
            key=value.
        output_format: The format in which to output the statistics. Options: table
            (rich console table), md-table (markdown table), csv (CSV format), json
            (JSON), yaml (YAML).
        output_file: Write output to the specified file instead of stdout.
        show_details: Output additional information on each object, such as names
            and descriptions.
        render_output: Render the output in the console. Only supported for markdown
            table output.

    Raises:
        typer.Exit: If no resource IDs are specified or matching resources are not found.
    """
    ado_configuration: AdoConfiguration = ctx.obj

    if use_latest:
        from ado.cli.utils.generic.common import get_effective_resource_id

        resource_id = get_effective_resource_id(
            explicit_resource_id=ids[0] if ids else None,
            resource_type=resource_type.value,
            project_context=ado_configuration.project_context,
        )
        ids = [resource_id]

    try:
        filter_conditions = prepare_query_filters_for_db(parse_key_value_pairs(filters))
        if labels:
            for parsed_label in parse_key_value_pairs(labels):
                for k, v in parsed_label.items():
                    filter_conditions.extend(
                        prepare_query_filters_for_db({"config.metadata.labels": {k: v}})
                    )
    except ValueError as e:
        console_print(f"{ERROR}{e}", stderr=True)
        raise typer.Exit(1) from e

    parameters = AdoShowStatsCommandParameters(
        ado_configuration=ado_configuration,
        output_format=output_format,
        output_file=output_file,
        filters=filter_conditions if (filters or labels) else None,
        render_output=render_output,
        resource_ids=ids,
        show_details=show_details,
    )

    method_mapping = {
        AdoShowStatsSupportedResourceTypes.DISCOVERY_SPACE: show_discovery_space_stats,
        AdoShowStatsSupportedResourceTypes.OPERATION: show_operation_stats,
        AdoShowStatsSupportedResourceTypes.SAMPLE_STORE: show_samplestore_stats,
        AdoShowStatsSupportedResourceTypes.DATA_CONTAINER: show_datacontainer_stats,
    }

    method_mapping[resource_type](parameters=parameters)


def register_show_stats_command(app: typer.Typer) -> None:
    """Register the 'stats' subcommand onto the given typer app.

    Args:
        app: The typer application to register the command on.
    """
    app.command(
        name="stats",
        help=SHOW_STATS_FOR_RESOURCES_HELP,
        no_args_is_help=True,
    )(show_stats_for_resources)
