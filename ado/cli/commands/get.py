# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
import typing
from typing import Annotated

import typer

from ado.cli.exceptions.handlers import (
    handle_no_related_resource,
    handle_resource_does_not_exist,
)
from ado.cli.models.parameters import AdoGetCommandParameters
from ado.cli.models.types import (
    AdoGetSupportedOutputFormats,
    AdoGetSupportedResourceTypes,
)
from ado.cli.resources.actuator.get import get_actuator
from ado.cli.resources.actuator_configuration.get import (
    get_actuator_configuration,
)
from ado.cli.resources.context.get import get_context
from ado.cli.resources.data_container.get import get_data_container
from ado.cli.resources.discovery_space.get import get_discovery_space
from ado.cli.resources.document.get import get_document
from ado.cli.resources.experiment.get import get_experiment
from ado.cli.resources.operation.get import get_operation
from ado.cli.resources.operator.get import get_operator
from ado.cli.resources.sample_store.get import get_sample_store
from ado.cli.utils.input.parsers import (
    enum_choice_with_plural_parser,
    parse_key_value_pairs,
    resource_shorthands_to_full_names,
)
from ado.cli.utils.output.prints import (
    ERROR,
    INFO,
    WARN,
    console_print,
)
from ado.cli.utils.queries.parser import (
    prepare_query_filters_for_db,
)
from ado.core.resources import CoreResourceKinds
from ado.metastore.base import (
    NoRelatedResourcesError,
    ResourceDoesNotExistError,
)
from ado.modules.actuators.errors import (
    UnknownActuatorError,
)

if typing.TYPE_CHECKING:
    from ado.cli.core.config import AdoConfiguration

OUTPUT_CONFIGURATION_OPTIONS = "Output configuration options"
ACTUATORS_ONLY_OPTIONS = "Actuators-only options"
DISCOVERY_SPACE_ONLY_OPTIONS = "Space-only options"


GET_RESOURCE_HELP = """
List, search, and retrieve representation of resources, contexts, actuators, and operators.

See https://ibm.github.io/ado/latest/cli-reference/#ado-get
for detailed documentation and examples.

Examples:

# List sample stores
ado get samplestores

# Save the configuration of a discovery space as YAML
ado get space <space-id> -o yaml > space.yaml

# Save the list of operations as CSV
ado get operations -o csv --output-file operations.csv

# Get the latest space as YAML
ado get space --use-latest -o yaml

# Get the latest operation as YAML
ado get operation --use-latest -o yaml

# List actuators and details about them
ado get actuators --details

# List all experiments
ado get experiments

# List experiments with details
ado get experiments --details

# Get all operations related to a sample store
ado get operations --related-to samplestore=<store-id>

# Get all discovery spaces related to a sample store (name output only)
ado get spaces --related-to samplestore=<store-id> -o name

# Get all operations related to a space, filtered by name
ado get operations --related-to discoveryspace=<space-id> --filter config.metadata.name=<op-name>
"""


def get_resource(
    ctx: typer.Context,
    resource_type: Annotated[
        AdoGetSupportedResourceTypes,
        typer.Argument(
            help="The kind of the resource(s) to get.",
            show_default=False,
            parser=enum_choice_with_plural_parser(AdoGetSupportedResourceTypes),
            metavar=f"[{'|'.join(m.value for m in AdoGetSupportedResourceTypes)}]",
        ),
    ],
    resource_id: Annotated[
        str | None,
        typer.Argument(
            help=(
                "The id of the resource to get. "
                "If unspecified, the command will return all resources of the specified type "
                "(unless --use-latest is used)."
            ),
            show_default=False,
        ),
    ] = None,
    use_latest: Annotated[
        bool,
        typer.Option(
            "--use-latest",
            help="Get the latest identifier of the selected resource type. "
            "Ignored if a resource identifier is also specified.",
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
    show_details: Annotated[
        bool,
        typer.Option(
            "--details",
            help="Add DESCRIPTION and LABELS columns to table and csv output.",
            show_default=True,
        ),
    ] = False,
    show_stats: Annotated[
        bool,
        typer.Option(
            "--stats",
            help=(
                "Add statistics to table, csv, yaml and json output: for operations "
                "(TOTAL_MEASUREMENTS, SUCCESSFUL_MEASUREMENTS, FAILED_MEASUREMENTS, SAMPLED_ENTITIES), "
                "for discovery spaces (EXPERIMENTS, OPERATIONS, EXPLORE_OPS, SAMPLED_ENTITIES), "
                "for sample stores (ENTITIES, RESULTS, EXPERIMENTS), and for data containers "
                "(TABLES, LOCATIONS, KEY_VALUES, DATA_BYTES). SAMPLED_ENTITIES counts entities with at "
                "least one measurement, whether successful, failed, or both. "
                "In yaml and json output the statistics are placed under metadata.stats "
                "with lowercase keys (e.g. total_measurements)."
            ),
            show_default=False,
        ),
    ] = False,
    include_properties: Annotated[
        list[str] | None,
        typer.Option(
            "--include-properties",
            "-p",
            help=(
                "Include discovery-space properties. Specify constitutive, parameterized, "
                "optional, all, or one or more property identifiers."
            ),
            rich_help_panel=DISCOVERY_SPACE_ONLY_OPTIONS,
            show_default=False,
        ),
    ] = None,
    output_format: Annotated[
        AdoGetSupportedOutputFormats,
        typer.Option(
            "--output",
            "-o",
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
            help="Output information in a different format. The 'json', 'raw', and 'yaml' formats will output the entire resource. The 'name' format outputs only resource identifiers (similar to kubectl get -o name). The 'csv' format outputs the same data as the table, as CSV. The 'stats' format is deprecated, use --stats instead. Not all formats may be supported by all resources.",
        ),
    ] = AdoGetSupportedOutputFormats.TABLE.value,
    exclude_default: Annotated[
        bool,
        typer.Option(
            help="Exclude/Include fields using default values in the output.",
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = True,
    exclude_unset: Annotated[
        bool,
        typer.Option(
            help="Exclude/Include fields that have not been set in the output.",
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = True,
    exclude_none: Annotated[
        bool,
        typer.Option(
            help="Exclude/Include fields that have a null/None value in the output.",
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = True,
    exclude_fields: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude-field",
            help="""
            Exclude fields from the output using JSONPath expressions.
            Only supported when the output type is yaml, json, config.

            *NOTE*: depending on the exclusions requested, this command might output
            models that are not valid if passed as input to ado create commands.
            """,
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
            show_default=False,
        ),
    ] = None,
    minimize_output: Annotated[
        bool,
        typer.Option(
            "--minimize-output",
            help="""
            Make an attempt to minimize the output produced.
            This might entail applying transformations on the model, changing it from the original.

            Ignored when the output type is table or raw.
            If set, implies --exclude-default --exclude-unset --exclude-none.
            """,
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = False,
    no_trunc: Annotated[
        bool,
        typer.Option(
            "--no-trunc",
            help="""
            Prevent truncation of table content. When enabled, columns will be sized to fit all content
            without truncation. Only applies to default (table) output format.
            """,
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = False,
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
            rich_help_panel=OUTPUT_CONFIGURATION_OPTIONS,
        ),
    ] = None,
    show_deprecated: Annotated[
        bool,
        typer.Option(
            "--show-deprecated",
            help="Show deprecated experiments. Ignored unless --details is provided.",
            rich_help_panel=ACTUATORS_ONLY_OPTIONS,
        ),
    ] = False,
    matching_point: Annotated[
        pathlib.Path | None,
        typer.Option(
            help="""
            Provide a point configuration to match a space. Only for spaces.

            If set, disregards --filter and --label.
            """,
            file_okay=True,
            dir_okay=False,
            exists=True,
            show_default=False,
            rich_help_panel=DISCOVERY_SPACE_ONLY_OPTIONS,
        ),
    ] = None,
    matching_space: Annotated[
        pathlib.Path | None,
        typer.Option(
            help="""
            Provide a space YAML file as a reference to find matching spaces. Only for spaces.

            A space matches if it shares at least one experiment with the reference
            and its entity space overlaps with or is hierarchically related to the reference.

            If set, disregards --filter and --label, and uses the table output format
            (or csv if requested).
            """,
            file_okay=True,
            dir_okay=False,
            exists=True,
            show_default=False,
            rich_help_panel=DISCOVERY_SPACE_ONLY_OPTIONS,
        ),
    ] = None,
    matching_space_id: Annotated[
        str | None,
        typer.Option(
            help="""
            Provide an existing space ID as a reference to find matching spaces. Only for spaces.
            Takes precedence over --matching-space.

            A space matches if it shares at least one experiment with the reference
            and its entity space overlaps with or is hierarchically related to the reference.

            If set, disregards --filter and --label, and uses the table output format
            (or csv if requested).
            """,
            show_default=False,
            rich_help_panel=DISCOVERY_SPACE_ONLY_OPTIONS,
        ),
    ] = None,
    related_to: Annotated[
        str | None,
        typer.Option(
            "--related-to",
            help="""
            Filter results to resources related to the given source resource,
            including through multi-hop relationships.
            Specify as kind=id (e.g. samplestore=store-123).
            Incompatible with specifying a direct resource_id argument or --use-latest.
            """,
            show_default=False,
        ),
    ] = None,
) -> None:
    """List, search, and retrieve representation of resources, contexts, actuators, and operators.

    Args:
        ctx: The Typer context; its ``obj`` holds the ado configuration.
        resource_type: The kind of the resource(s) to get.
        resource_id: The id of the resource to get. If unspecified, the command will
            return all resources of the specified type (unless --use-latest is
            used).
        use_latest: Get the latest identifier of the selected resource type. Ignored
            if a resource identifier is also specified.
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
        show_details: Add DESCRIPTION and LABELS columns to table and csv output.
        show_stats: Add statistics to table, csv, yaml and json output: for
            operations (TOTAL_MEASUREMENTS, SUCCESSFUL_MEASUREMENTS,
            FAILED_MEASUREMENTS, SAMPLED_ENTITIES), for discovery spaces
            (EXPERIMENTS, OPERATIONS, EXPLORE_OPS, SAMPLED_ENTITIES), for sample
            stores (ENTITIES, RESULTS, EXPERIMENTS), and for data containers
            (TABLES, LOCATIONS, KEY_VALUES, DATA_BYTES). SAMPLED_ENTITIES counts
            entities with at least one measurement, whether successful, failed, or
            both. In yaml and json output the statistics are placed under
            metadata.stats with lowercase keys (e.g. total_measurements).
        include_properties: Include discovery-space properties. Specify
            constitutive, parameterized, optional, all, or one or more property
            identifiers.
        output_format: Output information in a different format. The 'json', 'raw',
            and 'yaml' formats will output the entire resource. The 'name' format
            outputs only resource identifiers (similar to kubectl get -o name). The
            'csv' format outputs the same data as the table, as CSV. The 'stats'
            format is deprecated, use --stats instead. Not all formats may be
            supported by all resources.
        exclude_default: Exclude/Include fields using default values in the output.
        exclude_unset: Exclude/Include fields that have not been set in the output.
        exclude_none: Exclude/Include fields that have a null/None value in the
            output.
        exclude_fields: Exclude fields from the output using JSONPath expressions.
            Only supported when the output type is yaml, json, config. *NOTE*:
            depending on the exclusions requested, this command might output models
            that are not valid if passed as input to ado create commands.
        minimize_output: Make an attempt to minimize the output produced. This might
            entail applying transformations on the model, changing it from the
            original. Ignored when the output type is table or raw. If set, implies
            --exclude-default --exclude-unset --exclude-none.
        no_trunc: Prevent truncation of table content. When enabled, columns will be
            sized to fit all content without truncation. Only applies to default
            (table) output format.
        output_file: Write output to the specified file instead of stdout.
        show_deprecated: Show deprecated experiments. Ignored unless --details is
            provided.
        matching_point: Provide a point configuration to match a space. Only for
            spaces. If set, disregards --filter and --label.
        matching_space: Provide a space YAML file as a reference to find matching
            spaces. Only for spaces. A space matches if it shares at least one
            experiment with the reference and its entity space overlaps with or is
            hierarchically related to the reference. If set, disregards --filter and
            --label, and uses the table output format (or csv if requested).
        matching_space_id: Provide an existing space ID as a reference to find
            matching spaces. Only for spaces. Takes precedence over
            --matching-space. A space matches if it shares at least one experiment
            with the reference and its entity space overlaps with or is
            hierarchically related to the reference. If set, disregards --filter and
            --label, and uses the table output format (or csv if requested).
        related_to: Filter results to resources related to the given source
            resource, including through multi-hop relationships. Specify as kind=id
            (e.g. samplestore=store-123). Incompatible with specifying a direct
            resource_id argument or --use-latest.

    Raises:
        typer.Exit: If incompatible options or invalid arguments are provided.
    """
    ado_configuration: AdoConfiguration = ctx.obj

    # Parse --related-to
    parsed_related_to: tuple[CoreResourceKinds, str] | None = None
    if related_to is not None:
        _NON_METASTORE_KINDS = {
            AdoGetSupportedResourceTypes.ACTUATOR,
            AdoGetSupportedResourceTypes.EXPERIMENT,
            AdoGetSupportedResourceTypes.OPERATOR,
            AdoGetSupportedResourceTypes.CONTEXT,
        }
        if resource_type in _NON_METASTORE_KINDS:
            console_print(
                f"{ERROR}--related-to is not supported for {resource_type.value}",
                stderr=True,
            )
            raise typer.Exit(1)

        if resource_id is not None:
            console_print(
                f"{ERROR}--related-to cannot be used together with a resource_id argument",
                stderr=True,
            )
            raise typer.Exit(1)

        if use_latest:
            console_print(
                f"{ERROR}--related-to cannot be used together with --use-latest",
                stderr=True,
            )
            raise typer.Exit(1)

        try:
            parsed_pairs = parse_key_value_pairs([related_to])
        except ValueError:
            console_print(
                f"{ERROR}--related-to value must be in the form kind=id, got: {related_to!r}",
                stderr=True,
            )
            raise typer.Exit(1) from None

        raw_kind, source_id = next(iter(parsed_pairs[0].items()))
        resolved_kind = resource_shorthands_to_full_names(raw_kind)
        try:
            source_kind = CoreResourceKinds(resolved_kind)
        except ValueError:
            console_print(
                f"{ERROR}Unknown resource kind {raw_kind!r} in --related-to. "
                f"Valid kinds: {', '.join(k.value for k in CoreResourceKinds)}",
                stderr=True,
            )
            raise typer.Exit(1) from None

        parsed_related_to = (source_kind, source_id)

    # Resolve --use-latest to actual resource_id
    if use_latest:
        from ado.cli.utils.generic.common import get_effective_resource_id

        resource_id = get_effective_resource_id(
            explicit_resource_id=resource_id,
            resource_type=resource_type.value,
            project_context=ado_configuration.project_context,
        )

    if resource_type != AdoGetSupportedResourceTypes.DISCOVERY_SPACE and (
        matching_point or matching_space or matching_space_id
    ):
        console_print(
            f"{ERROR}--matching-point, --matching-space-id and --matching-space can only be used with "
            f"{AdoGetSupportedResourceTypes.DISCOVERY_SPACE.value}",
            stderr=True,
        )
        raise typer.Exit(1)

    if matching_space and matching_space_id:
        console_print(
            f"{WARN}--matching-space-id should not be used together with --matching-space.\n"
            f"{INFO}--matching-space will be ignored.",
            stderr=True,
        )
        matching_space = None

    if (matching_space or matching_space_id) and output_format not in {
        AdoGetSupportedOutputFormats.TABLE,
        AdoGetSupportedOutputFormats.CSV,
    }:
        console_print(
            f"{WARN}--matching-space and --matching-space-id only support "
            f"the {AdoGetSupportedOutputFormats.TABLE.value} and "
            f"{AdoGetSupportedOutputFormats.CSV.value} output formats.",
            stderr=True,
        )
        output_format = AdoGetSupportedOutputFormats.TABLE

    if output_format == AdoGetSupportedOutputFormats.STATS:
        console_print(
            f"{WARN}The '{AdoGetSupportedOutputFormats.STATS.value}' output format is deprecated. "
            "Use '--stats' instead.",
            stderr=True,
        )
        output_format = AdoGetSupportedOutputFormats.TABLE
        show_stats = True

    if show_stats and output_format not in {
        AdoGetSupportedOutputFormats.TABLE,
        AdoGetSupportedOutputFormats.CSV,
        AdoGetSupportedOutputFormats.YAML,
        AdoGetSupportedOutputFormats.JSON,
    }:
        console_print(
            f"{INFO}The {output_format.value} output format does not support statistics. "
            "--stats will be ignored.",
            stderr=True,
        )
        show_stats = False

    if exclude_fields and output_format not in {
        AdoGetSupportedOutputFormats.JSON,
        AdoGetSupportedOutputFormats.YAML,
        AdoGetSupportedOutputFormats.CONFIG,
    }:
        console_print(
            f"{INFO}The {output_format.value} output format does not support excluding fields. "
            "All fields will be displayed",
            stderr=True,
        )

    if minimize_output:
        exclude_none = True
        exclude_default = True
        exclude_unset = True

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

    parameters = AdoGetCommandParameters(
        ado_configuration=ado_configuration,
        exclude_default=exclude_default,
        exclude_fields=exclude_fields,
        exclude_none=exclude_none,
        exclude_unset=exclude_unset,
        field_selectors=filter_conditions,
        include_properties=include_properties,
        matching_point=matching_point,
        matching_space_id=matching_space_id,
        matching_space=matching_space,
        minimize_output=minimize_output,
        no_trunc=no_trunc,
        output_file=output_file,
        output_format=output_format,
        related_to=parsed_related_to,
        resource_id=resource_id,
        resource_type=resource_type,
        show_deprecated=show_deprecated,
        show_details=show_details,
        show_stats=show_stats,
        use_latest=use_latest,
    )

    method_mapping = {
        AdoGetSupportedResourceTypes.ACTUATOR: get_actuator,
        AdoGetSupportedResourceTypes.ACTUATOR_CONFIGURATION: get_actuator_configuration,
        AdoGetSupportedResourceTypes.CONTEXT: get_context,
        AdoGetSupportedResourceTypes.DATA_CONTAINER: get_data_container,
        AdoGetSupportedResourceTypes.DISCOVERY_SPACE: get_discovery_space,
        AdoGetSupportedResourceTypes.DOCUMENT: get_document,
        AdoGetSupportedResourceTypes.EXPERIMENT: get_experiment,
        AdoGetSupportedResourceTypes.SAMPLE_STORE: get_sample_store,
        AdoGetSupportedResourceTypes.OPERATION: get_operation,
        AdoGetSupportedResourceTypes.OPERATOR: get_operator,
    }

    try:
        method_mapping[resource_type](parameters=parameters)
    except ResourceDoesNotExistError as e:
        handle_resource_does_not_exist(
            error=e, project_context=ado_configuration.project_context
        )
    except NoRelatedResourcesError as e:
        handle_no_related_resource(
            error=e, project_context=ado_configuration.project_context
        )
    except UnknownActuatorError as e:
        console_print(f"{ERROR}{e}", stderr=True)
        raise typer.Exit(1) from e


def register_get_command(app: typer.Typer) -> None:
    """Register the 'get' command onto the given typer app.

    Args:
        app: The typer application to register the command on.
    """
    app.command(
        name="get",
        help=GET_RESOURCE_HELP,
        no_args_is_help=True,
    )(get_resource)
