# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
from pathlib import Path
from typing import Annotated

import pydantic

from ado.cli.core.config import AdoConfiguration
from ado.cli.models.types import (
    AdoCreateSupportedResourceTypes,
    AdoEditSupportedEditors,
    AdoGetSupportedOutputFormats,
    AdoGetSupportedResourceTypes,
    AdoShowMeasurementsSupportedEntityTypes,
    AdoShowMeasurementsSupportedOutputFormats,
    AdoShowMeasurementsSupportedPropertyFormats,
    AdoShowStatsSupportedOutputFormats,
    AdoShowTraceSupportedOutputFormats,
)
from ado.core import CoreResourceKinds
from ado.core.operation.config import DiscoveryOperationEnum
from ado.schema.virtual_property import PropertyAggregationMethodEnum


class AdoGetCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    exclude_default: bool
    exclude_fields: list[str] | None
    exclude_none: bool
    exclude_unset: bool
    field_selectors: list[dict[str, str]]
    include_properties: list[str] | None = None
    matching_point: pathlib.Path | None
    matching_space_id: str | None
    matching_space: pathlib.Path | None
    minimize_output: bool
    no_trunc: bool | list[str]
    output_file: pathlib.Path | None
    output_format: AdoGetSupportedOutputFormats
    related_to: tuple[CoreResourceKinds, str] | None = None
    resource_id: str | None
    resource_type: AdoGetSupportedResourceTypes
    show_deprecated: bool
    show_details: bool
    show_stats: bool
    use_latest: bool


class OperationInputReference(pydantic.BaseModel):
    """An ``INPUT:KIND`` qualifier naming an operation input and its kind.

    Attributes:
        input_name: Name of the operator input parameter.
        kind: Resource kind of the input.
    """  # noqa: DOC601, DOC603

    model_config = pydantic.ConfigDict(frozen=True)

    input_name: Annotated[
        str, pydantic.Field(description="Name of the operator input parameter")
    ]
    kind: Annotated[
        CoreResourceKinds, pydantic.Field(description="Resource kind of the input")
    ]


class OperationInputResourceOption(OperationInputReference):
    """A ``--with INPUT:KIND=VALUE`` option targeting a named operation input.

    Attributes:
        value: Resource identifier or path to a resource configuration file.
    """

    value: Annotated[
        pathlib.Path | str,
        pydantic.Field(
            description="Resource identifier or path to a resource configuration file"
        ),
    ]


class AdoCreateCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    dry_run: bool
    new_sample_store: bool
    override_values: list[dict[str, str | None]]
    resource_configuration_file: Path | None
    resource_type: AdoCreateSupportedResourceTypes
    use_default_sample_store: bool
    use_latest: list[CoreResourceKinds] | None
    with_resources: dict[CoreResourceKinds, pathlib.Path | str] | None
    use_latest_inputs: Annotated[
        list[OperationInputReference],
        pydantic.Field(
            default_factory=list,
            description="Named operation inputs from --use-latest INPUT:KIND",
        ),
    ]
    with_inputs: Annotated[
        list[OperationInputResourceOption],
        pydantic.Field(
            default_factory=list,
            description="Named operation inputs from --with INPUT:KIND=VALUE",
        ),
    ]


class AdoDeleteCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    delete_local_db: bool | None
    force: bool
    resource_ids: list[str]


class AdoDescribeCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    resource_id: str | None
    resource_configuration: Path | None


class AdoEditCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    editor: AdoEditSupportedEditors
    resource_ids: list[str]
    metadata_patch: str | None = pydantic.Field(
        default=None,
        description="Inline YAML/JSON patch; mutually exclusive with metadata_path.",
    )
    metadata_path: Path | None = pydantic.Field(
        default=None,
        description="Path to patch file; mutually exclusive with metadata_patch.",
    )


class AdoShowMeasurementsCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    aggregation_method: PropertyAggregationMethodEnum | None
    from_experiment: list[pathlib.Path | str] | None = None
    measurements_output_format: AdoShowMeasurementsSupportedOutputFormats
    measurements_property_format: AdoShowMeasurementsSupportedPropertyFormats
    measurements_type: AdoShowMeasurementsSupportedEntityTypes
    no_trunc: bool
    output_file: Path | None
    properties: list[str] | None
    resource_configuration: Path | None
    resource_id: str | None


class AdoShowRelatedCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    resource_id: str
    max_hops: int | None = None


class AdoShowTraceCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    field_selectors: list[dict[str, str]]
    hide_fields: list[str] | None
    unroll_entities: bool
    no_trunc: bool
    output_file: Path | None
    output_format: AdoShowTraceSupportedOutputFormats
    resource_id: str


class AdoShowStatsCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    output_format: AdoShowStatsSupportedOutputFormats
    output_file: Path | None
    filters: list[dict[str, str | None]] | None
    render_output: bool
    resource_ids: list[str] | None
    show_details: bool


class AdoTemplateCommandParameters(pydantic.BaseModel):
    actuator_identifier: str | None
    ado_configuration: AdoConfiguration
    from_experiments: list[str] | None
    include_schema: bool
    operator_name: str | None
    operator_type: DiscoveryOperationEnum | None
    output_file: Path | None
    parameters_only_schema: bool
    template_local_context: bool


class AdoUpgradeCommandParameters(pydantic.BaseModel):
    ado_configuration: AdoConfiguration
    upgrade_entities_and_results: bool
