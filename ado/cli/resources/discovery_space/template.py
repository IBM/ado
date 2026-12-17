# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
import typing

import typer
from rich.status import Status

from ado.cli.models.parameters import AdoTemplateCommandParameters
from ado.cli.utils.output.prints import (
    ADO_SPINNER_GETTING_OUTPUT_READY,
    ERROR,
    console_print,
)
from ado.cli.utils.resources.experiments import (
    _ado_lookup_cli_experiment,
)
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.schema.measurementspace import MeasurementSpace

if typing.TYPE_CHECKING:
    from ado.schema.entityspace import EntitySpaceRepresentation


def template_discovery_space(parameters: AdoTemplateCommandParameters) -> None:
    """Writes a discoveryspace template and, optionally, its JSON schema.

    Without experiments, the template is a default DiscoverySpaceConfiguration.
    With experiments, the template references them and its entity space is the
    one compatible with all of them: each dimension's domain is the
    intersection of the property's domains across the experiments. If those
    domains have no value in common, an error is printed and typer.Exit(1) is
    raised.

    Args:
        parameters: The template command parameters: the experiments to build
            the template from, the output file, and whether to include the
            schema.

    Raises:
        typer.Exit: With exit code 1 if the experiments' domains are
            incompatible.
    """
    from ado.cli.utils.pydantic.serializers import (
        serialise_pydantic_model,
        serialise_pydantic_model_json_schema,
    )

    if parameters.from_experiments:
        # Look up experiments before starting Status. Lookup errors print via a
        # separate Console and would otherwise share a line with the spinner.
        experiment_references = [
            _ado_lookup_cli_experiment(experiment_id).reference
            for experiment_id in parameters.from_experiments
        ]

        with Status(ADO_SPINNER_GETTING_OUTPUT_READY) as status:
            measurement_space = (
                MeasurementSpace.measurementSpaceFromExperimentReferences(
                    experimentReferences=experiment_references
                )
            )
            try:
                entity_space: EntitySpaceRepresentation = (
                    measurement_space.compatibleEntitySpace()
                )
            except ValueError as error:
                status.stop()
                console_print(
                    f"{ERROR}Cannot create template from experiments with incompatible domains:\n{error}",
                    stderr=True,
                )
                raise typer.Exit(1) from error

            model_instance = DiscoverySpaceConfiguration(
                sampleStoreIdentifier="default",
                entitySpace=entity_space.constitutiveProperties,
                experiments=experiment_references,
            )
    else:
        with Status(ADO_SPINNER_GETTING_OUTPUT_READY):
            model_instance = DiscoverySpaceConfiguration()

    serialise_pydantic_model(
        model=model_instance,
        output_path=parameters.output_file,
        exclude_none=True,
        context={"minimize_output": True},
    )

    if parameters.include_schema:
        if parameters.output_file is None:
            serialise_pydantic_model_json_schema(model_instance, None)
        else:
            schema_output_path = pathlib.Path(
                parameters.output_file.stem + "_schema.yaml"
            )
            serialise_pydantic_model_json_schema(model_instance, schema_output_path)
