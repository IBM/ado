# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Run the PKH example and inspect the resources published by the operator."""

import re
import sys
from collections.abc import Callable
from contextlib import chdir
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from active_learning.pkh.data import candidate_entities
from active_learning.pkh.operator import pkh
from active_learning.pkh.parameters import PKHOperatorParameters
from typer.testing import CliRunner

from ado.cli.core.cli import app
from ado.core.datacontainer.resource import DataContainerResource
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResource,
    OperationResourceEventEnum,
)
from ado.schema.observed_property import ObservedPropertyValue
from ado.schema.request import ReplayedMeasurement
from ado.schema.result import ValidMeasurementResult


def _ado_output(tmp_path: Path, *arguments: str) -> str:
    """Read a result from this test's ADO catalog.

    Args:
        tmp_path: Pytest-provided temporary directory.
        *arguments: Arguments of the ADO command line.

    Returns:
        The standard output of the command.
    """
    result = CliRunner().invoke(
        app, ["--override-ado-app-dir", str(tmp_path), *arguments]
    )
    assert result.exit_code == 0, result.output
    return result.stdout


@pytest.mark.parametrize(
    "operation_file",
    sorted((Path(__file__).parents[2] / "examples").rglob("operation_pkh*.yaml")),
    ids=lambda path: path.name,
)
def test_example_operations_are_valid(tmp_path: Path, operation_file: Path) -> None:
    """Accept every PKH example operation that the documentation includes.

    Args:
        tmp_path: Pytest-provided temporary directory.
        operation_file: An example operation shipped with the plugin.
    """
    result = CliRunner().invoke(
        app,
        [
            "--override-ado-app-dir",
            str(tmp_path),
            "create",
            "operation",
            "-f",
            str(operation_file),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "The configuration passed is valid!" in result.output


@pytest.mark.timeout(900)
def test_pkh_ideal_gas_example(tmp_path: Path) -> None:
    """PKH links its completed table and labels the rows measured by its walk.

    Args:
        tmp_path: Pytest-provided temporary directory.
    """
    budget = 8 if sys.version_info >= (3, 14) else 6
    operation_file = Path(
        "plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml"
    ).resolve()
    space_file = Path("tests/resources/trim/space_minimal.yaml").resolve()
    with chdir(tmp_path):
        result = CliRunner().invoke(
            app,
            [
                "--override-ado-app-dir",
                str(tmp_path),
                "create",
                "operation",
                "-f",
                str(operation_file),
                "--with",
                f"space={space_file}",
                "--set",
                f"operation.parameters.numberEntities={budget}",
            ],
        )
    assert result.exit_code == 0, result.output
    assert "pkhMmdSquared:" in result.output
    [pkh_id] = set(re.findall(r"operation-pkh@[\w.]+-[a-f0-9]{8}", result.output))
    related = _ado_output(
        tmp_path, "show", "related", "operation", pkh_id, "--max-hops", "1"
    )
    [container_id] = re.findall(r"datacontainer-[a-f0-9]{8}", related)
    [walk_id] = re.findall(r"random_walk@[\w.-]+", related)
    stored = _ado_output(tmp_path, "get", "datacontainer", container_id, "-o", "json")
    container = DataContainerResource.model_validate_json(stored)
    predictions = (
        container.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier", verify_integrity=True)
    )
    assert len(predictions) == 8
    assert predictions.is_predicted.sum() == 8 - budget
    assert predictions.pressure.notna().all()
    observations = _ado_output(
        tmp_path, "show", "measurements", "operation", walk_id, "-o", "csv"
    )
    measured = pd.read_csv(StringIO(observations)).set_index("identifier")
    measured_rows = predictions.loc[~predictions.is_predicted, "pressure"]
    assert measured_rows.to_dict() == pytest.approx(measured.pressure.to_dict())


@pytest.mark.timeout(300)
def test_oversized_budget_returns_failed_child_walk(
    tmp_path: Path, make_robotic_lab_space: Callable[[list[float]], DiscoverySpace]
) -> None:
    """Preserve the child walk and its error when the budget exceeds the pool.

    Args:
        tmp_path: Pytest-provided temporary directory.
        make_robotic_lab_space: Factory of example-actuator spaces over given
            concentrations.
    """
    space = make_robotic_lab_space([0.1])
    parameters = PKHOperatorParameters(
        targetOutput="adsorption_plateau_value", numberEntities=2
    )
    with chdir(tmp_path):
        result = pkh(space, parameters=parameters)

    status = result.exitStatus
    assert status.event == OperationResourceEventEnum.FINISHED
    assert status.exit_state == OperationExitStateEnum.ERROR

    [walk] = result.resources
    assert isinstance(walk, OperationResource)
    assert walk.config.operation.module.operatorName == "random_walk"
    finished = [
        entry
        for entry in walk.status
        if entry.event == OperationResourceEventEnum.FINISHED
    ]
    assert status == finished[-1]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "concentrations", [[0.1], [0.1, 0.4]], ids=["one-entity", "prior-plus-budget"]
)
def test_partial_prior_is_measured_by_the_requested_actuator(
    tmp_path: Path,
    make_robotic_lab_space: Callable[[list[float]], DiscoverySpace],
    concentrations: list[float],
) -> None:
    """Measure a target despite a stored sibling result, alone or filling the pool.

    Args:
        tmp_path: Pytest-provided temporary directory.
        make_robotic_lab_space: Factory of example-actuator spaces over given
            concentrations.
        concentrations: Peptide concentrations of the space.
    """
    space = make_robotic_lab_space(concentrations)
    entity, *prior_entities = candidate_entities(space)
    sibling, target = space.measurementSpace.observedProperties
    foreign_target = target.model_copy(
        update={
            "experimentReference": target.experimentReference.model_copy(
                update={"actuatorIdentifier": "other_lab"}
            )
        }
    )
    observations = [(entity, sibling, [0.25]), (entity, foreign_target, -1)]
    prior_value = 0.125
    observations.extend((prior, target, prior_value) for prior in prior_entities)
    results = [
        ValidMeasurementResult(
            entityIdentifier=observed_entity.identifier,
            measurements=[ObservedPropertyValue(property=prop, value=value)],
        )
        for observed_entity, prop, value in observations
    ]
    store = space.sample_store
    store.addEntities([entity, *prior_entities])
    store.add_measurement_results(results, skip_relationship_to_request=True)
    # Older stores also embed the results in the stored entity representation.
    legacy_entity = entity.model_copy(update={"measurement_results": results[:1]})
    table = store._metadata.tables[store._tablename]
    with store.engine.begin() as connection:
        connection.execute(
            table.update()
            .where(table.c.identifier == entity.identifier)
            .values(representation=legacy_entity.model_dump_json())
        )

    parameters = PKHOperatorParameters(
        targetOutput=target.targetProperty.identifier, numberEntities=1
    )
    with chdir(tmp_path):
        result = pkh.__wrapped__(space, parameters=parameters)

    assert result.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
    assert result.metadata == ({"pkhMmdSquared": 0.0} if prior_entities else {})
    walk, dataset = result.resources
    requests = space.measurement_requests_for_operation(walk.identifier)
    assert isinstance(requests, list)
    [request] = requests
    assert not isinstance(request, ReplayedMeasurement)
    assert request.measurements
    [measured_target] = [
        value.value
        for measurement in request.measurements
        if isinstance(measurement, ValidMeasurementResult)
        for value in measurement.measurements
        if value.property == target
    ]
    assert 0 <= measured_target < 1
    table = (
        dataset.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier")
    )
    assert not table.is_predicted.any()
    assert table.adsorption_plateau_value.to_dict() == {
        entity.identifier: measured_target,
        **dict.fromkeys((prior.identifier for prior in prior_entities), prior_value),
    }
