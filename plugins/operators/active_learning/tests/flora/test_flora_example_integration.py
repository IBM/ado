# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Run the FLORA titration example and inspect the resources published by FLORA."""

import re
from contextlib import chdir
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from active_learning.flora.operator import flora
from active_learning.flora.parameters import FLORAOperatorParameters
from typer.testing import CliRunner

from ado.cli.core.cli import app
from ado.cli.core.config import AdoConfiguration
from ado.core.datacontainer.resource import DataContainerResource
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResource,
    OperationResourceEventEnum,
)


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
    sorted((Path(__file__).parents[2] / "examples").rglob("operation_flora*.yaml")),
    ids=lambda path: path.name,
)
def test_example_operations_are_valid(tmp_path: Path, operation_file: Path) -> None:
    """Accept every FLORA example operation that the documentation includes.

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
def test_flora_titration_example(tmp_path: Path) -> None:
    """FLORA links its completed table and labels the rows measured by its walk.

    Args:
        tmp_path: Pytest-provided temporary directory.
    """
    budget = 8
    operation_file = Path(
        "plugins/operators/active_learning/examples/titration/operation_flora.yaml"
    ).resolve()
    space_file = Path("tests/resources/titration/space_minimal.yaml").resolve()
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
                "--set",
                "operation.parameters.pilotSize=3",
            ],
        )
    assert result.exit_code == 0, result.output
    [flora_id] = set(re.findall(r"operation-flora@[\w.]+-[a-f0-9]{8}", result.output))
    related = _ado_output(
        tmp_path, "show", "related", "operation", flora_id, "--max-hops", "1"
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
    assert len(predictions) == 16
    assert predictions.is_predicted.sum() == 16 - budget
    assert predictions.ph.notna().all()
    observations = _ado_output(
        tmp_path, "show", "measurements", "operation", walk_id, "-o", "csv"
    )
    measured = pd.read_csv(StringIO(observations)).set_index("identifier")
    measured_rows = predictions.loc[~predictions.is_predicted, "ph"]
    assert measured_rows.to_dict() == pytest.approx(measured.ph.to_dict())


@pytest.mark.timeout(900)
def test_flora_reuses_measurements_without_spending_new_budget(
    tmp_path: Path,
) -> None:
    """Reuse stored labels while applying the budget to new entities only.

    Args:
        tmp_path: Pytest-provided temporary directory.
    """
    budget = 4
    operation_file = Path(
        "plugins/operators/active_learning/examples/titration/operation_flora.yaml"
    ).resolve()
    space_file = Path("tests/resources/titration/space_minimal.yaml").resolve()
    runs = []
    with chdir(tmp_path):
        created = CliRunner().invoke(
            app,
            [
                "--override-ado-app-dir",
                str(tmp_path),
                "create",
                "space",
                "-f",
                str(space_file),
                "--new-sample-store",
            ],
        )
        assert created.exit_code == 0, created.output
        for _ in range(2):
            result = CliRunner().invoke(
                app,
                [
                    "--override-ado-app-dir",
                    str(tmp_path),
                    "create",
                    "operation",
                    "-f",
                    str(operation_file),
                    "--use-latest",
                    "space",
                    "--set",
                    f"operation.parameters.numberEntities={budget}",
                    "--set",
                    "operation.parameters.pilotSize=3",
                ],
            )
            assert result.exit_code == 0, result.output
            [flora_id] = set(
                re.findall(r"operation-flora@[\w.]+-[a-f0-9]{8}", result.output)
            )
            related = _ado_output(
                tmp_path, "show", "related", "operation", flora_id, "--max-hops", "1"
            )
            [container_id] = re.findall(r"datacontainer-[a-f0-9]{8}", related)
            [walk_id] = re.findall(r"random_walk@[\w.-]+", related)
            stored = _ado_output(
                tmp_path, "get", "datacontainer", container_id, "-o", "json"
            )
            observations = _ado_output(
                tmp_path, "show", "measurements", "operation", walk_id, "-o", "csv"
            )
            runs.append(
                (
                    DataContainerResource.model_validate_json(stored),
                    set(pd.read_csv(StringIO(observations))["identifier"]),
                )
            )

    (first_container, first_ids), (second_container, second_ids) = runs
    first_table = (
        first_container.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier", verify_integrity=True)
    )
    second_table = (
        second_container.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier", verify_integrity=True)
    )
    assert (~first_table.is_predicted).sum() == budget
    assert len(first_ids) == budget
    assert len(second_ids) == budget
    assert first_ids.isdisjoint(second_ids)
    assert len(second_table) == 16
    assert second_table.is_predicted.sum() == 16 - 2 * budget
    assert set(second_table.index[~second_table.is_predicted]) == first_ids | second_ids
    assert second_container.config.metadata.labels["predictorTrainingRows"] == str(
        2 * budget
    )


@pytest.mark.timeout(300)
def test_oversized_budget_returns_failed_child_walk(tmp_path: Path) -> None:
    """Preserve the child walk, its metadata and its error when the budget is too big.

    Args:
        tmp_path: Pytest-provided temporary directory.
    """
    space_file = Path("tests/resources/titration/space_minimal.yaml").resolve()
    created = CliRunner().invoke(
        app,
        [
            "--override-ado-app-dir",
            str(tmp_path),
            "create",
            "space",
            "-f",
            str(space_file),
            "--new-sample-store",
        ],
    )
    assert created.exit_code == 0, created.output
    [space_id] = re.findall(r"Created space with identifier: (\S+)", created.output)
    space = DiscoverySpace.from_stored_configuration(
        project_context=AdoConfiguration.load(
            _override_config_dir=tmp_path
        ).project_context,
        space_identifier=space_id,
    )
    parameters = FLORAOperatorParameters(targetOutput="ph", numberEntities=17)
    with chdir(tmp_path):
        result = flora(space, parameters=parameters)

    status = result.exitStatus
    assert status.event == OperationResourceEventEnum.FINISHED
    assert status.exit_state == OperationExitStateEnum.ERROR
    [walk] = result.resources
    assert isinstance(walk, OperationResource)
    assert walk.config.operation.module.operatorName == "random_walk"
    assert walk.config.metadata.name == "FLORA sampling"
    finished = [
        entry
        for entry in walk.status
        if entry.event == OperationResourceEventEnum.FINISHED
    ]
    assert status == finished[-1]
