# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the lns_mip and lns_portfolio custom experiments."""

from __future__ import annotations

import importlib.util
import itertools
import json
import pathlib
import re
from typing import TYPE_CHECKING, Any

import pytest
from cplex_mip_experiments.qoblib_formulations.lp_model import (
    MST_VALUE,
    column_values,
    max_row_violation,
    objective_value,
)

from ado.schema.experiment import Experiment

if TYPE_CHECKING:
    from collections.abc import Callable

TESTS = pathlib.Path(__file__).resolve().parent
MARKSHARE = str(TESTS / "markshare_4_0.mps.gz")

HAS_CPLEX = importlib.util.find_spec("cplex") is not None

SHARED_OPTIONAL = {
    "n_seeds",
    "time_limit_s",
    "n_threads",
    "neighbourhoods",
    "lns_subproblem_time_s",
    "lns_initial_size_pct",
    "lns_max_size_pct",
    "mip_emphasis",
    "node_selection",
    "variable_selection",
    "heuristic_frequency",
    "rins_frequency",
    "heuristic_effort",
    "submip_node_limit",
    "local_branching",
    "cut_passes_all",
    "qtolin",
    "presolve",
    "qpmakepsd",
    "parallel",
    "progress_interval_s",
    "warm_start_file",
    "export_solution",
    "lns_workers",
}
SHARED_TARGETS = {
    "objective_values",
    "solve_times",
    "solve_statuses",
    "best_solution_mst",
    "lns_iterations",
    "lns_improvements",
    "neighbourhood_stats",
    "progress_time_grid",
    "objective_over_time",
    "lns_history",
}


class TestRegistration:
    @pytest.mark.parametrize("name", ["lns_mip", "lns_portfolio"])
    def test_identifiers(self, request: pytest.FixtureRequest, name: str) -> None:
        """Both experiments are custom experiments with their function names.

        Args:
            request: Pytest request used to look up the experiment fixture.
            name: Experiment name, ``lns_mip`` or ``lns_portfolio``.
        """
        experiment = request.getfixturevalue(f"{name}_experiment")._experiment
        assert experiment.identifier == name
        assert experiment.actuatorIdentifier == "custom_experiments"
        assert [p.identifier for p in experiment.requiredProperties] == ["mps_file"]

    def test_lns_mip_properties(self, lns_mip_experiment: Callable[..., Any]) -> None:
        """lns_mip has the shared properties and the always-free pattern.

        Args:
            lns_mip_experiment: The ``lns_mip`` experiment function.
        """
        experiment = lns_mip_experiment._experiment
        optional = {p.identifier for p in experiment.optionalProperties}
        assert optional == SHARED_OPTIONAL | {"lns_always_free_regex"}
        assert {p.identifier for p in experiment.targetProperties} == SHARED_TARGETS

    def test_lns_portfolio_properties(
        self, lns_portfolio_experiment: Callable[..., Any]
    ) -> None:
        """lns_portfolio has the shared properties and reports the structure.

        Args:
            lns_portfolio_experiment: The ``lns_portfolio`` experiment function.
        """
        experiment = lns_portfolio_experiment._experiment
        optional = {p.identifier for p in experiment.optionalProperties}
        assert optional == SHARED_OPTIONAL
        assert {p.identifier for p in experiment.targetProperties} == SHARED_TARGETS | {
            "portfolio_summary"
        }

    @pytest.mark.parametrize("name", ["lns_mip", "lns_portfolio"])
    def test_round_trip(self, request: pytest.FixtureRequest, name: str) -> None:
        """Experiment definitions survive create, dump and create from dump.

        Args:
            request: Pytest request used to look up the experiment fixture.
            name: Experiment name, ``lns_mip`` or ``lns_portfolio``.
        """
        experiment = request.getfixturevalue(f"{name}_experiment")._experiment
        again = Experiment.model_validate(experiment.model_dump())
        assert again == experiment


def _start_file(directory: pathlib.Path, source: pathlib.Path, kind: str) -> str:
    """Write a variant of a MIP start file.

    Args:
        directory: Directory to write into.
        source: Complete feasible MIP start.
        kind: ``missing`` (no file), ``incomplete`` (first and last variables
            only) or ``infeasible`` (every value 0).

    Returns:
        Path of the variant.
    """
    path = directory / f"{kind}.mst"
    if kind == "missing":
        return str(path)
    text = source.read_text()
    if kind == "incomplete":
        variables = list(MST_VALUE.finditer(text))
        text = text[: variables[1].start()] + text[variables[-1].end() :]
    else:
        text = MST_VALUE.sub(
            lambda match: match.group(0).replace(
                f'value="{match.group(2)}"', 'value="0"'
            ),
            text,
        )
    path.write_text(text)
    return str(path)


@pytest.mark.skipif(not HAS_CPLEX, reason="CPLEX Python API not installed")
class TestRuns:
    @pytest.mark.parametrize(
        ("name", "extra"),
        [
            ("lns_portfolio", {}),
            ("lns_mip", {"lns_always_free_regex": r"^(y|s2)#"}),
        ],
    )
    def test_run_keeps_a_feasible_incumbent_no_worse_than_the_start(
        self,
        request: pytest.FixtureRequest,
        name: str,
        extra: dict[str, Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
        a010_l1e3_model: Any,  # noqa: ANN401
    ) -> None:
        """A short run returns a feasible solution with objective at most -8397.

        The outputs agree with each other: the statistics count every
        restricted MIP, the improvements are those of the statistics, and the
        objective over time starts at the start objective and never worsens.
        No restricted MIP frees a variable that is always free.

        Args:
            request: Pytest request used to look up the experiment fixture.
            name: Experiment name, ``lns_mip`` or ``lns_portfolio``.
            extra: Experiment arguments specific to that experiment.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
            a010_l1e3_model: The CPLEX model of that LP.
        """
        result = request.getfixturevalue(f"{name}_experiment")(
            mps_file=str(a010_l1e3_lp_path),
            warm_start_file=str(a010_l1e3_start_path),
            n_seeds=1,
            parallel=False,
            time_limit_s=10.0,
            lns_subproblem_time_s=3.0,
            progress_interval_s=2.0,
            export_solution=True,
            qtolin=0,
            **extra,
        )
        assert result["solve_statuses"] == ["lns_time_limit"]
        assert result["objective_values"][0] <= -8397 + 1e-6
        assert result["solve_times"][0] >= 9.0
        iterations = result["lns_iterations"][0]
        assert iterations >= 1
        stats = json.loads(result["neighbourhood_stats"][0])
        assert sum(entry["tried"] for entry in stats.values()) == iterations
        assert result["lns_improvements"][0] == sum(
            entry["improved"] for entry in stats.values()
        )
        history = json.loads(result["lns_history"][0])
        assert len(history) == iterations
        grid, over_time = result["progress_time_grid"], result["objective_over_time"][0]
        assert len(grid) >= 2
        assert len(over_time) == len(grid)
        assert over_time[0] == pytest.approx(-8397.0)
        assert all(
            current <= previous + 1e-9
            for previous, current in itertools.pairwise(over_time)
        )
        values = column_values(
            a010_l1e3_model,
            {
                match.group(1): float(match.group(2))
                for match in MST_VALUE.finditer(result["best_solution_mst"][0])
            },
        )
        assert max_row_violation(a010_l1e3_model, values) <= 1e-6
        assert objective_value(a010_l1e3_model, values) == pytest.approx(
            result["objective_values"][0]
        )
        names = a010_l1e3_model.variables.get_names()
        types = a010_l1e3_model.variables.get_types()
        if name == "lns_portfolio":
            assert json.loads(result["portfolio_summary"])["n_assets"] == 10
            fixable = sum(name.startswith("x$") for name in names)
        else:
            pattern = re.compile(extra["lns_always_free_regex"])
            fixable = sum(
                variable_type in ("B", "I") and not pattern.search(variable_name)
                for variable_name, variable_type in zip(names, types, strict=True)
            )
        assert max(entry["freed"] for entry in history) <= fixable

    def test_export_and_progress_can_be_switched_off(
        self,
        lns_portfolio_experiment: Callable[..., Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
    ) -> None:
        """Without export and progress the MST and the time series are empty.

        Args:
            lns_portfolio_experiment: The ``lns_portfolio`` experiment function.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
        """
        result = lns_portfolio_experiment(
            mps_file=str(a010_l1e3_lp_path),
            warm_start_file=str(a010_l1e3_start_path),
            n_seeds=1,
            parallel=False,
            time_limit_s=3.0,
            lns_subproblem_time_s=1.0,
            progress_interval_s=0,
            export_solution=False,
            qtolin=0,
        )
        assert result["solve_statuses"] == ["lns_time_limit"]
        assert result["best_solution_mst"] == [""]
        assert result["progress_time_grid"] == []
        assert result["objective_over_time"] == []

    @pytest.mark.parametrize(
        ("kind", "status"),
        [
            ("none", "warm_start_required"),
            ("missing", "warm_start_file_not_found"),
            ("incomplete", "warm_start_incomplete"),
            ("infeasible", "warm_start_infeasible"),
        ],
    )
    def test_unusable_warm_start_fails_the_seed(
        self,
        lns_mip_experiment: Callable[..., Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
        tmp_path: pathlib.Path,
        kind: str,
        status: str,
    ) -> None:
        """A start that is absent, missing, incomplete or infeasible fails the seed.

        Args:
            lns_mip_experiment: The ``lns_mip`` experiment function.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
            tmp_path: Temporary directory provided by pytest.
            kind: Kind of unusable start.
            status: Expected start of the solve status.
        """
        start = (
            "" if kind == "none" else _start_file(tmp_path, a010_l1e3_start_path, kind)
        )
        result = lns_mip_experiment(
            mps_file=str(a010_l1e3_lp_path),
            warm_start_file=start,
            n_seeds=1,
            parallel=False,
            time_limit_s=5.0,
        )
        assert result["solve_statuses"][0].startswith(status)
        assert result["objective_values"] == [None]
        assert result["lns_iterations"] == [0]

    @pytest.mark.parametrize(
        ("neighbourhoods", "message"),
        [
            ("random,bogus", "unknown neighbourhood"),
            (",", "at least one neighbourhood"),
            ("group:asset", "has no labels"),
        ],
    )
    def test_invalid_neighbourhoods_are_rejected_before_any_seed(
        self,
        lns_mip_experiment: Callable[..., Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
        neighbourhoods: str,
        message: str,
    ) -> None:
        """Invalid specifications raise before the Ray check and before any seed.

        Args:
            lns_mip_experiment: The ``lns_mip`` experiment function.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
            neighbourhoods: Invalid operator specification.
            message: Expected part of the ValueError message.
        """
        with pytest.raises(ValueError, match=message):
            lns_mip_experiment(
                mps_file=str(a010_l1e3_lp_path),
                warm_start_file=str(a010_l1e3_start_path),
                neighbourhoods=neighbourhoods,
                n_seeds=1,
                parallel=True,
            )

    def test_portfolio_rejects_non_portfolio_models(
        self, lns_portfolio_experiment: Callable[..., Any]
    ) -> None:
        """lns_portfolio fails clearly on a model without the portfolio structure.

        Args:
            lns_portfolio_experiment: The ``lns_portfolio`` experiment function.
        """
        with pytest.raises(ValueError, match="QOBLIB portfolio"):
            lns_portfolio_experiment(mps_file=MARKSHARE, n_seeds=1, parallel=False)

    def test_parallel_run_uses_several_workers(
        self,
        lns_portfolio_experiment: Callable[..., Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
    ) -> None:
        """With two workers, restricted MIPs are spread over both workers.

        Args:
            lns_portfolio_experiment: The ``lns_portfolio`` experiment function.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
        """
        result = lns_portfolio_experiment(
            mps_file=str(a010_l1e3_lp_path),
            warm_start_file=str(a010_l1e3_start_path),
            n_seeds=1,
            parallel=False,
            time_limit_s=15.0,
            lns_subproblem_time_s=3.0,
            n_threads=2,
            lns_workers=2,
            qtolin=0,
        )
        assert result["solve_statuses"] == ["lns_time_limit"]
        assert result["objective_values"][0] <= -8397 + 1e-6
        history = json.loads(result["lns_history"][0])
        assert {entry["worker"] for entry in history} == {0, 1}

    @pytest.mark.usefixtures("local_ray")
    def test_seeds_run_as_ray_tasks(
        self,
        lns_portfolio_experiment: Callable[..., Any],
        a010_l1e3_lp_path: pathlib.Path,
        a010_l1e3_start_path: pathlib.Path,
    ) -> None:
        """With parallel=True each seed runs as a Ray task and reports its vector.

        Args:
            lns_portfolio_experiment: The ``lns_portfolio`` experiment function.
            a010_l1e3_lp_path: Path of the a010 lambda 1e-3 QOBLIB LP.
            a010_l1e3_start_path: Path of the -8397 MIP start of that LP.
        """
        result = lns_portfolio_experiment(
            mps_file=str(a010_l1e3_lp_path),
            warm_start_file=str(a010_l1e3_start_path),
            n_seeds=2,
            parallel=True,
            time_limit_s=5.0,
            lns_subproblem_time_s=1.0,
            qtolin=0,
        )
        assert result["solve_statuses"] == ["lns_time_limit", "lns_time_limit"]
        assert all(value <= -8397 + 1e-6 for value in result["objective_values"])
        assert all(iterations >= 1 for iterations in result["lns_iterations"])
