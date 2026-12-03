# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the large-neighbourhood search core."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.lns import (  # noqa: E402
    MAX_ROW_COUPLING_SIZE,
    build_index,
    check_operators,
    make_operator,
    run_lns,
    run_parallel_lns,
    separable,
    start_infeasibility,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
)

if TYPE_CHECKING:
    from pathlib import Path

#: Choose two of four items to maximize their value; from items 1 and 2
#: (value 3) the optimum is items 3 and 4 (value 7).
MAXIMIZE_LP = """Maximize
 obj: x1 + 2 x2 + 3 x3 + 4 x4
Subject To
 pick: x1 + x2 + x3 + x4 <= 2
Binaries
 x1 x2 x3 x4
End
"""

#: x1 and x2 are coupled only in the objective, x3 and x4 only through a row.
SEPARABILITY_LP = """Minimize
 obj: - x1 - x2 - x3 - x4 + [ 2 x1 * x2 ] / 2
Subject To
 one: x1 <= 1
 two: x2 <= 1
 both: x3 + x4 <= 2
Binaries
 x1 x2 x3 x4
End
"""

#: Two independent variables that each improve the objective by 1.
TWO_BLOCK_LP = """Minimize
 obj: - x1 - x2
Subject To
 one: x1 <= 1
 two: x2 <= 1
{quadratic}Binaries
 x1 x2
End
"""


def _write(directory: Path, name: str, text: str) -> Path:
    """Write an LP file.

    Args:
        directory: Directory to write into.
        name: File name.
        text: LP file contents.

    Returns:
        Path of the file.
    """
    path = directory / name
    path.write_text(text)
    return path


def _feasible_points(model: Any) -> list[tuple[float, np.ndarray]]:  # noqa: ANN401
    """Return every binary point of the model that satisfies its rows.

    Args:
        model: CPLEX model with binary variables only.

    Returns:
        Objective and values of each feasible point, best (smallest) first.
    """
    points = []
    for bits in itertools.product([0.0, 1.0], repeat=model.variables.get_num()):
        point = np.array(bits)
        if max_row_violation(model, point) <= 1e-9:
            points.append((objective_value(model, point), point))
    return sorted(points, key=lambda item: item[0])


def _two_block(tmp_path: Path, quadratic: bool) -> tuple[Path, Any]:  # noqa: ANN401
    """Write the two-block LP and build its index with one label per block.

    Args:
        tmp_path: Directory to write into.
        quadratic: Add the constraint x1^2 + x2^2 <= 1.

    Returns:
        Path of the LP and its index.
    """
    constraint = " q: [ x1 ^ 2 + x2 ^ 2 ] <= 1\n" if quadratic else ""
    lp = _write(tmp_path, "blocks.lp", TWO_BLOCK_LP.format(quadratic=constraint))
    index = build_index(read_model(lp), labels={"block": {"x1": 0, "x2": 1}})
    return lp, index


def test_index_marks_lots_fixable_and_slacks_free(lns_toy: Any) -> None:  # noqa: ANN401
    """Only integer variables outside always_free can be fixed.

    Args:
        lns_toy: The LNS toy model.
    """
    index = lns_toy.index
    fixable_names = {index.names[i] for i in np.nonzero(index.fixable)[0]}
    assert fixable_names == set(lns_toy.labels["asset"])
    assert len(index.rows) == 2


def test_coupling_follows_the_objective_and_shared_rows(
    lns_toy: Any,  # noqa: ANN401
    tmp_path: Path,
) -> None:
    """Coupling is symmetric, larger for stronger objective terms, and set by rows.

    Args:
        lns_toy: The LNS toy model.
        tmp_path: Temporary directory provided by pytest.
    """
    coupling = lns_toy.index.coupling.toarray()
    assert np.allclose(coupling, coupling.T)
    strong = coupling[lns_toy.columns("a", 0)[0], lns_toy.columns("c", 0)[0]]
    weak = coupling[lns_toy.columns("b", 0)[0], lns_toy.columns("c", 0)[0]]
    assert strong > weak > 0
    row_only = build_index(read_model(_write(tmp_path, "s.lp", SEPARABILITY_LP)))
    assert row_only.coupling[2, 3] > 0


@pytest.mark.parametrize("spec", ["random", "constraint", "graph"])
def test_generic_operators_free_only_fixable_variables(
    lns_toy: Any,  # noqa: ANN401
    spec: str,
) -> None:
    """Generic operators reach the target size and never free fixed-out variables.

    Args:
        lns_toy: The LNS toy model.
        spec: Generic operator specification.
    """
    operator = make_operator(spec)
    freed = operator(lns_toy.index, 5, np.random.default_rng(0))
    assert len(freed) >= 5
    assert all(lns_toy.index.fixable[i] for i in freed)
    again = operator(lns_toy.index, 5, np.random.default_rng(0))
    assert sorted(freed) == sorted(again)


def test_graph_operator_adds_the_most_coupled_variable(lns_toy: Any) -> None:  # noqa: ANN401
    """A two-variable graph neighbourhood adds the start's most coupled variable.

    The start is random, so the pair's coupling is the largest coupling of one
    of its two members.

    Args:
        lns_toy: The LNS toy model.
    """
    coupling = lns_toy.index.coupling.toarray()
    for seed in range(10):
        first, second = make_operator("graph")(
            lns_toy.index, 2, np.random.default_rng(seed)
        )
        pair = coupling[first, second]
        assert pair in (
            pytest.approx(coupling[first].max()),
            pytest.approx(coupling[second].max()),
        )


def test_constraint_operator_frees_whole_rows(lns_toy: Any) -> None:  # noqa: ANN401
    """The constraint operator frees every fixable variable of the rows it picks.

    Args:
        lns_toy: The LNS toy model.
    """
    index = lns_toy.index
    freed = set(
        make_operator("constraint")(index, 1, np.random.default_rng(3)).tolist()
    )
    rows = [set(row[index.fixable[row]].tolist()) for row in index.rows]
    assert any(freed == row for row in rows)


def test_group_operator_frees_whole_label_groups(lns_toy: Any) -> None:  # noqa: ANN401
    """The group operator frees every lot of each asset it picks.

    Args:
        lns_toy: The LNS toy model.
    """
    index = lns_toy.index
    freed = set(
        make_operator("group:asset")(index, 3, np.random.default_rng(1)).tolist()
    )
    labels = index.labels["asset"]
    picked = {labels[i] for i in freed}
    assert freed == {i for i, label in enumerate(labels) if label in picked}


def test_window_operator_frees_consecutive_values(lns_toy: Any) -> None:  # noqa: ANN401
    """The window operator frees whole periods forming a contiguous range.

    Args:
        lns_toy: The LNS toy model.
    """
    index = lns_toy.index
    for seed in range(5):
        freed = make_operator("window:period")(index, 1, np.random.default_rng(seed))
        periods = sorted({index.labels["period"][i] for i in freed})
        assert periods == list(range(periods[0], periods[-1] + 1))
        lots = {
            i for i, period in enumerate(index.labels["period"]) if period in periods
        }
        assert set(freed.tolist()) == lots


def test_coupled_operator_adds_the_most_coupled_label(lns_toy: Any) -> None:  # noqa: ANN401
    """With two assets to free, the pair always includes the strongest coupling.

    Args:
        lns_toy: The LNS toy model.
    """
    for seed in range(10):
        freed = make_operator("coupled:asset")(
            lns_toy.index, 5, np.random.default_rng(seed)
        )
        picked = {lns_toy.index.labels["asset"][i] for i in freed}
        assert picked in ({"a", "c"}, {"a", "b"})


@pytest.mark.parametrize("spec", ["group:missing", "window:asset", "unknown"])
def test_invalid_operator_specification_raises(lns_toy: Any, spec: str) -> None:  # noqa: ANN401
    """Unknown operators, unlabelled dimensions and unordered windows are rejected.

    check_operators raises for them before any search.

    Args:
        lns_toy: The LNS toy model.
        spec: Invalid operator specification.
    """
    with pytest.raises(ValueError, match="neighbourhood"):
        check_operators(lns_toy.index, [(spec, make_operator(spec))])


def test_search_inputs_are_validated(lns_toy: Any, tmp_path: Path) -> None:  # noqa: ANN401
    """Missing operators, too few workers, a mismatched index and unlabelled order raise.

    Args:
        lns_toy: The LNS toy model.
        tmp_path: Temporary directory provided by pytest.
    """
    start = np.zeros(lns_toy.model.variables.get_num())
    with pytest.raises(ValueError, match="at least one neighbourhood operator"):
        run_lns(lns_toy.model, lns_toy.index, [], start, 5.0, 1.0)
    lp, index = _two_block(tmp_path, quadratic=False)
    operators = [("random", make_operator("random"))]
    with pytest.raises(ValueError, match="workers must be at least 1"):
        run_parallel_lns(str(lp), index, operators, np.zeros(2), 5.0, 1.0, 0, 1)
    with pytest.raises(ValueError, match="do not match"):
        run_parallel_lns(str(lp), lns_toy.index, operators, start, 5.0, 1.0, 2, 1)
    with pytest.raises(ValueError, match="ordered dimensions without labels"):
        build_index(lns_toy.model, ordered={"period"})


def test_start_infeasibility_names_the_violated_constraint(tmp_path: Path) -> None:
    """Bound, row and quadratic violations are each reported; a feasible point is not.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    lp, _ = _two_block(tmp_path, quadratic=True)
    model = read_model(lp)
    assert start_infeasibility(model, np.array([1.0, 0.0])) is None
    assert "bounds" in start_infeasibility(model, np.array([2.0, 0.0]))
    assert "quadratic" in start_infeasibility(model, np.array([1.0, 1.0]))
    rows = read_model(_write(tmp_path, "max.lp", MAXIMIZE_LP))
    assert "linear row" in start_infeasibility(rows, np.array([1.0, 1.0, 1.0, 0.0]))


def test_lns_improves_a_poor_start_to_the_optimum(lns_toy: Any) -> None:  # noqa: ANN401
    """LNS from the worst feasible point reaches the enumerated optimum.

    The bounds are restored, samples never worsen and statistics count every
    restricted MIP.

    Args:
        lns_toy: The LNS toy model.
    """
    model = lns_toy.model
    points = _feasible_points(model)
    best, worst = points[0], points[-1]
    original_bounds = (
        model.variables.get_lower_bounds(),
        model.variables.get_upper_bounds(),
    )
    result = run_lns(
        model,
        lns_toy.index,
        operators=[
            ("random", make_operator("random")),
            ("group:asset", make_operator("group:asset")),
        ],
        start=worst[1],
        time_limit_s=10.0,
        subproblem_time_s=2.0,
        initial_size_pct=20.0,
        max_size_pct=100.0,
        seed=0,
        n_threads=1,
    )
    assert result.objective == pytest.approx(best[0])
    assert max_row_violation(model, result.values) <= 1e-9
    assert objective_value(model, result.values) == pytest.approx(result.objective)
    objectives = [sample["best_objective"] for sample in result.samples]
    assert objectives[0] == pytest.approx(worst[0])
    assert all(
        current <= previous + 1e-9
        for previous, current in itertools.pairwise(objectives)
    )
    assert sum(stats["tried"] for stats in result.stats.values()) == result.iterations
    assert sum(entry["improved"] for entry in result.history) == sum(
        stats["improved"] for stats in result.stats.values()
    )
    assert len(result.history) == result.iterations
    assert (
        model.variables.get_lower_bounds(),
        model.variables.get_upper_bounds(),
    ) == original_bounds


def test_maximization_models_improve(tmp_path: Path) -> None:
    """A maximization start improves to the optimum, not away from it.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    model = read_model(_write(tmp_path, "max.lp", MAXIMIZE_LP))
    result = run_lns(
        model,
        build_index(model),
        operators=[("random", make_operator("random"))],
        start=np.array([1.0, 1.0, 0.0, 0.0]),
        time_limit_s=3.0,
        subproblem_time_s=1.0,
        initial_size_pct=100.0,
        max_size_pct=100.0,
    )
    assert result.objective == pytest.approx(7.0)


def test_size_grows_when_restricted_mips_are_proved_without_improvement(
    lns_toy: Any,  # noqa: ANN401
) -> None:
    """From the optimum every restricted MIP is proved, so the size grows to the maximum.

    An initial size above the maximum also starts at the maximum.

    Args:
        lns_toy: The LNS toy model.
    """
    best = _feasible_points(lns_toy.model)[0][1]
    operators = [("random", make_operator("random"))]
    result = run_lns(
        lns_toy.model, lns_toy.index, operators, best, 3.0, 1.0, 10.0, 40.0
    )
    sizes = [entry["size_pct"] for entry in result.history]
    assert all(entry["proved"] and not entry["improved"] for entry in result.history)
    assert sizes[:3] == pytest.approx([10.0, 12.5, 15.625])
    assert sizes[-1] == pytest.approx(40.0)
    clamped = run_lns(
        lns_toy.model, lns_toy.index, operators, best, 2.0, 1.0, 80.0, 50.0
    )
    assert clamped.history[0]["size_pct"] == 50.0


def test_successful_operators_are_chosen_more_often(lns_toy: Any) -> None:  # noqa: ANN401
    """An operator that never frees anything loses weight to one that improves.

    Args:
        lns_toy: The LNS toy model.
    """

    def frees_nothing(index: Any, target: int, rng: np.random.Generator) -> np.ndarray:  # noqa: ANN401
        """Return an empty neighbourhood.

        Args:
            index: Model index.
            target: Requested size.
            rng: Random generator.

        Returns:
            No variable indices.
        """
        return np.array([], dtype=int)

    worst = _feasible_points(lns_toy.model)[-1][1]
    result = run_lns(
        lns_toy.model,
        lns_toy.index,
        operators=[("none", frees_nothing), ("random", make_operator("random"))],
        start=worst,
        time_limit_s=3.0,
        subproblem_time_s=1.0,
        initial_size_pct=50.0,
        max_size_pct=100.0,
        seed=1,
    )
    first = [entry["operator"] for entry in result.history[:20]]
    assert first.count("random") > first.count("none")


def test_separability_needs_disjoint_rows_and_no_coupling(tmp_path: Path) -> None:
    """Objective coupling or a shared row each make two neighbourhoods inseparable.

    The shared row is checked on its own for a row too large to add coupling.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    index = build_index(read_model(_write(tmp_path, "s.lp", SEPARABILITY_LP)))
    assert separable(index, np.array([0]), np.array([2]))
    assert not separable(index, np.array([0]), np.array([1]))
    assert not separable(index, np.array([2]), np.array([3]))
    assert not separable(index, np.array([0, 2]), np.array([2]))

    wide = cplex.Cplex()
    size = MAX_ROW_COUPLING_SIZE + 2
    wide.variables.add(
        names=[f"w{k}" for k in range(size)],
        types=[wide.variables.type.binary] * size,
    )
    wide.linear_constraints.add(
        lin_expr=[cplex.SparsePair(ind=list(range(size)), val=[1.0] * size)],
        senses=["L"],
        rhs=[1.0],
    )
    wide_index = build_index(wide)
    assert wide_index.coupling.nnz == 0
    assert not separable(wide_index, np.array([0]), np.array([1]))


def test_parallel_lns_combines_separable_improvements(tmp_path: Path) -> None:
    """Two separable improvements in one round are applied together.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    lp, index = _two_block(tmp_path, quadratic=False)
    result = run_parallel_lns(
        str(lp),
        index,
        operators=[("group:block", make_operator("group:block"))],
        start=np.zeros(2),
        time_limit_s=3.0,
        subproblem_time_s=1.0,
        workers=2,
        threads_per_worker=1,
        initial_size_pct=50.0,
        max_size_pct=50.0,
    )
    first_round = [entry for entry in result.history if entry["round"] == 0]
    assert len(first_round) == 2
    assert all(entry["improved"] for entry in first_round)
    assert {entry["worker"] for entry in first_round} == {0, 1}
    assert first_round[0]["objective"] == pytest.approx(-2.0)
    assert result.objective == pytest.approx(-2.0)


def test_parallel_lns_keeps_one_improvement_under_quadratic_constraints(
    tmp_path: Path,
) -> None:
    """With a quadratic constraint only the best single improvement is applied.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    lp, index = _two_block(tmp_path, quadratic=True)
    result = run_parallel_lns(
        str(lp),
        index,
        operators=[("group:block", make_operator("group:block"))],
        start=np.zeros(2),
        time_limit_s=3.0,
        subproblem_time_s=1.0,
        workers=2,
        threads_per_worker=1,
        initial_size_pct=50.0,
        max_size_pct=50.0,
    )
    first_round = [entry for entry in result.history if entry["round"] == 0]
    assert sum(entry["improved"] for entry in first_round) == 1
    assert result.objective == pytest.approx(-1.0)
    assert start_infeasibility(read_model(lp), result.values) is None


def test_parallel_lns_reaches_the_optimum_and_records_workers(
    lns_toy: Any,  # noqa: ANN401
    tmp_path: Path,
) -> None:
    """Parallel LNS from the worst point reaches the optimum and logs each worker.

    Args:
        lns_toy: The LNS toy model.
        tmp_path: Temporary directory provided by pytest.
    """
    lp = tmp_path / "toy.lp"
    lns_toy.model.write(str(lp))
    model = read_model(lp)
    index = build_index(
        model, always_free={"s_0", "s_1"}, labels=lns_toy.labels, ordered={"period"}
    )
    points = _feasible_points(model)
    best, worst = points[0], points[-1]
    result = run_parallel_lns(
        str(lp),
        index,
        operators=[
            ("window:period", make_operator("window:period")),
            ("random", make_operator("random")),
        ],
        start=worst[1],
        time_limit_s=10.0,
        subproblem_time_s=2.0,
        workers=2,
        threads_per_worker=1,
        initial_size_pct=20.0,
        max_size_pct=100.0,
        seed=0,
        controls={},
    )
    assert result.objective == pytest.approx(best[0])
    assert max_row_violation(model, result.values) <= 1e-9
    assert objective_value(model, result.values) == pytest.approx(result.objective)
    objectives = [sample["best_objective"] for sample in result.samples]
    assert all(
        current <= previous + 1e-9
        for previous, current in itertools.pairwise(objectives)
    )
    assert len(result.history) == result.iterations
    assert {entry["worker"] for entry in result.history} <= {0, 1}
    assert all("round" in entry for entry in result.history)
