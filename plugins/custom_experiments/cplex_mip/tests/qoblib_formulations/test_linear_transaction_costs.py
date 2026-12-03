# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the QOBLIB portfolio linear transaction cost and copy ordering rewrite."""

from __future__ import annotations

import ast
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")


from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (  # noqa: E402
    build,
    convert_start,
    copy_groups,
    nested_solution,
    transaction_pairs,
    transaction_values,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    half_quadratic,
    max_row_violation,
    objective_value,
    period_of_variables,
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_formulations.structural_convexify import (  # noqa: E402
    convexify,
)

if TYPE_CHECKING:
    from pathlib import Path

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst", -69482.0),
    ("a010_t10_orig_b004_l1e-3", "gurobi_a010_l1e3.mst", -8397.0),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst", -1000.0),
]

#: Two periods whose only lots are linked by a positive cross-period product.
POSITIVE_CROSS_PERIOD_LP = """Minimize
 obj: - x1 - x2 + [ 2 x1 * x2 ] / 2
Subject To
 c2_1: x1 = 1
 c3_1: x1 <= 1
 c2_2: x2 = 1
 c3_2: x2 <= 1
Binaries
 x1 x2
End
"""

MODULE = "cplex_mip_experiments.qoblib_formulations.linear_transaction_costs"


def test_copy_groups_cover_every_lot_in_groups_of_three(
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """Each asset and side has three copies, linked from period 1 to 9.

    The lots of period 10 have no later period, so they form chains of length one.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
    """
    pairs = transaction_pairs(a010_l1e3_model)
    groups = copy_groups(a010_l1e3_model, pairs)
    names = a010_l1e3_model.variables.get_names()
    lots = [name for name in names if name.startswith("x$")]
    assert len(groups) == 40
    assert all(len(group) == 3 for group in groups)
    assert sorted(len(group[0]) for group in groups) == [1] * 20 + [9] * 20
    covered = sorted(i for group in groups for chain in group for i in chain)
    assert sorted(names[i] for i in covered) == sorted(lots)


def test_transaction_pairs_link_consecutive_periods(
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """Every transaction pair has a positive cost and appears once.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
    """
    pairs = transaction_pairs(a010_l1e3_model)
    assert len(pairs) == 60 * 8
    assert all(cost > 0 for _, _, cost in pairs)
    assert len({(i, j) for i, j, _ in pairs}) == len(pairs)


def test_positive_cross_period_product_is_rejected(tmp_path: Path) -> None:
    """A cross-period product that is not a transaction cost stops the rewrite.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    src = tmp_path / "positive.lp"
    src.write_text(POSITIVE_CROSS_PERIOD_LP)
    with pytest.raises(ValueError, match="unexpected cross-period product"):
        build(src, tmp_path / "out.lp", linear_costs=True, order_copies=False)


def test_unknown_shift_mode_is_rejected(qoblib_dir: Path, tmp_path: Path) -> None:
    """Only the global and per-period shift modes are accepted.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    with pytest.raises(ValueError, match="unknown shift_mode"):
        build(
            qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp",
            tmp_path / "out.lp",
            linear_costs=True,
            order_copies=False,
            shift_mode="per_asset",
        )


@pytest.mark.parametrize("order_copies", [False, True])
@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_linear_form_preserves_objective_and_is_convex(
    qoblib_dir: Path,
    tmp_path: Path,
    instance: str,
    mst: str,
    objective: float,
    order_copies: bool,
) -> None:
    """The linear form matches the original objective on a nested known solution.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
        order_copies: Whether copy-ordering rows are added.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    dst = tmp_path / f"lin_{instance}.lp"
    summary = build(src, dst, linear_costs=True, order_copies=order_copies)
    original, rewritten = read_model(src), read_model(dst)
    values = nested_solution(original, read_mst_values(qoblib_dir / "mst" / mst))

    assert objective_value(original, values) <= objective + 1e-6
    completed = transaction_values(rewritten, values)
    assert objective_value(rewritten, completed) == pytest.approx(
        objective_value(original, values), abs=1e-6
    )
    assert max_row_violation(rewritten, completed) <= 1e-9
    assert summary["transaction_variables"] == 480
    assert summary["ordering_rows"] == (400 if order_copies else 0)
    assert summary["period_shifts"] == [summary["uniform_shift"]]

    lots = np.array(
        [not name.startswith("tc#") for name in rewritten.variables.get_names()]
    )
    h = half_quadratic(rewritten)
    assert np.linalg.eigvalsh(h[np.ix_(lots, lots)])[0] >= 1e-3 * (1 - 1e-6)


def test_linear_form_matches_on_unordered_solution(
    qoblib_dir: Path, tmp_path: Path, a010_l1e3_model: cplex.Cplex
) -> None:
    """Without ordering the linear form is exact on the solution as found.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        a010_l1e3_model: The original a010 lambda 1e-3 model.
    """
    dst = tmp_path / "lin.lp"
    build(
        qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp",
        dst,
        linear_costs=True,
        order_copies=False,
    )
    rewritten = read_model(dst)
    values = read_mst_values(qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst")
    assert objective_value(
        rewritten, transaction_values(rewritten, values)
    ) == pytest.approx(objective_value(a010_l1e3_model, values), abs=1e-6)


def test_ordering_on_structural_form_preserves_objective(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """Copy ordering added to the structural rewrite keeps its objective.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    src = tmp_path / "struct_a010_t10_orig_b004_l1e-3.lp"
    convexify(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp", src, margin=1e-3)
    dst = tmp_path / "struct_ordered.lp"
    summary = build(src, dst, linear_costs=False, order_copies=True)
    original, rewritten = read_model(src), read_model(dst)
    values = nested_solution(
        original, read_mst_values(qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst")
    )
    assert objective_value(rewritten, values) == pytest.approx(
        objective_value(original, values), abs=1e-6
    )
    assert max_row_violation(rewritten, values) <= 1e-9
    assert summary["ordering_rows"] == 400
    assert summary["transaction_variables"] == 0


def test_converted_start_is_complete_and_feasible(
    qoblib_dir: Path,
    a010_l1e3_model: cplex.Cplex,
    a010_l1e3_linear_lp: Path,
    tmp_path: Path,
) -> None:
    """The converted start sets every variable and satisfies every row.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_linear_lp: Linear form with copy ordering of that model.
        tmp_path: Temporary directory provided by pytest.
    """
    mst = tmp_path / "lin_ordered.mst"
    start = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    objective = convert_start(a010_l1e3_linear_lp, start, mst)

    rewritten = read_model(a010_l1e3_linear_lp)
    values = read_mst_values(mst)
    assert set(values) == set(rewritten.variables.get_names())
    assert max_row_violation(rewritten, values) <= 1e-9
    assert objective_value(rewritten, values) == pytest.approx(objective, abs=1e-6)
    nested = nested_solution(a010_l1e3_model, read_mst_values(start))
    assert objective == pytest.approx(
        objective_value(a010_l1e3_model, nested), abs=1e-6
    )
    assert objective <= -8397.0 + 1e-6


def test_copy_groups_separate_assets_with_equal_coefficients(qoblib_dir: Path) -> None:
    """Assets whose rounded coefficients coincide stay in separate copy groups.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
    """
    model = read_model(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-6.lp")
    groups = copy_groups(model, transaction_pairs(model))
    assert len(groups) == 40
    assert all(len(group) == 3 for group in groups)


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_per_period_shift_preserves_objective_and_convexity(
    qoblib_dir: Path, tmp_path: Path, instance: str, mst: str, objective: float
) -> None:
    """Per-period shifts keep the objective and every block convex, below the global shift.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    per_period = tmp_path / "per_period.lp"
    uniform = tmp_path / "global.lp"
    summary = build(
        src, per_period, linear_costs=True, order_copies=True, shift_mode="per_period"
    )
    reference = build(src, uniform, linear_costs=True, order_copies=True)
    assert len(summary["period_shifts"]) == 10
    assert max(summary["period_shifts"]) <= reference["uniform_shift"] + 1e-9

    original, rewritten = read_model(src), read_model(per_period)
    values = nested_solution(original, read_mst_values(qoblib_dir / "mst" / mst))
    assert objective_value(
        rewritten, transaction_values(rewritten, values)
    ) == pytest.approx(objective_value(original, values), abs=1e-6)
    h = half_quadratic(rewritten)
    period = period_of_variables(rewritten)
    for t in sorted(set(period[period >= 0].tolist())):
        block = np.nonzero(period == t)[0]
        assert np.linalg.eigvalsh(h[np.ix_(block, block)])[0] >= 1e-3 * (1 - 1e-6)


def test_command_line_writes_the_rewrite_and_the_start(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """The CLI writes the requested form and converts the start into it.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    start = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    linear, start_out = tmp_path / "linear.lp", tmp_path / "linear.mst"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            MODULE,
            str(src),
            str(linear),
            "--order",
            "--start",
            str(start),
            "--start-out",
            str(start_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert ast.literal_eval(lines[0])["transaction_variables"] == 480
    start_objective = ast.literal_eval(lines[1])["start_objective"]
    assert start_objective <= -8397.0 + 1e-6
    model = read_model(linear)
    assert objective_value(model, read_mst_values(start_out)) == pytest.approx(
        start_objective, abs=1e-6
    )

    quadratic = tmp_path / "quadratic.lp"
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", MODULE, str(src), str(quadratic), "--no-linear"],
        capture_output=True,
        check=True,
    )
    quadratic_model = read_model(quadratic)
    assert not any(
        name.startswith("tc#") for name in quadratic_model.variables.get_names()
    )


def test_command_line_requires_start_out_with_start(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """A start without an output path is rejected before anything is written.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            MODULE,
            str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
            str(tmp_path / "out.lp"),
            "--start",
            str(qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2
    assert "--start requires --start-out" in result.stderr
    assert list(tmp_path.iterdir()) == []
