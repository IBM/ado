# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the QOBLIB portfolio structural convexification."""

from __future__ import annotations

import ast
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")


from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    half_quadratic,
    objective_value,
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

#: Two one-lot periods with a transaction-like product; the format fields break
#: one requirement each.
TWO_PERIOD_LP = """Minimize
 obj: - x1 - x2{extra_objective} + [ {product} x1 * x2 ] / 2
Subject To
 c2_1: x1 = 1
 c3_1: x1 <= 1
 c2_2: x2 = 1
 c3_2: x2 <= 1
Bounds
 0 <= x1 <= {upper}
 0 <= x2 <= 1
{extra_bound}Generals
 x1 x2 {extra_variable}
End
"""


def _rows(model: cplex.Cplex) -> list[list[tuple[int, float]]]:
    """Return the sorted (column, coefficient) entries of every row.

    Args:
        model: CPLEX model.

    Returns:
        One list of entries per row, in row order.
    """
    return [
        sorted(zip(row.ind, row.val, strict=True))
        for row in model.linear_constraints.get_rows()
    ]


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_rewrite_preserves_objective_and_is_convex(
    qoblib_dir: Path, tmp_path: Path, instance: str, mst: str, objective: float
) -> None:
    """The rewritten LP has a PSD quadratic part and the same objective on a feasible solution.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    dst = tmp_path / f"struct_{instance}.lp"
    summary = convexify(src, dst, margin=1e-3)
    values = read_mst_values(qoblib_dir / "mst" / mst)

    original, rewritten = read_model(src), read_model(dst)
    assert objective_value(original, values) == pytest.approx(objective, abs=1e-6)
    assert objective_value(rewritten, values) == pytest.approx(objective, abs=1e-6)
    assert summary["cross_period_entries"] > 0
    assert np.linalg.eigvalsh(half_quadratic(rewritten))[0] >= 1e-3 * (1 - 1e-6)
    assert _rows(rewritten) == _rows(original)
    assert (
        rewritten.linear_constraints.get_rhs() == original.linear_constraints.get_rhs()
    )


@pytest.mark.parametrize(
    ("product", "upper", "extra_variable", "message"),
    [
        ("-2", "2", "", "bounded 0..1"),
        ("2", "1", "", "must all be negative"),
        ("-2", "1", "x3", "not covered"),
    ],
    ids=["bounds", "positive-product", "uncovered-variable"],
)
def test_inputs_outside_the_portfolio_model_are_rejected(
    tmp_path: Path, product: str, upper: str, extra_variable: str, message: str
) -> None:
    """Non-binary bounds, positive cross-period products and unlabelled variables raise.

    Args:
        tmp_path: Temporary directory provided by pytest.
        product: Coefficient of the cross-period product x1 * x2.
        upper: Upper bound of x1.
        extra_variable: Name of a variable in no per-period row, or empty.
        message: Expected part of the ValueError message.
    """
    src = tmp_path / "toy.lp"
    src.write_text(
        TWO_PERIOD_LP.format(
            product=product,
            upper=upper,
            extra_objective=f" - {extra_variable}" if extra_variable else "",
            extra_bound=f" 0 <= {extra_variable} <= 1\n" if extra_variable else "",
            extra_variable=extra_variable,
        )
    )
    with pytest.raises(ValueError, match=message):
        convexify(src, tmp_path / "out.lp", margin=1e-3)


def test_command_line_writes_the_rewrite(qoblib_dir: Path, tmp_path: Path) -> None:
    """The CLI writes the convexified LP and prints its summary.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    dst = tmp_path / "struct_cli.lp"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "cplex_mip_experiments.qoblib_formulations.structural_convexify",
            str(src),
            str(dst),
            "--margin",
            "0.01",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ast.literal_eval(result.stdout.strip())["cross_period_entries"] > 0
    assert np.linalg.eigvalsh(half_quadratic(read_model(dst)))[0] >= 0.01 * (1 - 1e-6)
