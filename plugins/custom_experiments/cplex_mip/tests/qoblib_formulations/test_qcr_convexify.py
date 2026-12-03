# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the QCR convexification of a binary QP with equality rows."""

from __future__ import annotations

import ast
import itertools
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")
pytest.importorskip("cvxpy")


from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    objective_value,
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_formulations.qcr_convexify import (  # noqa: E402
    convexify,
    read_problem,
    relaxation_bound,
)

if TYPE_CHECKING:
    from pathlib import Path

#: The four binary points of the toy LP that choose exactly two items.
TOY_FEASIBLE = [
    np.array(point, float)
    for point in itertools.product([0, 1], repeat=4)
    if sum(point) == 2
]


def _constraints(model: cplex.Cplex) -> tuple:
    """Return the variables, bounds and rows of a model.

    Args:
        model: CPLEX model.

    Returns:
        Variable names, lower and upper bounds, and each row's sense,
        right-hand side and sorted entries.
    """
    return (
        model.variables.get_names(),
        model.variables.get_lower_bounds(),
        model.variables.get_upper_bounds(),
        [
            (sense, rhs, sorted(zip(row.ind, row.val, strict=True)))
            for sense, rhs, row in zip(
                model.linear_constraints.get_senses(),
                model.linear_constraints.get_rhs(),
                model.linear_constraints.get_rows(),
                strict=True,
            )
        ],
    )


def test_toy_rewrite_is_convex_exact_and_bounded_by_the_sdp(
    qcr_toy_lp: Path, tmp_path: Path
) -> None:
    """The rewrite keeps every feasible objective and the constraints, and is convex.

    Its quadratic part has smallest eigenvalue at least the margin, and the
    continuous relaxation of the written LP equals the SDP bound, which lies
    below the optimum.

    Args:
        qcr_toy_lp: Path of the toy binary QP.
        tmp_path: Temporary directory provided by pytest.
    """
    out = tmp_path / "qcr.lp"
    summary = convexify(qcr_toy_lp, out, margin=1e-3)
    original, rewritten = read_model(qcr_toy_lp), read_model(out)
    for x in TOY_FEASIBLE:
        assert objective_value(rewritten, x) == pytest.approx(
            objective_value(original, x), abs=1e-6
        )
    _, h, _, _ = read_problem(rewritten)
    assert np.linalg.eigvalsh(h)[0] >= 1e-3 * (1 - 1e-6)
    assert _constraints(rewritten) == _constraints(original)
    optimum = min(objective_value(original, x) for x in TOY_FEASIBLE)
    relaxed = relaxation_bound(read_model(out))
    assert relaxed <= optimum + 1e-6
    assert relaxed == pytest.approx(
        summary["sdp_bound"], abs=1e-3 * max(1.0, abs(optimum))
    )


def test_qoblib_rewrite_preserves_gurobi_objective(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """On a QOBLIB LP the Gurobi solution keeps its objective after the rewrite.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    out = tmp_path / "qcr_a010_t10_orig_b004_l1e-3.lp"
    convexify(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp", out, margin=1e-3)
    values = read_mst_values(qoblib_dir / "mst" / "gurobi_a010_l1e3.mst")
    assert objective_value(read_model(out), values) == pytest.approx(-8397.0, abs=1e-5)


def test_command_line_writes_the_rewrite(qcr_toy_lp: Path, tmp_path: Path) -> None:
    """The CLI writes the convexified LP and prints its summary.

    Args:
        qcr_toy_lp: Path of the toy binary QP.
        tmp_path: Temporary directory provided by pytest.
    """
    out = tmp_path / "qcr_cli.lp"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "cplex_mip_experiments.qoblib_formulations.qcr_convexify",
            str(qcr_toy_lp),
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = ast.literal_eval(result.stdout.strip())
    assert summary["relaxation_bound"] == pytest.approx(
        relaxation_bound(read_model(out))
    )
    for x in TOY_FEASIBLE:
        assert objective_value(read_model(out), x) == pytest.approx(
            objective_value(read_model(qcr_toy_lp), x), abs=1e-6
        )
