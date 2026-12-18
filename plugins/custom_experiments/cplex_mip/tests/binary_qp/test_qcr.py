# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the QCR convexification of a binary QP with equality rows."""

from __future__ import annotations

import itertools
import os
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

cplex = pytest.importorskip("cplex")
pytest.importorskip("cvxpy")

from cplex_mip_experiments.binary_qp.convexify import (  # noqa: E402
    eigenvalue_shift,
    qcr,
    relaxation_bound,
)
from cplex_mip_experiments.binary_qp.model import half_quadratic  # noqa: E402
from cplex_mip_experiments.optimization_model import (  # noqa: E402
    objective_value,
    read_model,
    read_mst_values,
)

#: A non-convex binary QP with one equality row: choose exactly two of four items.
QCR_TOY_LP = """\\Problem name: toy
Minimize
 obj: - x1 - 2 x2 - x3 - 3 x4 + [ 4 x1 * x2 - 6 x1 * x3 + 2 x2 * x4 - 4 x3 * x4 ] / 2
Subject To
 pick: x1 + x2 + x3 + x4 = 2
Bounds
 0 <= x1 <= 1
 0 <= x2 <= 1
 0 <= x3 <= 1
 0 <= x4 <= 1
Generals
 x1 x2 x3 x4
End
"""

#: Two copies of the toy, in x and in y, each with its own row.
DOUBLED_TOY_LP = """\\Problem name: doubled
Minimize
 obj: - x1 - 2 x2 - x3 - 3 x4 - y1 - 2 y2 - y3 - 3 y4
      + [ 4 x1 * x2 - 6 x1 * x3 + 2 x2 * x4 - 4 x3 * x4
          + 4 y1 * y2 - 6 y1 * y3 + 2 y2 * y4 - 4 y3 * y4 ] / 2
Subject To
 pick: x1 + x2 + x3 + x4 = 2
 other: y1 + y2 + y3 + y4 = 2
Bounds
 0 <= x1 <= 1
 0 <= x2 <= 1
 0 <= x3 <= 1
 0 <= x4 <= 1
 0 <= y1 <= 1
 0 <= y2 <= 1
 0 <= y3 <= 1
 0 <= y4 <= 1
Generals
 x1 x2 x3 x4 y1 y2 y3 y4
End
"""

#: The binary points of the toy that choose exactly two items.
TOY_FEASIBLE = [
    np.array(point, float)
    for point in itertools.product([0, 1], repeat=4)
    if sum(point) == 2
]


def _read_lp(tmp_path: Path, name: str, text: str) -> cplex.Cplex:
    """Write an LP file and read it.

    Args:
        tmp_path: Directory to write the file in.
        name: File name without suffix.
        text: LP file contents.

    Returns:
        The model.
    """
    path = tmp_path / f"{name}.lp"
    path.write_text(text)
    return read_model(path)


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


def test_toy_rewrite_is_convex_exact_and_bounded_by_the_sdp(tmp_path: Path) -> None:
    """The rewrite keeps every feasible objective and the constraints, and is convex.

    Its quadratic part has smallest eigenvalue at least the margin, and the
    continuous relaxation of the rewrite equals the SDP bound, which lies below
    the optimum and well above the relaxation bound of the eigenvalue shift.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    original = _read_lp(tmp_path, "toy", QCR_TOY_LP)
    rewritten = cplex.Cplex(original)
    rewrite = qcr(rewritten, margin=1e-3)
    for point in TOY_FEASIBLE:
        assert objective_value(rewritten, point) == pytest.approx(
            objective_value(original, point), abs=1e-6
        )
    assert np.linalg.eigvalsh(half_quadratic(rewritten))[0] >= 1e-3 * (1 - 1e-6)
    assert _constraints(rewritten) == _constraints(original)
    (block,) = rewrite.summary["blocks"]
    assert block["status"] in ("optimal", "optimal_inaccurate")
    assert block["min_eigenvalue"] >= 1e-3 * (1 - 1e-6)
    optimum = min(objective_value(original, point) for point in TOY_FEASIBLE)
    relaxed = relaxation_bound(rewritten)
    assert relaxed <= optimum + 1e-6
    assert relaxed == pytest.approx(
        block["sdp_bound"], abs=1e-3 * max(1.0, abs(optimum))
    )
    shifted = cplex.Cplex(original)
    eigenvalue_shift(shifted, margin=1e-3)
    assert relaxed >= relaxation_bound(shifted) + 0.1


def test_blocks_are_convexified_with_their_own_rows(tmp_path: Path) -> None:
    """Two copies of the toy, each with its own row, get one SDP per block.

    The bound of each block is that of the toy, and the rewrite keeps the
    objective of every point feasible for both rows.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    toy = _read_lp(tmp_path, "toy", QCR_TOY_LP)
    toy_bound = qcr(cplex.Cplex(toy), margin=1e-3).summary["blocks"][0]["sdp_bound"]
    original = _read_lp(tmp_path, "doubled", DOUBLED_TOY_LP)
    names = original.variables.get_names()
    blocks = [
        [names.index(f"{letter}{i}") for i in range(1, 5)] for letter in ("x", "y")
    ]
    rewritten = cplex.Cplex(original)
    summary = qcr(rewritten, margin=1e-3, blocks=blocks, rows=[[0], [1]]).summary
    assert [block["sdp_bound"] for block in summary["blocks"]] == pytest.approx(
        [toy_bound, toy_bound], abs=1e-4
    )
    for first, second in itertools.product(TOY_FEASIBLE, repeat=2):
        point = np.zeros(len(names))
        point[blocks[0]], point[blocks[1]] = first, second
        assert objective_value(rewritten, point) == pytest.approx(
            objective_value(original, point), abs=1e-6
        )
    assert relaxation_bound(rewritten) == pytest.approx(2 * toy_bound, abs=1e-3)


def test_relaxation_bound_keeps_the_binary_variable(tmp_path: Path) -> None:
    """The relaxation of x squared minus x is -1/4, and the variable stays binary.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    model = _read_lp(
        tmp_path,
        "square",
        "Minimize\n obj: - x + [ 2 x ^ 2 ] / 2\nBounds\n"
        " 0 <= x <= 1\nBinaries\n x\nEnd\n",
    )
    assert relaxation_bound(model) == pytest.approx(-0.25)
    assert model.variables.get_num_binary() == 1
    model.solve()
    assert model.solution.get_objective_value() == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("text", "blocks", "rows", "message"),
    [
        (
            (
                "Minimize\n obj: - x\nSubject To\n c: x <= 1\nBounds\n"
                " 0 <= x <= 1\nBinaries\n x\nEnd\n"
            ),
            None,
            None,
            "the row c must be an equality",
        ),
        (
            (
                "Minimize\n obj: [ 2 x * y ] / 2\nSubject To\n c: x + y + z = 2\n"
                "Bounds\n 0 <= x <= 1\n 0 <= y <= 1\n 0 <= z <= 1\n"
                "Binaries\n x y z\nEnd\n"
            ),
            [[0, 1]],
            [[0]],
            "the row c has the variable z outside its block",
        ),
    ],
    ids=["inequality", "row-outside-block"],
)
def test_rows_qcr_cannot_use_are_rejected(
    tmp_path: Path,
    text: str,
    blocks: list[list[int]] | None,
    rows: list[list[int]] | None,
    message: str,
) -> None:
    """A block row that is an inequality, or that leaves its block, is rejected.

    Args:
        tmp_path: Temporary directory provided by pytest.
        text: LP file contents.
        blocks: Column indices of each block, or None for the default.
        rows: Row indices of each block, or None for the default.
        message: Expected error message.
    """
    model = _read_lp(tmp_path, "rejected", text)
    with pytest.raises(ValueError, match=message):
        qcr(model, margin=1e-3, blocks=blocks, rows=rows)


@pytest.mark.skipif(
    os.environ.get("CPLEX_MIP_QCR_LARGE") != "1",
    reason="the a010 QCR SDP exceeds the memory of the default test run",
)
def test_qoblib_rewrite_preserves_gurobi_objective(
    a010_l1e3_model: cplex.Cplex, qoblib_dir: Path
) -> None:
    """On a QOBLIB model the Gurobi solution keeps its objective after the rewrite.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
    """
    model = cplex.Cplex(a010_l1e3_model)
    qcr(model, margin=1e-3)
    values = read_mst_values(qoblib_dir / "mst" / "gurobi_a010_l1e3.mst")
    assert objective_value(model, values) == pytest.approx(-8397.0, abs=1e-5)
