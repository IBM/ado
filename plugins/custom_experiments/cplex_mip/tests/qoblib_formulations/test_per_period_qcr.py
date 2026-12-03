# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the per-period QCR convexification of the linear form with copy ordering."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")


from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (  # noqa: E402
    transaction_values,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    half_quadratic,
    objective_value,
    read_model,
)

if TYPE_CHECKING:
    from pathlib import Path


def _rows_by_name(model: cplex.Cplex) -> dict[str, tuple]:
    """Return each row's sense, right-hand side and entries, keyed by row name.

    Args:
        model: CPLEX model.

    Returns:
        Sense, right-hand side and sorted (variable name, coefficient) pairs of
        every row, keyed by row name.
    """
    names = model.variables.get_names()
    return {
        row_name: (
            sense,
            rhs,
            sorted(
                (names[i], coefficient)
                for i, coefficient in zip(row.ind, row.val, strict=True)
            ),
        )
        for row_name, sense, rhs, row in zip(
            model.linear_constraints.get_names(),
            model.linear_constraints.get_senses(),
            model.linear_constraints.get_rhs(),
            model.linear_constraints.get_rows(),
            strict=True,
        )
    }


def test_rewrite_is_convex_and_keeps_objective_and_rows(
    per_period_qcr_build: tuple[Path, dict[str, Any]],
    a010_l1e3_linear_lp: Path,
    a010_l1e3_linear_incumbent: dict[str, float],
) -> None:
    """Every period SDP is solved and only the objective of the linear form changes.

    The rewrite has a convex quadratic part with every block's smallest
    eigenvalue at least the margin, keeps the objective of the nested -8397
    solution, and has exactly the rows of the linear form with copy ordering.

    Args:
        per_period_qcr_build: Path of the rewritten LP and the build summary.
        a010_l1e3_linear_lp: Linear form with copy ordering of the a010 lambda
            1e-3 model.
        a010_l1e3_linear_incumbent: The -8397 solution in that form.
    """
    dst, summary = per_period_qcr_build
    periods = summary["periods"]
    assert len(periods) == 10
    assert all(
        period_summary["status"] in ("optimal", "optimal_inaccurate")
        for period_summary in periods
    )
    assert min(period_summary["min_eigenvalue"] for period_summary in periods) >= (
        1e-3 * (1 - 1e-6)
    )
    rewritten, linear = read_model(dst), read_model(a010_l1e3_linear_lp)
    assert np.linalg.eigvalsh(half_quadratic(rewritten))[0] >= -1e-9
    assert objective_value(
        rewritten, transaction_values(rewritten, a010_l1e3_linear_incumbent)
    ) == pytest.approx(-8397.0, abs=1e-4)
    assert set(rewritten.variables.get_names()) == set(linear.variables.get_names())
    assert _rows_by_name(rewritten) == _rows_by_name(linear)


def test_command_line_requires_start_out_with_start(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """A start without an output path is rejected before any SDP is solved.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "cplex_mip_experiments.qoblib_formulations.per_period_qcr",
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
