# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the decoupled-period lower bound of the QOBLIB portfolio linear form."""

from __future__ import annotations

import ast
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

cplex = pytest.importorskip("cplex")


from cplex_mip_experiments.qoblib_formulations.decoupled_period_bound import (  # noqa: E402
    decoupled_bound,
    period_model,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
)

if TYPE_CHECKING:
    from pathlib import Path

INCUMBENT = -8397.0

#: Two periods linked by a budget row that is not a transaction row.
LINKED_ROW_LP = """Minimize
 obj: - x1 - x2
Subject To
 c2_1: x1 = 1
 c3_1: x1 <= 1
 c2_2: x2 = 1
 c3_2: x2 <= 1
 both: x1 + x2 <= 2
Binaries
 x1 x2
End
"""


def test_period_objectives_sum_to_objective_without_transaction_costs(
    a010_l1e3_linear_lp: Path, a010_l1e3_linear_incumbent: dict[str, float]
) -> None:
    """The period problems partition the lots and lose only the transaction costs.

    Args:
        a010_l1e3_linear_lp: Linear form with copy ordering of the a010 lambda
            1e-3 model.
        a010_l1e3_linear_incumbent: The -8397 solution in that form.
    """
    linear = read_model(a010_l1e3_linear_lp)
    names = linear.variables.get_names()
    assert objective_value(linear, a010_l1e3_linear_incumbent) == pytest.approx(
        INCUMBENT, abs=1e-4
    )
    costs = dict(zip(names, linear.objective.get_linear(), strict=True))
    transaction_cost = sum(
        costs[name] * a010_l1e3_linear_incumbent[name]
        for name in names
        if name.startswith("tc#")
    )
    assert transaction_cost > 0
    seen: set[str] = set()
    total = 0.0
    for period in range(1, 11):
        model = period_model(a010_l1e3_linear_lp, period)
        period_names = set(model.variables.get_names())
        assert not period_names & seen
        seen |= period_names
        assert max_row_violation(model, a010_l1e3_linear_incumbent) <= 1e-6
        total += objective_value(model, a010_l1e3_linear_incumbent)
    assert seen == {name for name in names if not name.startswith("tc#")}
    assert total == pytest.approx(INCUMBENT - transaction_cost, abs=1e-4)


def test_decoupled_bound_is_valid_and_reported_per_period(
    a010_l1e3_linear_lp: Path,
) -> None:
    """Solved to optimality, the summed period bounds lie below the incumbent.

    Args:
        a010_l1e3_linear_lp: Linear form with copy ordering of the a010 lambda
            1e-3 model.
    """
    result = decoupled_bound(a010_l1e3_linear_lp, time_limit_s=120, threads=2)
    assert len(result["periods"]) == 10
    assert all(period_result["proved"] for period_result in result["periods"])
    assert result["bound"] == pytest.approx(
        sum(period_result["bound"] for period_result in result["periods"])
    )
    assert result["bound"] <= INCUMBENT + 1e-6


def test_unfinished_periods_report_their_bound_without_proof(
    a010_l1e3_linear_lp: Path,
) -> None:
    """Periods stopped at the time limit report a valid bound and no proof.

    Args:
        a010_l1e3_linear_lp: Linear form with copy ordering of the a010 lambda
            1e-3 model.
    """
    result = decoupled_bound(a010_l1e3_linear_lp, time_limit_s=0.0, threads=1)
    assert not any(period_result["proved"] for period_result in result["periods"])
    assert all(
        period_result["objective"] is None for period_result in result["periods"]
    )
    assert result["bound"] <= INCUMBENT


def test_original_form_with_cross_period_products_is_rejected(
    qoblib_dir: Path,
) -> None:
    """The original model, whose objective links periods, cannot be decoupled.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
    """
    with pytest.raises(ValueError, match="quadratic objective links"):
        period_model(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp", 1)


def test_row_linking_periods_is_rejected(tmp_path: Path) -> None:
    """A row other than a transaction row may not hold variables of two periods.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    src = tmp_path / "linked.lp"
    src.write_text(LINKED_ROW_LP)
    with pytest.raises(ValueError, match="row both links"):
        period_model(src, 1)


def test_command_line_prints_the_bound(a010_l1e3_linear_lp: Path) -> None:
    """The CLI prints every period and the summed bound.

    Args:
        a010_l1e3_linear_lp: Linear form with copy ordering of the a010 lambda
            1e-3 model.
    """
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "cplex_mip_experiments.qoblib_formulations.decoupled_period_bound",
            str(a010_l1e3_linear_lp),
            "--time-limit",
            "120",
            "--workers",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 11
    assert ast.literal_eval(lines[-1])["bound"] <= INCUMBENT
