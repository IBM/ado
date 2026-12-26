# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the decoupled period bound of a QOBLIB portfolio model."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.optimization_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
)
from cplex_mip_experiments.qoblib_portfolio.period_bound import (  # noqa: E402
    decoupled_period_bound,
    main,
    period_model,
)

INCUMBENT = -8397.0

#: Two periods with an objective offset and nothing linking them.
OFFSET_LP = """Minimize
 obj: - x1 - x2 + 5
Subject To
 c2_1: x1 = 1
 c3_1: x1 <= 1
 c2_2: x2 = 1
 c3_2: x2 <= 1
Binaries
 x1 x2
End
"""

#: Two periods linked by a row that holds no variable of no period.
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

#: A variable of no period whose negative cost a relaxation cannot drop.
NEGATIVE_COST_LP = """Minimize
 obj: - x1 - y
Subject To
 c2_1: x1 = 1
 c3_1: x1 <= 1
 free: x1 + y <= 2
Binaries
 x1 y
End
"""


def test_period_objectives_sum_to_the_objective_without_transaction_costs(
    a010_l1e3_linear_form: tuple[cplex.Cplex, dict[str, float]],
) -> None:
    """The period models partition the lots and lose only the transaction costs.

    Each period model keeps the start feasible, and the period objectives of
    the start sum to its objective less its transaction costs and the offset.

    Args:
        a010_l1e3_linear_form: Linear ordered form of the a010 lambda 1e-3
            model and its -8397 start.
    """
    model, values = a010_l1e3_linear_form
    names = model.variables.get_names()
    assert objective_value(model, values) == pytest.approx(INCUMBENT, abs=1e-4)
    costs = dict(zip(names, model.objective.get_linear(), strict=True))
    transaction_cost = sum(
        costs[name] * values[name] for name in names if name.startswith("tc#")
    )
    assert transaction_cost > 0
    seen: set[str] = set()
    total = 0.0
    for period in range(10):
        period_problem = period_model(model, period)
        period_names = set(period_problem.variables.get_names())
        assert not period_names & seen
        seen |= period_names
        assert period_problem.objective.get_offset() == 0.0
        assert max_row_violation(period_problem, values) <= 1e-6
        total += objective_value(period_problem, values)
    assert seen == {name for name in names if not name.startswith("tc#")}
    assert total == pytest.approx(
        INCUMBENT - transaction_cost - model.objective.get_offset(), abs=1e-4
    )


def test_command_prints_proved_period_bounds_below_the_incumbent(
    a010_l1e3_linear_form: tuple[cplex.Cplex, dict[str, float]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Solved to optimality, the summed period bounds lie below the incumbent.

    Args:
        a010_l1e3_linear_form: Linear ordered form of the a010 lambda 1e-3
            model and its -8397 start.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    model, _ = a010_l1e3_linear_form
    src = tmp_path / "linear.lp"
    model.write(str(src))
    main([str(src), "--time-limit", "120", "--workers", "2"])
    result = json.loads(capsys.readouterr().out)
    periods = result["periods"]
    assert [entry["period"] for entry in periods] == list(range(10))
    assert all(entry["proved"] for entry in periods)
    assert result["bound"] == pytest.approx(
        sum(entry["bound"] for entry in periods) + model.objective.get_offset()
    )
    assert result["bound"] <= INCUMBENT + 1e-6


def test_unfinished_periods_report_their_bound_without_proof(
    a010_l1e3_linear_form: tuple[cplex.Cplex, dict[str, float]],
) -> None:
    """Periods stopped at the time limit report a valid bound and no proof.

    Args:
        a010_l1e3_linear_form: Linear ordered form of the a010 lambda 1e-3
            model and its -8397 start.
    """
    model, _ = a010_l1e3_linear_form
    result = decoupled_period_bound(model, time_limit=0.0)
    assert not any(entry["proved"] for entry in result["periods"])
    assert all(entry["objective"] is None for entry in result["periods"])
    assert result["bound"] <= INCUMBENT


def test_offset_is_counted_once(tmp_path: Path) -> None:
    """The objective offset is added once to the summed period bounds.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    src = tmp_path / "offset.lp"
    src.write_text(OFFSET_LP)
    result = decoupled_period_bound(read_model(src), time_limit=10)
    assert [entry["bound"] for entry in result["periods"]] == pytest.approx(
        [-1.0, -1.0]
    )
    assert result["bound"] == pytest.approx(-2.0 + 5.0)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (LINKED_ROW_LP, "the row both links variables of several periods"),
        (NEGATIVE_COST_LP, "y is in no period and has a negative cost"),
    ],
    ids=["linked-row", "negative-cost"],
)
def test_models_that_do_not_decouple_are_rejected(
    tmp_path: Path, text: str, message: str
) -> None:
    """A row linking periods, or a variable of no period that cannot be dropped.

    Args:
        tmp_path: Temporary directory provided by pytest.
        text: LP file contents.
        message: Expected error message.
    """
    src = tmp_path / "rejected.lp"
    src.write_text(text)
    with pytest.raises(ValueError, match=message):
        period_model(read_model(src), 0)


def test_command_rejects_the_original_form_with_cross_period_products(
    a010_l1e3_lp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The original objective links periods, so the command exits with status 1.

    Args:
        a010_l1e3_lp_path: Path of the original a010 lambda 1e-3 LP.
        capsys: Captured standard output and error.
    """
    with pytest.raises(SystemExit) as raised:
        main([str(a010_l1e3_lp_path)])
    assert raised.value.code == 1
    assert "is not inside one block" in capsys.readouterr().err
