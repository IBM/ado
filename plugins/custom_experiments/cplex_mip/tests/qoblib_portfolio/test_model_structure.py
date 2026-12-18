# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for QOBLIB portfolio structure detection."""

from __future__ import annotations

import collections
import pathlib
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.optimization_model import read_model  # noqa: E402
from cplex_mip_experiments.qoblib_portfolio.model_structure import (  # noqa: E402
    portfolio_structure,
)

MARKSHARE = pathlib.Path(__file__).resolve().parents[1] / "markshare_4_0.mps.gz"


def _rows(model: Any, prefix: str) -> dict[int, str]:  # noqa: ANN401
    """Return the budget or cardinality rows of a QOBLIB portfolio model by period.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        prefix: ``c2`` for budget rows or ``c3`` for cardinality rows.

    Returns:
        Row name of each period number.
    """
    return {
        int(name.partition("_")[2]): name
        for name in model.linear_constraints.get_names()
        if name.partition("_")[0] == prefix and name.partition("_")[2].isdigit()
    }


def _lot_in_period(model: Any, period: int, side: str = "") -> str:  # noqa: ANN401
    """Return the name of a lot variable in a budget row.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        period: Period number of the budget row.
        side: ``long`` for a lot with budget coefficient +1, ``short`` for
            one with -1, empty for any lot.

    Returns:
        Name of the first matching lot variable.
    """
    row = model.linear_constraints.get_rows(_rows(model, "c2")[period])
    names = model.variables.get_names()
    return next(
        names[column]
        for column, value in zip(row.ind, row.val, strict=True)
        if names[column].startswith("x$")
        and (not side or (value > 0) == (side == "long"))
    )


def _drop_from_cardinality(model: Any) -> None:  # noqa: ANN401
    """Remove one lot from its cardinality row.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c3"))
    lot = _lot_in_period(model, first)
    model.linear_constraints.set_coefficients(_rows(model, "c3")[first], lot, 0.0)


def _renumber_a_budget_row(model: Any) -> None:  # noqa: ANN401
    """Give the last budget row a period number that leaves a gap.

    Args:
        model: CPLEX model to edit.
    """
    rows = _rows(model, "c2")
    model.linear_constraints.set_names(rows[max(rows)], f"c2_{max(rows) + 5}")


def _move_cardinality_to_next_period(model: Any) -> None:  # noqa: ANN401
    """Move one lot from its cardinality row to that of the next period.

    Args:
        model: CPLEX model to edit.
    """
    rows = _rows(model, "c3")
    first = min(rows)
    lot = _lot_in_period(model, first)
    model.linear_constraints.set_coefficients(
        [(rows[first], lot, 0.0), (rows[first + 1], lot, 1.0)]
    )


def _scale_a_budget_coefficient(model: Any) -> None:  # noqa: ANN401
    """Set the budget coefficient of one lot to 2.

    Args:
        model: CPLEX model to edit.
    """
    rows = _rows(model, "c2")
    first = min(rows)
    model.linear_constraints.set_coefficients(
        rows[first], _lot_in_period(model, first), 2.0
    )


def _remove_the_asset_from_a_name(model: Any) -> None:  # noqa: ANN401
    """Rename one lot so that its name has no asset.

    Args:
        model: CPLEX model to edit.
    """
    model.variables.set_names(_lot_in_period(model, min(_rows(model, "c2"))), "x$#0")


def _remove_a_lot(model: Any) -> None:  # noqa: ANN401
    """Remove one lot from both its budget and cardinality rows.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    lot = _lot_in_period(model, first)
    model.linear_constraints.set_coefficients(
        [(_rows(model, "c2")[first], lot, 0.0), (_rows(model, "c3")[first], lot, 0.0)]
    )


def _link_different_positions(model: Any) -> None:  # noqa: ANN401
    """Add an objective term between a long and a short lot of consecutive periods.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    long_lot = _lot_in_period(model, first, side="long")
    short_lot = _lot_in_period(model, first + 1, side="short")
    model.objective.set_quadratic_coefficients(long_lot, short_lot, 1.0)


def test_summary_counts_assets_periods_lots_and_copies(
    a010_l1e3_structure: Any,  # noqa: ANN401
) -> None:
    """a010 has 10 assets, 10 periods, 600 lots and 3 copies per position.

    Args:
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
    """
    assert a010_l1e3_structure.summary == {
        "n_assets": 10,
        "n_periods": 10,
        "n_lots": 600,
        "n_copies": 3,
    }


def test_labels_cover_every_lot_evenly(a010_l1e3_structure: Any) -> None:  # noqa: ANN401
    """Each asset has 60 lots, each position 30 and each period 60.

    Args:
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
    """
    labels = a010_l1e3_structure.labels
    assert set(labels) == {"asset", "position", "period"}
    assert set(collections.Counter(labels["asset"].values()).values()) == {60}
    assert set(collections.Counter(labels["position"].values()).values()) == {30}
    assert set(collections.Counter(labels["period"].values()).values()) == {60}
    assert sorted(set(labels["period"].values())) == list(range(10))


def test_non_lot_variables_are_the_cash_and_slack_variables(
    a010_l1e3_structure: Any,  # noqa: ANN401
    a010_l1e3_model: Any,  # noqa: ANN401
) -> None:
    """The non-lot variables are exactly the variables that are not lots.

    Args:
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
        a010_l1e3_model: The a010 lambda 1e-3 model.
    """
    names = set(a010_l1e3_model.variables.get_names())
    lots = set(a010_l1e3_structure.labels["asset"])
    assert set(a010_l1e3_structure.non_lot_variables) == names - lots
    assert len(a010_l1e3_structure.non_lot_variables) == 110
    assert not any(
        name.startswith("x$") for name in a010_l1e3_structure.non_lot_variables
    )


def test_non_portfolio_model_is_rejected() -> None:
    """A model without the QOBLIB portfolio rows raises a clear error."""
    with pytest.raises(ValueError, match="no budget rows"):
        portfolio_structure(read_model(MARKSHARE))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_drop_from_cardinality, "lots differ"),
        (_renumber_a_budget_row, "not numbered consecutively"),
        (_move_cardinality_to_next_period, "rows of different periods"),
        (_scale_a_budget_coefficient, "budget coefficient 2.0"),
        (_remove_the_asset_from_a_name, "cannot read the asset"),
        (_remove_a_lot, "same number of copies"),
        (_link_different_positions, "cross-period term"),
    ],
)
def test_broken_portfolio_structure_is_rejected(
    a010_l1e3_model: Any,  # noqa: ANN401
    edit: Callable[[Any], None],
    message: str,
) -> None:
    """Each structural check rejects a copy of a010 broken in that one respect.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
        edit: Edit that breaks one property of the portfolio structure.
        message: Expected part of the error message.
    """
    model = cplex.Cplex(a010_l1e3_model)
    edit(model)
    with pytest.raises(ValueError, match=f"QOBLIB portfolio.*{message}"):
        portfolio_structure(model)
