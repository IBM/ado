# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for QOBLIB portfolio structure detection."""

from __future__ import annotations

import collections
import pathlib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from cplex_mip_experiments.qoblib_portfolio.model_structure import (
        PortfolioStructure,
    )

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.optimization_model import read_model  # noqa: E402
from cplex_mip_experiments.qoblib_portfolio.model_structure import (  # noqa: E402
    period_blocks,
    period_of_variables,
    period_rows,
    portfolio_structure,
)

MARKSHARE = pathlib.Path(__file__).resolve().parents[1] / "markshare_4_0.mps.gz"


def _rows(model: cplex.Cplex, prefix: str) -> dict[int, str]:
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


def _lot_in_period(model: cplex.Cplex, period: int, side: str = "") -> str:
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


def _drop_from_cardinality(model: cplex.Cplex) -> None:
    """Remove one lot from its cardinality row.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c3"))
    lot = _lot_in_period(model, first)
    model.linear_constraints.set_coefficients(_rows(model, "c3")[first], lot, 0.0)


def _renumber_a_budget_row(model: cplex.Cplex) -> None:
    """Give the last budget row a period number that leaves a gap.

    Args:
        model: CPLEX model to edit.
    """
    rows = _rows(model, "c2")
    model.linear_constraints.set_names(rows[max(rows)], f"c2_{max(rows) + 5}")


def _move_cardinality_to_next_period(model: cplex.Cplex) -> None:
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


def _scale_a_budget_coefficient(model: cplex.Cplex) -> None:
    """Set the budget coefficient of one lot to 2.

    Args:
        model: CPLEX model to edit.
    """
    rows = _rows(model, "c2")
    first = min(rows)
    model.linear_constraints.set_coefficients(
        rows[first], _lot_in_period(model, first), 2.0
    )


def _remove_the_asset_from_a_name(model: cplex.Cplex) -> None:
    """Rename one lot so that its name has no asset.

    Args:
        model: CPLEX model to edit.
    """
    model.variables.set_names(_lot_in_period(model, min(_rows(model, "c2"))), "x$#0")


def _remove_a_lot(model: cplex.Cplex) -> None:
    """Remove one lot from both its budget and cardinality rows.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    lot = _lot_in_period(model, first)
    model.linear_constraints.set_coefficients(
        [(_rows(model, "c2")[first], lot, 0.0), (_rows(model, "c3")[first], lot, 0.0)]
    )


def _link_different_positions(model: cplex.Cplex) -> None:
    """Add an objective term between a long and a short lot of consecutive periods.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    long_lot = _lot_in_period(model, first, side="long")
    short_lot = _lot_in_period(model, first + 1, side="short")
    model.objective.set_quadratic_coefficients(long_lot, short_lot, 1.0)


def _same_position_in_period(
    model: cplex.Cplex, lot: str, lot_period: int, period: int
) -> list[str]:
    """Return the lots of a period that hold the same position as a given lot.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        lot: Name of a lot variable.
        lot_period: Period number of the budget row of lot.
        period: Period number of the budget row to search.

    Returns:
        Names of the lots of period with the asset of lot and its budget sign.
    """
    names = model.variables.get_names()
    rows = _rows(model, "c2")
    own = model.linear_constraints.get_rows(rows[lot_period])
    long = dict(zip(own.ind, own.val, strict=True))[names.index(lot)] > 0
    asset = lot.split("#")[0]
    row = model.linear_constraints.get_rows(rows[period])
    return [
        names[column]
        for column, value in zip(row.ind, row.val, strict=True)
        if names[column].split("#")[0] == asset and (value > 0) == long
    ]


def _remove_a_position_from_a_period(model: cplex.Cplex) -> None:
    """Remove every copy of one position of one period from its rows.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    lot = _lot_in_period(model, first, side="long")
    model.linear_constraints.set_coefficients(
        [
            (_rows(model, prefix)[first], copy, 0.0)
            for copy in _same_position_in_period(model, lot, first, first)
            for prefix in ("c2", "c3")
        ]
    )


def _link_a_position_two_periods_apart(model: cplex.Cplex) -> None:
    """Add an objective term between one position in periods t and t + 2.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    lot = _lot_in_period(model, first, side="long")
    later = _same_position_in_period(model, lot, first, first + 2)[0]
    model.objective.set_quadratic_coefficients(lot, later, 1.0)


def _link_a_non_lot_variable_to_a_lot(model: cplex.Cplex) -> None:
    """Add an objective term between a cash or slack variable and a lot.

    Args:
        model: CPLEX model to edit.
    """
    other = next(
        name for name in model.variables.get_names() if not name.startswith("x$")
    )
    lot = _lot_in_period(model, min(_rows(model, "c2")) + 1)
    model.objective.set_quadratic_coefficients(other, lot, 1.0)


def _add_another_numbered_row_with_a_lot(model: cplex.Cplex) -> None:
    """Add a row ``c4_<first period>`` that holds a lot of the next period.

    Args:
        model: CPLEX model to edit.
    """
    first = min(_rows(model, "c2"))
    model.linear_constraints.add(
        lin_expr=[cplex.SparsePair(ind=[_lot_in_period(model, first + 1)], val=[1.0])],
        senses=["L"],
        rhs=[1.0],
        names=[f"c4_{first}"],
    )


def test_summary_counts_assets_periods_lots_and_copies(
    a010_l1e3_structure: PortfolioStructure,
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


def test_labels_cover_every_lot_evenly(a010_l1e3_structure: PortfolioStructure) -> None:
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


def test_positions_are_labelled_long_or_short_by_budget_sign(
    a010_l1e3_structure: PortfolioStructure,
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """A lot with budget coefficient +1 is long and one with -1 is short.

    Args:
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
        a010_l1e3_model: The a010 lambda 1e-3 model.
    """
    labels = a010_l1e3_structure.labels
    first = min(_rows(a010_l1e3_model, "c2"))
    for side in ("long", "short"):
        lot = _lot_in_period(a010_l1e3_model, first, side=side)
        assert labels["position"][lot] == f"{labels['asset'][lot]}:{side}"


def test_every_variable_has_the_period_of_its_budget_and_cardinality_rows(
    a010_l1e3_structure: PortfolioStructure,
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """Lots, cash and slack variables all have a period; 71 variables per period.

    The periods of the lots are their ``period`` labels, and the rows of each
    period are its budget and cardinality rows.

    Args:
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
        a010_l1e3_model: The a010 lambda 1e-3 model.
    """
    names = a010_l1e3_model.variables.get_names()
    period = period_of_variables(a010_l1e3_model)
    assert collections.Counter(period.tolist()) == dict.fromkeys(range(10), 71)
    for name, label in a010_l1e3_structure.labels["period"].items():
        assert period[names.index(name)] == label
    row_names = a010_l1e3_model.linear_constraints.get_names()
    first = min(_rows(a010_l1e3_model, "c2"))
    assert [[row_names[k] for k in rows] for rows in period_rows(a010_l1e3_model)] == [
        [f"c2_{first + t}", f"c3_{first + t}"] for t in range(10)
    ]


def test_period_blocks_leave_out_variables_of_no_period(
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """A variable in no budget or cardinality row is in no period block.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
    """
    model = cplex.Cplex(a010_l1e3_model)
    model.variables.add(names=["extra"], lb=[0.0], ub=[1.0])
    extra = model.variables.get_num() - 1
    assert period_of_variables(model)[extra] == -1
    blocks = period_blocks(model)
    assert len(blocks) == 10
    assert sorted(i for block in blocks for i in block) == list(range(extra))


def test_non_lot_variables_are_the_cash_and_slack_variables(
    a010_l1e3_structure: PortfolioStructure,
    a010_l1e3_model: cplex.Cplex,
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
        (_remove_a_position_from_a_period, "same number of copies"),
        (_link_a_position_two_periods_apart, "cross-period term"),
    ],
)
def test_broken_portfolio_structure_is_rejected(
    a010_l1e3_model: cplex.Cplex,
    edit: Callable[[cplex.Cplex], None],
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


@pytest.mark.parametrize(
    "edit", [_link_a_non_lot_variable_to_a_lot, _add_another_numbered_row_with_a_lot]
)
def test_changes_outside_the_portfolio_structure_keep_it(
    a010_l1e3_model: cplex.Cplex,
    a010_l1e3_structure: PortfolioStructure,
    edit: Callable[[cplex.Cplex], None],
) -> None:
    """Quadratic terms with non-lot variables and other numbered rows are ignored.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
        a010_l1e3_structure: Portfolio structure of the unedited model.
        edit: Edit that leaves the portfolio structure unchanged.
    """
    model = cplex.Cplex(a010_l1e3_model)
    edit(model)
    assert portfolio_structure(model) == a010_l1e3_structure
