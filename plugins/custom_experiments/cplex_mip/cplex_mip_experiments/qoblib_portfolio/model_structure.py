# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Structure of QOBLIB problem 06 (multi-period portfolio) models.

The QOBLIB portfolio BQP files, written by Zimpl, have one budget row ``c2_t`` and
one cardinality row ``c3_t`` per period t, numbered consecutively; periods are
renumbered from 0. Lot variables are named
``x$<asset>#<copy>#<side>#<period>`` (long names are truncated, but the asset is
kept). Each lot appears in the budget and cardinality rows of its period, with a
budget coefficient of +1 (long) or -1 (short). Cash and slack bits are the other
variables. Transaction costs link the same lot in consecutive periods through
quadratic objective terms.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import cplex

NOT_A_PORTFOLIO = "not a QOBLIB portfolio model"


@dataclasses.dataclass
class PortfolioStructure:
    """Labels and summary of a QOBLIB portfolio model.

    Attributes:
        labels: Labels of the lot variables for the dimensions ``asset``,
            ``position`` (asset and side) and ``period``.
        non_lot_variables: Names of the variables that are not lots (cash and
            slack).
        summary: Counts of assets, periods, lots and copies per position.
    """

    labels: dict[str, dict[str, Any]]
    non_lot_variables: list[str]
    summary: dict[str, int]


def portfolio_structure(model: cplex.Cplex) -> PortfolioStructure:
    """Derive asset, position and period labels of a QOBLIB portfolio model.

    Args:
        model: CPLEX model read from a QOBLIB portfolio LP file, in the original
            or a rewritten form that keeps the variable and row names.

    Returns:
        The portfolio structure.

    Raises:
        ValueError: If the model does not have the QOBLIB portfolio structure.
    """
    names = model.variables.get_names()
    budget: dict[int, tuple[int, float]] = {}
    cardinality: dict[int, int] = {}
    for row_name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        prefix, _, suffix = row_name.partition("_")
        if prefix not in ("c2", "c3") or not suffix.isdigit():
            continue
        period = int(suffix)
        for i, value in zip(row.ind, row.val, strict=True):
            if not names[i].startswith("x$"):
                continue
            if prefix == "c2":
                budget[i] = (period, value)
            else:
                cardinality[i] = period
    if not budget:
        raise ValueError(
            f"{NOT_A_PORTFOLIO}: no budget rows c2_t with lot variables x$..."
        )
    lots = sorted(budget)
    if set(lots) != set(cardinality):
        raise ValueError(
            f"{NOT_A_PORTFOLIO}: lots differ between the budget and cardinality rows"
        )
    row_periods = sorted({budget[i][0] for i in lots})
    first = row_periods[0]
    if row_periods != list(range(first, first + len(row_periods))):
        raise ValueError(
            f"{NOT_A_PORTFOLIO}: budget rows are not numbered consecutively: {row_periods}"
        )
    periods = list(range(len(row_periods)))
    asset_of, position_of, period_of = {}, {}, {}
    for i in lots:
        row_period, coefficient = budget[i]
        period = row_period - first
        if cardinality[i] != row_period:
            raise ValueError(
                f"{NOT_A_PORTFOLIO}: {names[i]} is in budget and cardinality rows of different periods"
            )
        if coefficient not in (1.0, -1.0):
            raise ValueError(
                f"{NOT_A_PORTFOLIO}: {names[i]} has budget coefficient {coefficient}, not +1 or -1"
            )
        asset = names[i][2:].split("#")[0]
        if not asset:
            raise ValueError(f"{NOT_A_PORTFOLIO}: cannot read the asset of {names[i]}")
        asset_of[names[i]] = asset
        position_of[names[i]] = f"{asset}:{'long' if coefficient > 0 else 'short'}"
        period_of[names[i]] = period
    cells = collections.Counter(
        (position_of[name], period_of[name]) for name in asset_of
    )
    copies = set(cells.values())
    positions = {position for position, _ in cells}
    if len(copies) != 1 or len(cells) != len(positions) * len(periods):
        raise ValueError(
            f"{NOT_A_PORTFOLIO}: positions do not have the same number of copies in every period"
        )
    _check_transaction_links(model, names, position_of, period_of)
    lot_names = set(asset_of)
    return PortfolioStructure(
        labels={"asset": asset_of, "position": position_of, "period": period_of},
        non_lot_variables=[name for name in names if name not in lot_names],
        summary={
            "n_assets": len(set(asset_of.values())),
            "n_periods": len(periods),
            "n_lots": len(lot_names),
            "n_copies": copies.pop(),
        },
    )


def _period_of_rows(model: cplex.Cplex) -> dict[int, int]:
    """Return the period of every budget and cardinality row, renumbered from 0.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        The period of each row ``c2_t`` or ``c3_t``, keyed by row index.
    """
    numbers = {}
    for k, name in enumerate(model.linear_constraints.get_names()):
        prefix, _, suffix = name.partition("_")
        if prefix in ("c2", "c3") and suffix.isdigit():
            numbers[k] = int(suffix)
    if not numbers:
        return {}
    first = min(numbers.values())
    return {k: number - first for k, number in numbers.items()}


def period_of_variables(model: cplex.Cplex) -> np.ndarray:
    """Return the period of every variable from the budget and cardinality rows.

    Every variable of a row ``c2_t`` or ``c3_t``, lot, cash or slack, belongs to
    period t. Periods are renumbered from 0, as the ``period`` labels of
    portfolio_structure are.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        The period of each variable in column order, -1 for a variable in no
        budget or cardinality row.

    Raises:
        ValueError: If a variable is in the rows of two periods.
    """
    period = -np.ones(model.variables.get_num(), dtype=int)
    names = model.variables.get_names()
    for k, row_period in _period_of_rows(model).items():
        for i in model.linear_constraints.get_rows(k).ind:
            if period[i] not in (-1, row_period):
                raise ValueError(
                    f"{NOT_A_PORTFOLIO}: {names[i]} is in the rows of two periods"
                )
            period[i] = row_period
    return period


def period_blocks(model: cplex.Cplex) -> list[list[int]]:
    """Return the columns of each period, in period order.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        One list of column indices per period; variables of no period are left
        out.
    """
    period = period_of_variables(model)
    return [
        np.nonzero(period == t)[0].tolist() for t in sorted(set(period.tolist()) - {-1})
    ]


def period_rows(model: cplex.Cplex) -> list[list[int]]:
    """Return the budget and cardinality rows of each period, in period order.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        One sorted list of row indices per period.
    """
    rows = collections.defaultdict(list)
    for k, row_period in sorted(_period_of_rows(model).items()):
        rows[row_period].append(k)
    return [rows[t] for t in sorted(rows)]


def _check_transaction_links(
    model: cplex.Cplex,
    names: list[str],
    position_of: dict[str, str],
    period_of: dict[str, int],
) -> None:
    """Check that cross-period quadratic terms link one position in consecutive periods.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        names: Variable names in column order.
        position_of: Position label (asset and side) of each lot variable.
        period_of: Period label of each lot variable.

    Raises:
        ValueError: If a cross-period term links different positions or
            non-consecutive periods.
    """
    if not model.objective.get_num_quadratic_nonzeros():
        return
    for i, row in enumerate(model.objective.get_quadratic()):
        first = names[i]
        if first not in period_of:
            continue
        for j in row.ind:
            second = names[j]
            if second not in period_of or period_of[first] == period_of[second]:
                continue
            if (
                position_of[first] != position_of[second]
                or abs(period_of[first] - period_of[second]) != 1
            ):
                raise ValueError(
                    f"{NOT_A_PORTFOLIO}: cross-period term between {first} and {second}"
                )
