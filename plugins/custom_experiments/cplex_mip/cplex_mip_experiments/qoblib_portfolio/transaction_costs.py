# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Rewrite the transaction costs of a QOBLIB portfolio model.

The QOBLIB model writes each transaction cost as c * (x + y - 2 x y), where x and
y hold the same position in consecutive periods. For binary x and y this equals
c * (x - y) ** 2. The squared form adds c to the diagonal of H = Q/2 for both
variables of every such pair and subtracts c from their linear coefficients,
which leaves the objective unchanged at every binary point.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cplex_mip_experiments.binary_qp.model import (
    Rewrite,
    check_binary,
    half_quadratic,
    shift_diagonal,
)
from cplex_mip_experiments.qoblib_portfolio.model_structure import (
    portfolio_structure,
)

if TYPE_CHECKING:
    import cplex


def transaction_pairs(model: cplex.Cplex) -> list[tuple[int, int, float]]:
    """Return the transaction terms as (earlier lot, later lot, cost) triples.

    A model without the QOBLIB portfolio structure raises ValueError from
    portfolio_structure.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        One triple per pair of lots in different periods linked by a quadratic
        term, with the cost c of the term c * (x + y - 2 x y), sorted by the
        earlier lot.

    Raises:
        ValueError: If a product of lots in different periods has a
            non-negative coefficient.
    """
    period = portfolio_structure(model).labels["period"]
    names = model.variables.get_names()
    half_quadratic_matrix = half_quadratic(model)
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(half_quadratic_matrix, k=1)), strict=True):
        first, second = names[i], names[j]
        if (
            first not in period
            or second not in period
            or period[first] == period[second]
        ):
            continue
        earlier, later = (i, j) if period[first] < period[second] else (j, i)
        if half_quadratic_matrix[i, j] >= 0:
            raise ValueError(
                f"the product of {names[earlier]} and {names[later]} links two "
                "periods and must have a negative coefficient"
            )
        pairs.append((int(earlier), int(later), float(-half_quadratic_matrix[i, j])))
    return sorted(pairs)


def square_transaction_costs(model: cplex.Cplex) -> Rewrite:
    """Write every transaction cost of model as c * (x - y) ** 2.

    A variable that is not binary, or a model without the QOBLIB portfolio
    structure or with a positive cross-period product, raises ValueError.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem, changed in place.

    Returns:
        The rewrite, whose summary holds the number of transaction pairs.
        Starts are unchanged.
    """
    check_binary(model)
    pairs = transaction_pairs(model)
    shifts = np.zeros(model.variables.get_num())
    for earlier, later, cost in pairs:
        shifts[earlier] += cost
        shifts[later] += cost
    shift_diagonal(model, shifts)
    return Rewrite(summary={"transaction_pairs": len(pairs)})
