# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Rewrite the transaction costs of a QOBLIB portfolio model.

The QOBLIB model writes each transaction cost as c * (x + y - 2 x y), where x and
y hold the same position in consecutive periods. For binary x and y this equals
c * (x - y) ** 2. The squared form adds c to the diagonal of H = Q/2 for both
variables of every such pair and subtracts c from their linear coefficients,
which leaves the objective unchanged at every binary point.

For binary x and y the cost also equals c * |x - y|. The linear form removes the
product, subtracts c from the linear coefficients of x and y, and adds a
continuous variable tc >= |x - y| with objective coefficient c.
"""

from __future__ import annotations

import cplex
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


def linear_transaction_costs(model: cplex.Cplex) -> Rewrite:
    """Replace every transaction product of model by a variable tc#k >= |x - y|.

    Transaction pair k gets a continuous variable ``tc#<k>`` in [0, 1] with the
    pair's cost, and rows ``tcp#<k>`` and ``tcm#<k>`` that bound it below by
    x - y and y - x. A variable that is not binary, or a model without the
    QOBLIB portfolio structure or with a positive cross-period product, raises
    ValueError.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem, changed in place.

    Returns:
        The rewrite, whose summary holds the number of transaction variables.
        Its start conversion sets each tc#k to the absolute change of its lots.
    """
    check_binary(model)
    names = model.variables.get_names()
    pairs = transaction_pairs(model)
    linear = np.array(model.objective.get_linear())
    for earlier, later, cost in pairs:
        linear[earlier] -= cost
        linear[later] -= cost
    model.objective.set_linear(list(enumerate(linear.tolist())))
    model.objective.set_quadratic_coefficients(
        [(earlier, later, 0.0) for earlier, later, _ in pairs]
    )
    num_variables = len(names)
    model.variables.add(
        obj=[cost for _, _, cost in pairs],
        lb=[0.0] * len(pairs),
        ub=[1.0] * len(pairs),
        types=[model.variables.type.continuous] * len(pairs),
        names=[f"tc#{k}" for k in range(len(pairs))],
    )
    rows, row_names = [], []
    for k, (earlier, later, _) in enumerate(pairs):
        transaction = num_variables + k
        rows += [
            cplex.SparsePair(ind=[transaction, earlier, later], val=[1.0, -1.0, 1.0]),
            cplex.SparsePair(ind=[transaction, earlier, later], val=[1.0, 1.0, -1.0]),
        ]
        row_names += [f"tcp#{k}", f"tcm#{k}"]
    model.linear_constraints.add(
        lin_expr=rows,
        senses=["G"] * len(rows),
        rhs=[0.0] * len(rows),
        names=row_names,
    )

    def convert_start(values: dict[str, float]) -> dict[str, float]:
        """Add every transaction variable to values at the change of its lots.

        Args:
            values: Values by name of every variable before the rewrite.

        Returns:
            A copy of values with each tc#k set to |x - y|.
        """
        converted = dict(values)
        for k, (earlier, later, _) in enumerate(pairs):
            converted[f"tc#{k}"] = abs(values[names[earlier]] - values[names[later]])
        return converted

    return Rewrite(
        summary={"transaction_variables": len(pairs)}, convert_start=convert_start
    )
