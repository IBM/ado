# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Compact (Glover) linearization of a binary QP.

For binary x the objective c'x + x'Hx equals c'x + sum_i H_ii x_i + sum_i x_i g_i(x),
with g_i(x) = sum_{j != i} H_ij x_j. Each product x_i g_i(x) with a non-zero
off-diagonal row of H is replaced by a continuous variable w_i and two rows

    w_i >= L_i x_i
    w_i >= g_i(x) - U_i (1 - x_i)

where L_i and U_i are the sums of the negative and positive off-diagonal entries of
row i. In a minimization the smallest feasible w_i equals x_i g_i(x) at every binary
point, so the linear model has the same optimal value, and the same objective at
every binary point once w is set to its smallest feasible value.
"""

from __future__ import annotations

import cplex
import numpy as np

from cplex_mip_experiments.binary_qp.model import (
    Rewrite,
    check_binary,
    check_minimization,
    half_quadratic,
    quadratic_columns,
)


def linearization_terms(model: cplex.Cplex) -> list[tuple[int, float, float]]:
    """Return (variable index, L_i, U_i) for every variable with off-diagonal terms.

    Args:
        model: Binary QP model with objective c'x + x'Hx.

    Returns:
        One triple per variable whose row of H has a non-zero off-diagonal entry.
    """
    half_quadratic_matrix = half_quadratic(model)
    off_diagonal = half_quadratic_matrix - np.diag(np.diag(half_quadratic_matrix))
    terms = []
    for i, row in enumerate(off_diagonal):
        if np.any(row != 0):
            terms.append((i, float(row[row < 0].sum()), float(row[row > 0].sum())))
    return terms


def compact_linearization(model: cplex.Cplex) -> Rewrite:
    """Replace the quadratic objective of model by its compact linearization.

    The diagonal of H moves to the linear coefficients, and one product variable
    ``w#<name>`` with rows ``wl#<k>`` and ``wg#<k>`` is added for every variable
    with off-diagonal terms. A maximization, or a variable of a quadratic term
    that is not binary, raises ValueError.

    Args:
        model: CPLEX model of a binary QP minimization, changed in place.

    Returns:
        The rewrite, whose summary holds the numbers of product variables and
        rows added. Its start conversion sets each product variable to
        x_i g_i(x), its smallest feasible value.
    """
    check_minimization(model)
    check_binary(model, quadratic_columns(model))
    names = model.variables.get_names()
    half_quadratic_matrix = half_quadratic(model)
    off_diagonal = half_quadratic_matrix - np.diag(np.diag(half_quadratic_matrix))
    terms = linearization_terms(model)
    linear = np.array(model.objective.get_linear()) + np.diag(half_quadratic_matrix)
    model.objective.set_linear(list(enumerate(linear.tolist())))
    model.set_problem_type(model.problem_type.MILP)
    num_variables = len(names)
    model.variables.add(
        obj=[1.0] * len(terms),
        lb=[low for _, low, _ in terms],
        ub=[high for _, _, high in terms],
        types=[model.variables.type.continuous] * len(terms),
        names=[f"w#{names[i]}" for i, _, _ in terms],
    )
    rows, rhs, row_names = [], [], []
    for k, (i, low, high) in enumerate(terms):
        product_index = num_variables + k
        others = np.nonzero(off_diagonal[i])[0]
        rows.append(cplex.SparsePair(ind=[product_index, i], val=[1.0, -low]))
        rhs.append(0.0)
        row_names.append(f"wl#{k}")
        rows.append(
            cplex.SparsePair(
                ind=[product_index, i, *others.tolist()],
                val=[1.0, -high, *(-off_diagonal[i, others]).tolist()],
            )
        )
        rhs.append(-high)
        row_names.append(f"wg#{k}")
    model.linear_constraints.add(
        lin_expr=rows, senses=["G"] * len(rows), rhs=rhs, names=row_names
    )

    def convert_start(values: dict[str, float]) -> dict[str, float]:
        """Add the product variables to values at x_i g_i(x).

        Args:
            values: Values by name of every variable of the quadratic model.

        Returns:
            A copy of values with every product variable set.
        """
        point = np.array([values[name] for name in names])
        products = point * (off_diagonal @ point)
        converted = dict(values)
        converted.update({f"w#{names[i]}": float(products[i]) for i, _, _ in terms})
        return converted

    return Rewrite(
        summary={"product_variables": len(terms), "rows_added": len(rows)},
        convert_start=convert_start,
    )
