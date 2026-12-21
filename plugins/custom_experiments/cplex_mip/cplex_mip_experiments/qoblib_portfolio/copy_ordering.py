# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Order the interchangeable lot copies of a QOBLIB portfolio model.

A QOBLIB portfolio model holds several copies of each asset and side in every
period. Copies are found from the model structure: chains of lots linked by
transaction terms across periods, grouped when their objective, risk and
constraint coefficients are identical. Copy ordering adds
x[copy 1, t] >= x[copy 2, t] >= x[copy 3, t] for every group and period. Every
solution has a nested counterpart with the same holdings and no larger
transaction cost, so the ordering keeps an optimal solution.
"""

from __future__ import annotations

import cplex
import numpy as np

from cplex_mip_experiments.binary_qp.model import Rewrite, half_quadratic
from cplex_mip_experiments.qoblib_portfolio.model_structure import (
    period_of_variables,
    portfolio_structure,
)
from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (
    transaction_pairs,
)


def _chains(lots: list[int], pairs: list[tuple[int, int, float]]) -> list[list[int]]:
    """Return lot chains formed by following transaction pairs forward in time.

    Lots in no transaction pair form chains of length one.

    Args:
        lots: Column indices of the lot variables.
        pairs: Transaction pairs as (earlier lot, later lot, cost).

    Returns:
        One list of lot indices per chain, in period order.
    """
    successor = {i: j for i, j, _ in pairs}
    predecessors = set(successor.values())
    chains = []
    for start in sorted(set(lots) - predecessors):
        chain = [start]
        while chain[-1] in successor:
            chain.append(successor[chain[-1]])
        chains.append(chain)
    return chains


def copy_groups(model: cplex.Cplex) -> list[list[list[int]]]:
    """Group the lot chains of model into sets of interchangeable copies.

    Chains are candidates for one group when their lots share, period by
    period, the linear coefficient, the diagonal of H, the transaction cost and
    the row coefficients. Two candidates join one group when exchanging them
    leaves every quadratic coefficient within each period unchanged.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem, in the original or
            squared form.

    Returns:
        Groups of chains; each chain lists its lot indices in period order, and
        the chains of a group are ordered by their first lot index. Lots in no
        transaction pair are chains of length one.

    Raises:
        ValueError: If the lots of a group in some period are not
            interchangeable.
    """
    pairs = transaction_pairs(model)
    names = model.variables.get_names()
    lots = sorted(
        names.index(name) for name in portfolio_structure(model).labels["period"]
    )
    period = period_of_variables(model)
    half_quadratic_matrix = half_quadratic(model)
    cost = {i: pair_cost for i, _, pair_cost in pairs}
    linear = np.array(model.objective.get_linear())
    column_coefficients: list[dict[int, float]] = [
        {} for _ in range(model.variables.get_num())
    ]
    for row_index, row in enumerate(model.linear_constraints.get_rows()):
        for variable, coefficient in zip(row.ind, row.val, strict=True):
            column_coefficients[variable][row_index] = coefficient
    same_period = period[:, None] == period[None, :]

    def chain_signature(chain: list[int]) -> tuple[tuple, ...]:
        """Return the coefficients that two interchangeable chains must share.

        Args:
            chain: Lot indices of the chain, in period order.

        Returns:
            One tuple per lot: its period, linear coefficient, diagonal of H,
            transaction cost and sorted row coefficients.
        """
        return tuple(
            (
                int(period[i]),
                float(linear[i]),
                float(half_quadratic_matrix[i, i]),
                cost.get(i, 0.0),
                tuple(sorted(column_coefficients[i].values())),
            )
            for i in chain
        )

    def swappable(first: list[int], second: list[int]) -> bool:
        """Return whether exchanging two chains leaves the objective unchanged.

        Args:
            first: Lot indices of one chain, in period order.
            second: Lot indices of the other chain, in period order.

        Returns:
            True if, in every period, the two lots have the same diagonal
            quadratic coefficient and the same quadratic coefficients with
            every other variable of that period.
        """
        for i, j in zip(first, second, strict=True):
            columns = same_period[i].copy()
            columns[[i, j]] = False
            if half_quadratic_matrix[i, i] != half_quadratic_matrix[
                j, j
            ] or not np.array_equal(
                half_quadratic_matrix[i, columns], half_quadratic_matrix[j, columns]
            ):
                return False
        return True

    grouped: dict[tuple, list[list[int]]] = {}
    for chain in _chains(lots, pairs):
        grouped.setdefault(chain_signature(chain), []).append(chain)
    groups: list[list[list[int]]] = []
    for candidates in grouped.values():
        classes: list[list[list[int]]] = []
        for chain in sorted(candidates):
            for members in classes:
                if swappable(members[0], chain):
                    members.append(chain)
                    break
            else:
                classes.append([chain])
        groups.extend(classes)
    for group in groups:
        for period_index in range(len(group[0])):
            group_lots = [chain[period_index] for chain in group]
            others = np.ones(len(period), dtype=bool)
            others[group_lots] = False
            others &= same_period[group_lots[0]]
            reference = half_quadratic_matrix[group_lots[0], others]
            within = half_quadratic_matrix[np.ix_(group_lots, group_lots)]
            off_diagonal = within[~np.eye(len(group_lots), dtype=bool)]
            same_rows = all(
                np.array_equal(half_quadratic_matrix[i, others], reference)
                for i in group_lots
            )
            same_diagonal = np.all(np.diag(within) == within[0, 0])
            same_off_diagonal = off_diagonal.size == 0 or np.all(
                off_diagonal == off_diagonal[0]
            )
            if not (same_rows and same_diagonal and same_off_diagonal):
                raise ValueError(
                    f"lots {[names[i] for i in group_lots]} are not interchangeable"
                )
    return sorted(groups)


def order_copies(model: cplex.Cplex) -> Rewrite:
    """Add rows that order the copies of every copy group of model.

    Group g, position p and period t get the row ``ord#<g>#<p>#<t>``:
    x[copy p, t] - x[copy p + 1, t] >= 0. A model without the QOBLIB portfolio
    structure, or with copies that are not interchangeable, raises ValueError.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem, changed in place.

    Returns:
        The rewrite, whose summary holds the numbers of copy groups and
        ordering rows. Its start conversion rounds every value and switches on
        the first n copies of each group and period, where n is the number
        held.
    """
    names = model.variables.get_names()
    groups = copy_groups(model)
    rows, row_names = [], []
    for group_index, group in enumerate(groups):
        for position in range(len(group) - 1):
            for t, (i, j) in enumerate(
                zip(group[position], group[position + 1], strict=True)
            ):
                rows.append(cplex.SparsePair(ind=[i, j], val=[1.0, -1.0]))
                row_names.append(f"ord#{group_index}#{position}#{t}")
    model.linear_constraints.add(
        lin_expr=rows,
        senses=["G"] * len(rows),
        rhs=[0.0] * len(rows),
        names=row_names,
    )
    ordered_sets = [
        [names[chain[t]] for chain in group]
        for group in groups
        for t in range(len(group[0]))
    ]

    def convert_start(values: dict[str, float]) -> dict[str, float]:
        """Round values and nest the copies of every group and period.

        Args:
            values: Values by name of every variable of the model.

        Returns:
            Values rounded to integers, with the same number of copies held per
            group and period, switched on in group order.
        """
        nested = {name: float(round(value)) for name, value in values.items()}
        for copies in ordered_sets:
            held = sum(nested[name] for name in copies)
            for position, name in enumerate(copies):
                nested[name] = 1.0 if position < held else 0.0
        return nested

    return Rewrite(
        summary={"copy_groups": len(groups), "ordering_rows": len(rows)},
        convert_start=convert_start,
    )
