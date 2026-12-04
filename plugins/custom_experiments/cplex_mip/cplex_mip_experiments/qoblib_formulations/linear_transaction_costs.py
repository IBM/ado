# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Write linear-transaction-cost and copy-ordered versions of a QOBLIB portfolio LP.

The QOBLIB model writes each transaction cost as c * (x + y - 2 x y), where x and
y are the same lot copy in consecutive periods. For binary x and y this equals
c * |x - y|. The linear form removes the product, subtracts c from the linear
coefficients of x and y, and adds a continuous variable tc >= |x - y| with
objective coefficient c. A diagonal shift (with the matching linear change) makes
the smallest eigenvalue of the remaining quadratic part at least ``margin``: one
uniform shift ``mu`` for every variable by default, or with ``--per-period-shift``
one shift per period that makes that period's block convex.

Copy ordering adds x[copy 1, t] >= x[copy 2, t] >= x[copy 3, t] for every asset,
side and period. Copies are found from the model structure: chains of lots linked
by transaction terms across periods, grouped when their objective, risk and
constraint coefficients are identical. Every solution has a nested counterpart
with the same holdings and no larger transaction cost, so the ordering keeps an
optimal solution.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.linear_transaction_costs IN.lp OUT.lp
        [--no-linear] [--order] [--margin 1e-3] [--per-period-shift]
        [--start IN.mst --start-out OUT.mst]
"""

import argparse
import pathlib
from typing import Any

import cplex
import numpy as np

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    half_quadratic,
    objective_value,
    period_of_variables,
    read_model,
    read_mst_values,
    set_half_quadratic,
)


def transaction_pairs(model: cplex.Cplex) -> list[tuple[int, int, float]]:
    """Return the transaction terms as (earlier lot, later lot, cost) triples.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem in original or
            structural form.

    Returns:
        One triple per pair of lots in consecutive periods linked by a quadratic
        term, with the cost c of the term c * |x - y|.

    Raises:
        ValueError: If a cross-period product is non-negative or links
            non-consecutive periods.
    """
    period = period_of_variables(model)
    h = half_quadratic(model)
    rows, cols = np.nonzero(np.triu(h, k=1))
    pairs = []
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        if period[i] == period[j]:
            continue
        if h[i, j] >= 0 or abs(period[i] - period[j]) != 1:
            raise ValueError(f"unexpected cross-period product between {i} and {j}")
        earlier, later = (i, j) if period[i] < period[j] else (j, i)
        pairs.append((earlier, later, float(-h[i, j])))
    return pairs


def lot_variables(model: cplex.Cplex) -> list[int]:
    """Return the indices of the lot variables, which appear in both c2_t and c3_t.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        Sorted lot variable indices.
    """
    in_budget: set[int] = set()
    in_cardinality: set[int] = set()
    for name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        if name.startswith("c2_"):
            in_budget.update(row.ind)
        elif name.startswith("c3_"):
            in_cardinality.update(row.ind)
    return sorted(in_budget & in_cardinality)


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


def copy_groups(
    model: cplex.Cplex, pairs: list[tuple[int, int, float]]
) -> list[list[list[int]]]:
    """Group lot chains into sets of interchangeable copies.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        pairs: Transaction pairs from transaction_pairs.

    Returns:
        Groups of chains; each chain lists its lot indices in period order, and the
        chains of a group are ordered by their first lot index. Lots in no
        transaction pair are chains of length one.

    Raises:
        ValueError: If a group fails the interchangeability check.
    """
    period = period_of_variables(model)
    h = half_quadratic(model)
    cost = {i: c for i, _, c in pairs}
    linear = np.array(model.objective.get_linear())
    column_coefficients: list[dict[int, float]] = [
        {} for _ in range(model.variables.get_num())
    ]
    for row_index, row in enumerate(model.linear_constraints.get_rows()):
        for variable, coefficient in zip(row.ind, row.val, strict=True):
            column_coefficients[variable][row_index] = coefficient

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
                float(h[i, i]),
                cost.get(i, 0.0),
                tuple(sorted(column_coefficients[i].values())),
            )
            for i in chain
        )

    same_period = period[:, None] == period[None, :]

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
            if h[i, i] != h[j, j] or not np.array_equal(h[i, columns], h[j, columns]):
                return False
        return True

    grouped: dict[tuple, list[list[int]]] = {}
    for chain in _chains(lot_variables(model), pairs):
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
        for t in range(len(group[0])):
            lots = [chain[t] for chain in group]
            others = np.ones(len(period), dtype=bool)
            others[lots] = False
            others &= same_period[lots[0]]
            reference = h[lots[0], others]
            within = h[np.ix_(lots, lots)]
            off_diagonal = within[~np.eye(len(lots), dtype=bool)]
            same_rows = all(np.array_equal(h[i, others], reference) for i in lots)
            same_diagonal = np.all(np.diag(within) == within[0, 0])
            same_off_diagonal = off_diagonal.size == 0 or np.all(
                off_diagonal == off_diagonal[0]
            )
            if not (same_rows and same_diagonal and same_off_diagonal):
                raise ValueError(f"lots {lots} are not interchangeable")
    return sorted(groups)


def _nest(values: dict[str, float], ordered_sets: list[list[str]]) -> dict[str, float]:
    """Switch on the first n lots of each ordered set, where n is the number held.

    Args:
        values: Variable values by name.
        ordered_sets: Lot names of each copy group, in ordering order.

    Returns:
        Values with every variable rounded and each ordered set nested.
    """
    nested = {name: float(round(value)) for name, value in values.items()}
    for lots in ordered_sets:
        held = sum(nested[name] for name in lots)
        for position, name in enumerate(lots):
            nested[name] = 1.0 if position < held else 0.0
    return nested


def nested_solution(model: cplex.Cplex, values: dict[str, float]) -> dict[str, float]:
    """Relabel the copies of a solution so that copy 1 >= copy 2 >= copy 3.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem in original or
            structural form.
        values: Variable values by name.

    Returns:
        Values rounded to integers, with the same number of copies held per asset,
        side and period, switched on in group order.
    """
    names = model.variables.get_names()
    ordered_sets = [
        [names[chain[t]] for chain in group]
        for group in copy_groups(model, transaction_pairs(model))
        for t in range(len(group[0]))
    ]
    return _nest(values, ordered_sets)


def ordered_sets_from_rows(model: cplex.Cplex) -> list[list[str]]:
    """Return the lot sets ordered by the ord# rows of a model written by build.

    Args:
        model: CPLEX model with copy ordering rows.

    Returns:
        One list of lot names per asset, side and period, in ordering order.
    """
    names = model.variables.get_names()
    successor: dict[tuple[int, int], dict[str, str]] = {}
    for name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        if name.startswith("ord#"):
            _, group, _, period = name.split("#")
            coefficients = dict(zip(row.val, row.ind, strict=True))
            upper, lower = names[coefficients[1.0]], names[coefficients[-1.0]]
            successor.setdefault((int(group), int(period)), {})[upper] = lower
    ordered_sets = []
    for links in successor.values():
        current = next(iter(set(links) - set(links.values())))
        lots = [current]
        while current in links:
            current = links[current]
            lots.append(current)
        ordered_sets.append(lots)
    return ordered_sets


def build(
    src: pathlib.Path,
    dst: pathlib.Path,
    linear_costs: bool,
    order_copies: bool,
    margin: float = 1e-3,
    shift_mode: str = "global",
) -> dict[str, Any]:
    """Write the rewritten LP and return a summary of the rewrite.

    Args:
        src: Input QOBLIB portfolio LP file, original BQP or structural form.
        dst: Output LP file.
        linear_costs: Replace quadratic transaction terms by linear variables.
        order_copies: Add copy ordering rows.
        margin: Minimum eigenvalue of the quadratic part when linear_costs is set.
        shift_mode: ``global`` shifts every variable by the amount that makes the
            whole quadratic part convex; ``per_period`` shifts each period's
            block by the amount that makes that block convex. The risk term
            couples only variables of the same period once transaction products
            are removed, so per-period shifts also give a convex objective.

    Returns:
        Summary with the counts of added variables and rows, the largest shift
        (``uniform_shift``) and ``period_shifts``: the shift of each period with
        ``shift_mode="per_period"``, or a one-element list holding the uniform
        shift with ``shift_mode="global"``. Both are empty without linear_costs.

    Raises:
        ValueError: If shift_mode is unknown, or per-period shifts are asked for
            while the quadratic part couples different periods.
    """
    if shift_mode not in ("global", "per_period"):
        raise ValueError(f"unknown shift_mode {shift_mode!r}")
    model = read_model(src)
    names = model.variables.get_names()
    pairs = transaction_pairs(model)
    groups = copy_groups(model, pairs)
    shift = 0.0
    if linear_costs:
        num_variables = len(names)
        h = half_quadratic(model)
        linear = np.array(model.objective.get_linear())
        for i, j, cost in pairs:
            h[i, j] = h[j, i] = 0.0
            linear[i] -= cost
            linear[j] -= cost
        if shift_mode == "global":
            shift = max(0.0, margin - np.linalg.eigvalsh(h)[0])
            shifts = np.full(num_variables, shift)
            period_shifts = [float(shift)]
        else:
            period = period_of_variables(model)
            cross = (period[:, None] != period[None, :]) & (h != 0)
            if cross.any():
                raise ValueError("the quadratic part couples different periods")
            shifts = np.zeros(num_variables)
            period_shifts = []
            for t in sorted(set(period.tolist())):
                block = np.nonzero(period == t)[0]
                value = max(
                    0.0, margin - np.linalg.eigvalsh(h[np.ix_(block, block)])[0]
                )
                shifts[block] = value
                period_shifts.append(float(value))
            shift = float(shifts.max())
        h += np.diag(shifts)
        linear -= shifts
        model.objective.set_linear(list(enumerate(linear.tolist())))
        set_half_quadratic(model, h)
        transaction_names = [f"tc#{k}" for k in range(len(pairs))]
        model.variables.add(
            obj=[cost for _, _, cost in pairs],
            lb=[0.0] * len(pairs),
            ub=[1.0] * len(pairs),
            types=[model.variables.type.continuous] * len(pairs),
            names=transaction_names,
        )
        rows, senses, row_names = [], [], []
        for k, (i, j, _) in enumerate(pairs):
            tc = num_variables + k
            rows += [
                cplex.SparsePair(ind=[tc, i, j], val=[1.0, -1.0, 1.0]),
                cplex.SparsePair(ind=[tc, i, j], val=[1.0, 1.0, -1.0]),
            ]
            senses += ["G", "G"]
            row_names += [f"tcp#{k}", f"tcm#{k}"]
        model.linear_constraints.add(
            lin_expr=rows, senses=senses, rhs=[0.0] * len(rows), names=row_names
        )
    ordering_rows = 0
    if order_copies:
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
        ordering_rows = len(rows)
    model.write(str(dst))
    return {
        "transaction_variables": len(pairs) if linear_costs else 0,
        "ordering_rows": ordering_rows,
        "uniform_shift": float(shift),
        "period_shifts": period_shifts if linear_costs else [],
    }


def transaction_values(
    model: cplex.Cplex, values: dict[str, float]
) -> dict[str, float]:
    """Return values with every transaction variable of a linear-form model set.

    Each transaction variable tc#k is set to the absolute change of the two lots
    in its tcp#k row.

    Args:
        model: CPLEX model in the linear form written by build.
        values: Values by name of every variable other than the transaction
            variables.

    Returns:
        A copy of values with the transaction variables added.
    """
    names = model.variables.get_names()
    completed = dict(values)
    for name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        if name.startswith("tcp#"):
            transaction = next(i for i in row.ind if names[i].startswith("tc#"))
            lots = [names[i] for i in row.ind if i != transaction]
            completed[names[transaction]] = abs(values[lots[0]] - values[lots[1]])
    return completed


def convert_start(
    lp: pathlib.Path, mst_in: pathlib.Path, mst_out: pathlib.Path
) -> float:
    """Write a complete MIP start for a rewritten LP from a start of the original.

    The copies are nested when the LP has ordering rows, and transaction variables
    are set to the absolute change of their lots.

    Args:
        lp: Rewritten LP file written by build.
        mst_in: CPLEX MST file with values for the original lot, cash and slack
            variables.
        mst_out: Output MST file.

    Returns:
        Objective value of the converted start in the rewritten LP.
    """
    model = read_model(lp)
    names = model.variables.get_names()
    values = _nest(read_mst_values(mst_in), ordered_sets_from_rows(model))
    values = transaction_values(model, values)
    x = np.array([values[name] for name in names])
    model.MIP_starts.add(
        cplex.SparsePair(ind=list(range(len(names))), val=x.tolist()),
        model.MIP_starts.effort_level.check_feasibility,
        "converted",
    )
    model.parameters.output.writelevel.set(1)
    model.MIP_starts.write(str(mst_out))
    return objective_value(model, x)


def main() -> None:
    """Parse arguments, write the rewritten LP and optionally convert a start."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    parser.add_argument("--no-linear", action="store_true")
    parser.add_argument("--order", action="store_true")
    parser.add_argument("--margin", type=float, default=1e-3)
    parser.add_argument(
        "--per-period-shift",
        action="store_true",
        help="Shift each period's block separately.",
    )
    parser.add_argument("--start", type=pathlib.Path)
    parser.add_argument("--start-out", type=pathlib.Path)
    args = parser.parse_args()
    if args.start is not None and args.start_out is None:
        parser.error("--start requires --start-out")
    print(
        build(
            args.src,
            args.dst,
            linear_costs=not args.no_linear,
            order_copies=args.order,
            margin=args.margin,
            shift_mode="per_period" if args.per_period_shift else "global",
        )
    )
    if args.start is not None:
        print({"start_objective": convert_start(args.dst, args.start, args.start_out)})


if __name__ == "__main__":
    main()
