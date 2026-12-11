# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Write a compact (Glover) linearization of a binary QP LP file.

For binary x the objective c'x + x'Hx equals c'x + sum_i H_ii x_i + sum_i x_i g_i(x),
with g_i(x) = sum_{j != i} H_ij x_j. Each product x_i g_i(x) with a non-zero
off-diagonal row of H is replaced by a continuous variable w_i and two rows

    w_i >= L_i x_i
    w_i >= g_i(x) - U_i (1 - x_i)

where L_i and U_i are the sums of the negative and positive off-diagonal entries of
row i. In a minimization the smallest feasible w_i equals x_i g_i(x) at every binary
point, so the linear model has the same optimal value and the same objective at every
binary point once w is set to its smallest feasible value.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.compact_linearization IN.lp OUT.lp
        [--start IN.mst --start-out OUT.mst]
"""

import argparse
import pathlib

import cplex
import numpy as np

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    check_unit_bounds,
    half_quadratic,
    read_model,
    read_mst_values,
)


def linearization_terms(model: cplex.Cplex) -> list[tuple[int, float, float]]:
    """Return (variable index, L_i, U_i) for every variable with off-diagonal terms.

    Args:
        model: Binary QP model with objective c'x + x'Hx.

    Returns:
        One triple per variable whose row of H has a non-zero off-diagonal entry.
    """
    h = half_quadratic(model)
    off_diagonal = h - np.diag(np.diag(h))
    terms = []
    for i in range(len(off_diagonal)):
        row = off_diagonal[i]
        if np.any(row != 0):
            terms.append((i, float(row[row < 0].sum()), float(row[row > 0].sum())))
    return terms


def build(src: pathlib.Path, dst: pathlib.Path) -> dict[str, int]:
    """Write the compact linearization of src to dst and return a summary.

    Args:
        src: Input binary QP LP file, minimization.
        dst: Output LP file with a linear objective.

    Returns:
        Summary with the numbers of product variables and rows added.

    Raises:
        ValueError: If the model is not a minimization, or a variable with a
            quadratic term is not binary or integer. A variable not bounded by 0
            and 1 raises ValueError from check_unit_bounds.
    """
    model = read_model(src)
    if model.objective.get_sense() != model.objective.sense.minimize:
        raise ValueError("the model must be a minimization")
    check_unit_bounds(model)
    names = model.variables.get_names()
    h = half_quadratic(model)
    integral = model.variables.get_num_binary() + model.variables.get_num_integer()
    types = model.variables.get_types() if integral else ["C"] * len(names)
    continuous = [
        names[i]
        for i in np.nonzero(np.any(h != 0, axis=1))[0]
        if types[i] not in ("B", "I")
    ]
    if continuous:
        raise ValueError(
            f"variables with quadratic terms must be binary: {continuous[:5]}"
        )
    terms = linearization_terms(model)
    linear = np.array(model.objective.get_linear()) + np.diag(h)
    model.objective.set_linear(list(enumerate(linear.tolist())))
    model.set_problem_type(model.problem_type.MILP)
    num_variables = len(names)
    product_names = [f"w#{names[i]}" for i, _, _ in terms]
    model.variables.add(
        obj=[1.0] * len(terms),
        lb=[low for _, low, _ in terms],
        ub=[high for _, _, high in terms],
        types=[model.variables.type.continuous] * len(terms),
        names=product_names,
    )
    rows, rhs, row_names = [], [], []
    for k, (i, low, high) in enumerate(terms):
        w = num_variables + k
        others = np.nonzero(h[i])[0]
        others = others[others != i]
        rows.append(cplex.SparsePair(ind=[w, i], val=[1.0, -low]))
        rhs.append(0.0)
        row_names.append(f"wl#{k}")
        rows.append(
            cplex.SparsePair(
                ind=[w, i, *others.tolist()],
                val=[1.0, -high, *(-h[i, others]).tolist()],
            )
        )
        rhs.append(-high)
        row_names.append(f"wg#{k}")
    model.linear_constraints.add(
        lin_expr=rows, senses=["G"] * len(rows), rhs=rhs, names=row_names
    )
    model.write(str(dst))
    return {"product_variables": len(terms), "rows_added": len(rows)}


def convert_start(
    lp: pathlib.Path, mst_in: pathlib.Path, mst_out: pathlib.Path
) -> float:
    """Write a complete MIP start for a linearized LP from a start of the original.

    The start values are rounded to the nearest integer, and each product variable
    w#name is set to x_name * g_name(x), its smallest feasible value.

    Args:
        lp: Linearized LP file written by build.
        mst_in: CPLEX MST file with values for every original variable.
        mst_out: Output MST file.

    Returns:
        Objective value of the converted start in the linearized LP.
    """
    model = read_model(lp)
    names = model.variables.get_names()
    index = {name: k for k, name in enumerate(names)}
    values = {
        name: float(round(value)) for name, value in read_mst_values(mst_in).items()
    }
    x = np.zeros(len(names))
    for name, value in values.items():
        if name in index:
            x[index[name]] = value
    for name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        if not name.startswith("wg#"):
            continue
        w = next(k for k in row.ind if names[k].startswith("w#"))
        own = index[names[w][2:]]
        others = [
            (k, coefficient)
            for k, coefficient in zip(row.ind, row.val, strict=True)
            if k not in (w, own)
        ]
        g = -sum(coefficient * x[k] for k, coefficient in others)
        x[w] = x[own] * g
    model.MIP_starts.add(
        cplex.SparsePair(ind=list(range(len(names))), val=x.tolist()),
        model.MIP_starts.effort_level.check_feasibility,
        "converted",
    )
    model.parameters.output.writelevel.set(1)
    model.MIP_starts.write(str(mst_out))
    return float(np.dot(model.objective.get_linear(), x)) + model.objective.get_offset()


def main() -> None:
    """Parse arguments, write the linearized LP and optionally convert a start."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    parser.add_argument("--start", type=pathlib.Path)
    parser.add_argument("--start-out", type=pathlib.Path)
    args = parser.parse_args()
    if args.start is not None and args.start_out is None:
        parser.error("--start requires --start-out")
    print(build(args.src, args.dst))
    if args.start is not None:
        print({"start_objective": convert_start(args.dst, args.start, args.start_out)})


if __name__ == "__main__":
    main()
