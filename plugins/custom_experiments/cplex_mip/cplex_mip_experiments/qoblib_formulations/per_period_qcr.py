# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Write the linear form with copy ordering, convexified period by period with QCR.

The linear form with copy ordering (linear_transaction_costs.py) leaves a quadratic
risk term that couples only variables of the same period, and the budget row c2_t and
cardinality row c3_t of each period hold only that period's variables. For each period
t this builder solves the QCR SDP (qcr_convexify.solve_qcr_sdp) on that period's
quadratic block H_t, its linear coefficients and its two rows A_t x = b_t, and adds

    u_t'(x^2 - x) + beta_t ||A_t x - b_t||^2 + gamma_t'(A_t x - b_t)

to the objective. Every added term is zero at every feasible binary point, so the
objective is unchanged there. A uniform shift per period then makes each block's
smallest eigenvalue at least ``margin``. The rows are those of the linear form.

Requires cvxpy and an SDP solver (default Clarabel), installed with the
plugin's ``qcr`` extra.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.per_period_qcr IN.lp OUT.lp
        [--margin 1e-3] [--solver CLARABEL] [--start IN.mst --start-out OUT.mst]
"""

from __future__ import annotations

import argparse
import pathlib
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np

from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (
    build as build_linear,
)
from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (
    convert_start,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (
    half_quadratic,
    period_of_variables,
    read_model,
    set_half_quadratic,
)
from cplex_mip_experiments.qoblib_formulations.qcr_convexify import solve_qcr_sdp

if TYPE_CHECKING:
    import cplex


def _period_rows(model: cplex.Cplex, period: int) -> tuple[list[int], list[float]]:
    """Return the indices and right-hand sides of the c2 and c3 rows of a period.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        period: Period index as used in the row names.

    Returns:
        Row indices and their right-hand sides.
    """
    names = model.linear_constraints.get_names()
    rhs = model.linear_constraints.get_rhs()
    rows = [
        k for k, name in enumerate(names) if name in (f"c2_{period}", f"c3_{period}")
    ]
    return rows, [rhs[k] for k in rows]


def build(
    src: pathlib.Path, dst: pathlib.Path, margin: float = 1e-3, solver: str = "CLARABEL"
) -> dict[str, Any]:
    """Write the per-period QCR convexification of the linear form with copy ordering.

    Args:
        src: Original QOBLIB portfolio BQP LP file.
        dst: Output LP file.
        margin: Minimum eigenvalue of each period's quadratic block.
        solver: cvxpy SDP solver name.

    Returns:
        Summary with one entry per period (SDP status, bound and seconds, the
        shift applied and the block's smallest eigenvalue).
    """
    with tempfile.TemporaryDirectory() as directory:
        unshifted = pathlib.Path(directory) / "linear_unshifted.lp"
        build_linear(src, unshifted, linear_costs=True, order_copies=True, margin=-1e30)
        model = read_model(unshifted)
    h = half_quadratic(model)
    c = np.array(model.objective.get_linear())
    offset = float(model.objective.get_offset())
    period = period_of_variables(model)
    row_list = model.linear_constraints.get_rows()
    h_new = h.copy()
    c_new = c.copy()
    summaries = []
    for t in sorted(set(period[period >= 0].tolist())):
        members = np.nonzero(period == t)[0]
        rows, rhs = _period_rows(model, t)
        local = {int(j): k for k, j in enumerate(members)}
        a = np.zeros((len(rows), len(members)))
        for row_position, k in enumerate(rows):
            for j, coefficient in zip(row_list[k].ind, row_list[k].val, strict=True):
                a[row_position, local[j]] = coefficient
        b = np.array(rhs)
        block = h[np.ix_(members, members)]
        sdp = solve_qcr_sdp(c[members], block, a, b, solver)
        u, beta, gamma = sdp["u"], sdp["beta"], sdp["gamma"]
        new_block = block + np.diag(u) + beta * (a.T @ a)
        shift = max(0.0, margin - float(np.linalg.eigvalsh(new_block)[0]))
        u = u + shift
        new_block = new_block + shift * np.eye(len(members))
        h_new[np.ix_(members, members)] = new_block
        c_new[members] = c[members] - u - 2 * beta * (a.T @ b) + a.T @ gamma
        offset += beta * float(b @ b) - float(b @ gamma)
        summaries.append(
            {
                "period": t,
                "status": sdp["status"],
                "sdp_bound": sdp["bound"],
                "seconds": sdp["seconds"],
                "shift": shift,
                "min_eigenvalue": float(np.linalg.eigvalsh(new_block)[0]),
            }
        )
    model.objective.set_linear(list(enumerate(c_new.tolist())))
    set_half_quadratic(model, h_new, drop_below=1e-12)
    model.objective.set_offset(offset)
    model.write(str(dst))
    return {"periods": summaries}


def main() -> None:
    """Parse arguments, write the convexified LP and optionally convert a start."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    parser.add_argument("--margin", type=float, default=1e-3)
    parser.add_argument("--solver", default="CLARABEL")
    parser.add_argument("--start", type=pathlib.Path)
    parser.add_argument("--start-out", type=pathlib.Path)
    args = parser.parse_args()
    if args.start is not None and args.start_out is None:
        parser.error("--start requires --start-out")
    summary = build(args.src, args.dst, args.margin, args.solver)
    for entry in summary["periods"]:
        print(entry)
    if args.start is not None:
        print({"start_objective": convert_start(args.dst, args.start, args.start_out)})


if __name__ == "__main__":
    main()
