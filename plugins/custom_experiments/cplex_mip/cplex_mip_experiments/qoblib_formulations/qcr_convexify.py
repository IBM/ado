# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Write a QCR-convexified, objective-equivalent version of a binary QP LP file.

QCR (Billionnet, Elloumi and Plateau) applies to a minimization over binary x with
equality rows A x = b. With the objective in CPLEX form

    f(x) = c'x + x'Hx + offset,  H = Q / 2,

the terms u_i (x_i^2 - x_i), beta ||A x - b||^2 and gamma'(A x - b) are zero at
every feasible binary point, so

    f(x) = x'(H + diag(u) + beta A'A) x + (c - u - 2 beta A'b + A'gamma)'x
           + beta b'b - b'gamma + offset.

An SDP chooses (u, beta, gamma) to make the continuous relaxation of the right-hand
side convex with the largest bound. After the solve, a uniform diagonal shift (with
the matching linear change, which leaves feasible objectives unchanged) makes the
smallest eigenvalue of the quadratic part at least ``margin``; this guards against
SDP solver tolerance, at a small cost in bound.

Requires cvxpy and an SDP solver (default Clarabel), installed with the
plugin's ``qcr`` extra: ``pip install "ado-cplex-mip[qcr]"``.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.qcr_convexify IN.lp OUT.lp
        [--margin 1e-3] [--solver CLARABEL]
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    check_unit_bounds,
    half_quadratic,
    read_model,
    set_half_quadratic,
)

if TYPE_CHECKING:
    import cplex


def read_problem(
    model: cplex.Cplex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (c, H, A, b) of a binary QP with equality rows, with H = Q / 2.

    Args:
        model: CPLEX model with 0/1 bounds and only equality rows.

    Returns:
        Linear coefficients, quadratic matrix H, row matrix A and right-hand side b.

    Raises:
        ValueError: If a row is not an equality. A variable not bounded by 0 and
            1 raises ValueError from check_unit_bounds.
    """
    check_unit_bounds(model)
    if set(model.linear_constraints.get_senses()) - {"E"}:
        raise ValueError("all rows must be equalities")
    c = np.array(model.objective.get_linear())
    h = half_quadratic(model)
    rows = model.linear_constraints.get_rows()
    a = np.zeros((len(rows), model.variables.get_num()))
    for k, row in enumerate(rows):
        a[k, row.ind] = row.val
    b = np.array(model.linear_constraints.get_rhs())
    return c, (h + h.T) / 2, a, b


def solve_qcr_sdp(
    c: np.ndarray, h: np.ndarray, a: np.ndarray, b: np.ndarray, solver: str = "CLARABEL"
) -> dict[str, Any]:
    """Solve the QCR SDP for the best convexification of x'Hx + c'x on A x = b.

    The SDP maximizes t such that the matrix [[beta b'b - b'gamma - t, l'/2],
    [l/2, H + diag(u) + beta A'A]] is positive semidefinite, where
    l = c - u - 2 beta A'b + A'gamma. Coefficients are scaled by max |H| for
    conditioning.

    Args:
        c: Linear coefficients.
        h: Quadratic matrix H.
        a: Equality row matrix.
        b: Right-hand side.
        solver: cvxpy SDP solver name.

    Returns:
        ``u``, ``beta``, ``gamma``, ``bound`` (the SDP bound), ``status`` and
        ``seconds``.
    """
    import cvxpy as cp

    num_variables, num_rows = len(c), len(b)
    scale = max(1.0, float(np.abs(h).max()))
    ata, atb = a.T @ a, a.T @ b
    u, beta, gamma, t = (
        cp.Variable(num_variables),
        cp.Variable(),
        cp.Variable(num_rows),
        cp.Variable(),
    )
    linear_term = (c / scale) - 2 * beta * atb + a.T @ gamma - u
    corner = cp.reshape(beta * float(b @ b) - b @ gamma - t, (1, 1), order="C")
    block = cp.bmat(
        [
            [corner, cp.reshape(linear_term / 2, (1, num_variables), order="C")],
            [
                cp.reshape(linear_term / 2, (num_variables, 1), order="C"),
                h / scale + cp.diag(u) + beta * ata,
            ],
        ]
    )
    problem = cp.Problem(cp.Maximize(t), [(block + block.T) / 2 >> 0])
    start = time.time()
    problem.solve(solver=solver)
    return {
        "u": np.asarray(u.value) * scale,
        "beta": float(beta.value) * scale,
        "gamma": np.asarray(gamma.value) * scale,
        "bound": float(t.value) * scale,
        "status": problem.status,
        "seconds": time.time() - start,
    }


def relaxation_bound(model: cplex.Cplex) -> float:
    """Return the continuous relaxation bound of a convex binary QP, solved with CPLEX.

    Args:
        model: Convex QP with 0/1 bounds.

    Returns:
        The relaxation optimum, including the objective offset.
    """
    model.set_problem_type(model.problem_type.QP)
    model.solve()
    return float(model.solution.get_objective_value())


def convexify(
    src: pathlib.Path, dst: pathlib.Path, margin: float = 1e-3, solver: str = "CLARABEL"
) -> dict[str, Any]:
    """Write the QCR-convexified LP and return a summary of the rewrite.

    Args:
        src: Input binary QP LP file with equality rows.
        dst: Output LP file.
        margin: Minimum eigenvalue of the quadratic part of the output objective.
        solver: cvxpy SDP solver name.

    Returns:
        SDP status, time and bound, the shift applied and the output relaxation bound.
    """
    model = read_model(src)
    c, h, a, b = read_problem(model)
    offset = float(model.objective.get_offset())
    sdp = solve_qcr_sdp(c, h, a, b, solver)
    u, beta, gamma = sdp["u"], sdp["beta"], sdp["gamma"]
    h_new = h + np.diag(u) + beta * (a.T @ a)
    shift = max(0.0, margin - float(np.linalg.eigvalsh(h_new)[0]))
    u = u + shift
    h_new = h_new + shift * np.eye(len(c))
    c_new = c - u - 2 * beta * (a.T @ b) + a.T @ gamma
    model.objective.set_linear(list(enumerate(c_new.tolist())))
    set_half_quadratic(model, h_new, drop_below=1e-12)
    model.objective.set_offset(offset + beta * float(b @ b) - float(b @ gamma))
    model.write(str(dst))
    return {
        "sdp_status": sdp["status"],
        "sdp_seconds": sdp["seconds"],
        "sdp_bound": sdp["bound"] + offset,
        "shift": shift,
        "relaxation_bound": relaxation_bound(read_model(dst)),
    }


def main() -> None:
    """Parse arguments and write the convexified LP file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    parser.add_argument("--margin", type=float, default=1e-3)
    parser.add_argument("--solver", default="CLARABEL")
    args = parser.parse_args()
    print(convexify(args.src, args.dst, args.margin, args.solver))


if __name__ == "__main__":
    main()
