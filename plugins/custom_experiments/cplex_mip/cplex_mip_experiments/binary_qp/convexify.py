# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Convexify the objective of a binary QP without changing feasible objectives.

The eigenvalue shift adds ``s x_i^2`` and subtracts ``s x_i`` for every variable
of a block, with ``s`` the smallest amount that makes the smallest eigenvalue
of the block's part of H at least ``margin``. When the quadratic part splits
into blocks that no quadratic term links, each block gets its own shift.

QCR (Billionnet, Elloumi and Plateau) also uses equality rows A x = b of a
block. The terms ``u_i (x_i^2 - x_i)``, ``beta ||A x - b||^2`` and
``gamma'(A x - b)`` are zero at every binary point that satisfies the rows, so
the block's part ``c'x + x'Hx`` of the objective equals

    x'(H + diag(u) + beta A'A) x + (c - u - 2 beta A'b + A'gamma)'x
    + beta b'b - b'gamma

there. An SDP chooses (u, beta, gamma) to make the continuous relaxation of the
right-hand side convex with the largest bound; a uniform shift then makes the
smallest eigenvalue at least ``margin``, which guards against SDP solver
tolerance at a small cost in bound. QCR requires cvxpy and an SDP solver
(default Clarabel), installed with the ``qcr`` extra of ado-cplex-mip.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import cplex
import numpy as np

from cplex_mip_experiments.binary_qp.model import (
    Rewrite,
    check_binary,
    half_quadratic,
    integer_columns,
    set_half_quadratic,
    shift_diagonal,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

SDP_SOLVED = ("optimal", "optimal_inaccurate")


def check_blocks(model: cplex.Cplex, blocks: list[list[int]]) -> None:
    """Check that every quadratic term of model links two variables of one block.

    Args:
        model: CPLEX model.
        blocks: Column indices of each block.

    Raises:
        ValueError: If a quadratic term links variables of different blocks, or
            involves a variable of no block.
    """
    block_of = -np.ones(model.variables.get_num(), dtype=int)
    for number, columns in enumerate(blocks):
        block_of[columns] = number
    if not model.objective.get_num_quadratic_nonzeros():
        return
    names = model.variables.get_names()
    for i, row in enumerate(model.objective.get_quadratic()):
        for j in row.ind:
            if block_of[i] < 0 or block_of[i] != block_of[j]:
                raise ValueError(
                    f"the quadratic term between {names[i]} and {names[j]} "
                    "is not inside one block"
                )


def relaxation_bound(model: cplex.Cplex) -> float:
    """Solve the continuous relaxation of a convex model and return its optimum.

    Solves a copy of model with problem type QP, or LP for a model without
    quadratic terms, and its output streams off.

    Args:
        model: CPLEX model with a convex objective.

    Returns:
        The relaxation optimum, including the objective offset.
    """
    relaxation = cplex.Cplex(model)
    for stream in (
        relaxation.set_results_stream,
        relaxation.set_log_stream,
        relaxation.set_warning_stream,
        relaxation.set_error_stream,
    ):
        stream(None)
    relaxation.set_problem_type(
        relaxation.problem_type.QP
        if relaxation.objective.get_num_quadratic_nonzeros()
        else relaxation.problem_type.LP
    )
    relaxation.solve()
    return float(relaxation.solution.get_objective_value())


def eigenvalue_shift(
    model: cplex.Cplex, margin: float, blocks: list[list[int]] | None = None
) -> Rewrite:
    """Shift the diagonal of each block so its smallest eigenvalue is at least margin.

    A block whose smallest eigenvalue is already at least margin is unchanged.
    Without blocks, the binary and integer variables form one block, so
    continuous variables without quadratic terms are not shifted. A block
    variable that is not binary, or a quadratic term that is not inside one
    block, raises ValueError.

    Args:
        model: CPLEX model of a binary QP, changed in place.
        margin: Smallest eigenvalue of each block after the shift.
        blocks: Column indices of each block, or None for one block of the
            binary and integer variables.

    Returns:
        The rewrite, whose summary holds the shift of each block as
        ``block_shifts``. Starts are unchanged.
    """
    if blocks is None:
        blocks = [integer_columns(model)]
    check_blocks(model, blocks)
    check_binary(model, [i for columns in blocks for i in columns])
    half_quadratic_matrix = half_quadratic(model)
    shifts = np.zeros(model.variables.get_num())
    block_shifts = []
    for columns in blocks:
        if not columns:
            block_shifts.append(0.0)
            continue
        smallest = float(
            np.linalg.eigvalsh(half_quadratic_matrix[np.ix_(columns, columns)])[0]
        )
        shift = max(0.0, margin - smallest)
        shifts[columns] = shift
        block_shifts.append(shift)
    shift_diagonal(model, shifts)
    return Rewrite(summary={"block_shifts": block_shifts})


def require_qcr_extra() -> None:
    """Import cvxpy, which QCR needs.

    Raises:
        ImportError: If cvxpy is not installed. The message names the
            ``ado-cplex-mip[qcr]`` extra.
    """
    try:
        import cvxpy  # noqa: F401
    except ModuleNotFoundError as error:
        raise ImportError(
            "QCR convexification requires cvxpy; install it with "
            'pip install "ado-cplex-mip[qcr]"'
        ) from error


def solve_qcr_sdp(
    linear_coefficients: np.ndarray,
    half_quadratic_matrix: np.ndarray,
    constraint_matrix: np.ndarray,
    right_hand_side: np.ndarray,
    solver: str = "CLARABEL",
) -> dict[str, Any]:
    """Solve the QCR SDP for the best convexification of c'x + x'Hx on A x = b.

    The SDP maximizes t such that the matrix [[beta b'b - b'gamma - t, l'/2],
    [l/2, H + diag(u) + beta A'A]] is positive semidefinite, where
    l = c - u - 2 beta A'b + A'gamma. Coefficients are scaled by max |H| for
    conditioning. Without cvxpy, require_qcr_extra raises ImportError.

    Args:
        linear_coefficients: Linear coefficients c.
        half_quadratic_matrix: Symmetric quadratic matrix H.
        constraint_matrix: Equality row matrix A.
        right_hand_side: Right-hand side b.
        solver: cvxpy SDP solver name.

    Returns:
        ``u``, ``beta``, ``gamma``, ``bound`` (the SDP bound), ``status`` and
        ``seconds``. The values are None when the solver ends without a
        solution.
    """
    require_qcr_extra()
    import cvxpy as cp

    num_variables, num_rows = len(linear_coefficients), len(right_hand_side)
    scale = max(1.0, float(np.abs(half_quadratic_matrix).max(initial=0.0)))
    diagonal_penalty = cp.Variable(num_variables)
    beta, gamma, bound = cp.Variable(), cp.Variable(num_rows), cp.Variable()
    linear_term = (
        linear_coefficients / scale
        - 2 * beta * (constraint_matrix.T @ right_hand_side)
        + constraint_matrix.T @ gamma
        - diagonal_penalty
    )
    corner = cp.reshape(
        beta * float(right_hand_side @ right_hand_side)
        - right_hand_side @ gamma
        - bound,
        (1, 1),
        order="C",
    )
    matrix = cp.bmat(
        [
            [corner, cp.reshape(linear_term / 2, (1, num_variables), order="C")],
            [
                cp.reshape(linear_term / 2, (num_variables, 1), order="C"),
                half_quadratic_matrix / scale
                + cp.diag(diagonal_penalty)
                + beta * (constraint_matrix.T @ constraint_matrix),
            ],
        ]
    )
    problem = cp.Problem(cp.Maximize(bound), [(matrix + matrix.T) / 2 >> 0])
    start = time.time()
    problem.solve(solver=solver)
    result: dict[str, Any] = {
        "u": None,
        "beta": None,
        "gamma": None,
        "bound": None,
        "status": problem.status,
        "seconds": time.time() - start,
    }
    if problem.status not in SDP_SOLVED:
        return result
    result.update(
        u=np.asarray(diagonal_penalty.value) * scale,
        beta=float(beta.value) * scale,
        gamma=np.asarray(gamma.value) * scale,
        bound=float(bound.value) * scale,
    )
    return result


def _block_rows(
    model: cplex.Cplex, columns: list[int], rows: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the matrix and right-hand side of a block's rows over its columns.

    Args:
        model: CPLEX model.
        columns: Column indices of the block.
        rows: Row indices of the block.

    Returns:
        The row matrix with one column per block column, and the right-hand side.

    Raises:
        ValueError: If a row is not an equality, or has a variable outside the
            block.
    """
    position = {column: k for k, column in enumerate(columns)}
    row_names = model.linear_constraints.get_names()
    names = model.variables.get_names()
    constraint_matrix = np.zeros((len(rows), len(columns)))
    for k, row_index in enumerate(rows):
        if model.linear_constraints.get_senses(row_index) != "E":
            raise ValueError(f"the row {row_names[row_index]} must be an equality")
        row = model.linear_constraints.get_rows(row_index)
        for i, coefficient in zip(row.ind, row.val, strict=True):
            if i not in position:
                raise ValueError(
                    f"the row {row_names[row_index]} has the variable {names[i]} "
                    "outside its block"
                )
            constraint_matrix[k, position[i]] = coefficient
    right_hand_side = np.array(
        [model.linear_constraints.get_rhs(row_index) for row_index in rows]
    )
    return constraint_matrix, right_hand_side


def qcr(
    model: cplex.Cplex,
    margin: float,
    solver: str = "CLARABEL",
    blocks: list[list[int]] | None = None,
    rows: list[list[int]] | None = None,
) -> Rewrite:
    """Convexify each block of the objective with QCR over the block's rows.

    Without blocks, the binary and integer variables form one block whose rows
    are all rows of the model. Every block row must be an equality over
    variables of the block. The objective is unchanged at binary points that
    satisfy the block rows; the rows, bounds and types are unchanged. A
    quadratic term outside one block, or a block variable that is not binary,
    raises ValueError from check_blocks or check_binary, and a missing cvxpy
    raises ImportError from require_qcr_extra.

    Args:
        model: CPLEX model of a binary QP, changed in place.
        margin: Smallest eigenvalue of each block after the rewrite.
        solver: cvxpy SDP solver name.
        blocks: Column indices of each block, or None for one block of the
            binary and integer variables.
        rows: Row indices of each block, one list per block; None uses all rows
            for the default block and no rows for given blocks.

    Returns:
        The rewrite. Its summary holds, for each non-empty block in
        ``blocks``, the SDP ``status``, ``sdp_bound`` (bound of the block's
        part of the objective) and ``seconds``, the ``shift`` applied after
        the SDP and the block's ``min_eigenvalue``. Starts are unchanged.

    Raises:
        ValueError: If a block row is not an equality or leaves its block, the
            number of row lists differs from the number of blocks, or an SDP
            ends without a solution.
    """  # noqa: DOC503
    require_qcr_extra()
    if blocks is None:
        blocks = [integer_columns(model)]
        if rows is None:
            rows = [list(range(model.linear_constraints.get_num()))]
    if rows is None:
        rows = [[] for _ in blocks]
    if len(rows) != len(blocks):
        raise ValueError(f"{len(rows)} row lists were given for {len(blocks)} blocks")
    check_blocks(model, blocks)
    check_binary(model, [i for columns in blocks for i in columns])
    block_matrices = [
        _block_rows(model, columns, block_rows)
        for columns, block_rows in zip(blocks, rows, strict=True)
    ]
    half_quadratic_matrix = half_quadratic(model)
    half_quadratic_matrix = (half_quadratic_matrix + half_quadratic_matrix.T) / 2
    linear_coefficients = np.array(model.objective.get_linear())
    offset = float(model.objective.get_offset())
    summaries = []
    for number, (columns, (constraint_matrix, right_hand_side)) in enumerate(
        zip(blocks, block_matrices, strict=True)
    ):
        if not columns:
            continue
        block = np.ix_(columns, columns)
        sdp = solve_qcr_sdp(
            linear_coefficients[columns],
            half_quadratic_matrix[block],
            constraint_matrix,
            right_hand_side,
            solver,
        )
        if sdp["status"] not in SDP_SOLVED:
            raise ValueError(
                f"the QCR SDP of block {number} ended with status {sdp['status']}"
            )
        beta, gamma = sdp["beta"], sdp["gamma"]
        new_block = (
            half_quadratic_matrix[block]
            + np.diag(sdp["u"])
            + beta * (constraint_matrix.T @ constraint_matrix)
        )
        shift = max(0.0, margin - float(np.linalg.eigvalsh(new_block)[0]))
        new_block += shift * np.eye(len(columns))
        half_quadratic_matrix[block] = new_block
        linear_coefficients[columns] += (
            constraint_matrix.T @ gamma
            - sdp["u"]
            - shift
            - 2 * beta * (constraint_matrix.T @ right_hand_side)
        )
        offset += beta * float(right_hand_side @ right_hand_side) - float(
            right_hand_side @ gamma
        )
        summaries.append(
            {
                "status": sdp["status"],
                "sdp_bound": sdp["bound"],
                "seconds": sdp["seconds"],
                "shift": shift,
                "min_eigenvalue": float(np.linalg.eigvalsh(new_block)[0]),
            }
        )
    model.objective.set_linear(list(enumerate(linear_coefficients.tolist())))
    set_half_quadratic(model, half_quadratic_matrix, drop_below=1e-12)
    model.objective.set_offset(offset)
    return Rewrite(summary={"blocks": summaries})
