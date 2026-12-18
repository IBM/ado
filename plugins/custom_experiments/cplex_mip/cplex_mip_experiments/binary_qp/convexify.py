# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Convexify the objective of a binary QP without changing binary objectives.

The eigenvalue shift adds ``s x_i^2`` and subtracts ``s x_i`` for every variable
of a block, with ``s`` the smallest amount that makes the smallest eigenvalue
of the block's part of H at least ``margin``. When the quadratic part splits
into blocks that no quadratic term links, each block gets its own shift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cplex_mip_experiments.binary_qp.model import (
    Rewrite,
    check_binary,
    half_quadratic,
    integer_columns,
    shift_diagonal,
)

if TYPE_CHECKING:
    import cplex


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
