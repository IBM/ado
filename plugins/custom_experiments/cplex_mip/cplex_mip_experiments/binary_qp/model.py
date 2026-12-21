# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Objective matrices, input checks and results of binary QP rewrites.

The objective of a model is ``c'x + x'Hx + offset``, where H is half the CPLEX
quadratic matrix Q. For binary x, ``x_i^2 = x_i``, so moving an amount between
the diagonal of H and the linear coefficients leaves every binary objective
unchanged.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import cplex
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclasses.dataclass
class Rewrite:
    """Summary of a rewrite of a model, and how to carry a start across it.

    Attributes:
        summary: JSON-serializable counts and amounts describing the rewrite.
        convert_start: Maps values by name of the model before the rewrite to
            values by name of every variable after it.
    """

    summary: dict[str, Any]
    convert_start: Callable[[dict[str, float]], dict[str, float]] = dict


def half_quadratic(model: cplex.Cplex) -> np.ndarray:
    """Return the dense matrix H with objective quadratic part x'Hx.

    Args:
        model: CPLEX model.

    Returns:
        Dense matrix equal to half the CPLEX Q matrix.
    """
    num_variables = model.variables.get_num()
    cplex_quadratic = np.zeros((num_variables, num_variables))
    if model.objective.get_num_quadratic_nonzeros():
        for i, row in enumerate(model.objective.get_quadratic()):
            cplex_quadratic[i, row.ind] = row.val
    return cplex_quadratic / 2


def set_half_quadratic(
    model: cplex.Cplex, half_quadratic_matrix: np.ndarray, drop_below: float = 0.0
) -> None:
    """Replace the quadratic part of the objective of model with x'Hx.

    A row of 2H that is all zeros is written with a zero coefficient on the
    first variable.

    Args:
        model: CPLEX model whose quadratic objective is replaced.
        half_quadratic_matrix: Dense matrix H; the CPLEX Q matrix is set to 2H.
        drop_below: Entries of 2H with absolute value below this are left out.
    """
    cplex_quadratic = 2 * half_quadratic_matrix
    cplex_quadratic[np.abs(cplex_quadratic) < drop_below] = 0.0
    rows = []
    for row in cplex_quadratic:
        indices = np.nonzero(row)[0].tolist()
        values = row[indices].tolist()
        if not indices:
            indices, values = [0], [0.0]
        rows.append(cplex.SparsePair(ind=indices, val=values))
    model.objective.set_quadratic(rows)


def shift_diagonal(model: cplex.Cplex, shifts: np.ndarray) -> None:
    """Add ``shifts_i x_i^2`` to the objective of model and subtract ``shifts_i x_i``.

    Args:
        model: CPLEX model of a binary QP, changed in place.
        shifts: One amount per variable, in column order.
    """
    columns = np.nonzero(shifts)[0]
    if not len(columns):
        return
    linear = np.array(model.objective.get_linear())
    model.objective.set_linear(
        [(int(i), float(linear[i] - shifts[i])) for i in columns]
    )
    diagonal = 2 * np.diag(half_quadratic(model))
    model.objective.set_quadratic_coefficients(
        [(int(i), int(i), float(diagonal[i] + 2 * shifts[i])) for i in columns]
    )


def integer_columns(model: cplex.Cplex) -> list[int]:
    """Return the columns of the binary and integer variables of model.

    Args:
        model: CPLEX model.

    Returns:
        Column indices in increasing order.
    """
    if not model.variables.get_num_binary() + model.variables.get_num_integer():
        return []
    return [
        i
        for i, variable_type in enumerate(model.variables.get_types())
        if variable_type in ("B", "I")
    ]


def quadratic_columns(model: cplex.Cplex) -> list[int]:
    """Return the columns of the variables in a quadratic term of the objective.

    Args:
        model: CPLEX model.

    Returns:
        Column indices in increasing order.
    """
    return np.nonzero(np.any(half_quadratic(model) != 0, axis=1))[0].tolist()


def check_binary(model: cplex.Cplex, columns: list[int] | None = None) -> None:
    """Check that variables of model are binary or integer and bounded 0..1.

    Args:
        model: CPLEX model.
        columns: Columns to check, or None for every variable.

    Raises:
        ValueError: If a checked variable has a lower bound other than 0, an
            upper bound other than 1, or a type other than binary or integer.
            The message names the first such variable.
    """
    if columns is None:
        columns = list(range(model.variables.get_num()))
    names = model.variables.get_names()
    lower = model.variables.get_lower_bounds()
    upper = model.variables.get_upper_bounds()
    for i in columns:
        if lower[i] != 0.0 or upper[i] != 1.0:
            raise ValueError(f"{names[i]} must be bounded 0..1")
    integral = set(integer_columns(model))
    for i in columns:
        if i not in integral:
            raise ValueError(f"{names[i]} must be binary or integer")


def check_minimization(model: cplex.Cplex) -> None:
    """Check that model minimizes its objective.

    Args:
        model: CPLEX model.

    Raises:
        ValueError: If model maximizes its objective.
    """
    if model.objective.get_sense() != model.objective.sense.minimize:
        raise ValueError("the model must be a minimization")
