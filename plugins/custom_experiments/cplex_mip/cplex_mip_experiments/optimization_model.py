# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Read optimization models and MIP starts, and evaluate a model at a point.

Models are read from any file format CPLEX reads (such as LP or MPS, optionally
compressed) into a CPLEX model. A point is a value for every variable of a
model. The objective of a model is ``c'x + x'Hx + offset``, where H is half the
CPLEX quadratic matrix Q.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import cplex
import numpy as np

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

MST_VALUE = re.compile(r'name="([^"]*)"[^>]*value="([^"]*)"')


def read_model(path: pathlib.Path) -> cplex.Cplex:
    """Read a model file into a CPLEX model with all output streams disabled.

    CPLEX chooses the file format from the extension of path. A file that
    cannot be read raises ``cplex.exceptions.CplexSolverError``, whose message
    is the CPLEX error.

    Args:
        path: Model file in a format CPLEX reads, such as LP or MPS,
            optionally compressed.

    Returns:
        The silent CPLEX model.
    """
    model = cplex.Cplex()
    for stream in (
        model.set_results_stream,
        model.set_log_stream,
        model.set_warning_stream,
        model.set_error_stream,
    ):
        stream(None)
    model.read(str(path))
    return model


def read_mst_values(path: pathlib.Path) -> dict[str, float]:
    """Return the variable values in a CPLEX MST file.

    Args:
        path: MIP start file.

    Returns:
        Variable values by name.
    """
    return {
        match.group(1): float(match.group(2))
        for match in MST_VALUE.finditer(path.read_text())
    }


def column_values(
    model: cplex.Cplex, values: Mapping[str, float] | np.ndarray
) -> np.ndarray:
    """Return values in the column order of model.

    Args:
        model: CPLEX model.
        values: Values by variable name, or already in column order.

    Returns:
        One value per variable of model, in column order.
    """
    if isinstance(values, np.ndarray):
        return values
    return np.array([values[name] for name in model.variables.get_names()])


def objective_value(
    model: cplex.Cplex, values: Mapping[str, float] | np.ndarray
) -> float:
    """Evaluate the objective of model, including its offset, at values.

    Args:
        model: CPLEX model.
        values: Values by variable name, or in column order.

    Returns:
        The objective value ``c'x + x'Hx + offset``.
    """
    point = column_values(model, values)
    total = float(np.dot(model.objective.get_linear(), point))
    total += model.objective.get_offset()
    if model.objective.get_num_quadratic_nonzeros():
        for column, row in enumerate(model.objective.get_quadratic()):
            if row.ind:
                total += 0.5 * float(point[column] * np.dot(row.val, point[row.ind]))
    return total


def max_row_violation(
    model: cplex.Cplex, values: Mapping[str, float] | np.ndarray
) -> float:
    """Return the largest violation of any linear row of model at values.

    Only linear rows are evaluated. A ranged row with right-hand side r and
    range value d holds when its activity lies between r and r + d.

    Args:
        model: CPLEX model.
        values: Values by variable name, or in column order.

    Returns:
        The largest amount by which a linear row is violated, 0 if every
        linear row holds.
    """
    point = column_values(model, values)
    worst = 0.0
    for row, sense, rhs, range_value in zip(
        model.linear_constraints.get_rows(),
        model.linear_constraints.get_senses(),
        model.linear_constraints.get_rhs(),
        model.linear_constraints.get_range_values(),
        strict=True,
    ):
        activity = float(np.dot(row.val, point[row.ind]))
        if sense == "E":
            worst = max(worst, abs(activity - rhs))
        elif sense == "G":
            worst = max(worst, rhs - activity)
        elif sense == "L":
            worst = max(worst, activity - rhs)
        else:
            lower, upper = sorted((rhs, rhs + range_value))
            worst = max(worst, lower - activity, activity - upper)
    return worst
