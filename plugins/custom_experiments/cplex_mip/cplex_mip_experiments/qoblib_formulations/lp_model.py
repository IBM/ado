# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Read and write the parts of a CPLEX model that the QOBLIB builders share.

The objective of a model is ``c'x + x'Hx + offset``, where H is half the CPLEX
quadratic matrix Q. The QOBLIB portfolio rows ``c2_<period>`` (budget) and
``c3_<period>`` (cardinality) label each variable with its period.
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
    """Read an LP file into a CPLEX model with all output streams disabled.

    Args:
        path: LP file to read.

    Returns:
        The silent CPLEX model.
    """
    model = cplex.Cplex()
    for stream in (
        model.set_results_stream,
        model.set_log_stream,
        model.set_warning_stream,
    ):
        stream(None)
    model.read(str(path))
    return model


def period_of_variables(model: cplex.Cplex) -> np.ndarray:
    """Return the period index of each variable from the per-period rows c2_t and c3_t.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.

    Returns:
        Integer array with the period of each variable, -1 for variables in no
        per-period row.
    """
    period = -np.ones(model.variables.get_num(), dtype=int)
    for name, row in zip(
        model.linear_constraints.get_names(),
        model.linear_constraints.get_rows(),
        strict=True,
    ):
        if name[:3] in ("c2_", "c3_"):
            period[row.ind] = int(name.split("_")[1])
    return period


def half_quadratic(model: cplex.Cplex) -> np.ndarray:
    """Return the dense matrix H with objective quadratic part x'Hx.

    Args:
        model: CPLEX model.

    Returns:
        Dense matrix equal to half the CPLEX Q matrix.
    """
    num_variables = model.variables.get_num()
    q = np.zeros((num_variables, num_variables))
    for i, row in enumerate(model.objective.get_quadratic()):
        q[i, row.ind] = row.val
    return q / 2


def set_half_quadratic(
    model: cplex.Cplex, h: np.ndarray, drop_below: float = 0.0
) -> None:
    """Replace the quadratic part of the objective of model with x'Hx.

    Args:
        model: CPLEX model whose quadratic objective is replaced.
        h: Dense matrix H; the CPLEX Q matrix is set to 2H.
        drop_below: Entries of 2H with absolute value below this are left out.
    """
    q = 2 * h
    q[np.abs(q) < drop_below] = 0.0
    model.objective.set_quadratic(
        [
            cplex.SparsePair(
                ind=np.nonzero(q[i])[0].tolist(), val=q[i][q[i] != 0].tolist()
            )
            for i in range(len(q))
        ]
    )


def check_unit_bounds(model: cplex.Cplex) -> None:
    """Check that every variable of model has bounds 0 and 1.

    Args:
        model: CPLEX model.

    Raises:
        ValueError: If a variable has a lower bound other than 0 or an upper
            bound other than 1.
    """
    if set(model.variables.get_lower_bounds()) != {0.0} or set(
        model.variables.get_upper_bounds()
    ) != {1.0}:
        raise ValueError("all variables must be bounded 0..1")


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

    Args:
        model: CPLEX model.
        values: Values by variable name, or in column order.

    Returns:
        The largest amount by which a row is violated, 0 if every row holds.
    """
    x = column_values(model, values)
    worst = 0.0
    for row, sense, rhs in zip(
        model.linear_constraints.get_rows(),
        model.linear_constraints.get_senses(),
        model.linear_constraints.get_rhs(),
        strict=True,
    ):
        activity = float(np.dot(row.val, x[row.ind]))
        if sense == "E":
            worst = max(worst, abs(activity - rhs))
        elif sense == "G":
            worst = max(worst, rhs - activity)
        else:
            worst = max(worst, activity - rhs)
    return worst
