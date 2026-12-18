# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for reading optimization models and evaluating them at a point."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.optimization_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
    write_mst_values,
)

#: A convex binary QP with an objective offset, so CPLEX can solve it with the
#: variables fixed to give a reference objective.
CONVEX_TOY_LP = """\\Problem name: convex_toy
Minimize
 obj: 3 x - 2 y + z + [ 4 x ^ 2 + 2 x * y + 6 y ^ 2 + 2 z ^ 2 ] / 2 + 5
Subject To
 pick: x + y + z >= 1
Binaries
 x y z
End
"""


@pytest.mark.parametrize(
    "point",
    [(0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)],
)
def test_objective_value_matches_cplex(
    tmp_path: Path, point: tuple[float, float, float]
) -> None:
    """The objective at a point equals the CPLEX objective with the variables fixed.

    Args:
        tmp_path: Temporary directory provided by pytest.
        point: Values of x, y and z.
    """
    path = tmp_path / "convex_toy.lp"
    path.write_text(CONVEX_TOY_LP)
    model = read_model(path)
    values = dict(zip(("x", "y", "z"), point, strict=True))
    model.variables.set_lower_bounds(list(values.items()))
    model.variables.set_upper_bounds(list(values.items()))
    model.linear_constraints.delete("pick")
    model.solve()
    assert objective_value(model, values) == pytest.approx(
        model.solution.get_objective_value()
    )


def test_objective_value_of_qoblib_start(
    a010_l1e3_model: cplex.Cplex,
    a010_l1e3_start_path: Path,
) -> None:
    """The CPLEX -8397 start of the a010 lambda 1e-3 model is feasible at -8397.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_start_path: Path of its -8397 MIP start.
    """
    values = read_mst_values(a010_l1e3_start_path)
    assert objective_value(a010_l1e3_model, values) == pytest.approx(-8397.0)
    assert max_row_violation(a010_l1e3_model, values) == pytest.approx(0.0, abs=1e-9)


def test_written_start_reads_back_with_every_value(
    a010_l1e3_model: cplex.Cplex, a010_l1e3_start_path: Path, tmp_path: Path
) -> None:
    """A start written for every variable of a model reads back unchanged.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_start_path: Path of its -8397 MIP start.
        tmp_path: Temporary directory provided by pytest.
    """
    values = read_mst_values(a010_l1e3_start_path)
    path = tmp_path / "start.mst"
    write_mst_values(a010_l1e3_model, values, path)
    assert read_mst_values(path) == values


def test_written_start_needs_a_value_for_every_variable(
    a010_l1e3_model: cplex.Cplex, a010_l1e3_start_path: Path, tmp_path: Path
) -> None:
    """A start without a value for some variable is rejected with its name.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_start_path: Path of its -8397 MIP start.
        tmp_path: Temporary directory provided by pytest.
    """
    values = read_mst_values(a010_l1e3_start_path)
    missing = a010_l1e3_model.variables.get_names()[0]
    del values[missing]
    with pytest.raises(ValueError, match=f"no value for {re.escape(missing)}"):
        write_mst_values(a010_l1e3_model, values, tmp_path / "start.mst")


@pytest.mark.parametrize(
    ("sense", "point", "expected"),
    [
        ("E", (1.0, 0.0), 2.0),
        ("E", (1.0, 1.0), 0.0),
        ("E", (1.0, 2.0), 2.0),
        ("G", (1.0, 0.0), 2.0),
        ("G", (1.0, 2.0), 0.0),
        ("L", (1.0, 2.0), 2.0),
        ("L", (1.0, 0.0), 0.0),
    ],
)
def test_max_row_violation_by_sense(
    sense: str, point: tuple[float, float], expected: float
) -> None:
    """The violation of the row x + 2y {sense} 3 depends on its sense.

    Args:
        sense: CPLEX row sense.
        point: Values of x and y in column order.
        expected: The violation of the row at point.
    """
    model = cplex.Cplex()
    model.variables.add(names=["x", "y"], ub=[3.0, 3.0])
    model.linear_constraints.add(
        lin_expr=[cplex.SparsePair(ind=["x", "y"], val=[1.0, 2.0])],
        senses=[sense],
        rhs=[3.0],
    )
    assert max_row_violation(model, np.array(point)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("rhs", "range_value", "x", "expected"),
    [
        (3.0, 2.0, 0.0, 3.0),
        (3.0, 2.0, 4.0, 0.0),
        (3.0, 2.0, 10.0, 5.0),
        (5.0, -2.0, 0.0, 3.0),
        (5.0, -2.0, 4.0, 0.0),
        (5.0, -2.0, 10.0, 5.0),
    ],
)
def test_max_row_violation_of_ranged_row(
    rhs: float, range_value: float, x: float, expected: float
) -> None:
    """The ranged row 3 <= x <= 5 is violated below 3 and above 5.

    The row is written with a positive and with a negative range value.

    Args:
        rhs: Right-hand side of the ranged row.
        range_value: Range value of the ranged row.
        x: Value of x.
        expected: The violation of the row at x.
    """
    model = cplex.Cplex()
    model.variables.add(names=["x"], ub=[20.0])
    model.linear_constraints.add(
        lin_expr=[cplex.SparsePair(ind=["x"], val=[1.0])],
        senses=["R"],
        rhs=[rhs],
        range_values=[range_value],
    )
    assert max_row_violation(model, np.array([x])) == pytest.approx(expected)


def test_max_row_violation_is_the_largest_over_rows() -> None:
    """With rows violated by 2, 3 and 0.5, the violation is 3."""
    model = cplex.Cplex()
    model.variables.add(names=["x", "y"], ub=[3.0, 3.0])
    model.linear_constraints.add(
        lin_expr=[
            cplex.SparsePair(ind=["x", "y"], val=[1.0, 1.0]),
            cplex.SparsePair(ind=["x", "y"], val=[1.0, -1.0]),
            cplex.SparsePair(ind=["x"], val=[1.0]),
        ],
        senses=["G", "E", "L"],
        rhs=[4.0, 3.0, 0.5],
    )
    assert max_row_violation(model, np.array([1.0, 1.0])) == pytest.approx(3.0)


def test_read_model_of_missing_file_raises_without_printing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reading a missing file raises the CPLEX error and prints nothing.

    Args:
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    with pytest.raises(cplex.exceptions.CplexSolverError, match="1423"):
        read_model(tmp_path / "missing.lp")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
