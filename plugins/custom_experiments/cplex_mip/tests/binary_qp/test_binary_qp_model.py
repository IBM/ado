# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the binary QP objective helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.binary_qp.model import (  # noqa: E402
    check_binary,
    check_minimization,
    half_quadratic,
    set_half_quadratic,
    shift_diagonal,
)
from cplex_mip_experiments.optimization_model import objective_value  # noqa: E402


def test_all_zero_quadratic_replaces_the_previous_quadratic() -> None:
    """Replacing the quadratic with an all-zero matrix stores zeros."""
    model = cplex.Cplex()
    model.variables.add(
        names=["x", "y"], lb=[0.0, 0.0], ub=[1.0, 1.0], types=["B", "B"]
    )
    set_half_quadratic(model, np.diag([1.0, 0.0]))
    requested = np.zeros((2, 2))
    set_half_quadratic(model, requested)
    assert half_quadratic(model) == pytest.approx(requested)


def test_half_quadratic_is_half_the_cplex_matrix(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """The LP term [4 x1 * x2 + 2 x2 ^ 2] / 2 gives H[0, 1] = 1 and H[1, 1] = 1.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    matrix = half_quadratic(toy_qp())
    assert matrix[0, 1] == matrix[1, 0] == pytest.approx(1.0)
    assert matrix[1, 1] == pytest.approx(1.0)
    assert matrix[0, 2] == pytest.approx(-1.5)


def test_diagonal_shift_keeps_the_objective_at_every_binary_point(
    toy_qp: Callable[..., cplex.Cplex],
    binary_points: Callable[[cplex.Cplex], Iterator[dict[str, float]]],
) -> None:
    """Adding s_i x_i^2 and subtracting s_i x_i leaves binary objectives unchanged.

    Args:
        toy_qp: Reads the toy binary QP.
        binary_points: Lists every binary point of a model.
    """
    original, shifted = toy_qp(), toy_qp()
    shifts = np.array([1.0, 2.5, 4.0])
    shift_diagonal(shifted, shifts)
    assert np.diag(half_quadratic(shifted) - half_quadratic(original)) == (
        pytest.approx(shifts)
    )
    for point in binary_points(original):
        assert objective_value(shifted, point) == pytest.approx(
            objective_value(original, point)
        )


@pytest.mark.parametrize(
    ("upper", "message"),
    [(2, "bounded 0..1"), (1, "must be binary or integer")],
    ids=["bounds", "continuous"],
)
def test_variables_that_are_not_binary_are_rejected(
    toy_qp: Callable[..., cplex.Cplex], upper: int, message: str
) -> None:
    """Variables bounded beyond 0..1, or continuous ones, are rejected.

    Args:
        toy_qp: Reads the toy binary QP.
        upper: Upper bound of x1 in the continuous toy.
        message: Expected part of the ValueError message.
    """
    with pytest.raises(ValueError, match=message):
        check_binary(toy_qp(binary=False, upper=upper))


def test_maximization_is_rejected(toy_qp: Callable[..., cplex.Cplex]) -> None:
    """A maximization is rejected where a minimization is required.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    check_minimization(toy_qp())
    with pytest.raises(ValueError, match="must be a minimization"):
        check_minimization(toy_qp(sense="Maximize"))
