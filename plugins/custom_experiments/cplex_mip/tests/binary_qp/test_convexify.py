# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for convexifying the objective of a binary QP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.binary_qp.convexify import eigenvalue_shift  # noqa: E402
from cplex_mip_experiments.binary_qp.model import (  # noqa: E402
    half_quadratic,
    set_half_quadratic,
)
from cplex_mip_experiments.optimization_model import objective_value  # noqa: E402


def _two_block_model() -> cplex.Cplex:
    """Return a binary QP whose quadratic part has two uncoupled 2x2 blocks.

    The block of x0 and x1 has eigenvalues 1 and -3, that of x2 and x3 has
    eigenvalues 3 and -1.

    Returns:
        The model.
    """
    model = cplex.Cplex()
    model.variables.add(
        names=["x0", "x1", "x2", "x3"],
        obj=[1.0, -2.0, 0.5, 3.0],
        types=[model.variables.type.binary] * 4,
    )
    matrix = np.zeros((4, 4))
    matrix[:2, :2] = [[-1.0, 2.0], [2.0, -1.0]]
    matrix[2:, 2:] = [[1.0, 2.0], [2.0, 1.0]]
    set_half_quadratic(model, matrix)
    return model


@pytest.mark.parametrize("margin", [1e-3, 0.5])
def test_shift_makes_the_smallest_eigenvalue_the_margin(
    toy_qp: Callable[..., cplex.Cplex],
    binary_points: Callable[[cplex.Cplex], Iterator[dict[str, float]]],
    margin: float,
) -> None:
    """A non-convex QP is shifted to smallest eigenvalue margin, same binary objectives.

    Args:
        toy_qp: Reads the toy binary QP.
        binary_points: Lists every binary point of a model.
        margin: Requested smallest eigenvalue.
    """
    original, shifted = toy_qp(), toy_qp()
    assert np.linalg.eigvalsh(half_quadratic(original))[0] < 0
    rewrite = eigenvalue_shift(shifted, margin)
    assert np.linalg.eigvalsh(half_quadratic(shifted))[0] == pytest.approx(margin)
    assert rewrite.summary["block_shifts"] == pytest.approx(
        [margin - np.linalg.eigvalsh(half_quadratic(original))[0]]
    )
    for point in binary_points(original):
        assert objective_value(shifted, point) == pytest.approx(
            objective_value(original, point)
        )


def test_convex_enough_objective_is_not_shifted(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """An objective whose smallest eigenvalue exceeds the margin is unchanged.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    model = toy_qp()
    set_half_quadratic(model, np.diag([2.0, 3.0, 4.0]))
    linear = model.objective.get_linear()
    rewrite = eigenvalue_shift(model, margin=1.0)
    assert rewrite.summary["block_shifts"] == [0.0]
    assert model.objective.get_linear() == linear


def test_each_block_is_shifted_by_its_own_amount(
    binary_points: Callable[[cplex.Cplex], Iterator[dict[str, float]]],
) -> None:
    """Uncoupled blocks are shifted separately, each to smallest eigenvalue margin.

    Args:
        binary_points: Lists every binary point of a model.
    """
    original, shifted = _two_block_model(), _two_block_model()
    rewrite = eigenvalue_shift(shifted, margin=0.5, blocks=[[0, 1], [2, 3]])
    assert rewrite.summary["block_shifts"] == pytest.approx([3.5, 1.5])
    matrix = half_quadratic(shifted)
    for block in ([0, 1], [2, 3]):
        assert np.linalg.eigvalsh(matrix[np.ix_(block, block)])[0] == pytest.approx(0.5)
    for point in binary_points(original):
        assert objective_value(shifted, point) == pytest.approx(
            objective_value(original, point)
        )


@pytest.mark.parametrize(
    "blocks", [[[0, 1], [2, 3]], [[0, 1], [3]]], ids=["coupled", "uncovered"]
)
def test_blocks_must_hold_the_whole_quadratic_part(blocks: list[list[int]]) -> None:
    """Blocks that a quadratic term links, or that miss a quadratic term, are rejected.

    Args:
        blocks: Column indices of each block.
    """
    model = _two_block_model()
    model.objective.set_quadratic_coefficients("x1", "x2", 1.0)
    with pytest.raises(ValueError, match="quadratic term between x1 and x2"):
        eigenvalue_shift(model, margin=0.5, blocks=blocks)


def test_continuous_variable_outside_the_quadratic_part_is_not_shifted(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """A continuous variable without quadratic terms keeps its coefficient.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    model = toy_qp()
    model.variables.add(names=["t"], obj=[2.0], lb=[0.0], ub=[1.0])
    rewrite = eigenvalue_shift(model, margin=0.5)
    assert rewrite.summary["block_shifts"][0] > 0
    assert model.objective.get_linear("t") == 2.0
    assert half_quadratic(model)[3, 3] == 0.0


def test_continuous_variable_in_the_quadratic_part_is_rejected(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """A quadratic term with a continuous variable cannot be shifted.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    model = toy_qp()
    model.variables.add(names=["t"], lb=[0.0], ub=[1.0])
    model.objective.set_quadratic_coefficients("x1", "t", 1.0)
    with pytest.raises(ValueError, match="quadratic term between x1 and t"):
        eigenvalue_shift(model, margin=0.5)
