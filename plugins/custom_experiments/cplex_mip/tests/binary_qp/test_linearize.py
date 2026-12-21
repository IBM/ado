# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the compact linearization of a binary QP."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.binary_qp.linearize import (  # noqa: E402
    compact_linearization,
    linearization_terms,
)
from cplex_mip_experiments.binary_qp.model import half_quadratic  # noqa: E402
from cplex_mip_experiments.optimization_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
)

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst"),
    ("a010_t10_orig_b004_l1e-3", "a010_l1e3_inc_-8397.mst"),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst"),
]


def test_lower_bounds_equal_products_at_every_binary_point(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """At every binary point the tightest w allowed by the rows is x_i * g_i(x).

    Args:
        toy_qp: Reads the toy binary QP.
    """
    model = toy_qp()
    half_quadratic_matrix = half_quadratic(model)
    terms = linearization_terms(model)
    assert [i for i, _, _ in terms] == [0, 1, 2]
    for values in itertools.product([0, 1], repeat=3):
        point = np.array(values, float)
        for i, low, high in terms:
            row_gradient = float(
                half_quadratic_matrix[i] @ point
                - half_quadratic_matrix[i, i] * point[i]
            )
            tightest = max(low * point[i], row_gradient - high * (1 - point[i]))
            assert tightest == pytest.approx(point[i] * row_gradient)


def test_converted_points_keep_the_objective_at_every_binary_point(
    toy_qp: Callable[..., cplex.Cplex],
    binary_points: Callable[[cplex.Cplex], Iterator[dict[str, float]]],
) -> None:
    """Each binary point, with its product variables set, keeps its objective.

    The product rows hold at every converted point, so the only rows violated
    are those of the quadratic model.

    Args:
        toy_qp: Reads the toy binary QP.
        binary_points: Lists every binary point of a model.
    """
    original, linearized = toy_qp(), toy_qp()
    rewrite = compact_linearization(linearized)
    assert linearized.objective.get_num_quadratic_nonzeros() == 0
    assert rewrite.summary == {"product_variables": 3, "rows_added": 6}
    for point in binary_points(original):
        converted = rewrite.convert_start(point)
        assert set(converted) == set(linearized.variables.get_names())
        assert max_row_violation(linearized, converted) == pytest.approx(
            max_row_violation(original, point)
        )
        assert objective_value(linearized, converted) == pytest.approx(
            objective_value(original, point)
        )


@pytest.mark.parametrize(
    ("sense", "binary", "message"),
    [
        ("Maximize", True, "must be a minimization"),
        ("Minimize", False, "must be binary or integer"),
    ],
    ids=["maximization", "continuous"],
)
def test_models_outside_binary_minimization_are_rejected(
    toy_qp: Callable[..., cplex.Cplex], sense: str, binary: bool, message: str
) -> None:
    """Maximizations and continuous variables with quadratic terms raise.

    Args:
        toy_qp: Reads the toy binary QP.
        sense: LP objective section of the toy.
        binary: Declare the toy variables binary.
        message: Expected part of the ValueError message.
    """
    with pytest.raises(ValueError, match=message):
        compact_linearization(toy_qp(sense=sense, binary=binary))


def test_continuous_variable_outside_the_quadratic_part_is_kept(
    toy_qp: Callable[..., cplex.Cplex],
) -> None:
    """A continuous variable without quadratic terms gets no product variable.

    Args:
        toy_qp: Reads the toy binary QP.
    """
    model = toy_qp()
    model.variables.add(names=["t"], obj=[2.0], lb=[0.0], ub=[1.0])
    rewrite = compact_linearization(model)
    assert rewrite.summary["product_variables"] == 3
    assert model.objective.get_linear("t") == 2.0


@pytest.mark.parametrize(("instance", "mst"), CASES)
def test_converted_qoblib_start_is_feasible_with_its_objective(
    qoblib_dir: Path, instance: str, mst: str
) -> None:
    """A known QOBLIB solution, converted, is feasible and keeps its objective.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    original, linearized = read_model(src), read_model(src)
    start = read_mst_values(qoblib_dir / "mst" / mst)
    rewrite = compact_linearization(linearized)
    converted = rewrite.convert_start(start)
    assert rewrite.summary == {"product_variables": 600, "rows_added": 1200}
    assert max_row_violation(linearized, converted) <= 1e-6
    assert objective_value(linearized, converted) == pytest.approx(
        objective_value(original, start), abs=1e-6
    )
