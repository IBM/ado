# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for rewriting the transaction costs of QOBLIB portfolio models."""

from __future__ import annotations

import collections
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from cplex_mip_experiments.qoblib_portfolio.model_structure import (
        PortfolioStructure,
    )

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.binary_qp.model import half_quadratic  # noqa: E402
from cplex_mip_experiments.optimization_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_portfolio.model_structure import (  # noqa: E402
    period_of_variables,
)
from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (  # noqa: E402
    linear_transaction_costs,
    square_transaction_costs,
    transaction_pairs,
)

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst", -69482.0),
    ("a010_t10_orig_b004_l1e-3", "gurobi_a010_l1e3.mst", -8397.0),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst", -1000.0),
]


def _rows(model: cplex.Cplex) -> list[list[tuple[int, float]]]:
    """Return the sorted (column, coefficient) entries of every row.

    Args:
        model: CPLEX model.

    Returns:
        One list of entries per row, in row order.
    """
    return [
        sorted(zip(row.ind, row.val, strict=True))
        for row in model.linear_constraints.get_rows()
    ]


def test_pairs_link_each_lot_to_the_next_period(
    a010_l1e3_model: cplex.Cplex, a010_l1e3_structure: PortfolioStructure
) -> None:
    """Each pair links one position in periods t and t + 1 at a positive cost.

    a010 has 60 lots per period and transaction costs into periods 1 to 8, so
    the 60 lots of each of the periods 0 to 7 have one successor.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
        a010_l1e3_structure: Portfolio structure of the a010 lambda 1e-3 model.
    """
    names = a010_l1e3_model.variables.get_names()
    labels = a010_l1e3_structure.labels
    pairs = transaction_pairs(a010_l1e3_model)
    assert collections.Counter(
        labels["period"][names[earlier]] for earlier, _, _ in pairs
    ) == dict.fromkeys(range(8), 60)
    assert len({earlier for earlier, _, _ in pairs}) == len(pairs)
    for earlier, later, cost in pairs:
        assert cost > 0
        assert labels["position"][names[earlier]] == labels["position"][names[later]]
        assert labels["period"][names[later]] == labels["period"][names[earlier]] + 1


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_squared_costs_keep_the_objective_at_binary_points(
    qoblib_dir: Path, instance: str, mst: str, objective: float
) -> None:
    """The squared form keeps the rows and every binary objective.

    The objective is checked at a known solution and at random binary points,
    and the diagonal grows by twice the summed transaction costs.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    original, squared = read_model(src), read_model(src)
    rewrite = square_transaction_costs(squared)
    costs = sum(cost for _, _, cost in transaction_pairs(original))
    assert rewrite.summary == {"transaction_pairs": 480}
    assert np.trace(half_quadratic(squared)) - np.trace(
        half_quadratic(original)
    ) == pytest.approx(2 * costs)
    values = read_mst_values(qoblib_dir / "mst" / mst)
    assert objective_value(squared, values) == pytest.approx(objective, abs=1e-6)
    rng = np.random.default_rng(3)
    for _ in range(5):
        point = rng.integers(0, 2, original.variables.get_num()).astype(float)
        assert objective_value(squared, point) == pytest.approx(
            objective_value(original, point), abs=1e-6
        )
    assert _rows(squared) == _rows(original)


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_linear_costs_keep_the_objective_of_converted_points(
    qoblib_dir: Path, instance: str, mst: str, objective: float
) -> None:
    """With each tc#k at |x - y|, binary points keep their objective and rows.

    The quadratic part left after the rewrite links only variables of one
    period.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    original, linear = read_model(src), read_model(src)
    rewrite = linear_transaction_costs(linear)
    assert rewrite.summary == {"transaction_variables": 480}
    start = rewrite.convert_start(read_mst_values(qoblib_dir / "mst" / mst))
    assert set(start) == set(linear.variables.get_names())
    assert objective_value(linear, start) == pytest.approx(objective, abs=1e-6)
    assert max_row_violation(linear, start) <= 1e-9
    names = original.variables.get_names()
    rng = np.random.default_rng(5)
    for _ in range(5):
        point = rng.integers(0, 2, len(names)).astype(float)
        converted = rewrite.convert_start(dict(zip(names, point.tolist(), strict=True)))
        assert objective_value(linear, converted) == pytest.approx(
            objective_value(original, point), abs=1e-6
        )
    period = period_of_variables(linear)
    rows, columns = np.nonzero(half_quadratic(linear))
    assert (period[rows] == period[columns]).all()


def test_positive_transaction_product_is_rejected(
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """A cross-period product with a positive coefficient is not a transaction cost.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
    """
    model = cplex.Cplex(a010_l1e3_model)
    earlier, later, _ = transaction_pairs(model)[0]
    model.objective.set_quadratic_coefficients(earlier, later, 1.0)
    names = model.variables.get_names()
    with pytest.raises(
        ValueError, match=re.escape(f"product of {names[earlier]} and {names[later]}")
    ):
        transaction_pairs(model)
