# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for ordering the interchangeable lot copies of QOBLIB portfolio models."""

from __future__ import annotations

import collections
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.optimization_model import (  # noqa: E402
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_portfolio.copy_ordering import (  # noqa: E402
    copy_groups,
    order_copies,
)
from cplex_mip_experiments.qoblib_portfolio.model_structure import (  # noqa: E402
    portfolio_structure,
)
from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (  # noqa: E402
    square_transaction_costs,
)

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst"),
    ("a010_t10_orig_b004_l1e-3", "a010_l1e3_inc_-8397.mst"),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst"),
]


def _holdings(model: cplex.Cplex, values: dict[str, float]) -> collections.Counter:
    """Return the number of copies held of each position in each period.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        values: Values by variable name.

    Returns:
        Copies held by (position, period).
    """
    labels = portfolio_structure(model).labels
    held: collections.Counter = collections.Counter()
    for name, position in labels["position"].items():
        held[position, labels["period"][name]] += round(values[name])
    return held


def test_copy_groups_cover_every_lot_in_groups_of_three(
    a010_l1e3_model: cplex.Cplex,
) -> None:
    """Each asset and side has three copies, linked from period 0 to 8.

    The lots of the last period have no transaction cost, so they form chains
    of length one.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
    """
    groups = copy_groups(a010_l1e3_model)
    names = a010_l1e3_model.variables.get_names()
    assert len(groups) == 40
    assert all(len(group) == 3 for group in groups)
    assert sorted(len(group[0]) for group in groups) == [1] * 20 + [9] * 20
    covered = sorted(names[i] for group in groups for chain in group for i in chain)
    assert covered == sorted(name for name in names if name.startswith("x$"))


def test_copy_groups_separate_assets_with_equal_coefficients(qoblib_dir: Path) -> None:
    """Assets whose rounded coefficients coincide stay in separate copy groups.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
    """
    model = read_model(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-6.lp")
    groups = copy_groups(model)
    assert len(groups) == 40
    assert all(len(group) == 3 for group in groups)


@pytest.mark.parametrize(("instance", "mst"), CASES)
def test_nested_start_keeps_holdings_and_satisfies_the_ordering(
    qoblib_dir: Path, instance: str, mst: str
) -> None:
    """A converted start holds as many copies per position and period, in order.

    The ordering rows hold at the converted start, the objective is unchanged
    by the rows, and nesting does not raise the objective.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    original, ordered = read_model(src), read_model(src)
    start = read_mst_values(qoblib_dir / "mst" / mst)
    rewrite = order_copies(ordered)
    nested = rewrite.convert_start(start)
    assert rewrite.summary == {"copy_groups": 40, "ordering_rows": 400}
    assert _holdings(original, nested) == _holdings(original, start)
    assert max_row_violation(ordered, nested) <= 1e-9
    assert objective_value(ordered, nested) == pytest.approx(
        objective_value(original, nested)
    )
    assert objective_value(ordered, nested) <= objective_value(original, start) + 1e-6


def test_ordering_of_the_squared_form_keeps_its_objective(
    qoblib_dir: Path, a010_l1e3_start_path: Path
) -> None:
    """Copy ordering finds the same copies after the costs are squared.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        a010_l1e3_start_path: Path of the -8397 start of the a010 lambda 1e-3 model.
    """
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    squared = read_model(src)
    square_transaction_costs(squared)
    reference = cplex.Cplex(squared)
    rewrite = order_copies(squared)
    nested = rewrite.convert_start(read_mst_values(a010_l1e3_start_path))
    assert rewrite.summary == {"copy_groups": 40, "ordering_rows": 400}
    assert max_row_violation(squared, nested) <= 1e-9
    assert objective_value(squared, nested) == pytest.approx(
        objective_value(reference, nested), abs=1e-6
    )
