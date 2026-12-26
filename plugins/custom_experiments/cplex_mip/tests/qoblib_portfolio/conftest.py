# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures for the QOBLIB portfolio tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    import cplex
    from cplex_mip_experiments.qoblib_portfolio.model_structure import (
        PortfolioStructure,
    )


@pytest.fixture(scope="session")
def a010_l1e3_structure(a010_l1e3_model: cplex.Cplex) -> PortfolioStructure:
    """Derive the portfolio structure of the a010 lambda 1e-3 QOBLIB model.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.

    Returns:
        The portfolio structure of the model.
    """
    from cplex_mip_experiments.qoblib_portfolio.model_structure import (
        portfolio_structure,
    )

    return portfolio_structure(a010_l1e3_model)


@pytest.fixture(scope="session")
def a010_l1e3_linear_form(
    a010_l1e3_model: cplex.Cplex, a010_l1e3_start_path: Path
) -> tuple[cplex.Cplex, dict[str, float]]:
    """Return the linear ordered form of the a010 lambda 1e-3 model and its start.

    The copies are ordered first, then the transaction costs are made linear,
    as reformulate-bqp does with ``--order-copies --transaction-costs linear``.

    Args:
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_start_path: Path of its -8397 MIP start.

    Returns:
        The rewritten model and the -8397 start converted to it.
    """
    import cplex
    from cplex_mip_experiments.optimization_model import read_mst_values
    from cplex_mip_experiments.qoblib_portfolio.copy_ordering import order_copies
    from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (
        linear_transaction_costs,
    )

    model = cplex.Cplex(a010_l1e3_model)
    values = {
        name: float(round(value))
        for name, value in read_mst_values(a010_l1e3_start_path).items()
    }
    for step in (order_copies, linear_transaction_costs):
        values = step(model).convert_start(values)
    return model, values
