# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures for the QOBLIB portfolio tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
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
