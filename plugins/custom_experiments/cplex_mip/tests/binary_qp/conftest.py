# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures for the binary QP rewrite tests."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import cplex

#: A non-convex binary QP: minimize, three binaries, one covering row.
TOY_LP = """\\Problem name: toy
{sense}
 obj: - x1 - 2 x2 + x3 + [ 4 x1 * x2 - 6 x1 * x3 + 2 x2 * x3 + 2 x2 ^ 2 ] / 2
Subject To
 pick: x1 + x2 + x3 >= 1
Bounds
 0 <= x1 <= {upper}
 0 <= x2 <= 1
 0 <= x3 <= 1
{types}
End
"""


@pytest.fixture
def toy_qp(tmp_path: Path) -> Callable[..., cplex.Cplex]:
    """Return a function that reads the toy binary QP with chosen variants.

    Args:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        A function of ``sense`` (``Minimize`` or ``Maximize``), ``binary``
        (declare the variables binary) and ``upper`` (upper bound of x1) that
        returns the toy model.
    """
    from cplex_mip_experiments.optimization_model import read_model

    def read(
        sense: str = "Minimize", binary: bool = True, upper: int = 1
    ) -> cplex.Cplex:
        """Write and read the toy binary QP.

        Args:
            sense: LP objective section, ``Minimize`` or ``Maximize``.
            binary: Declare the variables binary.
            upper: Upper bound of x1.

        Returns:
            The toy model.
        """
        path = tmp_path / f"toy_{sense}_{binary}_{upper}.lp"
        types = "Binaries\n x1 x2 x3" if binary else ""
        path.write_text(TOY_LP.format(sense=sense, types=types, upper=upper))
        return read_model(path)

    return read


@pytest.fixture
def binary_points() -> Callable[[cplex.Cplex], Iterator[dict[str, float]]]:
    """Return a function that lists every binary point of a model's variables.

    Returns:
        A function that yields one values-by-name mapping per binary point.
    """

    def points(model: cplex.Cplex) -> Iterator[dict[str, float]]:
        """Yield every binary point of the variables of model.

        Args:
            model: CPLEX model with few variables.

        Yields:
            Values by variable name.
        """
        names = model.variables.get_names()
        for point in itertools.product([0.0, 1.0], repeat=len(names)):
            yield dict(zip(names, np.array(point).tolist(), strict=True))

    return points
