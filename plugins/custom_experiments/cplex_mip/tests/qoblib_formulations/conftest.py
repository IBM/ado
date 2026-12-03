# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures for the QOBLIB portfolio formulation tests."""

from __future__ import annotations

import gzip
import lzma
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import cplex

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "qoblib"
A010_L1E3 = "a010_t10_orig_b004_l1e-3"

#: A non-convex binary QP with one equality row: choose exactly two of four items.
QCR_TOY_LP = """\\Problem name: toy
Minimize
 obj: - x1 - 2 x2 - x3 - 3 x4 + [ 4 x1 * x2 - 6 x1 * x3 + 2 x2 * x4 - 4 x3 * x4 ] / 2
Subject To
 pick: x1 + x2 + x3 + x4 = 2
Bounds
 0 <= x1 <= 1
 0 <= x2 <= 1
 0 <= x3 <= 1
 0 <= x4 <= 1
Generals
 x1 x2 x3 x4
End
"""


@pytest.fixture(scope="session")
def qoblib_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Decompress the QOBLIB fixtures into ``lp/`` and ``mst/`` of a directory.

    Args:
        tmp_path_factory: Factory for the session temporary directory.

    Returns:
        Directory holding ``lp/bqp_<instance>.lp`` and ``mst/<name>.mst``. The
        CPLEX solution ``cplex_a010_l1e3_inc_-8397.mst.gz`` is written as
        ``mst/a010_l1e3_inc_-8397.mst``.
    """
    root = tmp_path_factory.mktemp("qoblib")
    (root / "lp").mkdir()
    (root / "mst").mkdir()
    for path in FIXTURES.glob("*.lp.xz"):
        (root / "lp" / path.name.removesuffix(".xz")).write_bytes(
            lzma.decompress(path.read_bytes())
        )
    for path in FIXTURES.glob("*.mst.gz"):
        name = path.name.removesuffix(".gz").removeprefix("cplex_")
        (root / "mst" / name).write_bytes(gzip.decompress(path.read_bytes()))
    return root


@pytest.fixture(scope="session")
def a010_l1e3_model(qoblib_dir: Path) -> cplex.Cplex:
    """Read the original a010 lambda 1e-3 QOBLIB model.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.

    Returns:
        The CPLEX model of ``bqp_a010_t10_orig_b004_l1e-3.lp``.
    """
    from cplex_mip_experiments.qoblib_formulations.lp_model import read_model

    return read_model(qoblib_dir / "lp" / f"bqp_{A010_L1E3}.lp")


@pytest.fixture(scope="session")
def a010_l1e3_linear_lp(
    qoblib_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Build the linear form with copy ordering of the a010 lambda 1e-3 model.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path_factory: Factory for the session temporary directory.

    Returns:
        Path of the built LP.
    """
    from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (
        build,
    )

    dst = tmp_path_factory.mktemp("linear") / f"lin_ord_{A010_L1E3}.lp"
    build(qoblib_dir / "lp" / f"bqp_{A010_L1E3}.lp", dst, True, True)
    return dst


@pytest.fixture(scope="session")
def a010_l1e3_linear_incumbent(
    qoblib_dir: Path, a010_l1e3_model: cplex.Cplex, a010_l1e3_linear_lp: Path
) -> dict[str, float]:
    """Return the -8397 solution in the linear form with copy ordering.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        a010_l1e3_model: The original a010 lambda 1e-3 model.
        a010_l1e3_linear_lp: Linear form with copy ordering of that model.

    Returns:
        Values of every linear-form variable: the nested lots and each
        transaction variable at ``|x - y|``.
    """
    from cplex_mip_experiments.qoblib_formulations.linear_transaction_costs import (
        nested_solution,
        transaction_values,
    )
    from cplex_mip_experiments.qoblib_formulations.lp_model import (
        read_model,
        read_mst_values,
    )

    start = nested_solution(
        a010_l1e3_model,
        read_mst_values(qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"),
    )
    return transaction_values(read_model(a010_l1e3_linear_lp), start)


@pytest.fixture(scope="session")
def per_period_qcr_build(
    qoblib_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any]]:
    """Build the per-period QCR rewrite of the a010 lambda 1e-3 model.

    Skips when cvxpy is not installed.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path_factory: Factory for the session temporary directory.

    Returns:
        Path of the rewritten LP and the build summary.
    """
    pytest.importorskip("cvxpy")
    from cplex_mip_experiments.qoblib_formulations.per_period_qcr import build

    dst = tmp_path_factory.mktemp("ppqcr") / f"ppqcr_ord_{A010_L1E3}.lp"
    summary = build(qoblib_dir / "lp" / f"bqp_{A010_L1E3}.lp", dst, margin=1e-3)
    return dst, summary


@pytest.fixture
def qcr_toy_lp(tmp_path: Path) -> Path:
    """Write the toy binary QP of the QCR tests into the test directory.

    Args:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        Path of the toy LP.
    """
    path = tmp_path / "qcr_toy.lp"
    path.write_text(QCR_TOY_LP)
    return path
