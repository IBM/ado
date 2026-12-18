# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures shared by the cplex_mip plugin tests."""

from __future__ import annotations

import gzip
import lzma
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import cplex

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qoblib"
A010_L1E3 = "a010_t10_orig_b004_l1e-3"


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
def a010_l1e3_lp_path(qoblib_dir: Path) -> Path:
    """Return the path of the original a010 lambda 1e-3 QOBLIB LP.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.

    Returns:
        Path of ``bqp_a010_t10_orig_b004_l1e-3.lp``.
    """
    return qoblib_dir / "lp" / f"bqp_{A010_L1E3}.lp"


@pytest.fixture(scope="session")
def a010_l1e3_start_path(qoblib_dir: Path) -> Path:
    """Return the path of the -8397 MIP start of the a010 lambda 1e-3 LP.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.

    Returns:
        Path of the MIP start file.
    """
    return qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"


@pytest.fixture(scope="session")
def a010_l1e3_model(a010_l1e3_lp_path: Path) -> cplex.Cplex:
    """Read the original a010 lambda 1e-3 QOBLIB model.

    Args:
        a010_l1e3_lp_path: Path of the LP.

    Returns:
        The CPLEX model of ``bqp_a010_t10_orig_b004_l1e-3.lp``.
    """
    from cplex_mip_experiments.optimization_model import read_model

    return read_model(a010_l1e3_lp_path)
