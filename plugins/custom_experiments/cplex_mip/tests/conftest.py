# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures shared by the cplex_mip plugin tests."""

from __future__ import annotations

import dataclasses
import gzip
import itertools
import lzma
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qoblib"
A010_L1E3 = "a010_t10_orig_b004_l1e-3"

#: Assets, periods and lot copies of the LNS toy model.
LNS_ASSETS = ("a", "b", "c")
LNS_PERIODS = (0, 1)
LNS_COPIES = (0, 1)
#: Off-diagonal coupling between assets: a-c strong, a-b medium, b-c weak.
LNS_COUPLING = {("a", "c"): 6.0, ("a", "b"): 3.0, ("b", "c"): 0.5}


@dataclasses.dataclass
class LnsToy:
    """A 14-binary QP with lots per (asset, period, copy) and one slack per period.

    Each period has one equality row over its lots and slack; the objective
    couples the lots of different assets within a period.

    Attributes:
        model: The CPLEX model.
        index: Its LNS index with the slacks always free.
        labels: Asset and period label of every lot.
    """

    model: Any
    index: Any
    labels: dict[str, dict[str, Any]]

    @staticmethod
    def lot(asset: str, period: int, copy: int) -> str:
        """Return the variable name of one lot.

        Args:
            asset: Asset name.
            period: Period index.
            copy: Copy index.

        Returns:
            The name ``x_<asset>_<period>_<copy>``.
        """
        return f"x_{asset}_{period}_{copy}"

    def columns(
        self, asset: str | None = None, period: int | None = None
    ) -> np.ndarray:
        """Return the column indices of the lots of an asset, a period, or both.

        Args:
            asset: Asset to select, or None for every asset.
            period: Period to select, or None for every period.

        Returns:
            The column indices of the selected lots.
        """
        position = {name: i for i, name in enumerate(self.index.names)}
        return np.array(
            [
                position[self.lot(lot_asset, lot_period, copy)]
                for lot_asset in LNS_ASSETS
                for lot_period in LNS_PERIODS
                for copy in LNS_COPIES
                if asset in (None, lot_asset) and period in (None, lot_period)
            ]
        )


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
def a010_l1e3_model(a010_l1e3_lp_path: Path) -> Any:  # noqa: ANN401
    """Read the original a010 lambda 1e-3 QOBLIB model.

    Args:
        a010_l1e3_lp_path: Path of the LP.

    Returns:
        The CPLEX model of ``bqp_a010_t10_orig_b004_l1e-3.lp``.
    """
    from cplex_mip_experiments.qoblib_formulations.lp_model import read_model

    return read_model(a010_l1e3_lp_path)


@pytest.fixture(scope="session")
def lns_mip_experiment() -> Callable[..., Any]:
    """Return the ``lns_mip`` experiment function.

    Returns:
        The experiment function.
    """
    from cplex_mip_experiments.lns_experiments import lns_mip

    return lns_mip


@pytest.fixture(scope="session")
def lns_portfolio_experiment() -> Callable[..., Any]:
    """Return the ``lns_portfolio`` experiment function.

    Returns:
        The experiment function.
    """
    from cplex_mip_experiments.lns_experiments import lns_portfolio

    return lns_portfolio


@pytest.fixture
def lns_toy() -> LnsToy:
    """Build the LNS toy model and its index.

    Returns:
        The toy model with its index and lot labels.
    """
    cplex = pytest.importorskip("cplex")
    from cplex_mip_experiments.lns import build_index

    model = cplex.Cplex()
    for stream in (
        model.set_results_stream,
        model.set_log_stream,
        model.set_warning_stream,
    ):
        stream(None)
    lots = [
        (asset, period, copy)
        for asset in LNS_ASSETS
        for period in LNS_PERIODS
        for copy in LNS_COPIES
    ]
    lot_names = [LnsToy.lot(*lot) for lot in lots]
    names = lot_names + [f"s_{period}" for period in LNS_PERIODS]
    rng = np.random.default_rng(7)
    linear = [float(value) for value in rng.integers(-9, 3, len(lots))] + [0.0, 0.0]
    model.variables.add(
        names=names, obj=linear, types=[model.variables.type.binary] * len(names)
    )
    for period in LNS_PERIODS:
        members = [
            LnsToy.lot(asset, period, copy)
            for asset in LNS_ASSETS
            for copy in LNS_COPIES
        ]
        model.linear_constraints.add(
            lin_expr=[
                cplex.SparsePair(
                    ind=[*members, f"s_{period}"], val=[1.0] * len(members) + [2.0]
                )
            ],
            senses=["E"],
            rhs=[4.0],
            names=[f"card_{period}"],
        )
    for (first, second), weight in LNS_COUPLING.items():
        for period in LNS_PERIODS:
            for copy_first, copy_second in itertools.product(LNS_COPIES, LNS_COPIES):
                model.objective.set_quadratic_coefficients(
                    LnsToy.lot(first, period, copy_first),
                    LnsToy.lot(second, period, copy_second),
                    weight,
                )
    labels = {
        "asset": {LnsToy.lot(*lot): lot[0] for lot in lots},
        "period": {LnsToy.lot(*lot): lot[1] for lot in lots},
    }
    index = build_index(
        model, always_free={"s_0", "s_1"}, labels=labels, ordered={"period"}
    )
    return LnsToy(model=model, index=index, labels=labels)


@pytest.fixture(scope="session")
def local_ray() -> Generator[None, None, None]:
    """Start a local Ray instance for the tests that run seeds as Ray tasks.

    Ray workers reuse the test interpreter's environment instead of building a
    uv environment.

    Yields:
        Nothing; Ray is shut down afterwards.
    """
    import os

    ray = pytest.importorskip("ray")
    previous = os.environ.get("RAY_ENABLE_UV_RUN_RUNTIME_ENV")
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    ray.init(num_cpus=4, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()
    if previous is None:
        os.environ.pop("RAY_ENABLE_UV_RUN_RUNTIME_ENV", None)
    else:
        os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = previous
