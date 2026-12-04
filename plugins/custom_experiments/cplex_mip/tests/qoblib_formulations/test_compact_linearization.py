# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the compact (Glover) linearization of a binary QP."""

from __future__ import annotations

import ast
import itertools
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

cplex = pytest.importorskip("cplex")


from cplex_mip_experiments.qoblib_formulations.compact_linearization import (  # noqa: E402
    build,
    convert_start,
    linearization_terms,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (  # noqa: E402
    MST_VALUE,
    half_quadratic,
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
)

if TYPE_CHECKING:
    from pathlib import Path

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst"),
    ("a010_t10_orig_b004_l1e-3", "a010_l1e3_inc_-8397.mst"),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst"),
]

MODULE = "cplex_mip_experiments.qoblib_formulations.compact_linearization"

TOY_LP = """\\Problem name: toy
{sense}
 obj: - x1 - 2 x2 + x3 + [ 4 x1 * x2 - 6 x1 * x3 + 2 x2 * x3 + 2 x2 ^ 2 ] / 2
Subject To
 pick: x1 + x2 + x3 >= 1
Bounds
 0 <= x1 <= 1
 0 <= x2 <= 1
 0 <= x3 <= 1
{types}
End
"""


def _write_toy(
    directory: Path, sense: str = "Minimize", types: str = "Binaries"
) -> Path:
    """Write the toy QP with the given objective sense and variable types.

    Args:
        directory: Directory to write the LP into.
        sense: LP objective section, ``Minimize`` or ``Maximize``.
        types: LP section declaring the variable types; empty for continuous.

    Returns:
        Path of the toy LP.
    """
    path = directory / "toy.lp"
    section = f"{types}\n x1 x2 x3" if types else ""
    path.write_text(TOY_LP.format(sense=sense, types=section))
    return path


def test_lower_bounds_equal_products_at_every_binary_point(tmp_path: Path) -> None:
    """At every binary point the tightest w allowed by the rows is x_i * g_i(x).

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    model = read_model(_write_toy(tmp_path))
    h = half_quadratic(model)
    terms = linearization_terms(model)
    for point in itertools.product([0, 1], repeat=3):
        x = np.array(point, float)
        for i, low, high in terms:
            g = float(h[i] @ x - h[i, i] * x[i])
            tightest = max(low * x[i], g - high * (1 - x[i]))
            assert tightest == pytest.approx(x[i] * g)


def test_toy_rewrite_matches_original_at_every_binary_point(tmp_path: Path) -> None:
    """The linear model with minimal w equals the original objective everywhere.

    Args:
        tmp_path: Temporary directory provided by pytest.
    """
    src = _write_toy(tmp_path)
    dst = tmp_path / "toy_lin.lp"
    build(src, dst)
    original, rewritten = read_model(src), read_model(dst)
    assert not rewritten.objective.get_quadratic() or all(
        len(row.ind) == 0 for row in rewritten.objective.get_quadratic()
    )
    names = original.variables.get_names()
    rewritten_names = set(rewritten.variables.get_names())
    h = half_quadratic(original)
    for point in itertools.product([0, 1], repeat=3):
        values = dict(zip(names, map(float, point), strict=True))
        x = np.array(point, float)
        for i, name in enumerate(names):
            if f"w#{name}" in rewritten_names:
                values[f"w#{name}"] = x[i] * float(h[i] @ x - h[i, i] * x[i])
        assert objective_value(rewritten, values) == pytest.approx(
            objective_value(original, values)
        )


@pytest.mark.parametrize(
    ("sense", "types", "message"),
    [
        ("Maximize", "Binaries", "must be a minimization"),
        ("Minimize", "", "must be binary"),
    ],
    ids=["maximization", "continuous"],
)
def test_models_outside_binary_minimization_are_rejected(
    tmp_path: Path, sense: str, types: str, message: str
) -> None:
    """Maximizations and continuous variables with quadratic terms raise.

    Args:
        tmp_path: Temporary directory provided by pytest.
        sense: LP objective section of the toy.
        types: LP section declaring the variable types of the toy.
        message: Expected part of the ValueError message.
    """
    src = _write_toy(tmp_path, sense=sense, types=types)
    with pytest.raises(ValueError, match=message):
        build(src, tmp_path / "out.lp")


@pytest.mark.parametrize(("instance", "mst"), CASES)
def test_converted_start_matches_original_objective(
    qoblib_dir: Path, tmp_path: Path, instance: str, mst: str
) -> None:
    """A converted known solution is complete, feasible and keeps its objective.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    dst = tmp_path / f"glover_{instance}.lp"
    out = tmp_path / "start.mst"
    summary = build(src, dst)
    objective = convert_start(dst, qoblib_dir / "mst" / mst, out)

    original, rewritten = read_model(src), read_model(dst)
    start = read_mst_values(qoblib_dir / "mst" / mst)
    values = read_mst_values(out)
    assert set(values) == set(rewritten.variables.get_names())
    assert max_row_violation(rewritten, values) <= 1e-6
    assert objective_value(rewritten, values) == pytest.approx(objective, abs=1e-6)
    assert objective == pytest.approx(objective_value(original, start), abs=1e-6)
    assert summary["product_variables"] == 600
    assert summary["rows_added"] == 1200


def test_near_integer_start_values_are_rounded(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """A start with values a solver tolerance away from 0 and 1 converts exactly.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    exact = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    noisy = tmp_path / "noisy.mst"
    noisy.write_text(
        MST_VALUE.sub(
            lambda match: match.group(0).replace(
                f'value="{match.group(2)}"',
                f'value="{0.9999999 if float(match.group(2)) == 1 else 1e-9}"',
            ),
            exact.read_text(),
        )
    )
    dst = tmp_path / "glover.lp"
    build(src, dst)
    assert convert_start(dst, noisy, tmp_path / "from_noisy.mst") == pytest.approx(
        convert_start(dst, exact, tmp_path / "from_exact.mst"), abs=1e-9
    )
    assert read_mst_values(tmp_path / "from_noisy.mst") == pytest.approx(
        read_mst_values(tmp_path / "from_exact.mst"), abs=1e-12
    )


def test_command_line_writes_the_linearization_and_the_start(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """The CLI linearizes the source and converts the start into the result.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    start = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    dst, start_out = tmp_path / "glover.lp", tmp_path / "glover.mst"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            MODULE,
            str(src),
            str(dst),
            "--start",
            str(start),
            "--start-out",
            str(start_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert ast.literal_eval(lines[0])["product_variables"] == 600
    start_objective = ast.literal_eval(lines[1])["start_objective"]
    assert start_objective == pytest.approx(
        objective_value(read_model(src), read_mst_values(start)), abs=1e-6
    )
    linearized = read_model(dst)
    assert objective_value(linearized, read_mst_values(start_out)) == pytest.approx(
        start_objective, abs=1e-6
    )


def test_command_line_requires_start_out_with_start(
    qoblib_dir: Path, tmp_path: Path
) -> None:
    """A start without an output path is rejected before anything is written.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
    """
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            MODULE,
            str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
            str(tmp_path / "out.lp"),
            "--start",
            str(qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2
    assert "--start requires --start-out" in result.stderr
    assert list(tmp_path.iterdir()) == []
