# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the reformulate-bqp command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

cplex = pytest.importorskip("cplex")

from cplex_mip_experiments.binary_qp.model import half_quadratic  # noqa: E402
from cplex_mip_experiments.optimization_model import (  # noqa: E402
    MST_VALUE,
    max_row_violation,
    objective_value,
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_portfolio.model_structure import (  # noqa: E402
    period_blocks,
)
from cplex_mip_experiments.qoblib_portfolio.reformulate_bqp import main  # noqa: E402
from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (  # noqa: E402
    transaction_pairs,
)

CASES = [
    ("a010_t10_orig_b004_l1e-4", "gurobi_a010_l1e4.mst", -69482.0),
    ("a010_t10_orig_b004_l1e-3", "gurobi_a010_l1e3.mst", -8397.0),
    ("a010_t10_orig_b004_l1e-2", "gurobi_a010_l1e2.mst", -1000.0),
]


def _run(capsys: pytest.CaptureFixture[str], *arguments: Any) -> dict[str, Any]:  # noqa: ANN401
    """Run reformulate-bqp and return the JSON summary it prints.

    Args:
        capsys: Captured standard output and error.
        *arguments: Command-line arguments; paths are converted to strings.

    Returns:
        The printed summary.
    """
    main([str(argument) for argument in arguments])
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_squared_and_shifted_form_is_convex_with_the_same_start_objective(
    qoblib_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    instance: str,
    mst: str,
    objective: float,
) -> None:
    """Squared costs with a shift give a convex objective and keep the rows and start.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    dst, start_out = tmp_path / "squared.lp", tmp_path / "squared.mst"
    summary = _run(
        capsys,
        src,
        dst,
        "--transaction-costs",
        "square",
        "--convexify",
        "shift",
        "--margin",
        "1e-3",
        "--start",
        qoblib_dir / "mst" / mst,
        "--start-out",
        start_out,
    )
    original, rewritten = read_model(src), read_model(dst)
    assert summary["steps"]["transaction_costs"] == {"transaction_pairs": 480}
    assert summary["original_start_objective"] == pytest.approx(objective, abs=1e-6)
    assert summary["start_objective"] == pytest.approx(objective, abs=1e-6)
    assert objective_value(rewritten, read_mst_values(start_out)) == pytest.approx(
        objective, abs=1e-6
    )
    assert np.linalg.eigvalsh(half_quadratic(rewritten))[0] >= 1e-3 * (1 - 1e-6)
    assert [
        sorted(zip(row.ind, row.val, strict=True))
        for row in rewritten.linear_constraints.get_rows()
    ] == [
        sorted(zip(row.ind, row.val, strict=True))
        for row in original.linear_constraints.get_rows()
    ]


@pytest.mark.parametrize(("instance", "mst", "objective"), CASES)
def test_linear_ordered_form_shifted_per_period_is_convex_per_period(
    qoblib_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    instance: str,
    mst: str,
    objective: float,
) -> None:
    """Linear costs, copy ordering and per-period shifts give a convex form.

    Each period block has smallest eigenvalue at least the margin, no period
    is shifted more than the global shift, and the converted start is
    feasible with an objective no larger than the original start's.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
        instance: QOBLIB instance name, for example ``a010_t10_orig_b004_l1e-3``.
        mst: Name of a MIP start in ``mst/`` with a known solution of the instance.
        objective: Objective of that solution in the original LP.
    """
    src = qoblib_dir / "lp" / f"bqp_{instance}.lp"
    options = ["--order-copies", "--transaction-costs", "linear"]
    options += ["--convexify", "shift"]
    dst, start_out = tmp_path / "per_period.lp", tmp_path / "per_period.mst"
    summary = _run(
        capsys,
        src,
        dst,
        *options,
        "--per-period",
        "--start",
        qoblib_dir / "mst" / mst,
        "--start-out",
        start_out,
    )
    uniform = _run(capsys, src, tmp_path / "global.lp", *options)
    steps = summary["steps"]
    assert steps["order_copies"] == {"copy_groups": 40, "ordering_rows": 400}
    assert steps["transaction_costs"] == {"transaction_variables": 480}
    assert len(steps["convexify"]["block_shifts"]) == 10
    assert max(steps["convexify"]["block_shifts"]) <= (
        uniform["steps"]["convexify"]["block_shifts"][0] + 1e-9
    )
    assert summary["original_start_objective"] == pytest.approx(objective, abs=1e-6)
    assert summary["start_objective"] <= objective + 1e-6
    rewritten = read_model(dst)
    values = read_mst_values(start_out)
    assert max_row_violation(rewritten, values) <= 1e-9
    assert objective_value(rewritten, values) == pytest.approx(
        summary["start_objective"], abs=1e-6
    )
    matrix = half_quadratic(rewritten)
    for block in period_blocks(rewritten):
        assert np.linalg.eigvalsh(matrix[np.ix_(block, block)])[0] >= 1e-3 * (1 - 1e-6)


def _rows_by_name(model: cplex.Cplex) -> dict[str, tuple]:
    """Return each row's sense, right-hand side and entries, keyed by row name.

    Args:
        model: CPLEX model.

    Returns:
        Sense, right-hand side and sorted (variable name, coefficient) pairs of
        every row, keyed by row name.
    """
    names = model.variables.get_names()
    return {
        row_name: (
            sense,
            rhs,
            sorted(
                (names[i], coefficient)
                for i, coefficient in zip(row.ind, row.val, strict=True)
            ),
        )
        for row_name, sense, rhs, row in zip(
            model.linear_constraints.get_names(),
            model.linear_constraints.get_senses(),
            model.linear_constraints.get_rhs(),
            model.linear_constraints.get_rows(),
            strict=True,
        )
    }


def test_linear_ordered_form_with_per_period_qcr_keeps_rows_and_start(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Per-period QCR solves one SDP per period and changes only the objective.

    Every period block has smallest eigenvalue at least the margin, the start
    keeps its objective in the linear ordered form, and the rows are those of
    that form.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    pytest.importorskip("cvxpy")
    src = qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"
    start = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    options = ["--order-copies", "--transaction-costs", "linear"]
    linear = _run(
        capsys,
        src,
        tmp_path / "linear.lp",
        *options,
        "--start",
        start,
        "--start-out",
        tmp_path / "linear.mst",
    )
    dst, start_out = tmp_path / "qcr.lp", tmp_path / "qcr.mst"
    summary = _run(
        capsys,
        src,
        dst,
        *options,
        "--convexify",
        "qcr",
        "--per-period",
        "--start",
        start,
        "--start-out",
        start_out,
    )
    blocks = summary["steps"]["convexify"]["blocks"]
    assert len(blocks) == 10
    assert all(block["status"] in ("optimal", "optimal_inaccurate") for block in blocks)
    assert min(block["min_eigenvalue"] for block in blocks) >= 1e-3 * (1 - 1e-6)
    assert summary["start_objective"] == pytest.approx(
        linear["start_objective"], abs=1e-4
    )
    rewritten = read_model(dst)
    matrix = half_quadratic(rewritten)
    for block in period_blocks(rewritten):
        assert np.linalg.eigvalsh(matrix[np.ix_(block, block)])[0] >= 1e-3 * (1 - 1e-6)
    assert _rows_by_name(rewritten) == _rows_by_name(read_model(tmp_path / "linear.lp"))


def test_whole_model_qcr_of_the_linear_form_is_rejected(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The transaction rows of the linear form are inequalities QCR cannot use.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    pytest.importorskip("cvxpy")
    with pytest.raises(SystemExit) as raised:
        main(
            [
                str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
                str(tmp_path / "out.lp"),
                "--transaction-costs",
                "linear",
                "--convexify",
                "qcr",
            ]
        )
    assert raised.value.code == 1
    assert "must be an equality" in capsys.readouterr().err
    assert not (tmp_path / "out.lp").exists()


def test_linearized_form_has_a_feasible_start_with_the_same_objective(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The compact linearization is linear, and the converted start is feasible.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    dst, start_out = tmp_path / "compact.lp", tmp_path / "compact.mst"
    summary = _run(
        capsys,
        qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp",
        dst,
        "--linearize",
        "compact",
        "--start",
        qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst",
        "--start-out",
        start_out,
    )
    linearized = read_model(dst)
    values = read_mst_values(start_out)
    assert summary["steps"] == {
        "linearize": {"product_variables": 600, "rows_added": 1200}
    }
    assert summary["start_objective"] == pytest.approx(-8397.0, abs=1e-6)
    assert linearized.objective.get_num_quadratic_nonzeros() == 0
    assert set(values) == set(linearized.variables.get_names())
    assert max_row_violation(linearized, values) <= 1e-6


def test_near_integer_start_values_are_rounded(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A start a solver tolerance away from 0 and 1 converts as the exact start.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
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
    for start, out in ((exact, "from_exact"), (noisy, "from_noisy")):
        _run(
            capsys,
            src,
            tmp_path / f"{out}.lp",
            "--linearize",
            "compact",
            "--start",
            start,
            "--start-out",
            tmp_path / f"{out}.mst",
        )
    assert read_mst_values(tmp_path / "from_noisy.mst") == read_mst_values(
        tmp_path / "from_exact.mst"
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--start", "start.mst"], "--start and --start-out must be given together"),
        (["--start-out", "out.mst"], "--start and --start-out must be given together"),
        (
            ["--convexify", "shift", "--linearize", "compact"],
            "--linearize compact cannot be combined with --convexify",
        ),
        (["--per-period"], "--per-period requires --convexify"),
    ],
    ids=["start-only", "start-out-only", "convexify-and-linearize", "per-period"],
)
def test_conflicting_options_are_rejected_before_anything_is_written(
    qoblib_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    message: str,
) -> None:
    """Options that do not go together exit with status 2 and write no file.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
        monkeypatch: Changes the working directory to tmp_path.
        options: Options added to the input and output paths.
        message: Expected part of the error message.
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as raised:
        main(
            [
                str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
                "out.lp",
                *options,
            ]
        )
    assert raised.value.code == 2
    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_model_a_step_cannot_rewrite_exits_with_its_error(
    a010_l1e3_model: cplex.Cplex,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A positive cross-period product stops the squared form with status 1.

    Args:
        a010_l1e3_model: The a010 lambda 1e-3 model.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    model = cplex.Cplex(a010_l1e3_model)
    earlier, later, _ = transaction_pairs(model)[0]
    model.objective.set_quadratic_coefficients(earlier, later, 1.0)
    src = tmp_path / "positive.lp"
    model.write(str(src))
    with pytest.raises(SystemExit) as raised:
        main([str(src), str(tmp_path / "out.lp"), "--transaction-costs", "square"])
    assert raised.value.code == 1
    assert "must have a negative coefficient" in capsys.readouterr().err
    assert not (tmp_path / "out.lp").exists()


def test_per_period_shift_of_the_squared_form_is_rejected(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Squared costs keep cross-period products, so periods cannot be shifted apart.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    with pytest.raises(SystemExit) as raised:
        main(
            [
                str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
                str(tmp_path / "out.lp"),
                "--transaction-costs",
                "square",
                "--convexify",
                "shift",
                "--per-period",
            ]
        )
    assert raised.value.code == 1
    assert "is not inside one block" in capsys.readouterr().err


def test_start_without_every_variable_is_rejected(
    qoblib_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A start that misses a variable exits with status 2 and names it.

    Args:
        qoblib_dir: Directory with the decompressed QOBLIB fixtures.
        tmp_path: Temporary directory provided by pytest.
        capsys: Captured standard output and error.
    """
    exact = qoblib_dir / "mst" / "a010_l1e3_inc_-8397.mst"
    first = next(MST_VALUE.finditer(exact.read_text()))
    partial = tmp_path / "partial.mst"
    partial.write_text(exact.read_text().replace(first.group(0), "", 1))
    with pytest.raises(SystemExit) as raised:
        main(
            [
                str(qoblib_dir / "lp" / "bqp_a010_t10_orig_b004_l1e-3.lp"),
                str(tmp_path / "out.lp"),
                "--start",
                str(partial),
                "--start-out",
                str(tmp_path / "out.mst"),
            ]
        )
    assert raised.value.code == 2
    assert f"the start has no value for {first.group(1)}" in capsys.readouterr().err
    assert not (tmp_path / "out.lp").exists()
