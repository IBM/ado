# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Lower bound of a QOBLIB portfolio model from independent period problems.

Every variable of a budget or cardinality row belongs to that row's period
(model_structure.period_of_variables). A variable of no period with a
non-negative cost and lower bound, such as a transaction variable of the
linear transaction costs, can be removed together with every row that holds
it: the result is a relaxation. When every other row and every quadratic term
lies inside one period, the relaxation separates into one MIQP per period, and
the sum of the period best bounds plus the objective offset is a lower bound of
the model. It equals the relaxation optimum when every period is solved to
optimality.

The ``bqp-period-bound`` command solves the period problems of a model file
and prints a JSON summary with the summed ``bound`` and, per period, its
``bound``, ``objective`` (null without an incumbent), whether it was
``proved`` optimal, the CPLEX ``status`` and the solve ``seconds``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import tempfile
import time
from typing import Any

import cplex
import numpy as np

from cplex_mip_experiments.binary_qp.convexify import check_blocks
from cplex_mip_experiments.optimization_model import read_model
from cplex_mip_experiments.qoblib_portfolio.model_structure import (
    period_blocks,
    period_of_variables,
)


def period_model(model: cplex.Cplex, period: int) -> cplex.Cplex:
    """Return the problem of one period, without the variables of no period.

    Variables of no period, and every row that holds one, are removed; so are
    the variables and rows of the other periods. The objective offset is set
    to 0. A quadratic term outside one period raises ValueError from
    check_blocks.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        period: Period number, counted from 0.

    Returns:
        A new model holding the variables of the period, the rows of the
        period, and the objective restricted to them.

    Raises:
        ValueError: If a variable of no period has a negative cost or lower
            bound, or a row without such a variable links variables of several
            periods.
    """  # noqa: DOC503
    period_of = period_of_variables(model)
    check_blocks(model, period_blocks(model))
    names = model.variables.get_names()
    costs = np.array(model.objective.get_linear())
    lower = np.array(model.variables.get_lower_bounds())
    not_removable = np.nonzero((period_of == -1) & ((costs < 0) | (lower < 0)))[0]
    if not_removable.size:
        raise ValueError(
            f"{names[not_removable[0]]} is in no period and has a negative cost "
            "or lower bound"
        )
    drop_rows = []
    for k, (name, row) in enumerate(
        zip(
            model.linear_constraints.get_names(),
            model.linear_constraints.get_rows(),
            strict=True,
        )
    ):
        row_periods = set(period_of[row.ind].tolist())
        if -1 in row_periods:
            drop_rows.append(k)
            continue
        if len(row_periods) > 1:
            raise ValueError(f"the row {name} links variables of several periods")
        if row_periods != {period}:
            drop_rows.append(k)
    problem = cplex.Cplex(model)
    problem.linear_constraints.delete(drop_rows)
    problem.variables.delete(np.nonzero(period_of != period)[0].tolist())
    problem.objective.set_offset(0.0)
    return problem


def _solve_period(
    path: str, period: int, time_limit: float, threads: int
) -> dict[str, Any]:
    """Solve the problem of one period from a file and return its results.

    The quadratic part is kept (qtolin 0) and left unmodified by presolve
    (qpmakepsd 0), with best-bound emphasis.

    Args:
        path: Model file of the period problem.
        period: Period number, reported in the results.
        time_limit: Time limit in seconds.
        threads: CPLEX threads.

    Returns:
        The period, its best bound, its objective (None without an incumbent),
        whether it was proved optimal, the CPLEX status and the solve seconds.
    """
    model = read_model(pathlib.Path(path))
    model.parameters.preprocessing.qtolin.set(0)
    model.parameters.preprocessing.qpmakepsd.set(0)
    model.parameters.emphasis.mip.set(3)
    model.parameters.threads.set(threads)
    model.parameters.timelimit.set(time_limit)
    model.parameters.mip.tolerances.mipgap.set(1e-9)
    model.parameters.mip.tolerances.absmipgap.set(1e-6)
    began = time.monotonic()
    model.solve()
    status = model.solution.status
    return {
        "period": period,
        "bound": model.solution.MIP.get_best_objective(),
        "objective": (
            model.solution.get_objective_value()
            if model.solution.is_primal_feasible()
            else None
        ),
        "proved": model.solution.get_status()
        in {status.MIP_optimal, status.optimal_tolerance},
        "status": model.solution.get_status_string(),
        "seconds": time.monotonic() - began,
    }


def decoupled_period_bound(
    model: cplex.Cplex, time_limit: float = 3600.0, threads: int = 1, workers: int = 1
) -> dict[str, Any]:
    """Solve every period problem of model and sum their best bounds.

    Every period problem is built with period_model, which raises ValueError
    for a model that does not decouple, before any is solved. Each is written
    to a temporary file and solved in a separate process. The objective offset
    of model is added once to the summed bound.

    Args:
        model: CPLEX model of a QOBLIB portfolio problem.
        time_limit: Time limit of each period problem in seconds.
        threads: CPLEX threads of each period problem.
        workers: Period problems solved at the same time.

    Returns:
        The summed ``bound`` and, in ``periods``, the results of each period
        in period order.
    """
    num_periods = len(period_blocks(model))
    problems = [period_model(model, period) for period in range(num_periods)]
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for period, problem in enumerate(problems):
            path = pathlib.Path(directory) / f"period_{period}.lp"
            problem.write(str(path))
            paths.append(str(path))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    _solve_period,
                    paths,
                    range(num_periods),
                    [time_limit] * num_periods,
                    [threads] * num_periods,
                )
            )
    return {
        "bound": sum(entry["bound"] for entry in results)
        + float(model.objective.get_offset()),
        "periods": results,
    }


def main(argv: list[str] | None = None) -> None:
    """Print the decoupled period bound of a model file as JSON.

    A model that does not decouple into periods exits with status 1.

    Args:
        argv: Command-line arguments; None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(
        prog="bqp-period-bound", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("src", type=pathlib.Path, help="Input model file.")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=3600.0,
        help="Time limit of each period problem in seconds (default: 3600).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPLEX threads of each period problem (default: 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Period problems solved at the same time (default: 1).",
    )
    arguments = parser.parse_args(argv)
    try:
        result = decoupled_period_bound(
            read_model(arguments.src),
            arguments.time_limit,
            arguments.threads,
            arguments.workers,
        )
    except ValueError as error:
        parser.exit(1, f"{parser.prog}: error: {error}\n")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
