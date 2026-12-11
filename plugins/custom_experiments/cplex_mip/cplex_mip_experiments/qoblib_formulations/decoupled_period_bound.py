# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Lower bound of a QOBLIB portfolio linear form from independent period problems.

In the linear form (linear_transaction_costs.py) the periods are linked only by the
transaction variables tc#... and their rows tcp#... and tcm#...; every other row and
the whole quadratic part involve the lots of a single period. The transaction
variables have lower bound 0 and positive costs, so removing them with their rows
relaxes the problem, and the relaxation separates into one MIQP per period. The sum
of the period best bounds is a lower bound of the full problem; it equals the sum of
the period optima when every period is solved to optimality.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.decoupled_period_bound IN.lp
        [--time-limit 3600] [--threads 8] [--workers 1]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    half_quadratic,
    period_of_variables,
    read_model,
)

if TYPE_CHECKING:
    import cplex


def period_model(lp_path: pathlib.Path, period: int) -> cplex.Cplex:
    """Return the problem of one period with transaction variables and rows removed.

    Args:
        lp_path: Linear form LP file.
        period: Period index as used in the c2_<period> and c3_<period> rows.

    Returns:
        CPLEX model holding the lots of the period, the rows whose variables all
        belong to it, and the objective restricted to them.

    Raises:
        ValueError: If a row other than tcp#/tcm# or a quadratic objective term
            links variables of different periods, or a transaction variable has
            a negative cost or lower bound.
    """
    model = read_model(lp_path)
    names = model.variables.get_names()
    period_of = period_of_variables(model)
    transaction = np.array([name.startswith("tc#") for name in names])
    costs = np.array(model.objective.get_linear())
    lower = np.array(model.variables.get_lower_bounds())
    if (costs[transaction] < 0).any() or (lower[transaction] < 0).any():
        raise ValueError("transaction variables must have non-negative cost and bound")
    h = half_quadratic(model)
    if ((period_of[:, None] != period_of[None, :]) & (h != 0)).any():
        raise ValueError("the quadratic objective links variables of several periods")
    drop_rows = []
    for k, (name, row) in enumerate(
        zip(
            model.linear_constraints.get_names(),
            model.linear_constraints.get_rows(),
            strict=True,
        )
    ):
        if name.startswith(("tcp#", "tcm#")):
            drop_rows.append(k)
            continue
        periods = set(period_of[row.ind].tolist())
        if len(periods) != 1 or -1 in periods:
            raise ValueError(f"row {name} links variables of several periods")
        if periods != {period}:
            drop_rows.append(k)
    model.linear_constraints.delete(drop_rows)
    model.variables.delete(np.nonzero(period_of != period)[0].tolist())
    return model


def _solve_period(
    lp_path: str, period: int, time_limit_s: float, threads: int
) -> dict[str, Any]:
    """Solve the problem of one period and return its bound and objective.

    The quadratic part is kept (qtolin 0) and left unmodified by presolve
    (qpmakepsd 0), with best-bound emphasis.

    Args:
        lp_path: Linear form LP file.
        period: Period index as used in the c2_<period> and c3_<period> rows.
        time_limit_s: Time limit in seconds.
        threads: CPLEX threads.

    Returns:
        The period, its best bound, its objective (None without an incumbent),
        whether it was proved optimal, the CPLEX status and the solve seconds.
    """
    model = period_model(pathlib.Path(lp_path), period)
    model.parameters.preprocessing.qtolin.set(0)
    model.parameters.preprocessing.qpmakepsd.set(0)
    model.parameters.emphasis.mip.set(3)
    model.parameters.threads.set(threads)
    model.parameters.timelimit.set(time_limit_s)
    model.parameters.mip.tolerances.mipgap.set(1e-9)
    model.parameters.mip.tolerances.absmipgap.set(1e-6)
    began = time.monotonic()
    model.solve()
    status = model.solution.status
    proved = model.solution.get_status() in {
        status.MIP_optimal,
        status.optimal_tolerance,
    }
    objective = (
        model.solution.get_objective_value()
        if model.solution.is_primal_feasible()
        else None
    )
    return {
        "period": period,
        "bound": model.solution.MIP.get_best_objective(),
        "objective": objective,
        "proved": proved,
        "status": model.solution.get_status_string(),
        "seconds": time.monotonic() - began,
    }


def decoupled_bound(
    lp_path: pathlib.Path,
    time_limit_s: float = 3600.0,
    threads: int = 1,
    workers: int = 1,
) -> dict[str, Any]:
    """Solve every period problem and sum their best bounds.

    Args:
        lp_path: Linear form LP file.
        time_limit_s: Time limit of each period problem in seconds.
        threads: CPLEX threads of each period problem.
        workers: Period problems solved at the same time.

    Returns:
        The summed bound and, per period, its bound, objective, whether it was
        proved optimal, CPLEX status and seconds.
    """
    model = read_model(lp_path)
    periods = sorted(set(period_of_variables(model).tolist()) - {-1})
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(
                _solve_period,
                [str(lp_path)] * len(periods),
                periods,
                [time_limit_s] * len(periods),
                [threads] * len(periods),
            )
        )
    return {
        "bound": sum(period_result["bound"] for period_result in results),
        "periods": results,
    }


def main() -> None:
    """Parse arguments and print the per-period results and the summed bound."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lp", type=pathlib.Path)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = decoupled_bound(args.lp, args.time_limit, args.threads, args.workers)
    for entry in result["periods"]:
        print(entry)
    print({"bound": result["bound"]})


if __name__ == "__main__":
    main()
