# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Rewrite a QOBLIB portfolio BQP without changing the objective of binary points.

The selected steps run in this order:

1. ``--transaction-costs square`` writes each transaction cost c * (x + y - 2 x y)
   as c * (x - y) ** 2.
2. ``--convexify shift`` shifts the diagonal of H so its smallest eigenvalue is
   at least ``--margin``.
3. ``--linearize compact`` replaces the quadratic objective by its compact
   (Glover) linearization.

With ``--start`` and ``--start-out``, a start of the input model is rounded to
the nearest integers, carried through every step and written for the output
model. The command prints a JSON summary with each step's summary and, with a
start, the objective of the start in the input and in the output model.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import TYPE_CHECKING, Any

from cplex_mip_experiments.binary_qp.convexify import eigenvalue_shift
from cplex_mip_experiments.binary_qp.linearize import compact_linearization
from cplex_mip_experiments.optimization_model import (
    objective_value,
    read_model,
    read_mst_values,
    write_mst_values,
)
from cplex_mip_experiments.qoblib_portfolio.transaction_costs import (
    square_transaction_costs,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import cplex

    from cplex_mip_experiments.binary_qp.model import Rewrite


def _parser() -> argparse.ArgumentParser:
    """Return the argument parser of reformulate-bqp.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="reformulate-bqp",
        description=__doc__.split("\n\n")[0],
        epilog="Steps run in the order transaction costs, convexify, linearize.",
    )
    parser.add_argument("src", type=pathlib.Path, help="Input model file.")
    parser.add_argument("dst", type=pathlib.Path, help="Output model file.")
    parser.add_argument(
        "--transaction-costs",
        choices=["quadratic", "square"],
        default="quadratic",
        help="Form of the transaction costs (default: quadratic, unchanged).",
    )
    parser.add_argument(
        "--convexify",
        choices=["none", "shift"],
        default="none",
        help="Convexification of the objective (default: none).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1e-3,
        help="Smallest eigenvalue after convexification (default: 1e-3).",
    )
    parser.add_argument(
        "--linearize",
        choices=["none", "compact"],
        default="none",
        help="Linearization of the objective (default: none).",
    )
    parser.add_argument("--start", type=pathlib.Path, help="MIP start of src.")
    parser.add_argument(
        "--start-out", type=pathlib.Path, help="Output MIP start for dst."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the selected rewrite steps on a model and write it with its start.

    Conflicting options, or a start without a value for some variable, exit
    with status 2 before anything is written. A model that a step cannot
    rewrite exits with status 1.

    Args:
        argv: Command-line arguments; None reads them from sys.argv.
    """
    parser = _parser()
    arguments = parser.parse_args(argv)
    if (arguments.start is None) != (arguments.start_out is None):
        parser.error("--start and --start-out must be given together")
    if arguments.linearize != "none" and arguments.convexify != "none":
        parser.error(
            f"--linearize {arguments.linearize} cannot be combined with "
            f"--convexify {arguments.convexify}"
        )
    model = read_model(arguments.src)
    values = None
    if arguments.start is not None:
        values = {
            name: float(round(value))
            for name, value in read_mst_values(arguments.start).items()
        }
        missing = next(
            (name for name in model.variables.get_names() if name not in values),
            None,
        )
        if missing is not None:
            parser.error(f"the start has no value for {missing}")
    steps: list[tuple[str, Callable[[cplex.Cplex], Rewrite]]] = []
    if arguments.transaction_costs == "square":
        steps.append(("transaction_costs", square_transaction_costs))
    if arguments.convexify == "shift":
        steps.append(
            ("convexify", lambda model: eigenvalue_shift(model, arguments.margin))
        )
    if arguments.linearize == "compact":
        steps.append(("linearize", compact_linearization))
    summary: dict[str, Any] = {"steps": {}}
    if values is not None:
        summary["original_start_objective"] = objective_value(model, values)
    for name, step in steps:
        try:
            rewrite = step(model)
        except ValueError as error:
            parser.exit(1, f"{parser.prog}: error: {error}\n")
        summary["steps"][name] = rewrite.summary
        if values is not None:
            values = rewrite.convert_start(values)
    model.write(str(arguments.dst))
    if values is not None:
        write_mst_values(model, values, arguments.start_out)
        summary["start_objective"] = objective_value(model, values)
    print(json.dumps(summary, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
