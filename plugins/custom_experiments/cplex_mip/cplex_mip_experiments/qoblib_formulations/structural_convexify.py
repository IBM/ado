# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Write a convex, objective-equivalent version of a QOBLIB portfolio BQP LP file.

The QOBLIB model writes each transaction cost as c * (x + y - 2 x y), where x and
y hold the same position in consecutive periods. For binary x and y this equals
c * (x - y) ** 2. The rewrite adds c to the diagonal of H = Q/2 (that is, c x^2 and
c y^2) for both variables of every such pair and subtracts c from their linear
coefficients, which leaves the objective unchanged at every binary point. A uniform diagonal shift ``mu`` is then
applied (again with the matching linear change) so that the smallest eigenvalue of
the quadratic part is at least ``margin``.

Usage:
    python -m cplex_mip_experiments.qoblib_formulations.structural_convexify IN.lp OUT.lp [--margin 1e-3]
"""

import argparse
import pathlib

import numpy as np

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    check_unit_bounds,
    half_quadratic,
    period_of_variables,
    read_model,
    set_half_quadratic,
)


def convexify(src: pathlib.Path, dst: pathlib.Path, margin: float) -> dict[str, float]:
    """Write the structurally convexified LP and return a summary of the rewrite.

    Args:
        src: Input QOBLIB portfolio BQP LP file.
        dst: Output LP file.
        margin: Minimum eigenvalue of the quadratic part of the output objective.

    Returns:
        Summary with the number of cross-period entries and the uniform shift used.

    Raises:
        ValueError: If a variable is in no per-period row or a cross-period
            product is not negative. A variable not bounded by 0 and 1 raises
            ValueError from check_unit_bounds.
    """
    model = read_model(src)
    check_unit_bounds(model)
    period = period_of_variables(model)
    if (period < 0).any():
        raise ValueError("variable not covered by any per-period row")
    linear = np.array(model.objective.get_linear())
    h = half_quadratic(model)
    cross = (period[:, None] != period[None, :]) & (h != 0)
    if (h[cross] > 0).any():
        raise ValueError("cross-period products must all be negative")
    diag = -np.where(cross, h, 0.0).sum(axis=1)
    h_new = h + np.diag(diag)
    mu = max(0.0, margin - np.linalg.eigvalsh(h_new)[0])
    h_new += mu * np.eye(len(h))
    linear_new = linear - diag - mu
    model.objective.set_linear(list(enumerate(linear_new.tolist())))
    set_half_quadratic(model, h_new)
    model.write(str(dst))
    return {"cross_period_entries": int(cross.sum()), "uniform_shift": float(mu)}


def main() -> None:
    """Parse arguments and write the convexified LP file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=pathlib.Path)
    parser.add_argument("dst", type=pathlib.Path)
    parser.add_argument("--margin", type=float, default=1e-3)
    args = parser.parse_args()
    print(convexify(args.src, args.dst, args.margin))


if __name__ == "__main__":
    main()
