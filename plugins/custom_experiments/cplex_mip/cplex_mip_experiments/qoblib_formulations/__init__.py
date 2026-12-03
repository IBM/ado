# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Code for the QOBLIB portfolio problem (06-portfolio).

``lp_model`` reads and writes the parts of a CPLEX model the other modules share,
and ``portfolio_structure`` derives asset, position and period labels of a
portfolio model. The builder modules read a QOBLIB portfolio BQP LP file and
write an equivalent reformulation, or compute a bound from it; each runs with
``python -m cplex_mip_experiments.qoblib_formulations.<module>``.
"""
