# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Formulation builders for the QOBLIB portfolio problem (06-portfolio).

Each module reads a QOBLIB portfolio BQP LP file and writes an equivalent
reformulation, or computes a bound from it, and can be run with
``python -m cplex_mip_experiments.qoblib_formulations.<module>``.
"""
