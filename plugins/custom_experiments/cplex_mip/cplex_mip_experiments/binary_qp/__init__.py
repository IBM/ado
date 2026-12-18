# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Objective-preserving rewrites of binary quadratic programs.

A binary QP minimizes ``c'x + x'Hx + offset`` over binary x. ``model`` holds the
matrix helpers, input checks and the ``Rewrite`` result shared by the rewrites.
``convexify`` makes the objective convex and ``linearize`` makes it linear; each
rewrite changes a CPLEX model in place and keeps the objective of every binary
point, with added variables set by the rewrite's start conversion.
"""
