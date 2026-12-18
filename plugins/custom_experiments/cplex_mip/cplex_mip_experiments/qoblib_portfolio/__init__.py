# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Code for the QOBLIB multi-period portfolio problem (06-portfolio).

``model_structure`` derives the asset, position and period labels of a CPLEX
model of a QOBLIB portfolio instance, ``transaction_costs`` rewrites its
transaction costs, ``copy_ordering`` orders its interchangeable lot copies, and
``reformulate_bqp`` is the ``reformulate-bqp`` command
that combines these rewrites with those of ``binary_qp``. ``period_bound`` is
the ``bqp-period-bound`` command, which bounds a model by solving its periods
independently.
"""
