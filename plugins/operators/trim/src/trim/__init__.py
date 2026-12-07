# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

# Before any other imports: AutoGluon rejects Ray releases outside a narrow
# range unless AG_LOOSE_RAY_VERSION is "True". Defaulting it here lets this
# process, its child processes, and Ray workers that import this package use
# any compatible Ray. Set the variable to "False" to restore the strict check.
import os

os.environ.setdefault("AG_LOOSE_RAY_VERSION", "True")

from trim.operator import trim

__all__ = ["trim"]
