# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Deprecated alias of ado.modules.operators.random_walk.

Re-exports the public names of ado.modules.operators.random_walk and emits a
DeprecationWarning when imported.
"""

import warnings

from ado.modules.operators.random_walk import *  # noqa: F403
from ado.modules.operators.random_walk import __all__  # noqa: F401

warnings.warn(
    "ado.modules.operators.randomwalk is deprecated and will be removed; "
    "import from ado.modules.operators.random_walk instead.",
    DeprecationWarning,
    stacklevel=2,
)
