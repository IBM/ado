# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Sample store classes and registry.

The exports are resolved lazily so importing this package does not import the
sample store implementations and their dependencies.
"""

import typing

if typing.TYPE_CHECKING:
    from ado.core.samplestore.base import (
        ActiveSampleStore,
        PassiveSampleStore,
        SampleStore,
    )
    from ado.core.samplestore.csv import CSVSampleStore
    from ado.core.samplestore.registry import SampleStoreRegistry
    from ado.core.samplestore.sql import SQLSampleStore

__all__ = [
    "ActiveSampleStore",
    "CSVSampleStore",
    "PassiveSampleStore",
    "SQLSampleStore",
    "SampleStore",
    "SampleStoreRegistry",
]


def __getattr__(name: str) -> typing.Any:  # noqa: ANN401
    """Resolve sample store exports on first access.

    Args:
        name: The name of the export to resolve.

    Returns:
        The sample store class or registry corresponding to ``name``.

    Raises:
        AttributeError: If ``name`` is not a sample store export.
    """
    if name == "SampleStore":
        from ado.core.samplestore.base import SampleStore

        return SampleStore
    if name == "ActiveSampleStore":
        from ado.core.samplestore.base import ActiveSampleStore

        return ActiveSampleStore
    if name == "PassiveSampleStore":
        from ado.core.samplestore.base import PassiveSampleStore

        return PassiveSampleStore
    if name == "CSVSampleStore":
        from ado.core.samplestore.csv import CSVSampleStore

        return CSVSampleStore
    if name == "SQLSampleStore":
        from ado.core.samplestore.sql import SQLSampleStore

        return SQLSampleStore
    if name == "SampleStoreRegistry":
        from ado.core.samplestore.registry import SampleStoreRegistry

        return SampleStoreRegistry

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
