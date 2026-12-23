# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the SampleStore registry and its entry-point loading."""

import importlib.metadata
import logging

import pytest

from ado.core.samplestore.csv import CSVSampleStore
from ado.core.samplestore.registry import (
    AmbiguousSampleStoreError,
    SampleStoreRegistry,
    UnknownSampleStoreError,
    load_sample_store_entry_points,
)
from ado.core.samplestore.sql import SQLSampleStore


class ExampleSampleStore(CSVSampleStore):
    """A sample store used to test entry-point loading."""


class AnotherExampleSampleStore(CSVSampleStore):
    """A second sample store used to test module entry-point scanning."""


def test_builtin_sample_stores_resolve() -> None:
    """The built-in CSV and SQL sample stores are registered by class name."""
    registry = SampleStoreRegistry()

    assert registry.sample_store_for_name("CSVSampleStore") is CSVSampleStore
    assert registry.sample_store_for_name("SQLSampleStore") is SQLSampleStore
    assert {"CSVSampleStore", "SQLSampleStore"} <= set(registry.sample_store_names)


def test_class_entry_point_is_registered_under_class_name() -> None:
    """A class entry point is registered under the class ``__name__``."""
    registry = SampleStoreRegistry()
    entry_point = importlib.metadata.EntryPoint(
        name="example",
        value="tests.samplestore.test_registry:ExampleSampleStore",
        group="ado.samplestores",
    )

    load_sample_store_entry_points(registry, entry_points=[entry_point])

    assert registry.sample_store_for_name("ExampleSampleStore") is ExampleSampleStore


def test_module_entry_point_is_scanned_for_sample_stores() -> None:
    """A module entry point is imported and scanned for sample store classes."""
    registry = SampleStoreRegistry()
    entry_point = importlib.metadata.EntryPoint(
        name="example-module",
        value="tests.samplestore.test_registry",
        group="ado.samplestores",
    )

    load_sample_store_entry_points(registry, entry_points=[entry_point])

    assert registry.sample_store_for_name("ExampleSampleStore") is ExampleSampleStore
    assert (
        registry.sample_store_for_name("AnotherExampleSampleStore")
        is AnotherExampleSampleStore
    )


def test_entry_point_name_is_a_label_not_a_lookup_key() -> None:
    """The entry-point name is only a label; lookup uses the class name."""
    registry = SampleStoreRegistry()
    entry_point = importlib.metadata.EntryPoint(
        name="csv",
        value="ado.core.samplestore.csv:CSVSampleStore",
        group="ado.samplestores",
    )

    load_sample_store_entry_points(registry, entry_points=[entry_point])

    assert registry.sample_store_for_name("CSVSampleStore") is CSVSampleStore
    with pytest.raises(UnknownSampleStoreError):
        registry.sample_store_for_name("csv")


def test_registering_duplicate_class_names_logs_error_and_lookup_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Registering two classes with the same name logs an error and lookup raises.

    Args:
        caplog: Pytest fixture capturing log records.
    """
    registry = SampleStoreRegistry()
    first = type(
        "DuplicateSampleStore",
        (CSVSampleStore,),
        {"__module__": "tests.samplestore.test_registry"},
    )
    second = type(
        "DuplicateSampleStore",
        (CSVSampleStore,),
        {"__module__": "tests.samplestore.test_registry"},
    )

    with caplog.at_level(logging.ERROR, logger="samplestore.registry"):
        registry.register(first)
        registry.register(second)

    assert "DuplicateSampleStore" not in registry.sample_store_names
    assert "DuplicateSampleStore" not in registry.sample_store_classes
    with pytest.raises(AmbiguousSampleStoreError, match="DuplicateSampleStore"):
        registry.sample_store_for_name("DuplicateSampleStore")


def test_plugin_class_cannot_replace_builtin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A plugin class named like a built-in is rejected and the built-in stays.

    Args:
        caplog: Pytest fixture capturing log records.
    """
    registry = SampleStoreRegistry()
    impostor = type(
        "SQLSampleStore",
        (CSVSampleStore,),
        {"__module__": "tests.samplestore.test_registry"},
    )

    with caplog.at_level(logging.WARNING, logger="samplestore.registry"):
        registry.register(impostor)

    assert registry.sample_store_for_name("SQLSampleStore") is SQLSampleStore
    assert "SQLSampleStore" in caplog.text


def test_unknown_sample_store_name_raises() -> None:
    """Looking up an unregistered name raises UnknownSampleStoreError."""
    registry = SampleStoreRegistry()

    with pytest.raises(UnknownSampleStoreError, match="NotASampleStore"):
        registry.sample_store_for_name("NotASampleStore")
