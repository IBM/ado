# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Regression tests for SQL bound-variable limits in SQLSampleStore.

SQLite accepts a limited number of bound variables per statement (32,766 by
default, 999 on older builds).  A store holding more entities than that limit
must still be readable when every entity is requested or when a large set of
identifiers is passed in.
"""

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import event

from ado.core.samplestore.sql import SQLSampleStore
from ado.schema.entity import Entity
from ado.schema.observed_property import (
    ObservedProperty,
    ObservedPropertyValue,
)
from ado.schema.property import (
    AbstractPropertyDescriptor,
    ConstitutiveProperty,
)
from ado.schema.property_value import ConstitutivePropertyValue
from ado.schema.reference import ExperimentReference
from ado.schema.result import ValidMeasurementResult
from ado.utilities.location import SQLiteStoreConfiguration

# Small enough that 12 identifiers exceed a single SQLite IN list.
_VARIABLE_LIMIT = 8
_ENTITY_COUNT = 12
_EXPERIMENT_REFERENCE = ExperimentReference(
    experimentIdentifier="sql-variable-limit", actuatorIdentifier="replay"
)


def _entity(index: int) -> Entity:
    return Entity(
        identifier=f"entity-{index}",
        generatorid="testgen",
        constitutive_property_values=(
            ConstitutivePropertyValue(
                value=float(index),
                property=ConstitutiveProperty(identifier="param"),
            ),
        ),
    )


def _result(entity_id: str) -> ValidMeasurementResult:
    return ValidMeasurementResult(
        entityIdentifier=entity_id,
        measurements=[
            ObservedPropertyValue(
                value=0.5,
                property=ObservedProperty(
                    targetProperty=AbstractPropertyDescriptor(identifier="score"),
                    experimentReference=_EXPERIMENT_REFERENCE,
                ),
            )
        ],
    )


def _make_store(db_path: Path) -> SQLSampleStore:
    store = SQLSampleStore(
        identifier="sql-variable-limit",
        storageLocation=SQLiteStoreConfiguration(scheme="sqlite", path=str(db_path)),
        parameters={},
    )

    def _limit_variables(dbapi_connection, connection_record) -> None:  # noqa: ANN001
        if isinstance(dbapi_connection, sqlite3.Connection):
            dbapi_connection.setlimit(
                sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, _VARIABLE_LIMIT
            )

    event.listen(store.engine, "connect", _limit_variables)
    store.engine.dispose()
    return store


def _populate(store: SQLSampleStore) -> set[str]:
    entities = [_entity(i) for i in range(_ENTITY_COUNT)]
    store.addEntities(entities)
    store.add_measurement_results(
        [_result(entity.identifier) for entity in entities],
        skip_relationship_to_request=True,
    )
    return {entity.identifier for entity in entities}


def test_get_entities_without_identifiers_ignores_sqlite_variable_limit(
    tmp_path: Path,
) -> None:
    """get_entities(require_measurements=True) must not bind one variable per entity."""
    store = _make_store(tmp_path / "all.db")
    entity_ids = _populate(store)

    result = store.get_entities(require_measurements=True)

    assert {entity.identifier for entity in result} == entity_ids
    assert all(len(entity.measurement_results) == 1 for entity in result)


def test_large_identifier_sets_are_batched_under_sqlite_variable_limit(
    tmp_path: Path,
) -> None:
    """Entity, verdict and reference lookups must batch large IN lists."""
    store = _make_store(tmp_path / "ids.db")
    entity_ids = _populate(store)

    fetched = store.get_entities(identifiers=entity_ids, require_measurements=True)
    assert {entity.identifier for entity in fetched} == entity_ids
    assert all(len(entity.measurement_results) == 1 for entity in fetched)

    valid = store.entities_with_valid_measurements(entity_ids)
    assert valid == entity_ids

    references = store.experiment_references_by_entity(entity_ids)
    assert set(references) == entity_ids
    assert all(
        _EXPERIMENT_REFERENCE in refs.with_valid_measurements
        for refs in references.values()
    )


def test_get_entities_all_after_partial_measurement_load_reads_only_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warm cache must not reread results of entities whose measurements are loaded."""
    store = _make_store(tmp_path / "partial.db")
    entity_ids = _populate(store)

    # All entities are cached, and all but one have their measurements loaded.
    store.get_entities(require_measurements=False)
    loaded = sorted(entity_ids)[:-1]
    store.get_entities(identifiers=set(loaded), require_measurements=True)
    missing_id = max(entity_ids)

    calls: list[dict] = []
    original = ValidMeasurementResult.model_validate

    def counting(
        cls: type, value: dict, *args: object, **kwargs: object
    ) -> ValidMeasurementResult:
        calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(ValidMeasurementResult, "model_validate", classmethod(counting))
    result = store.get_entities(require_measurements=True)

    assert {entity.identifier for entity in result} == entity_ids
    assert [value["entityIdentifier"] for value in calls] == [missing_id]
    assert all(len(entity.measurement_results) == 1 for entity in result)


def test_get_entities_cold_cache_reads_every_measurement_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold cache still loads every measurement result once, by insert_id."""
    store = _make_store(tmp_path / "cold.db")
    entity_ids = _populate(store)

    calls: list[dict] = []
    original = ValidMeasurementResult.model_validate

    def counting(
        cls: type, value: dict, *args: object, **kwargs: object
    ) -> ValidMeasurementResult:
        calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(ValidMeasurementResult, "model_validate", classmethod(counting))
    result = store.get_entities(require_measurements=True)

    assert {entity.identifier for entity in result} == entity_ids
    assert sorted(value["entityIdentifier"] for value in calls) == sorted(entity_ids)
    assert all(len(entity.measurement_results) == 1 for entity in result)
