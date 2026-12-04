# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for DataContainerStatistics and SQLResourceStore.get_datacontainer_stats."""

from collections.abc import Callable

from ado.core import DataContainerResource
from ado.core.datacontainer.resource import DataContainer, TabularData
from ado.core.resources import ADOResource
from ado.metastore.sqlstore import SQLResourceStore
from ado.utilities.location import SQLStoreConfiguration

# ---------------------------------------------------------------------------
# Integration tests for SQLResourceStore.get_datacontainer_stats
# ---------------------------------------------------------------------------


def test_get_datacontainer_stats_empty_set_returns_empty_dict(
    sql_store: SQLResourceStore,
) -> None:
    """Passing an empty set returns {} immediately without any DB query.

    Args:
        sql_store: SQL resource store fixture.
    """
    result = sql_store.get_datacontainer_stats(set())
    assert result == {}


def test_get_datacontainer_stats_all_fields(
    sql_store: SQLResourceStore,
    create_resources: Callable[[list[ADOResource]], None],
    testTabularDataString: TabularData,
    test_sample_store_location: SQLStoreConfiguration,
    random_identifier: Callable[[], str],
) -> None:
    """Container with tabularData, locationData, and data: all four counts match.

    Args:
        sql_store: SQL resource store fixture.
        create_resources: Fixture that persists resources in the metastore.
        testTabularDataString: Tabular data fixture used as data container content.
        test_sample_store_location: SQL store configuration for the test sample store.
        random_identifier: Fixture returning a short random identifier.
    """
    data = {"key1": {"nested": "value"}, "key2": [1, 2, 3]}
    dc = DataContainerResource(
        config=DataContainer(
            tabularData={"t1": testTabularDataString},
            locationData={"loc1": test_sample_store_location},
            data=data,
        )
    )
    create_resources([dc])

    result = sql_store.get_datacontainer_stats({dc.identifier})

    assert dc.identifier in result
    stats = result[dc.identifier]
    assert stats.number_of_tables == 1
    assert stats.number_of_locations == 1
    assert stats.number_of_key_values == 2
    assert stats.total_data_bytes > 0


def test_get_datacontainer_stats_partial_fields(
    sql_store: SQLResourceStore,
    create_resources: Callable[[list[ADOResource]], None],
    random_identifier: Callable[[], str],
) -> None:
    """Container with only data set: tables and locations report 0.

    Args:
        sql_store: SQL resource store fixture.
        create_resources: Fixture that persists resources in the metastore.
        random_identifier: Fixture returning a short random identifier.
    """
    dc = DataContainerResource(
        config=DataContainer(
            data={"only_key": "only_value"},
        )
    )
    create_resources([dc])

    result = sql_store.get_datacontainer_stats({dc.identifier})

    assert dc.identifier in result
    stats = result[dc.identifier]
    assert stats.number_of_tables == 0
    assert stats.number_of_locations == 0
    assert stats.number_of_key_values == 1
    assert stats.total_data_bytes > 0


def test_get_datacontainer_stats_total_data_bytes_excludes_metadata(
    sql_store: SQLResourceStore,
    create_resources: Callable[[list[ADOResource]], None],
    random_identifier: Callable[[], str],
) -> None:
    """total_data_bytes excludes the metadata field from the byte count.

    Args:
        sql_store: SQL resource store fixture.
        create_resources: Fixture that persists resources in the metastore.
        random_identifier: Fixture returning a short random identifier.
    """
    dc = DataContainerResource(
        config=DataContainer(
            data={"x": "y"},
        )
    )
    create_resources([dc])

    result = sql_store.get_datacontainer_stats({dc.identifier})
    stats = result[dc.identifier]

    # The reported bytes must exclude the metadata section.
    # Verify by computing the full config size vs reported bytes:
    # config JSON (all fields) > total_data_bytes because metadata is stripped.
    import json

    full_config_json = json.dumps(dc.config.model_dump())
    full_config_bytes = len(full_config_json)
    assert stats.total_data_bytes < full_config_bytes


def test_get_datacontainer_stats_unknown_id_returns_zeros(
    sql_store: SQLResourceStore,
) -> None:
    """An ID not in the store is returned with all-zero stats.

    Args:
        sql_store: SQL resource store fixture.
    """
    unknown_id = "datacontainer-does-not-exist"
    result = sql_store.get_datacontainer_stats({unknown_id})

    assert unknown_id in result
    stats = result[unknown_id]
    assert stats.number_of_tables == 0
    assert stats.number_of_locations == 0
    assert stats.number_of_key_values == 0
    assert stats.total_data_bytes == 0
