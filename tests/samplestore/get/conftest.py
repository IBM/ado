# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import pytest

from ado.core.samplestore.sql import SQLSampleStore
from ado.schema.entity import Entity
from ado.schema.result import (
    MeasurementResult,
    MeasurementResultStateEnum,
)


@pytest.fixture
def sample_store_with_each_result_type(
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> tuple[SQLSampleStore, MeasurementResult, MeasurementResult, MeasurementResult]:
    """Store one valid, one invalid and one intermediate result in an empty sample store.

    Each result measures its own entity.

    Args:
        random_sql_sample_store: Fixture creating empty SQL sample stores.
        random_ml_multi_cloud_benchmark_performance_entities: Fixture creating
            entities.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Fixture
            creating results with a given status.
        add_entities_to_sample_store: Fixture adding entities to a SQL sample store.

    Returns:
        The sample store, followed by the stored valid, invalid and intermediate
        results.
    """
    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(3)
    add_entities_to_sample_store(sample_store, entities)

    valid_result, invalid_result, intermediate_result = (
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity, 1, status
        )
        for entity, status in zip(
            entities,
            [
                MeasurementResultStateEnum.VALID,
                MeasurementResultStateEnum.INVALID,
                MeasurementResultStateEnum.INTERMEDIATE,
            ],
            strict=True,
        )
    )
    sample_store.add_measurement_results(
        [valid_result, invalid_result, intermediate_result],
        skip_relationship_to_request=True,
    )

    return sample_store, valid_result, invalid_result, intermediate_result
