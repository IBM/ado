# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import NamedTuple

import pytest

from ado.core.samplestore.sql import SQLSampleStore
from ado.schema.entity import Entity
from ado.schema.result import (
    IntermediateMeasurementResult,
    InvalidMeasurementResult,
    MeasurementResult,
    MeasurementResultStateEnum,
    ValidMeasurementResult,
)


class SampleStoreWithEachResultType(NamedTuple):
    """A sample store holding only one result of each type, each for its own entity.

    Attributes:
        sample_store: The sample store holding the results.
        valid_result: The stored valid result.
        invalid_result: The stored invalid result.
        intermediate_result: The stored intermediate result.
    """

    sample_store: SQLSampleStore
    valid_result: ValidMeasurementResult
    invalid_result: InvalidMeasurementResult
    intermediate_result: IntermediateMeasurementResult


@pytest.fixture
def sample_store_with_each_result_type(
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
) -> SampleStoreWithEachResultType:
    """Store one valid, one invalid and one intermediate result in an empty sample store.

    Args:
        random_sql_sample_store: Fixture creating empty SQL sample stores.
        random_ml_multi_cloud_benchmark_performance_entities: Fixture creating
            entities.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Fixture
            creating results with a given status.

    Returns:
        The sample store and the three stored results.
    """

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(3)
    sample_store.addEntities(entities)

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

    return SampleStoreWithEachResultType(
        sample_store=sample_store,
        valid_result=valid_result,
        invalid_result=invalid_result,
        intermediate_result=intermediate_result,
    )
