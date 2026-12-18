# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for computing the status of a measurement request from its results."""

from collections.abc import Callable

import pytest

from ado.schema.entity import Entity
from ado.schema.request import MeasurementRequestStateEnum
from ado.schema.result import MeasurementResult, MeasurementResultStateEnum
from ado.utilities.support import compute_measurement_status


@pytest.mark.parametrize(
    ("result_statuses", "expected_request_status"),
    [
        ([MeasurementResultStateEnum.INTERMEDIATE], MeasurementRequestStateEnum.FAILED),
        (
            [MeasurementResultStateEnum.INTERMEDIATE, MeasurementResultStateEnum.VALID],
            MeasurementRequestStateEnum.SUCCESS,
        ),
    ],
    ids=["only-intermediate", "intermediate-and-valid"],
)
def test_compute_measurement_status_with_intermediate_results(
    result_statuses: list[MeasurementResultStateEnum],
    expected_request_status: MeasurementRequestStateEnum,
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
) -> None:
    """A request succeeds only if at least one of its results is a completed valid result.

    Args:
        result_statuses: The statuses of the results held by the request.
        expected_request_status: The request status expected for those results.
        random_ml_multi_cloud_benchmark_performance_entities: Fixture creating
            distinct entities.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Fixture
            creating results with a given status.
    """
    entities = random_ml_multi_cloud_benchmark_performance_entities(
        len(result_statuses)
    )
    results = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity, 1, result_status
        )
        for entity, result_status in zip(entities, result_statuses, strict=True)
    ]

    assert compute_measurement_status(results) == expected_request_status
