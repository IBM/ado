# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import pytest

from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.schema.entity import Entity
from ado.schema.request import (
    MeasurementRequestStateEnum,
    ReplayedMeasurement,
)
from ado.schema.result import (
    IntermediateMeasurementResult,
    InvalidMeasurementResult,
    MeasurementResult,
    MeasurementResultStateEnum,
    ValidMeasurementResult,
)

if TYPE_CHECKING:
    from ado.core.operation.config import DiscoveryOperationResourceConfiguration


class OperationWithResults(NamedTuple):
    """An operation stored in a sample store with a given number of results of each type.

    Each result belongs to its own request and its own entity.

    Attributes:
        sample_store: The sample store holding the operation's requests and results.
        operation_id: The identifier of the stored operation.
        results_by_status: The stored results, grouped by their status.
    """

    sample_store: SQLSampleStore
    operation_id: str
    results_by_status: dict[MeasurementResultStateEnum, list[MeasurementResult]]


class OperationWithEachResultType(NamedTuple):
    """An operation stored in a sample store with one result of each type.

    Each result belongs to its own request and its own entity.

    Attributes:
        sample_store: The sample store holding the operation's requests and results.
        operation_id: The identifier of the stored operation.
        valid_result: The stored valid result.
        invalid_result: The stored invalid result.
        intermediate_result: The stored intermediate result.
    """

    sample_store: SQLSampleStore
    operation_id: str
    valid_result: ValidMeasurementResult
    invalid_result: InvalidMeasurementResult
    intermediate_result: IntermediateMeasurementResult


@pytest.fixture
def store_operation_with_results(
    ml_multi_cloud_sample_store: SQLSampleStore,
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_operation_configuration: "DiscoveryOperationResourceConfiguration",
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    random_identifier: Callable[[], str],
) -> Callable[[dict[MeasurementResultStateEnum, int]], OperationWithResults]:
    """Return a function that stores an operation with a given number of results of each type.

    Each result is held by its own request and measures its own entity.

    Args:
        ml_multi_cloud_sample_store: The sample store the requests are added to.
        valid_ado_project_context: The project context holding the operation.
        ml_multi_cloud_operation_configuration: The configuration of the operation.
        random_ml_multi_cloud_benchmark_performance_entities: Fixture creating
            distinct entities.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Fixture
            creating results with a given status.
        random_identifier: Fixture creating random identifiers.

    Returns:
        A function that takes the number of results to store for each status and
        returns the sample store, the operation identifier and the stored results.
    """
    from ado.core import OperationResource
    from ado.core.operation.config import DiscoveryOperationEnum
    from ado.metastore.sqlstore import SQLResourceStore

    request_status_for_result_status = {
        MeasurementResultStateEnum.VALID: MeasurementRequestStateEnum.SUCCESS,
        MeasurementResultStateEnum.INVALID: MeasurementRequestStateEnum.FAILED,
        MeasurementResultStateEnum.INTERMEDIATE: MeasurementRequestStateEnum.UNKNOWN,
    }

    def _store_operation_with_results(
        result_count_by_status: dict[MeasurementResultStateEnum, int],
    ) -> OperationWithResults:
        operation_id = random_identifier()
        SQLResourceStore(
            project_context=valid_ado_project_context
        ).addResourceWithRelationships(
            OperationResource(
                identifier=operation_id,
                config=ml_multi_cloud_operation_configuration,
                operationType=DiscoveryOperationEnum.EXPLORE,
                operatorIdentifier="test-operator",
            ),
            relatedIdentifiers=ml_multi_cloud_operation_configuration.spaces,
        )

        result_statuses = [
            result_status
            for result_status, result_count in result_count_by_status.items()
            for _ in range(result_count)
        ]
        entities = random_ml_multi_cloud_benchmark_performance_entities(
            len(result_statuses)
        )

        results_by_status: dict[MeasurementResultStateEnum, list[MeasurementResult]] = {
            result_status: [] for result_status in result_count_by_status
        }
        for request_index, (entity, result_status) in enumerate(
            zip(entities, result_statuses, strict=True)
        ):
            result = random_ml_multi_cloud_benchmark_performance_measurement_results(
                entity, 1, result_status
            )
            request = ReplayedMeasurement(
                operation_id=operation_id,
                requestIndex=request_index,
                experimentReference=result.experimentReference,
                entities=[entity],
                requestid=random_identifier(),
                status=request_status_for_result_status[result_status],
                measurements=(result,),
            )
            request_db_id = ml_multi_cloud_sample_store.add_measurement_request(
                request=request
            )
            ml_multi_cloud_sample_store.add_measurement_results(
                results=[result],
                skip_relationship_to_request=False,
                request_db_id=request_db_id,
            )
            results_by_status[result_status].append(result)

        return OperationWithResults(
            sample_store=ml_multi_cloud_sample_store,
            operation_id=operation_id,
            results_by_status=results_by_status,
        )

    return _store_operation_with_results


@pytest.fixture
def operation_with_each_result_type(
    store_operation_with_results: Callable[
        [dict[MeasurementResultStateEnum, int]], OperationWithResults
    ],
) -> OperationWithEachResultType:
    """Store an operation with one valid, one invalid and one intermediate result.

    Each result is held by its own request and measures its own entity.

    Args:
        store_operation_with_results: Fixture storing an operation with a given
            number of results of each type.

    Returns:
        The sample store, the operation identifier and the three stored results.
    """
    stored = store_operation_with_results(dict.fromkeys(MeasurementResultStateEnum, 1))
    ((valid_result,), (invalid_result,), (intermediate_result,)) = (
        stored.results_by_status[result_status]
        for result_status in (
            MeasurementResultStateEnum.VALID,
            MeasurementResultStateEnum.INVALID,
            MeasurementResultStateEnum.INTERMEDIATE,
        )
    )

    return OperationWithEachResultType(
        sample_store=stored.sample_store,
        operation_id=stored.operation_id,
        valid_result=valid_result,
        invalid_result=invalid_result,
        intermediate_result=intermediate_result,
    )
