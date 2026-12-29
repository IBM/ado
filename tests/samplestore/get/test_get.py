# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import random
from collections.abc import Callable
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from ado.core import ADOResource, CoreResourceKinds
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.schema.entity import Entity
from ado.schema.experiment import Experiment
from ado.schema.request import (
    MeasurementRequest,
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
from tests.conftest import requires_sqlite_3_38

if TYPE_CHECKING:
    from ado.core.operation.config import (
        DiscoveryOperationResourceConfiguration,
    )


def test_get_single_resource_by_id(
    resource_generator_from_db: tuple[CoreResourceKinds, str],
    get_single_resource_by_identifier: Callable[
        [str, CoreResourceKinds], ADOResource | None
    ],
    request: pytest.FixtureRequest,
) -> None:
    resource_kind, generator = resource_generator_from_db
    resource = request.getfixturevalue(generator)()
    assert resource.identifier is not None

    db_resource = get_single_resource_by_identifier(
        identifier=resource.identifier, kind=resource_kind
    )
    assert db_resource is not None


@requires_sqlite_3_38
def test_get_all_resources_of_kind(
    resource_generator_from_db: tuple[CoreResourceKinds, str],
    get_resource_identifiers_by_resource_kind: Callable[[str], pd.DataFrame],
    request: pytest.FixtureRequest,
) -> None:
    resource_kind, generator = resource_generator_from_db
    quantity = 3
    for _ in range(quantity):
        request.getfixturevalue(generator)()

    resources = get_resource_identifiers_by_resource_kind(kind=resource_kind.value)
    assert resources.shape[0], quantity


def test_cannot_get_resources_of_kind_for_wrong_kind(
    get_resource_identifiers_by_resource_kind: Callable[[str], pd.DataFrame],
) -> None:
    with pytest.raises(ValueError, match="Unknown kind specified: IDoNotExist"):
        get_resource_identifiers_by_resource_kind(kind="IDoNotExist")


def test_get_multiple_resources_by_id(
    resource_generator_from_db: tuple[CoreResourceKinds, str],
    get_multiple_resources_by_identifier: Callable[[list[str]], dict[str, ADOResource]],
    request: pytest.FixtureRequest,
) -> None:
    resource_kind, generator = resource_generator_from_db
    quantity = 3
    resource_ids = [
        request.getfixturevalue(generator)().identifier for _ in range(quantity)
    ]
    assert len(resource_ids), quantity
    resources = get_multiple_resources_by_identifier(identifiers=resource_ids)
    assert len(resources), quantity
    for resource in resources.values():
        assert resource.kind == resource_kind


def test_count_measurement_requests_and_results(
    ml_multi_cloud_benchmark_performance_experiment: Experiment,
    random_ml_multi_cloud_benchmark_performance_measurement_requests: Callable[
        [int, int, MeasurementRequestStateEnum | None, str | None],
        ReplayedMeasurement,
    ],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_identifier: Callable[[], str],
) -> None:
    assert ml_multi_cloud_benchmark_performance_experiment is not None

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, _, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id,
    )

    assert (
        sample_store.measurement_requests_count_for_operation(operation_id=operation_id)
        == number_requests
    )
    assert (
        sample_store.measurement_results_count_for_operation(operation_id=operation_id)
        == number_requests * number_entities
    )


def test_operation_entity_statistics_all_valid(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test operation_entity_statistics with all valid measurement results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, _requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # The random results might include the same entity multiple times.
    # To be sure of how many entities we should expect to see, we need
    # to check all the measurements of all the requests
    expected_entities = {
        result.entityIdentifier
        for request in _requests
        for result in request.measurements
    }

    # Get statistics
    stats = sample_store.operation_entity_statistics(operation_id=operation_id)

    # Verify counts - all entities should have all successful measurements
    assert stats["total_entities"] == len(expected_entities)
    # All entities from this operation should have all successful measurements
    # (since fixture creates all valid results)
    assert stats["entities_with_all_successful_measurements"] == len(expected_entities)
    assert stats["entities_with_at_least_one_successful_measurement"] == len(
        expected_entities
    )

    # Verify logical consistency
    assert (
        stats["entities_with_all_successful_measurements"]
        <= stats["entities_with_at_least_one_successful_measurement"]
    )
    assert (
        stats["entities_with_at_least_one_successful_measurement"]
        <= stats["total_entities"]
    )


def test_operation_entity_statistics_mixed_valid_invalid(
    random_identifier: Callable[[], str],
    ml_multi_cloud_sample_store: SQLSampleStore,
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_operation_configuration: "DiscoveryOperationResourceConfiguration",
) -> None:
    """Test operation_entity_statistics with mixed valid and invalid results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        valid_ado_project_context: Project context fixture for the test metastore.
        ml_multi_cloud_operation_configuration: Random walk operation configuration fixture for the ml-multi-cloud example.
    """
    from ado.core import OperationResource
    from ado.core.operation.config import DiscoveryOperationEnum
    from ado.metastore.sqlstore import SQLResourceStore
    from ado.schema.reference import ExperimentReference

    number_entities = 3
    measurements_per_result = 2
    operation_id = random_identifier()
    sample_store = ml_multi_cloud_sample_store

    # Create operation in metastore
    sql = SQLResourceStore(project_context=valid_ado_project_context)
    sql.addResourceWithRelationships(
        OperationResource(
            identifier=operation_id,
            config=ml_multi_cloud_operation_configuration,
            operationType=DiscoveryOperationEnum.EXPLORE,
            operatorIdentifier="test-operator",
        ),
        relatedIdentifiers=ml_multi_cloud_operation_configuration.spaces,
    )

    # Create entities once - these will be reused across both requests
    entities = random_ml_multi_cloud_benchmark_performance_entities(number_entities)

    # Create mixed scenarios from the start:
    # Entity 0: 2 valid results -> all successful
    # Entity 1: 1 valid + 1 invalid result -> partially successful
    # Entity 2: 2 invalid results -> no successful

    # Request 0: All entities with valid results
    measurements_req0 = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[1],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[2],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.INVALID,
        ),
    ]

    request0 = ReplayedMeasurement(
        operation_id=operation_id,
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(measurements_req0),
    )
    request_id0 = sample_store.add_measurement_request(request=request0)
    sample_store.add_measurement_results(
        results=measurements_req0,
        skip_relationship_to_request=False,
        request_db_id=request_id0,
    )

    # Request 1: Entity 0 valid, Entity 1 invalid, Entity 2 invalid
    measurements_req1 = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[1],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.INVALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[2],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.INVALID,
        ),
    ]

    request1 = ReplayedMeasurement(
        operation_id=operation_id,
        requestIndex=1,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(measurements_req1),
    )
    request_id1 = sample_store.add_measurement_request(request=request1)
    sample_store.add_measurement_results(
        results=measurements_req1,
        skip_relationship_to_request=False,
        request_db_id=request_id1,
    )

    # Get statistics
    stats = sample_store.operation_entity_statistics(operation_id=operation_id)

    # Verify counts
    assert stats["total_entities"] == number_entities
    # Entity 0: all 2 valid -> entities_with_all_successful_measurements
    assert stats["entities_with_all_successful_measurements"] == 1
    # Entities 0 and 1 have at least one successful measurement
    assert stats["entities_with_at_least_one_successful_measurement"] == 2


def test_operation_entity_statistics_excludes_intermediate_results(
    store_operation_with_results: Callable[
        [dict[MeasurementResultStateEnum, int]],
        tuple[
            SQLSampleStore,
            str,
            dict[MeasurementResultStateEnum, list[MeasurementResult]],
        ],
    ],
) -> None:
    """An entity whose only result is intermediate has no successful measurement.

    Args:
        store_operation_with_results: Fixture storing an operation with a given number of results of each status.
    """
    sample_store, operation_id, _ = store_operation_with_results(
        dict.fromkeys(MeasurementResultStateEnum, 1)
    )

    assert sample_store.operation_entity_statistics(operation_id=operation_id) == {
        "entities_with_all_successful_measurements": 1,
        "entities_with_at_least_one_successful_measurement": 1,
        "total_entities": 3,
    }


def test_measurement_results_for_operation(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()
    results = []

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # We return requests sorted by requestIndex
    requests = sorted(requests, key=lambda r: r.requestIndex)
    for r in requests:
        results.extend(r.measurements)

    retrieved_results = sample_store.measurement_results_for_operation(
        operation_id=operation_id
    )

    # Check all the measurements are there
    assert len(retrieved_results) == len(results)

    for i, result in enumerate(results):
        assert result.__class__.__name__ == retrieved_results[i].__class__.__name__
        assert result.entityIdentifier == retrieved_results[i].entityIdentifier
        assert result.uid == retrieved_results[i].uid

        if isinstance(result, InvalidMeasurementResult):
            assert result.reason == retrieved_results[i].reason
            continue

        assert len(result.measurements) == len(retrieved_results[i].measurements)
        for j, measurement in enumerate(result.measurements):
            assert (
                abs(measurement.value - retrieved_results[i].measurements[j].value)
                < 1e-15
            )


def test_measurement_results_for_operation_returns_each_result_type(
    store_operation_with_results: Callable[
        [dict[MeasurementResultStateEnum, int]],
        tuple[
            SQLSampleStore,
            str,
            dict[MeasurementResultStateEnum, list[MeasurementResult]],
        ],
    ],
) -> None:
    """Stored results are read back as their own types.

    Args:
        store_operation_with_results: Fixture storing an operation with a given number of results of each status.
    """
    sample_store, operation_id, results_by_status = store_operation_with_results(
        dict.fromkeys(MeasurementResultStateEnum, 1)
    )
    (valid_result,) = results_by_status[MeasurementResultStateEnum.VALID]
    (invalid_result,) = results_by_status[MeasurementResultStateEnum.INVALID]
    (intermediate_result,) = results_by_status[MeasurementResultStateEnum.INTERMEDIATE]

    results = sample_store.measurement_results_for_operation(operation_id=operation_id)

    assert {result.uid: type(result) for result in results} == {
        valid_result.uid: ValidMeasurementResult,
        invalid_result.uid: InvalidMeasurementResult,
        intermediate_result.uid: IntermediateMeasurementResult,
    }


def test_measurement_requests_for_operation(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()
    results = []

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # We return requests sorted by requestIndex
    requests = sorted(requests, key=lambda r: r.requestIndex)
    for r in requests:
        results.extend(r.measurements)

    retrieved_requests = sample_store.measurement_requests_for_operation(
        operation_id=operation_id
    )

    # Check all the measurement requests are there
    assert len(retrieved_requests) == len(requests)

    for i in range(len(requests)):
        # Check all the measurement results are there
        assert len(requests[i].measurements) == len(retrieved_requests[i].measurements)

        for j in range(len(requests[i].measurements)):
            # Check the values are correct
            if isinstance(requests[i].measurements[j], ValidMeasurementResult):
                assert (
                    requests[i].measurements[j].uid
                    == retrieved_requests[i].measurements[j].uid
                )

                assert len(requests[i].measurements[j].measurements) == len(
                    retrieved_requests[i].measurements[j].measurements
                )
                for k in range(len(requests[i].measurements[j].measurements)):
                    assert (
                        abs(
                            requests[i].measurements[j].measurements[k].value
                            - retrieved_requests[i]
                            .measurements[j]
                            .measurements[k]
                            .value
                        )
                        < 1e-15
                    )
            else:
                assert isinstance(
                    retrieved_requests[i].measurements[j], InvalidMeasurementResult
                )


def test_measurement_requests_for_operation_returns_each_result_type(
    store_operation_with_results: Callable[
        [dict[MeasurementResultStateEnum, int]],
        tuple[
            SQLSampleStore,
            str,
            dict[MeasurementResultStateEnum, list[MeasurementResult]],
        ],
    ],
) -> None:
    """Results attached to stored requests are read back as their own types.

    Args:
        store_operation_with_results: Fixture storing an operation with a given number of results of each status.
    """
    sample_store, operation_id, results_by_status = store_operation_with_results(
        dict.fromkeys(MeasurementResultStateEnum, 1)
    )
    (valid_result,) = results_by_status[MeasurementResultStateEnum.VALID]
    (invalid_result,) = results_by_status[MeasurementResultStateEnum.INVALID]
    (intermediate_result,) = results_by_status[MeasurementResultStateEnum.INTERMEDIATE]

    requests = sample_store.measurement_requests_for_operation(
        operation_id=operation_id
    )

    assert {
        result.uid: type(result)
        for request in requests
        for result in request.measurements
    } == {
        valid_result.uid: ValidMeasurementResult,
        invalid_result.uid: InvalidMeasurementResult,
        intermediate_result.uid: IntermediateMeasurementResult,
    }


def test_measurement_requests_for_operation_multi_id(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id_1 = random_identifier()
    operation_id_2 = random_identifier()

    sample_store, requests_1, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_1,
    )
    sample_store, requests_2, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_2,
    )

    retrieved_requests = sample_store.measurement_requests_for_operation(
        operation_id={operation_id_1, operation_id_2}
    )

    assert isinstance(retrieved_requests, dict)
    assert set(retrieved_requests) == {operation_id_1, operation_id_2}

    expected_requests = {
        operation_id_1: sorted(requests_1, key=lambda request: request.requestIndex),
        operation_id_2: sorted(requests_2, key=lambda request: request.requestIndex),
    }

    for operation_id, requests in expected_requests.items():
        assert len(retrieved_requests[operation_id]) == len(requests)
        assert [
            request.operation_id for request in retrieved_requests[operation_id]
        ] == [operation_id] * len(requests)
        assert [
            request.requestIndex for request in retrieved_requests[operation_id]
        ] == [request.requestIndex for request in requests]


def test_measurement_request_by_id(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    to_be_found: MeasurementRequest = random.choice(requests)
    result_from_db = sample_store.measurement_request_by_id(
        measurement_request_id=to_be_found.requestid
    )

    assert result_from_db is not None
    assert len(to_be_found.measurements) == len(result_from_db.measurements)

    for i in range(len(to_be_found.measurements)):
        # Check the values are correct
        if isinstance(to_be_found.measurements[i], ValidMeasurementResult):
            assert len(to_be_found.measurements[i].measurements) == len(
                result_from_db.measurements[i].measurements
            )
            for j in range(len(to_be_found.measurements[i].measurements)):
                assert (
                    abs(
                        to_be_found.measurements[i].measurements[j].value
                        - result_from_db.measurements[i].measurements[j].value
                    )
                    < 1e-15
                )
        else:
            assert isinstance(result_from_db.measurements[i], InvalidMeasurementResult)


def test_experiments_in_operation(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
    ml_multi_cloud_benchmark_performance_experiment: Experiment,
) -> None:

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, _requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    retrieved_experiment_references = sample_store.experiments_in_operation(
        operation_id=operation_id
    )
    assert len(retrieved_experiment_references) == 1
    assert (
        retrieved_experiment_references[0]
        == ml_multi_cloud_benchmark_performance_experiment
    )


def test_entity_identifiers_in_operations(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    entity_ids = set()
    for r in requests:
        entity_ids = entity_ids.union({e.identifier for e in r.entities})

    retrieved_entity_ids = sample_store.entity_identifiers_in_operations(
        operation_ids=operation_id
    )
    assert len(entity_ids) == len(retrieved_entity_ids)
    assert len(entity_ids.intersection(retrieved_entity_ids)) == len(entity_ids)


def test_entity_identifiers_in_operations_grouped(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    operation_id_1 = random_identifier()
    operation_id_2 = random_identifier()

    sample_store, requests_1, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_1,
    )
    _, requests_2, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_2,
    )

    # Two-operation grouped result.
    result = sample_store.entity_identifiers_in_operations(
        operation_ids={operation_id_1, operation_id_2},
        group_by_operation=True,
    )

    assert isinstance(result, dict)
    assert set(result.keys()) == {operation_id_1, operation_id_2}

    expected_ids_1 = {e.identifier for r in requests_1 for e in r.entities}
    expected_ids_2 = {e.identifier for r in requests_2 for e in r.entities}
    assert result[operation_id_1] == expected_ids_1
    assert result[operation_id_2] == expected_ids_2

    # Single-string operation ID with group_by_operation=True returns a single-key dict.
    single_result = sample_store.entity_identifiers_in_operations(
        operation_ids=operation_id_1,
        group_by_operation=True,
    )
    assert isinstance(single_result, dict)
    assert set(single_result.keys()) == {operation_id_1}
    assert single_result[operation_id_1] == expected_ids_1


def test_entity_identifiers_in_sample_store(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:

    expected_identifiers = [
        e.identifier
        for e in ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    ]
    retrieved_identifiers = ml_multi_cloud_sample_store.entity_identifiers()

    assert len(expected_identifiers) == len(retrieved_identifiers)
    assert len(set(expected_identifiers).intersection(retrieved_identifiers)) == len(
        retrieved_identifiers
    )


def test_entity_results_keep_uids(
    entity: Entity, ml_multi_cloud_sample_store: SQLSampleStore
) -> None:

    ml_multi_cloud_sample_store.add_external_entities([entity])
    results = ml_multi_cloud_sample_store.get_entities(
        identifiers=entity.identifier, require_measurements=True
    )
    retrieved_entity = results[0]

    assert len(entity.measurement_results) == len(retrieved_entity.measurement_results)
    for i in range(len(retrieved_entity.measurement_results)):
        assert (
            entity.measurement_results[i].uid
            == retrieved_entity.measurement_results[i].uid
        )


def test_float_precision_errors_when_retrieving_results(
    ml_multi_cloud_sample_store: SQLSampleStore,
    random_ml_multi_cloud_benchmark_performance_measurement_requests: Callable[
        [int, int, MeasurementRequestStateEnum | None, str | None],
        ReplayedMeasurement,
    ],
) -> None:

    measurement_request = (
        random_ml_multi_cloud_benchmark_performance_measurement_requests(
            number_entities=1, measurements_per_result=1
        )
    )
    request_db_id = ml_multi_cloud_sample_store.add_measurement_request(
        measurement_request
    )
    ml_multi_cloud_sample_store.add_measurement_results(
        results=measurement_request.measurements,
        skip_relationship_to_request=False,
        request_db_id=request_db_id,
    )
    assert request_db_id is not None

    max_retries = 100
    errors_found = False
    for _ in range(max_retries):
        retrieved_request: MeasurementRequest = (
            ml_multi_cloud_sample_store.measurement_request_by_id(
                measurement_request_id=measurement_request.requestid
            )
        )
        if (
            retrieved_request.measurements[0].measurements[0].value
            != measurement_request.measurements[0].measurements[0].value
        ):
            float_inconsistency = abs(
                retrieved_request.measurements[0].measurements[0].value
                - measurement_request.measurements[0].measurements[0].value
            )
            assert float_inconsistency < 1e-15, (
                f"The floats had an error bigger than 1e-15 (was {float_inconsistency}"
            )
            errors_found = True
            break

    if not errors_found:
        pytest.xfail("No float inconsistency errors were spotted")
    else:
        assert errors_found


def test_entities_by_identifiers_empty_input(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers with empty input returns empty list.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers([])
    assert result == []

    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(set())
    assert result == []


def test_entities_by_identifiers_list_input(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers accepts list input.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    all_entities = ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    assert len(all_entities) > 0

    entity_ids_list = [all_entities[0].identifier, all_entities[1].identifier]
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(entity_ids_list)

    assert len(result) == 2
    assert {e.identifier for e in result} == set(entity_ids_list)


def test_entities_by_identifiers_set_input(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers accepts set input.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    all_entities = ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    assert len(all_entities) > 0

    entity_ids_set = {all_entities[0].identifier, all_entities[1].identifier}
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(entity_ids_set)

    assert len(result) == 2
    assert {e.identifier for e in result} == entity_ids_set


def test_entities_by_identifiers_subset(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers returns only requested entities.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    all_entities = ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    assert len(all_entities) >= 3

    requested_ids = {all_entities[0].identifier, all_entities[2].identifier}
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(requested_ids)

    assert len(result) == 2
    assert {e.identifier for e in result} == requested_ids

    # Verify we got the correct entities
    result_ids = {e.identifier for e in result}
    expected_entity_ids = {
        e.identifier for e in all_entities if e.identifier in requested_ids
    }
    assert len(result) == len(expected_entity_ids)
    assert result_ids == expected_entity_ids
    for entity in result:
        assert entity.identifier in requested_ids


def test_entities_by_identifiers_nonexistent_entities(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers with non-existent entity identifiers.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    nonexistent_ids = {"nonexistent_id_1", "nonexistent_id_2"}
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(nonexistent_ids)

    # Should return empty list, not raise an error
    assert result == []


def test_entities_by_identifiers_mixed_existing_nonexistent(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers with mix of existing and non-existent identifiers.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    all_entities = ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    assert len(all_entities) > 0

    mixed_ids = {
        all_entities[0].identifier,
        "nonexistent_id_1",
        all_entities[1].identifier if len(all_entities) > 1 else "nonexistent_id_2",
    }
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(mixed_ids)

    # Should return only the existing entities
    existing_ids = {
        id for id in mixed_ids if id in {e.identifier for e in all_entities}
    }
    assert len(result) == len(existing_ids)
    assert {e.identifier for e in result} == existing_ids


def test_entities_by_identifiers_partial_cache_reuse(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Test entities_with_identifiers reuses cached entities and only queries the rest.

    Args:
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
    """
    all_entities = ml_multi_cloud_sample_store.get_entities(require_measurements=False)
    assert len(all_entities) >= 3

    # Pre-warm the cache with only the first entity
    first_id = all_entities[0].identifier
    second_id = all_entities[1].identifier
    # Access entities property to populate _entities cache
    assert ml_multi_cloud_sample_store._entities is not None

    # Remove all but the first entity from the cache to simulate partial warm cache
    cached_only = {first_id: ml_multi_cloud_sample_store._entities[first_id]}
    ml_multi_cloud_sample_store._entities = cached_only

    # Now request both the cached entity and an uncached one
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        result = ml_multi_cloud_sample_store.entities_with_identifiers(
            {first_id, second_id}
        )

    assert len(result) == 2
    assert {e.identifier for e in result} == {first_id, second_id}


def test_entities_by_identifiers_with_measurement_results(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test entities_with_identifiers includes measurement results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 3
    number_requests = 2
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # Get entity IDs from the operation
    entity_ids = set()
    for r in requests:
        entity_ids.update({e.identifier for e in r.entities})

    # Fetch entities by identifiers
    with pytest.warns(
        DeprecationWarning, match="entities_with_identifiers is deprecated"
    ):
        retrieved_entities = sample_store.entities_with_identifiers(entity_ids)

    assert len(retrieved_entities) == len(entity_ids)

    # Verify entities have measurement results
    for entity in retrieved_entities:
        assert entity.identifier in entity_ids
        # Entities should have measurement results from the operation
        assert len(entity.measurement_results) > 0


def test_entities_in_operations_empty_operation(
    random_identifier: Callable[[], str],
    ml_multi_cloud_sample_store: SQLSampleStore,
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_operation_configuration: "DiscoveryOperationResourceConfiguration",
) -> None:
    """Test entities_in_operations with operation that has no entities.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
        valid_ado_project_context: Project context fixture for the test metastore.
        ml_multi_cloud_operation_configuration: Random walk operation configuration fixture for the ml-multi-cloud example.
    """
    from ado.core import OperationResource
    from ado.core.operation.config import DiscoveryOperationEnum
    from ado.metastore.sqlstore import SQLResourceStore

    operation_id = random_identifier()

    # Create an operation with no entities
    sql = SQLResourceStore(project_context=valid_ado_project_context)
    sql.addResource(
        OperationResource(
            identifier=operation_id,
            config=ml_multi_cloud_operation_configuration,
            operationType=DiscoveryOperationEnum.EXPLORE,
            operatorIdentifier="test-operator",
        )
    )

    # Should return empty list, not raise an error
    result = ml_multi_cloud_sample_store.entities_in_operations(
        operation_ids=operation_id
    )
    assert result == []


def test_entities_in_operations_single_operation(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test entities_in_operations returns correct entities for a single operation.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 5
    number_requests = 3
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # Get expected entity IDs from requests
    expected_entity_ids = set()
    for r in requests:
        expected_entity_ids.update({e.identifier for e in r.entities})

    # Fetch entities using entities_in_operations
    retrieved_entities = sample_store.entities_in_operations(operation_ids=operation_id)

    # Should get all entities from the operation
    retrieved_entity_ids = {e.identifier for e in retrieved_entities}
    assert len(retrieved_entity_ids) == len(expected_entity_ids)
    assert retrieved_entity_ids == expected_entity_ids


def test_entities_in_operations_with_measurement_results(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test entities_in_operations includes measurement results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 3
    number_requests = 2
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, _requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # Fetch entities using entities_in_operations
    retrieved_entities = sample_store.entities_in_operations(operation_ids=operation_id)

    # Verify entities have measurement results
    for entity in retrieved_entities:
        assert len(entity.measurement_results) > 0
        # Verify measurement results are valid
        for result in entity.measurement_results:
            assert result.uid is not None
            assert len(result.measurements) > 0


def test_entities_in_operations_deduplication(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test entities_in_operations deduplicates entities when same entity appears in multiple requests.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 3
    number_requests = 5  # Multiple requests, some entities may repeat
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    # Get all unique entity IDs from requests
    all_entity_ids = set()
    for r in requests:
        all_entity_ids.update({e.identifier for e in r.entities})

    # Fetch entities using entities_in_operations
    retrieved_entities = sample_store.entities_in_operations(operation_ids=operation_id)

    # Should get unique entities (no duplicates)
    retrieved_entity_ids = {e.identifier for e in retrieved_entities}
    assert len(retrieved_entity_ids) == len(retrieved_entities)  # No duplicates
    assert retrieved_entity_ids == all_entity_ids


def test_entities_in_multiple_operations(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test entities_in_operations returns deduplicated entities from multiple operations.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    number_entities = 3
    number_requests = 3
    measurements_per_result = 2
    op1 = random_identifier()
    op2 = random_identifier()

    sample_store, requests1, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=op1,
    )
    _, requests2, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=op2,
    )

    expected_ids = set()
    for r in requests1 + requests2:
        expected_ids.update({e.identifier for e in r.entities})

    retrieved_entities = sample_store.entities_in_operations(operation_ids={op1, op2})
    retrieved_ids = {e.identifier for e in retrieved_entities}

    # All expected entities returned, no duplicates
    assert retrieved_ids == expected_ids
    assert len(retrieved_entities) == len(retrieved_ids)


@requires_sqlite_3_38
def test_operation_measurement_statistics_all_valid(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test operation_measurement_statistics with all valid measurement results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    from ado.core.operation.stats import OperationMeasurementStatistics

    number_entities = 3
    number_requests = 4
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    expected_entities = {
        result.entityIdentifier
        for request in requests
        for result in request.measurements
    }

    result = sample_store.operation_measurement_statistics(operation_ids={operation_id})

    assert len(result) == 1
    stats = result[0]
    assert isinstance(stats, OperationMeasurementStatistics)
    assert stats.operation_id == operation_id
    assert stats.total_requests == number_requests
    assert stats.failed_requests == 0
    assert stats.successful_requests == number_requests
    assert stats.total_results == number_requests * number_entities
    assert stats.successful_results == number_requests * number_entities
    assert stats.failed_results == 0
    assert stats.measured_entities == len(expected_entities)


@requires_sqlite_3_38
def test_operation_measurement_statistics_mixed_valid_invalid(
    random_identifier: Callable[[], str],
    ml_multi_cloud_sample_store: SQLSampleStore,
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    random_ml_multi_cloud_benchmark_performance_measurement_requests: Callable[
        [int, int, MeasurementRequestStateEnum | None, str | None],
        ReplayedMeasurement,
    ],
    valid_ado_project_context: "ProjectContext",
    ml_multi_cloud_operation_configuration: "DiscoveryOperationResourceConfiguration",
) -> None:
    """Test operation_measurement_statistics with mixed valid/invalid results and a failed request.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_requests: Factory fixture that builds random measurement requests for the ml-multi-cloud benchmark.
        valid_ado_project_context: Project context fixture for the test metastore.
        ml_multi_cloud_operation_configuration: Random walk operation configuration fixture for the ml-multi-cloud example.
    """
    from ado.core import OperationResource
    from ado.core.operation.config import DiscoveryOperationEnum
    from ado.core.operation.stats import OperationMeasurementStatistics
    from ado.metastore.sqlstore import SQLResourceStore
    from ado.schema.reference import ExperimentReference

    number_entities = 3
    measurements_per_result = 2
    operation_id = random_identifier()
    sample_store = ml_multi_cloud_sample_store

    sql = SQLResourceStore(project_context=valid_ado_project_context)
    sql.addResourceWithRelationships(
        OperationResource(
            identifier=operation_id,
            config=ml_multi_cloud_operation_configuration,
            operationType=DiscoveryOperationEnum.EXPLORE,
            operatorIdentifier="test-operator",
        ),
        relatedIdentifiers=ml_multi_cloud_operation_configuration.spaces,
    )

    entities = random_ml_multi_cloud_benchmark_performance_entities(number_entities)

    # Request 0 (SUCCESS): entity0=valid, entity1=valid, entity2=invalid — built manually
    # so we can control the per-entity result status (the fixture always produces valid results)
    measurements_req0 = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[1],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[2],
            measurements_per_result=measurements_per_result,
            status=MeasurementResultStateEnum.INVALID,
        ),
    ]
    request0 = ReplayedMeasurement(
        operation_id=operation_id,
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(measurements_req0),
    )
    request_id0 = sample_store.add_measurement_request(request=request0)
    sample_store.add_measurement_results(
        results=measurements_req0,
        skip_relationship_to_request=False,
        request_db_id=request_id0,
    )

    # Request 1 (FAILED): use the fixture — it sets the request status and generates
    # valid results for all entities (valid results on a failed request are fine here;
    # we are testing the request-level failed_requests count, not result validity)
    request1 = random_ml_multi_cloud_benchmark_performance_measurement_requests(
        number_entities=number_entities,
        measurements_per_result=measurements_per_result,
        status=MeasurementRequestStateEnum.FAILED,
        operation_id=operation_id,
    )
    request_id1 = sample_store.add_measurement_request(request=request1)
    sample_store.add_measurement_results(
        results=list(request1.measurements),
        skip_relationship_to_request=False,
        request_db_id=request_id1,
    )

    # The fixture creates its own fresh entities for request1, so the two requests
    # cover different entity sets; collect the full expected distinct set.
    expected_entities = {r.entityIdentifier for r in request0.measurements} | {
        r.entityIdentifier for r in request1.measurements
    }

    result = sample_store.operation_measurement_statistics(operation_ids={operation_id})

    assert len(result) == 1
    stats = result[0]
    assert isinstance(stats, OperationMeasurementStatistics)
    assert stats.operation_id == operation_id
    assert stats.total_requests == 2
    assert stats.failed_requests == 1
    assert stats.successful_requests == 1
    # request0: 3 results (2 valid + 1 invalid); request1: 3 results (all valid)
    assert stats.total_results == number_entities * 2
    assert stats.successful_results == 5  # 2 from req0 + 3 from req1
    assert stats.failed_results == 1  # entity2 from req0 only
    assert stats.measured_entities == len(expected_entities)


@requires_sqlite_3_38
def test_operation_measurement_statistics_counts_intermediate_results_separately(
    store_operation_with_results: Callable[
        [dict[MeasurementResultStateEnum, int]],
        tuple[
            SQLSampleStore,
            str,
            dict[MeasurementResultStateEnum, list[MeasurementResult]],
        ],
    ],
) -> None:
    """Intermediate results are counted apart from successful and failed results.

    Unequal numbers of results per status make a statistic that reads the results
    of another status report a different count.

    Args:
        store_operation_with_results: Fixture storing an operation with a given number of results of each status.
    """
    sample_store, operation_id, _ = store_operation_with_results(
        {
            MeasurementResultStateEnum.VALID: 1,
            MeasurementResultStateEnum.INVALID: 2,
            MeasurementResultStateEnum.INTERMEDIATE: 3,
        }
    )

    (statistics,) = sample_store.operation_measurement_statistics(
        operation_ids={operation_id}
    )

    assert statistics.total_results == 6
    assert statistics.successful_results == 1
    assert statistics.failed_results == 2
    assert statistics.intermediate_results == 3
    assert statistics.measured_entities == 6


@requires_sqlite_3_38
def test_operation_measurement_statistics_measured_entities_distinct(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test that measured_entities counts distinct entities across all results.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    from ado.core.operation.stats import OperationMeasurementStatistics

    # Use more requests than entities so the same entities appear in multiple requests
    number_entities = 3
    number_requests = 5
    measurements_per_result = 2
    operation_id = random_identifier()

    sample_store, requests, _request_ids = (
        simulate_ml_multi_cloud_random_walk_operation(
            number_entities=number_entities,
            number_requests=number_requests,
            measurements_per_result=measurements_per_result,
            operation_id=operation_id,
        )
    )

    expected_entities = {
        result.entityIdentifier
        for request in requests
        for result in request.measurements
    }

    result = sample_store.operation_measurement_statistics(operation_ids={operation_id})

    assert len(result) == 1
    stats = result[0]
    assert isinstance(stats, OperationMeasurementStatistics)
    assert stats.operation_id == operation_id
    # measured_entities is DISTINCT — repeated entities across requests count once
    assert stats.measured_entities == len(expected_entities)
    # total_results counts every result row, including repeats
    assert stats.total_results == number_requests * number_entities
    assert stats.total_results >= stats.measured_entities


@requires_sqlite_3_38
def test_operation_measurement_statistics_multiple_ids(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test operation_measurement_statistics with two operation IDs returns two stats objects.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    from ado.core.operation.stats import OperationMeasurementStatistics

    operation_id_a = random_identifier()
    operation_id_b = random_identifier()

    number_entities = 3
    number_requests_a = 2
    number_requests_b = 4
    measurements_per_result = 2

    sample_store, _requests_a, _ids_a = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests_a,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_a,
    )
    _sample_store, _requests_b, _ids_b = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests_b,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_b,
    )

    result = sample_store.operation_measurement_statistics(
        operation_ids={operation_id_a, operation_id_b}
    )

    assert len(result) == 2
    stats_by_id = {s.operation_id: s for s in result}

    assert operation_id_a in stats_by_id
    assert operation_id_b in stats_by_id

    for stats in result:
        assert isinstance(stats, OperationMeasurementStatistics)

    assert stats_by_id[operation_id_a].total_requests == number_requests_a
    assert stats_by_id[operation_id_b].total_requests == number_requests_b
    assert (
        stats_by_id[operation_id_a].total_results == number_requests_a * number_entities
    )
    assert (
        stats_by_id[operation_id_b].total_results == number_requests_b * number_entities
    )


@requires_sqlite_3_38
def test_operation_measurement_statistics_no_ids(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test operation_measurement_statistics with operation_ids=None returns all operations.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    from ado.core.operation.stats import OperationMeasurementStatistics

    operation_id_a = random_identifier()
    operation_id_b = random_identifier()

    number_entities = 3
    number_requests = 3
    measurements_per_result = 2

    sample_store, _requests_a, _ids_a = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_a,
    )
    _sample_store, _requests_b, _ids_b = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=number_requests,
        measurements_per_result=measurements_per_result,
        operation_id=operation_id_b,
    )

    result = sample_store.operation_measurement_statistics(operation_ids=None)

    returned_ids = {s.operation_id for s in result}
    assert operation_id_a in returned_ids
    assert operation_id_b in returned_ids

    for stats in result:
        assert isinstance(stats, OperationMeasurementStatistics)
        assert stats.total_requests == number_requests
        assert stats.total_results == number_requests * number_entities


@requires_sqlite_3_38
def test_operation_measurement_statistics_empty_set(
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Test that operation_measurement_statistics raises ValueError for an empty set.

    Args:
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    import pytest

    sample_store, _requests, _ids = simulate_ml_multi_cloud_random_walk_operation()

    with pytest.raises(
        ValueError, match="operation_ids must be a non-empty set or None"
    ):
        sample_store.operation_measurement_statistics(operation_ids=set())


# ---------------------------------------------------------------------------
# entities_with_valid_measurements
# ---------------------------------------------------------------------------


def test_entities_with_valid_measurements_empty_input(
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Empty input returns an empty set without a DB round-trip.

    Args:
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    sample_store, _requests, _ids = simulate_ml_multi_cloud_random_walk_operation()

    result = sample_store.entities_with_valid_measurements(set())

    assert result == set()


def test_entities_with_valid_measurements_all_valid(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """All entities with valid results → full input set returned.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    operation_id = random_identifier()
    number_entities = 3

    sample_store, requests, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=1,
        operation_id=operation_id,
    )

    entity_ids = {r.entityIdentifier for req in requests for r in req.measurements}

    result = sample_store.entities_with_valid_measurements(entity_ids)

    assert result == entity_ids


def test_entities_with_valid_measurements_none_valid(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """No valid results → empty set returned (uses a fresh isolated store).

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(2)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    results = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=e,
            measurements_per_result=1,
            status=MeasurementResultStateEnum.INVALID,
        )
        for e in entities
    ]
    request = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(results),
    )
    req_id = sample_store.add_measurement_request(request=request)
    sample_store.add_measurement_results(
        results=results,
        skip_relationship_to_request=False,
        request_db_id=req_id,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.entities_with_valid_measurements(entity_ids)

    assert result == set()


def test_entities_with_valid_measurements_mixed(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Mixed valid/invalid results → only entities with a valid result returned (fresh store).

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(3)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    # entity 0 → valid, entity 1 → invalid, entity 2 → valid
    results = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[1],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.INVALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[2],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.VALID,
        ),
    ]
    request = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(results),
    )
    req_id = sample_store.add_measurement_request(request=request)
    sample_store.add_measurement_results(
        results=results,
        skip_relationship_to_request=False,
        request_db_id=req_id,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.entities_with_valid_measurements(entity_ids)

    expected = {entities[0].identifier, entities[2].identifier}
    assert result == expected


# ---------------------------------------------------------------------------
# experiment_references_by_entity
# ---------------------------------------------------------------------------


def test_entities_with_valid_measurements_excludes_intermediate_results(
    sample_store_with_each_result_type: tuple[
        SQLSampleStore, MeasurementResult, MeasurementResult, MeasurementResult
    ],
) -> None:
    """Only the entity with a valid result is returned.

    Args:
        sample_store_with_each_result_type: Fixture storing one valid, one invalid and one intermediate result in an empty sample store.
    """
    sample_store, valid_result, invalid_result, intermediate_result = (
        sample_store_with_each_result_type
    )

    assert sample_store.entities_with_valid_measurements(
        {
            valid_result.entityIdentifier,
            invalid_result.entityIdentifier,
            intermediate_result.entityIdentifier,
        }
    ) == {valid_result.entityIdentifier}


def test_experiment_references_by_entity_empty_input(
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """Empty input returns an empty dict without a DB round-trip.

    Args:
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    sample_store, _requests, _ids = simulate_ml_multi_cloud_random_walk_operation()

    result = sample_store.experiment_references_by_entity(set())

    assert result == {}


def test_experiment_references_by_entity_all_valid(
    random_identifier: Callable[[], str],
    simulate_ml_multi_cloud_random_walk_operation: Callable[
        [int, int, int, str | None],
        tuple[SQLSampleStore, list[MeasurementRequest], list[str]],
    ],
) -> None:
    """All entities with valid results → every entity mapped to its experiment reference.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        simulate_ml_multi_cloud_random_walk_operation: Factory fixture that simulates a random walk operation on the ml-multi-cloud sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.reference import ExperimentReference

    operation_id = random_identifier()
    number_entities = 3

    sample_store, requests, _ = simulate_ml_multi_cloud_random_walk_operation(
        number_entities=number_entities,
        number_requests=1,
        operation_id=operation_id,
    )

    entity_ids = {r.entityIdentifier for req in requests for r in req.measurements}
    expected_exp_ref = ExperimentReference(
        experimentIdentifier="benchmark_performance",
        actuatorIdentifier="replay",
    )

    result = sample_store.experiment_references_by_entity(entity_ids)

    assert set(result.keys()) == entity_ids
    for refs in result.values():
        assert isinstance(refs, ExperimentReferencesByMeasurementValidity)
        assert expected_exp_ref in refs.with_valid_measurements
        assert refs.with_invalid_measurements == set()


def test_experiment_references_by_entity_only_invalid_results(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Entity with only invalid results → present with empty with_valid_measurements.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(2)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    results = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=e,
            measurements_per_result=1,
            status=MeasurementResultStateEnum.INVALID,
        )
        for e in entities
    ]
    request = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(results),
    )
    req_id = sample_store.add_measurement_request(request=request)
    sample_store.add_measurement_results(
        results=results,
        skip_relationship_to_request=False,
        request_db_id=req_id,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.experiment_references_by_entity(entity_ids)

    assert set(result.keys()) == entity_ids
    expected_exp_ref = ExperimentReference(
        experimentIdentifier="benchmark_performance",
        actuatorIdentifier="replay",
    )
    for refs in result.values():
        assert isinstance(refs, ExperimentReferencesByMeasurementValidity)
        assert refs.with_valid_measurements == set()
        assert refs.with_invalid_measurements == {expected_exp_ref}


def test_experiment_references_by_entity_mixed_valid_invalid(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Entity with mixed valid and invalid results for different experiments.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
    from ado.schema.property import AbstractPropertyDescriptor
    from ado.schema.reference import ExperimentReference
    from ado.schema.result import ValidMeasurementResult

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(2)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    exp_ref_a = ExperimentReference(
        experimentIdentifier="experiment_a", actuatorIdentifier="replay"
    )
    exp_ref_b = ExperimentReference(
        experimentIdentifier="experiment_b", actuatorIdentifier="replay"
    )

    # Entity 1: valid for A
    result_e1_valid = ValidMeasurementResult(
        entityIdentifier=entities[0].identifier,
        measurements=[
            ObservedPropertyValue(
                value=1.0,
                property=ObservedProperty(
                    targetProperty=AbstractPropertyDescriptor(
                        identifier="wallClockRuntime"
                    ),
                    experimentReference=exp_ref_a,
                ),
            )
        ],
    )
    request1 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=exp_ref_a,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e1_valid,),
    )
    req_id1 = sample_store.add_measurement_request(request=request1)
    sample_store.add_measurement_results(
        results=[result_e1_valid],
        skip_relationship_to_request=False,
        request_db_id=req_id1,
    )

    # Entity 1: invalid for B
    result_e1_invalid = InvalidMeasurementResult(
        entityIdentifier=entities[0].identifier,
        reason="test failure",
        experimentReference=exp_ref_b,
    )
    request2 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=1,
        experimentReference=exp_ref_b,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e1_invalid,),
    )
    req_id2 = sample_store.add_measurement_request(request=request2)
    sample_store.add_measurement_results(
        results=[result_e1_invalid],
        skip_relationship_to_request=False,
        request_db_id=req_id2,
    )

    # Entity 2: invalid for A
    result_e2_invalid = InvalidMeasurementResult(
        entityIdentifier=entities[1].identifier,
        reason="test failure",
        experimentReference=exp_ref_a,
    )
    request3 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=2,
        experimentReference=exp_ref_a,
        entities=[entities[1]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e2_invalid,),
    )
    req_id3 = sample_store.add_measurement_request(request=request3)
    sample_store.add_measurement_results(
        results=[result_e2_invalid],
        skip_relationship_to_request=False,
        request_db_id=req_id3,
    )

    # Entity 2: valid for B
    result_e2_valid = ValidMeasurementResult(
        entityIdentifier=entities[1].identifier,
        measurements=[
            ObservedPropertyValue(
                value=1.0,
                property=ObservedProperty(
                    targetProperty=AbstractPropertyDescriptor(
                        identifier="wallClockRuntime"
                    ),
                    experimentReference=exp_ref_b,
                ),
            )
        ],
    )
    request4 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=3,
        experimentReference=exp_ref_b,
        entities=[entities[1]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e2_valid,),
    )
    req_id4 = sample_store.add_measurement_request(request=request4)
    sample_store.add_measurement_results(
        results=[result_e2_valid],
        skip_relationship_to_request=False,
        request_db_id=req_id4,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.experiment_references_by_entity(entity_ids)

    assert set(result.keys()) == entity_ids
    # Entity 1: valid A, invalid B
    e1_refs = result[entities[0].identifier]
    assert isinstance(e1_refs, ExperimentReferencesByMeasurementValidity)
    assert e1_refs.with_valid_measurements == {exp_ref_a}
    assert e1_refs.with_invalid_measurements == {exp_ref_b}
    # Entity 2: invalid A, valid B
    e2_refs = result[entities[1].identifier]
    assert isinstance(e2_refs, ExperimentReferencesByMeasurementValidity)
    assert e2_refs.with_valid_measurements == {exp_ref_b}
    assert e2_refs.with_invalid_measurements == {exp_ref_a}


def test_experiment_references_by_entity_separates_intermediate_results(
    sample_store_with_each_result_type: tuple[
        SQLSampleStore, MeasurementResult, MeasurementResult, MeasurementResult
    ],
) -> None:
    """The experiment of an intermediate result is listed only under intermediate measurements.

    Args:
        sample_store_with_each_result_type: Fixture storing one valid, one invalid and one intermediate result in an empty sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity

    sample_store, valid_result, invalid_result, intermediate_result = (
        sample_store_with_each_result_type
    )

    references_by_entity = sample_store.experiment_references_by_entity(
        {
            valid_result.entityIdentifier,
            invalid_result.entityIdentifier,
            intermediate_result.entityIdentifier,
        }
    )

    assert references_by_entity == {
        valid_result.entityIdentifier: ExperimentReferencesByMeasurementValidity(
            with_valid_measurements={valid_result.experimentReference}
        ),
        invalid_result.entityIdentifier: ExperimentReferencesByMeasurementValidity(
            with_invalid_measurements={invalid_result.experimentReference}
        ),
        intermediate_result.entityIdentifier: ExperimentReferencesByMeasurementValidity(
            with_intermediate_measurements={intermediate_result.experimentReference}
        ),
    }


def test_experiment_references_by_entity_same_experiment_invalid_then_valid(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Same experiment invalid then valid → ref in both fields.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(1)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    exp_ref = ExperimentReference(
        experimentIdentifier="benchmark_performance", actuatorIdentifier="replay"
    )

    # First add invalid result
    invalid_result = InvalidMeasurementResult(
        entityIdentifier=entities[0].identifier,
        reason="first attempt failed",
        experimentReference=exp_ref,
    )
    request1 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=exp_ref,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(invalid_result,),
    )
    req_id1 = sample_store.add_measurement_request(request=request1)
    sample_store.add_measurement_results(
        results=[invalid_result],
        skip_relationship_to_request=False,
        request_db_id=req_id1,
    )

    # Then add valid result for same experiment
    valid_result = random_ml_multi_cloud_benchmark_performance_measurement_results(
        entity=entities[0],
        measurements_per_result=1,
        status=MeasurementResultStateEnum.VALID,
    )
    request2 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=1,
        experimentReference=exp_ref,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(valid_result,),
    )
    req_id2 = sample_store.add_measurement_request(request=request2)
    sample_store.add_measurement_results(
        results=[valid_result],
        skip_relationship_to_request=False,
        request_db_id=req_id2,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.experiment_references_by_entity(entity_ids)

    assert set(result.keys()) == entity_ids
    refs = result[entities[0].identifier]
    assert isinstance(refs, ExperimentReferencesByMeasurementValidity)
    assert refs.with_valid_measurements == {exp_ref}
    assert refs.with_invalid_measurements == {exp_ref}


def test_experiment_references_by_entity_unknown_entity_omitted(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Entity present in store but with no results is omitted from output dict.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(2)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    # Add valid result for only the first entity
    results = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.VALID,
        )
    ]
    exp_ref = ExperimentReference(
        experimentIdentifier="benchmark_performance", actuatorIdentifier="replay"
    )
    request = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=exp_ref,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(results),
    )
    req_id = sample_store.add_measurement_request(request=request)
    sample_store.add_measurement_results(
        results=results,
        skip_relationship_to_request=False,
        request_db_id=req_id,
    )

    # Query for both entities
    entity_ids = {e.identifier for e in entities}
    result = sample_store.experiment_references_by_entity(entity_ids)

    # Only the entity with results should be present
    assert set(result.keys()) == {entities[0].identifier}
    refs = result[entities[0].identifier]
    assert isinstance(refs, ExperimentReferencesByMeasurementValidity)
    assert refs.with_valid_measurements == {exp_ref}
    assert refs.with_invalid_measurements == set()


def test_experiment_references_by_entity_model_lifecycle(
    random_identifier: Callable[[], str],
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """Test model lifecycle: create -> dump -> create from dump.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    from ado.core.samplestore.base import ExperimentReferencesByMeasurementValidity
    from ado.schema.reference import ExperimentReference

    sample_store = random_sql_sample_store()
    entities = random_ml_multi_cloud_benchmark_performance_entities(2)
    for e in entities:
        e.measurement_results = []
    add_entities_to_sample_store(sample_store, entities)

    exp_ref_a = ExperimentReference(
        experimentIdentifier="experiment_a", actuatorIdentifier="replay"
    )
    exp_ref_b = ExperimentReference(
        experimentIdentifier="experiment_b", actuatorIdentifier="replay"
    )

    # Entity 1: valid for A
    result_e1 = random_ml_multi_cloud_benchmark_performance_measurement_results(
        entity=entities[0],
        measurements_per_result=1,
        status=MeasurementResultStateEnum.VALID,
    )
    request1 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=0,
        experimentReference=exp_ref_a,
        entities=[entities[0]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e1,),
    )
    req_id1 = sample_store.add_measurement_request(request=request1)
    sample_store.add_measurement_results(
        results=[result_e1],
        skip_relationship_to_request=False,
        request_db_id=req_id1,
    )

    # Entity 2: invalid for B
    result_e2 = InvalidMeasurementResult(
        entityIdentifier=entities[1].identifier,
        reason="test failure",
        experimentReference=exp_ref_b,
    )
    request2 = ReplayedMeasurement(
        operation_id=random_identifier(),
        requestIndex=1,
        experimentReference=exp_ref_b,
        entities=[entities[1]],
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=(result_e2,),
    )
    req_id2 = sample_store.add_measurement_request(request=request2)
    sample_store.add_measurement_results(
        results=[result_e2],
        skip_relationship_to_request=False,
        request_db_id=req_id2,
    )

    entity_ids = {e.identifier for e in entities}
    result = sample_store.experiment_references_by_entity(entity_ids)

    # Test model lifecycle for each entity's result
    for refs in result.values():
        # Dump to JSON-compatible dict (sets become lists)
        dumped = refs.model_dump(mode="json")
        # Re-create from dump
        recreated = ExperimentReferencesByMeasurementValidity.model_validate(dumped)
        assert recreated == refs

    # Also test empty instance lifecycle
    empty_refs = ExperimentReferencesByMeasurementValidity()
    dumped_empty = empty_refs.model_dump(mode="json")
    recreated_empty = ExperimentReferencesByMeasurementValidity.model_validate(
        dumped_empty
    )
    assert recreated_empty == empty_refs
    assert recreated_empty.with_valid_measurements == set()
    assert recreated_empty.with_invalid_measurements == set()


@requires_sqlite_3_38
def test_measurement_results_count_for_operation_with_status_filter(
    random_identifier: Callable[[], str],
    ml_multi_cloud_sample_store: SQLSampleStore,
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_operation_configuration: "DiscoveryOperationResourceConfiguration",
) -> None:
    """measurement_results_count_for_operation counts only the results of the filtered status.

    The operation holds 2 valid, 1 invalid and 3 intermediate results. The unequal
    counts make a filter that reads the results of another status report a different
    count.

    Args:
        random_identifier: Factory fixture that returns a random identifier.
        ml_multi_cloud_sample_store: Sample store fixture for the ml-multi-cloud example.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
        valid_ado_project_context: Project context fixture for the test metastore.
        ml_multi_cloud_operation_configuration: Random walk operation configuration fixture for the ml-multi-cloud example.
    """
    from ado.core import OperationResource
    from ado.core.operation.config import DiscoveryOperationEnum
    from ado.metastore.sqlstore import SQLResourceStore
    from ado.schema.reference import ExperimentReference

    operation_id = random_identifier()
    sample_store = ml_multi_cloud_sample_store

    sql = SQLResourceStore(project_context=valid_ado_project_context)
    sql.addResourceWithRelationships(
        OperationResource(
            identifier=operation_id,
            config=ml_multi_cloud_operation_configuration,
            operationType=DiscoveryOperationEnum.EXPLORE,
            operatorIdentifier="test-operator",
        ),
        relatedIdentifiers=ml_multi_cloud_operation_configuration.spaces,
    )

    entities = random_ml_multi_cloud_benchmark_performance_entities(6)

    # 2 valid results, 1 invalid result, 3 intermediate results
    measurements = [
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[0],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[1],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.VALID,
        ),
        random_ml_multi_cloud_benchmark_performance_measurement_results(
            entity=entities[2],
            measurements_per_result=1,
            status=MeasurementResultStateEnum.INVALID,
        ),
        *(
            random_ml_multi_cloud_benchmark_performance_measurement_results(
                entity=entity,
                measurements_per_result=1,
                status=MeasurementResultStateEnum.INTERMEDIATE,
            )
            for entity in entities[3:]
        ),
    ]

    request = ReplayedMeasurement(
        operation_id=operation_id,
        requestIndex=0,
        experimentReference=ExperimentReference(
            experimentIdentifier="benchmark_performance",
            actuatorIdentifier="replay",
        ),
        entities=entities,
        requestid=random_identifier(),
        status=MeasurementRequestStateEnum.SUCCESS,
        measurements=tuple(measurements),
    )
    req_id = sample_store.add_measurement_request(request=request)
    sample_store.add_measurement_results(
        results=measurements,
        skip_relationship_to_request=False,
        request_db_id=req_id,
    )

    total = sample_store.measurement_results_count_for_operation(
        operation_id=operation_id
    )
    valid = sample_store.measurement_results_count_for_operation(
        operation_id=operation_id, status_filter=MeasurementResultStateEnum.VALID
    )
    invalid = sample_store.measurement_results_count_for_operation(
        operation_id=operation_id, status_filter=MeasurementResultStateEnum.INVALID
    )
    intermediate = sample_store.measurement_results_count_for_operation(
        operation_id=operation_id,
        status_filter=MeasurementResultStateEnum.INTERMEDIATE,
    )

    assert total == 6
    assert valid == 2
    assert invalid == 1
    assert intermediate == 3
