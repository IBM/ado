# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Regression tests for PKH measurement and completed dataset publication."""

import sys
from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest
from active_learning.pkh import operator
from active_learning.pkh.data import (
    candidate_coordinates,
    candidate_entities,
    feature_frame,
    validate_target_output,
)
from active_learning.pkh.parameters import PKHOperatorParameters
from active_learning.pkh.sampler import PKHState

from ado.core.datacontainer.resource import DataContainerResource
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.operation import OperationOutput
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResource,
    OperationResourceStatus,
)
from ado.schema.domain import PropertyDomain
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import ConstitutiveProperty


@pytest.mark.parametrize(
    ("walk_state", "expected_state", "expected_message"),
    [
        ("fail", OperationExitStateEnum.FAIL, "Child walk finished"),
        ("success", OperationExitStateEnum.ERROR, "budget is incomplete"),
    ],
    ids=["sampling-failure", "publication-failure"],
)
def test_failures_return_child_operation_and_cause(
    categorical_space: DiscoverySpace,
    child_walk: OperationOutput,
    walk_state: str,
    expected_state: OperationExitStateEnum,
    expected_message: str,
) -> None:
    """PKH retains the child and reports the stage that failed.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
        child_walk: RandomWalk output associated with the categorical space.
        walk_state: Final state of the child walk.
        expected_state: Exit state PKH should report.
        expected_message: Fragment of the expected status message.
    """
    child_walk.exitStatus = OperationResourceStatus(
        event="finished", exit_state=walk_state, message="Child walk finished"
    )
    parameters = PKHOperatorParameters(targetOutput="self", numberEntities=1)
    target = validate_target_output(parameters.targetOutput, categorical_space)
    result = operator._output_after_sampling(
        child_walk, categorical_space, parameters, target
    )
    assert result.resources == [child_walk.operation]
    assert result.exitStatus.exit_state == expected_state
    assert expected_message in result.exitStatus.message


@pytest.mark.parametrize("child_result", ["missing", "sibling", "target"])
def test_publication_uses_the_child_walks_measurement(
    categorical_space: DiscoverySpace,
    child_walk: OperationOutput,
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
    child_result: Literal["missing", "sibling", "target"],
) -> None:
    """Check that a concurrent measurement cannot supply or replace the child's target.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
        child_walk: RandomWalk output associated with the categorical space.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
        child_result: Whether the walk's own target is missing, or only a sibling or the
            target is present.
    """
    child_walk.operation.metadata["entities_submitted"] = 1
    entity = categorical_space.entitySpace.entity_for_point({"code": None})
    target, _, sibling = categorical_space.measurementSpace.observedProperties
    record_pkh_measurement(categorical_space, entity, "another-walk", target, 999)
    if child_result != "missing":
        record_pkh_measurement(
            categorical_space,
            entity,
            child_walk.operation.identifier,
            target if child_result == "target" else sibling,
            17,
        )

    result = operator._output_after_sampling(
        child_walk,
        categorical_space,
        PKHOperatorParameters(targetOutput="self", numberEntities=1),
        target,
    )
    assert result.resources[0] == child_walk.operation
    if child_result == "target":
        assert result.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
        assert result.metadata == {"pkhMmdSquared": 0.0}
        table = result.resources[1].config.tabularData["predictions"].data
        row = table["entityIdentifier"].index(entity.identifier)
        assert table["self"][row] == 17
        assert table["is_predicted"][row] is False
    else:
        assert result.exitStatus.exit_state == OperationExitStateEnum.ERROR
        expected = (
            "missing measurement results"
            if child_result == "missing"
            else "Missing finite target measurement"
        )
        assert expected in result.exitStatus.message
        assert result.resources == [child_walk.operation]


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="AutoGluon requires Python < 3.14"
)
def test_publication_matches_predictions_to_unmeasured_entities(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
) -> None:
    """Publish aligned predictions, predictor labels, and the forest discrepancy.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
    """
    coordinates = [0, 1, 2, 3, 100, 101, 102]
    observations = {0: 10, 2: 10, 100: 90, 102: 90}
    space = make_pkh_space(
        [
            ConstitutiveProperty(
                identifier="x",
                propertyDomain=PropertyDomain(values=coordinates),
            )
        ]
    )
    target = validate_target_output("self", space)
    point = space.entitySpace.entity_for_point
    sampled = {}
    for coordinate, value in observations.items():
        entity = point({"x": coordinate})
        record_pkh_measurement(space, entity, "pkh-walk", target, value)
        sampled[entity.identifier] = value

    parameters = PKHOperatorParameters(
        targetOutput="self",
        numberEntities=4,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"KNN": {"n_neighbors": 1}}},
    )
    dataset, mmd_squared = operator._complete_dataset(
        space, parameters, target, sampled
    )
    state = PKHState(
        np.array(coordinates).reshape(-1, 1),
        initial_measured_indices=[
            coordinates.index(coordinate) for coordinate in observations
        ],
        initial_labels=list(observations.values()),
        params=parameters,
    )
    state.fit_forest_and_histograms()
    assert mmd_squared == pytest.approx(state.mmd_squared())
    assert dataset.config.metadata.labels == {
        "predictor": "KNeighbors_FULL",
        "predictorTrainingRows": "4",
    }
    table = (
        dataset.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier")
    )
    assert table.loc[table.is_predicted, "self"].to_dict() == pytest.approx(
        {
            point({"x": 1}).identifier: 10,
            point({"x": 3}).identifier: 10,
            point({"x": 101}).identifier: 90,
        }
    )


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="AutoGluon requires Python < 3.14"
)
@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_publication_rejects_nonfinite_predictions(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
) -> None:
    """Reject predictions that overflow AutoGluon's float32 regression output.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
    """
    prop = ConstitutiveProperty(
        identifier="x", propertyDomain=PropertyDomain(values=list(range(5)))
    )
    space = make_pkh_space([prop])
    target = validate_target_output("self", space)
    sampled = {}
    for coordinate in range(4):
        entity = space.entitySpace.entity_for_point({"x": coordinate})
        record_pkh_measurement(space, entity, "pkh-walk", target, 10**39)
        sampled[entity.identifier] = 10**39
    parameters = PKHOperatorParameters(targetOutput="self", numberEntities=4)
    with pytest.raises(ValueError, match="Non-finite predictions"):
        operator._complete_dataset(space, parameters, target, sampled)


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="AutoGluon requires Python < 3.14"
)
def test_published_mixed_coordinates_and_targets(
    categorical_space: DiscoverySpace,
) -> None:
    """Keep distinct model inputs and exact observations alongside a prediction.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    candidates = candidate_entities(categorical_space)
    frame = feature_frame(categorical_space, candidate_coordinates(candidates))
    assert frame["code"][0] != frame["code"][1]
    target = validate_target_output("self", categorical_space)
    parameters = PKHOperatorParameters(
        targetOutput="self", numberEntities=1, nEstimators=3
    )
    sampled = {candidates[1].identifier: 2**53 + 1}
    dataset, _ = operator._complete_dataset(
        categorical_space, parameters, target, sampled
    )
    stored = DataContainerResource.model_validate_json(dataset.model_dump_json())
    rows = stored.config.tabularData["predictions"].data
    binary_code = {"valueType": "BLOB_VALUE_TYPE", "value": "Y29kZQ=="}
    assert rows["code"] == [1, "1", binary_code, 2**53 + 1, None]
    assert rows["self"][:4] == [0, 2**53 + 1, 2, 3]
    assert rows["is_predicted"] == [False, False, False, False, True]


def test_prediction_budget_counts_only_the_selected_target(
    categorical_space: DiscoverySpace,
) -> None:
    """Exclude the identically named target from another actuator at both stages.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    parameters = PKHOperatorParameters(
        targetOutput="selected-selected-self", numberEntities=1
    )
    with pytest.raises(ValueError, match=r"at least 4.*at most 2"):
        operator.pkh.__wrapped__(categorical_space, parameters=parameters)

    target = validate_target_output(parameters.targetOutput, categorical_space)
    other_lab = categorical_space.entitySpace.entity_for_point({"code": None})
    with pytest.raises(ValueError, match="Missing finite target measurements"):
        operator._complete_dataset(
            categorical_space, parameters, target, {other_lab.identifier: None}
        )


@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="AutoGluon requires Python < 3.14"
)
def test_publication_reports_the_forest_discrepancy_in_metadata(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
) -> None:
    """Publish the sample's MMD² of a partly measured pool as operation metadata.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
    """
    coordinates = [0, 1, 2, 3, 100, 101, 102]
    observations = {0: 10, 2: 10, 100: 90, 102: 90}
    space = make_pkh_space(
        [
            ConstitutiveProperty(
                identifier="x", propertyDomain=PropertyDomain(values=coordinates)
            )
        ]
    )
    target = validate_target_output("self", space)
    walk = OperationOutput(
        operation=OperationResource(
            operationType="explore",
            operatorIdentifier="random_walk",
            config={
                "inputs": {"discoverySpace": space.reference},
                "operation": {
                    "module": {
                        "operatorName": "random_walk",
                        "operationType": "explore",
                    },
                },
            },
        )
    )
    walk.operation.metadata["entities_submitted"] = len(observations)
    for coordinate, value in observations.items():
        entity = space.entitySpace.entity_for_point({"x": coordinate})
        record_pkh_measurement(space, entity, walk.operation.identifier, target, value)

    parameters = PKHOperatorParameters(
        targetOutput="self",
        numberEntities=len(observations),
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"KNN": {"n_neighbors": 1}}},
    )
    state = PKHState(
        np.array(coordinates).reshape(-1, 1),
        initial_measured_indices=[
            coordinates.index(coordinate) for coordinate in observations
        ],
        initial_labels=list(observations.values()),
        params=parameters,
    )
    state.fit_forest_and_histograms()
    result = operator._output_after_sampling(walk, space, parameters, target)
    assert result.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
    assert result.metadata["pkhMmdSquared"] > 0
    assert result.metadata["pkhMmdSquared"] == pytest.approx(state.mmd_squared())
