# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's checks before sampling and its publication of the completed table."""

from collections.abc import Callable
from typing import Literal

import pytest
from active_learning.flora import operator
from active_learning.flora.parameters import FLORAOperatorParameters
from active_learning.pkh.data import validate_target_output

from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.operation import OperationOutput
from ado.core.operation.resource import (
    OperationExitStateEnum,
    OperationResourceStatus,
)
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import ConstitutiveProperty


@pytest.mark.parametrize(
    ("domain", "settings", "match"),
    [
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
            ),
            {},
            "finite domain",
            id="unbounded-space",
        ),
        pytest.param(
            PropertyDomain(values=list(range(6))),
            {},
            r"FLORA requires at least 4 target labels.*at most 2",
            id="small-budget",
        ),
        pytest.param(
            PropertyDomain(values=list(range(6))),
            {
                "numberEntities": 3,
                "finalPredictor": "autogluon",
                "autoGluon": {"hyperparameters": {"KNN": {"n_neighbors": 5}}},
            },
            "n_neighbors=5 exceeds",
            id="knn-neighbors",
        ),
    ],
)
def test_flora_rejects_spaces_and_budgets_before_sampling(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
    domain: PropertyDomain,
    settings: dict[str, object],
    match: str,
) -> None:
    """Fail before any measurement when FLORA cannot sample or predict the space.

    One stored label counts toward the labels available to the final predictor.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
        domain: Domain of the single input property.
        settings: FLORA parameters that override the one-entity budget.
        match: Fragment of the expected error message.
    """
    space = make_flora_space(
        [ConstitutiveProperty(identifier="x", propertyDomain=domain)]
    )
    if domain.values:
        record_flora_measurement(
            space,
            space.entitySpace.entity_for_point({"x": 0}),
            "prior-walk",
            space.measurementSpace.observedProperties[0],
            1.0,
        )
    parameters = FLORAOperatorParameters(
        **{"targetOutput": "self", "numberEntities": 1, **settings}
    )
    with pytest.raises(ValueError, match=match):
        operator.flora.__wrapped__(space, parameters=parameters)


@pytest.mark.parametrize(
    ("walk_result", "expected_state", "expected_message"),
    [
        ("fail", OperationExitStateEnum.FAIL, "Child walk finished"),
        ("unmeasured", OperationExitStateEnum.ERROR, "missing measurement results"),
        ("sibling", OperationExitStateEnum.ERROR, "Missing finite target measurement"),
        ("short", OperationExitStateEnum.ERROR, "budget is incomplete"),
    ],
    ids=["sampling-failure", "missing-result", "missing-target", "short-budget"],
)
def test_failures_return_child_operation_and_cause(
    partially_measured_space: DiscoverySpace,
    make_flora_child_random_walk_operation_output: Callable[
        [DiscoverySpace], OperationOutput
    ],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
    walk_result: Literal["fail", "unmeasured", "sibling", "short"],
    expected_state: OperationExitStateEnum,
    expected_message: str,
) -> None:
    """FLORA retains the child walk and reports the stage that failed.

    Args:
        partially_measured_space: Space with four of six entities labelled.
        make_flora_child_random_walk_operation_output: Factory of outputs of the
            RandomWalk operation that FLORA runs as its child.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
        walk_result: Whether the walk failed, lost a submitted result, measured
            only a sibling of the target, or submitted fewer entities than the
            budget while candidates remain.
        expected_state: Exit state FLORA should report.
        expected_message: Fragment of the expected status message.
    """
    space = partially_measured_space
    walk = make_flora_child_random_walk_operation_output(space)
    walk.exitStatus = OperationResourceStatus(
        event="finished",
        exit_state="fail" if walk_result == "fail" else "success",
        message="Child walk finished",
    )
    walk.operation.metadata["entities_submitted"] = 0 if walk_result == "short" else 1
    target, _, sibling = space.measurementSpace.observedProperties
    if walk_result == "sibling":
        entity = space.entitySpace.entity_for_point({"kind": "b", "level": 2})
        record_flora_measurement(space, entity, walk.operation.identifier, sibling, 5.0)

    result = operator._output_after_sampling(
        walk,
        space,
        FLORAOperatorParameters(targetOutput="self", numberEntities=1),
        target,
    )
    assert result.resources == [walk.operation]
    assert result.exitStatus.exit_state == expected_state
    assert expected_message in result.exitStatus.message


def test_publication_completes_the_table_with_the_walks_measurement(
    partially_measured_space: DiscoverySpace,
    make_flora_child_random_walk_operation_output: Callable[
        [DiscoverySpace], OperationOutput
    ],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Publish stored and walk labels as measured and predict the remaining entity.

    Args:
        partially_measured_space: Space with four of six entities labelled.
        make_flora_child_random_walk_operation_output: Factory of outputs of the
            RandomWalk operation that FLORA runs as its child.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
    """
    space = partially_measured_space
    point = space.entitySpace.entity_for_point
    walk = make_flora_child_random_walk_operation_output(space)
    walk.operation.metadata["entities_submitted"] = 1
    target = validate_target_output("self", space)
    record_flora_measurement(
        space, point({"kind": "b", "level": 1}), walk.operation.identifier, target, 3.0
    )

    result = operator._output_after_sampling(
        walk,
        space,
        FLORAOperatorParameters(targetOutput="self", numberEntities=1),
        target,
    )
    assert result.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
    assert result.metadata == {}
    walk_operation, dataset = result.resources
    assert walk_operation == walk.operation
    assert dataset.config.metadata.name == "FLORA predictions"
    assert dataset.config.metadata.labels["predictor"] == "RandomForest_FULL"
    table = (
        dataset.config.tabularData["predictions"]
        .dataframe()
        .set_index("entityIdentifier")
    )
    measured = {
        point({"kind": kind, "level": level}).identifier: value
        for (kind, level), value in [
            (("a", 0), 0.0),
            (("a", 1), 1.0),
            (("a", 2), 2.0),
            (("b", 0), 4.0),
            (("b", 1), 3.0),
        ]
    }
    assert table.loc[~table.is_predicted, "self"].to_dict() == measured
    [predicted] = table.index[table.is_predicted]
    assert predicted == point({"kind": "b", "level": 2}).identifier
    assert (
        min(measured.values()) <= table.loc[predicted, "self"] <= max(measured.values())
    )


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_publication_rejects_nonfinite_predictions(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Reject predictions that overflow AutoGluon's float32 regression output.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
    """
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier="x", propertyDomain=PropertyDomain(values=list(range(5)))
            )
        ]
    )
    target = validate_target_output("self", space)
    sampled = {}
    for coordinate in range(4):
        entity = space.entitySpace.entity_for_point({"x": coordinate})
        record_flora_measurement(space, entity, "flora-walk", target, 10**39)
        sampled[entity.identifier] = 10**39
    parameters = FLORAOperatorParameters(targetOutput="self", numberEntities=4)
    with pytest.raises(ValueError, match="Non-finite predictions"):
        operator._complete_dataset(space, parameters, target, sampled)
