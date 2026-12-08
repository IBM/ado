# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's leaf gain, tie-breaking, refit schedule and measurement feedback."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager

import numpy as np
import pytest
import ray
from active_learning.flora.parameters import FLORAParameters
from active_learning.flora.sampler import FLORASampleSelector, FLORASelectionState

from ado.core.discoveryspace.space import DiscoverySpace
from ado.modules.actuators.measurement_queue import MeasurementQueue
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import ConstitutiveProperty


@contextmanager
def _discovery_space_manager(space: DiscoverySpace) -> Iterator[DiscoverySpaceManager]:
    """Start and clean up a Ray discovery space manager and its queue.

    Args:
        space: The space to serve.

    Yields:
        The running discovery space manager.
    """
    with ExitStack() as cleanup:
        queue = MeasurementQueue()
        cleanup.callback(queue.shutdown, force=True)
        manager = DiscoverySpaceManager.remote(space=space, queue=queue)
        cleanup.callback(ray.kill, manager)
        yield manager


def test_selection_maximizes_risk_reduction_across_refits() -> None:
    """Check greedy choices, seeded ties and refits as measurements arrive."""
    features = np.random.default_rng(7).normal(size=(30, 3))
    labels = features.sum(axis=1)
    initial_indices = [0, 3, 7, 9, 12]
    state = FLORASelectionState(
        features,
        initial_measured_indices=initial_indices,
        initial_labels=labels[initial_indices].tolist(),
        params=FLORAParameters(
            targetOutput="response", numberEntities=8, nEstimators=8, seed=42
        ),
    )
    refit_counts = []
    forest = None
    for _ in range(8):
        selected = state.select_next()
        assert selected is not None
        if state.forest is not forest:
            refit_counts.append(len(state.measured_indices))
            forest = state.forest
        assert forest is not None
        prediction_variance = np.var(
            [tree.predict(features) for tree in forest.estimators_], axis=0
        )
        scores = np.zeros(len(features))
        for leaves in forest.apply(features).T:
            for leaf in np.unique(leaves):
                members = leaves == leaf
                measured_count = members[state.measured_indices].sum()
                leaf_size = members.sum()
                entities_per_label = leaf_size / measured_count
                after_one_more_label = leaf_size / (measured_count + 1)
                weight = prediction_variance[members].mean() / len(features)
                scores[members] += weight * (
                    entities_per_label - after_one_more_label + 1
                )
        scores[state.measured_indices] = -np.inf
        assert scores[selected] == pytest.approx(scores.max())
        state.record_measurement(selected, labels[selected])
    assert refit_counts == [5, 8, 12]
    # The first two active choices each have three equally scoring candidates.
    active_choices = state.measured_indices[len(initial_indices) :]
    assert active_choices[:2] == [14, 29]


@pytest.mark.parametrize(
    ("domain", "expected"),
    [
        pytest.param(PropertyDomain(values=[1, 2]), True, id="finite"),
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
            ),
            False,
            id="unbounded",
        ),
    ],
)
def test_sampler_compatibility_with_remote_space(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    domain: PropertyDomain,
    expected: bool,
) -> None:
    """Accept finite grids and reject unbounded domains through the remote API.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        domain: Domain of the single property.
        expected: Whether the space is compatible.
    """
    space = make_flora_space(
        [ConstitutiveProperty(identifier="temperature", propertyDomain=domain)]
    )
    with _discovery_space_manager(space) as manager:
        assert (
            FLORASampleSelector.samplerCompatibleWithDiscoverySpaceRemote(manager)
            is expected
        )


@pytest.mark.asyncio
async def test_live_target_changes_the_next_selection(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Use the child walk's newly measured target when fitting the first forest.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
    """
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier=name, propertyDomain=PropertyDomain(values=list(range(4)))
            )
            for name in ("x", "y")
        ]
    )
    target = space.measurementSpace.observedProperties[0]
    for (x_coordinate, y_coordinate), value in [((0, 0), 1), ((0, 3), 5), ((2, 3), 9)]:
        entity = space.entitySpace.entity_for_point(
            {"x": x_coordinate, "y": y_coordinate}
        )
        record_flora_measurement(space, entity, "prior-walk", target, value)

    sampler = FLORASampleSelector(
        FLORAParameters(
            targetOutput="self",
            numberEntities=2,
            pilotSize=4,
            seed=0,
            nEstimators=20,
            minSamplesLeaf=1,
            maxFeatures=1.0,
        )
    )
    with _discovery_space_manager(space) as manager:
        low_stream = sampler._entity_stream(manager, "low-walk")
        high_stream = sampler._entity_stream(manager, "high-walk")
        [low_pilot] = await anext(low_stream)
        [high_pilot] = await anext(high_stream)
        assert low_pilot.identifier == high_pilot.identifier
        record_flora_measurement(space, low_pilot, "low-walk", target, 0)
        record_flora_measurement(space, high_pilot, "high-walk", target, 2000)
        [low_choice] = await anext(low_stream)
        [high_choice] = await anext(high_stream)
        assert low_choice.identifier != high_choice.identifier


@pytest.mark.asyncio
async def test_sampler_requires_current_target_before_another_selection(
    categorical_space: DiscoverySpace,
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Require the selected point's target from the active walk.

    Args:
        categorical_space: Space with four of six entities labelled.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
    """
    with _discovery_space_manager(categorical_space) as manager:
        sampler = FLORASampleSelector(
            FLORAParameters(targetOutput="self", numberEntities=2, pilotSize=5)
        )
        stream = sampler._entity_stream(manager, "flora-walk")
        [first] = await anext(stream)
        target, _, sibling = categorical_space.measurementSpace.observedProperties
        record_flora_measurement(categorical_space, first, "flora-walk", sibling, 17)
        record_flora_measurement(categorical_space, first, "another-walk", target, 999)
        with pytest.raises(ValueError, match="Missing finite target measurement"):
            await anext(stream)


@pytest.mark.asyncio
async def test_sampler_stops_when_every_candidate_is_measured(
    categorical_space: DiscoverySpace,
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Yield nothing when the whole pool already has labels.

    Args:
        categorical_space: Space with four of six entities labelled.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
    """
    target = categorical_space.measurementSpace.observedProperties[0]
    for point in ({"kind": "b", "level": 1}, {"kind": "b", "level": 2}):
        entity = categorical_space.entitySpace.entity_for_point(point)
        record_flora_measurement(categorical_space, entity, "prior-walk", target, 3.0)
    with _discovery_space_manager(categorical_space) as manager:
        sampler = FLORASampleSelector(
            FLORAParameters(targetOutput="self", numberEntities=1)
        )
        assert [batch async for batch in sampler._entity_stream(manager, "walk")] == []


def test_sampler_rejects_batches_and_the_local_iterator(
    categorical_space: DiscoverySpace,
) -> None:
    """Only single-entity remote iteration supports measurement feedback.

    Args:
        categorical_space: A finite discovery space.
    """
    sampler = FLORASampleSelector(
        FLORAParameters(targetOutput="self", numberEntities=1)
    )
    with pytest.raises(NotImplementedError, match="remoteEntityIterator"):
        sampler.entityIterator(categorical_space)
    assert sampler.parameters_model() is FLORAParameters
