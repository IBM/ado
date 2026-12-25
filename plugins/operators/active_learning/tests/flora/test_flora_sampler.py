# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's leaf gain, tie-breaking, refit schedule and measurement feedback."""

from collections.abc import Callable

import numpy as np
import pytest
from active_learning.flora.parameters import FLORAOperatorParameters
from active_learning.flora.sampler import FLORASampleSelector, FLORASelectionState

from ado.core.discoveryspace.space import DiscoverySpace
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
from ado.schema.domain import PropertyDomain
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import ConstitutiveProperty


def test_selection_maximizes_leaf_gain_across_refits() -> None:
    """Check greedy choices, seeded ties, refits, and the configured sampling forest."""
    features = np.random.default_rng(7).normal(size=(30, 3))
    labels = features.sum(axis=1)
    initial_indices = [0, 3, 7, 9, 12]
    state = FLORASelectionState(
        features,
        initial_measured_indices=initial_indices,
        initial_labels=labels[initial_indices].tolist(),
        params=FLORAOperatorParameters(
            targetOutput="response",
            numberEntities=13,
            nEstimators=8,
            seed=42,
            criterion="absolute_error",
            minSamplesLeaf=1,
            maxFeatures=2,
            nJobs=2,
        ),
    )
    forests = []
    refit_counts = []
    for _ in range(13):
        selected = state.select_next()
        assert selected is not None
        forest = state.forest
        assert forest is not None
        if not forests or forest is not forests[-1]:
            forests.append(forest)
            refit_counts.append(len(state.measured_indices))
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
    assert refit_counts == [5, 8, 12, 17]
    assert (
        forests[-1].get_params().items()
        >= {
            "n_estimators": 8,
            "criterion": "absolute_error",
            "min_samples_leaf": 1,
            "max_features": 2,
            "n_jobs": 2,
        }.items()
    )
    assert len({forest.random_state for forest in forests}) == len(forests)


def test_exact_ties_are_drawn_with_the_seed() -> None:
    """With one tree every candidate ties, so the seeded draw orders the selection."""
    features = np.arange(20, dtype=float).reshape(-1, 1)

    def selection_order(seed: int) -> list[int]:
        """Select every candidate after a one-entity pilot.

        Args:
            seed: The FLORA seed.

        Returns:
            The selected candidate indices, in selection order.
        """
        state = FLORASelectionState(
            features,
            initial_measured_indices=[0],
            initial_labels=[0.0],
            params=FLORAOperatorParameters(
                targetOutput="response",
                numberEntities=19,
                pilotSize=1,
                nEstimators=1,
                seed=seed,
            ),
        )
        selected = []
        while (index := state.select_next()) is not None:
            selected.append(index)
            state.record_measurement(index, float(index))
        return selected

    order = selection_order(3)
    assert sorted(order) == list(range(1, 20))
    assert order != sorted(order)
    assert selection_order(3) == order


@pytest.mark.asyncio
async def test_live_target_changes_the_next_selection(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
    start_discovery_space_manager: Callable[[DiscoverySpace], DiscoverySpaceManager],
) -> None:
    """Use the child walk's newly measured target when fitting the first forest.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
        start_discovery_space_manager: Function starting a Ray manager for a space.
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
        FLORAOperatorParameters(
            targetOutput="self",
            numberEntities=2,
            pilotSize=4,
            seed=0,
            nEstimators=20,
            minSamplesLeaf=1,
            maxFeatures=1.0,
        )
    )
    manager = start_discovery_space_manager(space)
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
    partially_measured_space: DiscoverySpace,
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
    start_discovery_space_manager: Callable[[DiscoverySpace], DiscoverySpaceManager],
) -> None:
    """Score categorical candidates, then require the selected one's target.

    Args:
        partially_measured_space: Space with four of six entities labelled.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.
        start_discovery_space_manager: Function starting a Ray manager for a space.
    """
    space = partially_measured_space
    manager = start_discovery_space_manager(space)
    # The four stored labels fill the pilot, so the forest selects the first entity.
    sampler = FLORASampleSelector(
        FLORAOperatorParameters(targetOutput="self", numberEntities=2, pilotSize=4)
    )
    stream = sampler._entity_stream(manager, "flora-walk")
    [first] = await anext(stream)
    unlabelled = [
        space.entitySpace.entity_for_point({"kind": "b", "level": level}).identifier
        for level in (1, 2)
    ]
    assert first.identifier in unlabelled
    target, _, sibling = space.measurementSpace.observedProperties
    record_flora_measurement(space, first, "flora-walk", sibling, 17)
    record_flora_measurement(space, first, "another-walk", target, 999)
    with pytest.raises(ValueError, match="Missing finite target measurement"):
        await anext(stream)
