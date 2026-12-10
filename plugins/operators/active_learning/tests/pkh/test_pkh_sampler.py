# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""PKH herding scores, refitting, and measurement feedback."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager

import numpy as np
import pytest
import ray
from active_learning.pkh.parameters import PKHOperatorParameters
from active_learning.pkh.sampler import PKHSampleSelector, PKHState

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


def test_herding_and_mmd_match_forest_proximity_kernel() -> None:
    """Fill the pilot shortfall and check herding and MMD across refits."""
    features = np.random.default_rng(7).normal(size=(12, 3))
    labels = features.sum(axis=1)
    initial = [0, 3, 7]
    state = PKHState(
        features,
        initial_measured_indices=initial,
        initial_labels=labels[initial].tolist(),
        params=PKHOperatorParameters(
            targetOutput="response",
            numberEntities=5,
            pilotSize=6,
            nEstimators=8,
            epochLength=2,
            seed=2**32 - 1,
            criterion="absolute_error",
            minSamplesLeaf=1,
            maxFeatures=1.0,
            nJobs=2,
        ),
    )
    # A measurement arriving before the first selection counts toward the pilot.
    state.record_measurement(9, labels[9])
    for _ in range(2):
        chosen = state.select_next()
        assert chosen is not None
        assert chosen not in state.measured_indices
        assert state.forest is None
        state.record_measurement(chosen, labels[chosen])

    forests = []
    measured_at_fit = []
    for _ in range(3):
        measured_count = len(state.measured_indices)
        chosen = state.select_next()
        forest = state.forest
        assert forest is not None
        if not forests or forest is not forests[-1]:
            measured_at_fit.append(measured_count)
        forests.append(forest)
        assert (
            forest.get_params().items()
            >= {
                "n_estimators": 8,
                "criterion": "absolute_error",
                "min_samples_leaf": 1,
                "max_features": 1.0,
                "n_jobs": 2,
            }.items()
        )
        leaves = forest.apply(features)
        kernel = (leaves[:, None, :] == leaves[None, :, :]).mean(axis=2)
        measured = state.measured_indices
        scores = kernel.mean(axis=1) - kernel[:, measured].mean(axis=1)
        scores[measured] = -np.inf
        assert chosen is not None
        assert scores[chosen] == pytest.approx(scores.max())
        sample_kernel = kernel[np.ix_(measured, measured)]
        expected_mmd_squared = (
            kernel.mean() - 2 * kernel[measured].mean() + sample_kernel.mean()
        )
        assert state.mmd_squared() == pytest.approx(expected_mmd_squared)
        state.record_measurement(chosen, labels[chosen])
    assert forests[0] is forests[1]
    assert forests[1] is not forests[2]
    # Each refit is seeded from the number of labels it was fitted on.
    assert [forest.random_state for forest in (forests[0], forests[2])] == [
        (2**32 - 1 + count) % 2**32 for count in measured_at_fit
    ]
    assert forests[0].random_state != forests[2].random_state


def test_one_label_pilot_draws_a_second_candidate_before_herding() -> None:
    """Use a seeded draw while the sampling forest still needs a second label."""
    first, repeat, different_seed = [
        PKHState(
            np.arange(9).reshape(-1, 1),
            initial_measured_indices=[0],
            initial_labels=[1.0],
            params=PKHOperatorParameters(
                targetOutput="response", numberEntities=3, pilotSize=1, seed=seed
            ),
        ).select_next()
        for seed in (42, 42, 2)
    ]
    assert first in range(1, 9)
    assert repeat == first
    assert different_seed in range(1, 9)
    assert different_seed != first


def test_oversized_pilot_selects_each_candidate_once() -> None:
    """Exhaust the pool when the pilot exceeds the candidate count."""
    state = PKHState(
        np.arange(10).reshape(-1, 1),
        initial_measured_indices=[],
        initial_labels=[],
        params=PKHOperatorParameters(
            targetOutput="response", numberEntities=10, pilotSize=12, seed=0
        ),
    )
    for _ in range(10):
        chosen = state.select_next()
        assert chosen is not None
        state.record_measurement(chosen, float(chosen))
    assert sorted(state.measured_indices) == list(range(10))
    assert state.select_next() is None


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
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    domain: PropertyDomain,
    expected: bool,
) -> None:
    """Accept finite grids and reject unbounded domains through the remote API.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        domain: Domain of the single property.
        expected: Whether the space is compatible.
    """
    space = make_pkh_space(
        [ConstitutiveProperty(identifier="temperature", propertyDomain=domain)]
    )
    with _discovery_space_manager(space) as manager:
        assert (
            PKHSampleSelector.samplerCompatibleWithDiscoverySpaceRemote(manager)
            is expected
        )


@pytest.mark.asyncio
async def test_live_target_changes_the_next_selection(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
) -> None:
    """Use the child walk's newly measured target when fitting the first forest.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
    """
    space = make_pkh_space(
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
        record_pkh_measurement(space, entity, "prior-walk", target, value)

    sampler = PKHSampleSelector(
        PKHOperatorParameters(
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
        record_pkh_measurement(space, low_pilot, "low-walk", target, 0)
        record_pkh_measurement(space, high_pilot, "high-walk", target, 2000)
        [low_choice] = await anext(low_stream)
        [high_choice] = await anext(high_stream)
        assert low_choice.identifier != high_choice.identifier


@pytest.mark.asyncio
async def test_sampler_requires_current_target_before_another_selection(
    categorical_space: DiscoverySpace,
    record_pkh_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, int], None
    ],
) -> None:
    """Require the selected point's target from the active walk.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
        record_pkh_measurement: Function writing one measurement of a given operation to
            the catalog.
    """
    with _discovery_space_manager(categorical_space) as manager:
        sampler = PKHSampleSelector(
            PKHOperatorParameters(targetOutput="self", numberEntities=2)
        )
        stream = sampler._entity_stream(manager, "pkh-walk")
        [first] = await anext(stream)
        assert (
            first.identifier
            == categorical_space.entitySpace.entity_for_point({"code": None}).identifier
        )
        target, _, sibling = categorical_space.measurementSpace.observedProperties
        record_pkh_measurement(categorical_space, first, "pkh-walk", sibling, 17)
        record_pkh_measurement(categorical_space, first, "another-walk", target, 999)
        with pytest.raises(ValueError, match="Missing finite target measurement"):
            await anext(stream)


@pytest.mark.asyncio
async def test_remote_iterator_requires_single_entity_batches(
    categorical_space: DiscoverySpace,
) -> None:
    """Reject a larger batch before reading the walk, so no sampling begins.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    sampler = PKHSampleSelector(
        PKHOperatorParameters(targetOutput="self", numberEntities=2)
    )
    with (
        _discovery_space_manager(categorical_space) as manager,
        pytest.raises(ValueError, match="requires batchsize=1"),
    ):
        await sampler.remoteEntityIterator(manager, batchsize=2)
