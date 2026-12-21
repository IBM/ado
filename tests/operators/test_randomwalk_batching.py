# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from ado.modules.operators.random_walk import EntitySubmissionTracker
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.experiment import Experiment, ParameterizedExperiment
from ado.schema.property import (
    AbstractPropertyDescriptor,
    ConstitutiveProperty,
    ConstitutivePropertyDescriptor,
)
from ado.schema.property_value import ConstitutivePropertyValue
from tests.fixtures.schema.measurementspace import measurement_space_from_experiments

_ACTUATOR = "test_actuator"


def _experiment(identifier: str, *requires: Experiment) -> Experiment:
    """Build an experiment that may require observed properties from requires.

    Args:
        identifier: Experiment identifier.
        *requires: Experiments whose first observed property is a required input.

    Returns:
        An experiment with one target property.
    """

    return Experiment(
        actuatorIdentifier=_ACTUATOR,
        identifier=identifier,
        targetProperties=[
            AbstractPropertyDescriptor(identifier=f"{identifier}_output")
        ],
        requiredProperties=tuple(
            requirement.observedProperties[0] for requirement in requires
        ),
        version="1.0.0",
    )


def _parameterized_provider(value: str) -> ParameterizedExperiment:
    """Build a parameterization of the shared provider experiment.

    Args:
        value: Non-default value of the ``level`` optional property.

    Returns:
        A parameterized provider experiment.
    """

    level = ConstitutiveProperty(
        identifier="level",
        propertyDomain=PropertyDomain(
            variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
            values=["low", "mid", "high"],
        ),
    )
    return ParameterizedExperiment(
        actuatorIdentifier=_ACTUATOR,
        identifier="provider",
        targetProperties=[AbstractPropertyDescriptor(identifier="bound")],
        optionalProperties=(level,),
        defaultParameterization=(
            ConstitutivePropertyValue(
                value="low",
                property=ConstitutivePropertyDescriptor(identifier="level"),
            ),
        ),
        parameterization=[
            ConstitutivePropertyValue(
                value=value,
                property=ConstitutivePropertyDescriptor(identifier="level"),
            )
        ],
        version="1.0.0",
    )


def test_independent_experiments_free_the_slot_once_submitted() -> None:
    """Three submitted independent experiments free a batch-size-1 slot before any finish."""

    experiments = [_experiment("a"), _experiment("b"), _experiment("c")]
    space = measurement_space_from_experiments(*experiments)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, experiments[0].reference, request_ids=["request"])
    tracker.mark_submitted(0, experiments[1].reference, request_ids=["request"])
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, experiments[2].reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_requeued_experiment_keeps_the_slot_until_it_is_submitted_again() -> None:
    """A submitted experiment queued again for retry occupies the slot until resubmitted."""

    experiment = _experiment("a")
    space = measurement_space_from_experiments(experiment)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, experiment.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()

    tracker.mark_queued(0, experiment.reference)
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, experiment.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_single_dependent_holds_the_slot_until_it_is_submitted() -> None:
    """A dependent of the only submitted experiment keeps the slot until it is submitted."""

    prerequisite = _experiment("a")
    dependent = _experiment("b", prerequisite)
    space = measurement_space_from_experiments(prerequisite, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, prerequisite.reference, request_ids=["request"])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(
        0, prerequisite.reference, queued_dependent_experiments=[dependent.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, dependent.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_dependent_blocked_on_inflight_prerequisite_holds_the_slot() -> None:
    """Finishing an unrelated experiment leaves the slot occupied while the prerequisite is in flight."""

    finished = _experiment("a")
    prerequisite = _experiment("b")
    dependent = _experiment("c", prerequisite)
    space = measurement_space_from_experiments(finished, prerequisite, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, finished.reference, request_ids=["request"])
    tracker.mark_submitted(0, prerequisite.reference, request_ids=["request"])
    tracker.mark_finished(0, finished.reference, queued_dependent_experiments=[])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(
        0, prerequisite.reference, queued_dependent_experiments=[dependent.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, dependent.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_dependent_on_two_providers_holds_the_slot_until_both_finish() -> None:
    """A dependent of two experiments keeps the slot when only one provider has finished."""

    first = _experiment("a")
    second = _experiment("b")
    dependent = _experiment("c", first, second)
    space = measurement_space_from_experiments(first, second, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, first.reference, request_ids=["request"])
    tracker.mark_submitted(0, second.reference, request_ids=["request"])
    tracker.mark_finished(0, first.reference, queued_dependent_experiments=[])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(
        0, second.reference, queued_dependent_experiments=[dependent.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, dependent.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_chain_holds_the_slot_until_the_last_experiment_is_submitted() -> None:
    """A chain stays open from the first submission until the last experiment is submitted."""

    first = _experiment("a")
    second = _experiment("b", first)
    third = _experiment("c", second)
    space = measurement_space_from_experiments(first, second, third)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, first.reference, request_ids=["request"])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(
        0, first.reference, queued_dependent_experiments=[second.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, second.reference, request_ids=["request"])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(
        0, second.reference, queued_dependent_experiments=[third.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, third.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_diamond_holds_the_slot_while_the_join_is_blocked() -> None:
    """The join experiment keeps the slot after both branches are in flight."""

    source = _experiment("a")
    extra = _experiment("e")
    left = _experiment("b", source)
    right = _experiment("c", source)
    join = _experiment("d", left, right)
    space = measurement_space_from_experiments(source, extra, left, right, join)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, source.reference, request_ids=["request"])
    tracker.mark_submitted(0, extra.reference, request_ids=["request"])
    tracker.mark_finished(
        0,
        source.reference,
        queued_dependent_experiments=[left.reference, right.reference],
    )
    tracker.mark_submitted(0, left.reference, request_ids=["request"])
    tracker.mark_submitted(0, right.reference, request_ids=["request"])
    tracker.mark_finished(0, extra.reference, queued_dependent_experiments=[])
    assert not tracker.has_free_batch_slot()

    tracker.mark_finished(0, left.reference, queued_dependent_experiments=[])
    tracker.mark_finished(
        0, right.reference, queued_dependent_experiments=[join.reference]
    )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, join.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_terminal_failure_frees_the_slot_when_the_dependent_cannot_run() -> None:
    """A failed prerequisite that never queues its dependent frees the slot."""

    prerequisite = _experiment("b")
    dependent = _experiment("c", prerequisite)
    space = measurement_space_from_experiments(prerequisite, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, prerequisite.reference, request_ids=["request"])
    tracker.mark_finished(0, prerequisite.reference, queued_dependent_experiments=[])
    assert tracker.has_free_batch_slot()


def test_terminal_failure_of_a_chain_root_frees_the_slot() -> None:
    """A failed root frees the slot when the rest of the chain was never queued."""

    root = _experiment("a")
    middle = _experiment("b", root)
    dependent = _experiment("c", middle)
    space = measurement_space_from_experiments(root, middle, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(0, root.reference, request_ids=["request"])
    tracker.mark_finished(0, root.reference, queued_dependent_experiments=[])
    assert tracker.has_free_batch_slot()


def test_batch_size_two_frees_one_slot_when_one_entity_is_fully_submitted() -> None:
    """Two blocked entities fill the batch, and submitting one dependent frees one slot."""

    finished = _experiment("a")
    prerequisite = _experiment("b")
    dependent = _experiment("c", prerequisite)
    space = measurement_space_from_experiments(finished, prerequisite, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=2)

    for request_index in (0, 1):
        tracker.mark_submitted(
            request_index, finished.reference, request_ids=["request"]
        )
        tracker.mark_submitted(
            request_index, prerequisite.reference, request_ids=["request"]
        )
    assert not tracker.has_free_batch_slot()

    tracker.mark_submitted(0, dependent.reference, request_ids=["request"])
    assert tracker.has_free_batch_slot()


def test_second_parameterization_keeps_the_dependent_reachable_until_both_finish() -> (
    None
):
    """A dependent stays reachable until every parameterization of its provider has finished.

    Submitting the dependent frees the slot while another parameterization is in flight.
    """

    mid = _parameterized_provider("mid")
    high = _parameterized_provider("high")
    provider = Experiment(
        actuatorIdentifier=_ACTUATOR,
        identifier="provider",
        targetProperties=[AbstractPropertyDescriptor(identifier="bound")],
        optionalProperties=mid.optionalProperties,
        defaultParameterization=mid.defaultParameterization,
        version="1.0.0",
    )
    dependent = _experiment("analyze", provider)
    space = measurement_space_from_experiments(mid, high, dependent)

    waiting_on_both = EntitySubmissionTracker(measurement_space=space, batch_size=1)
    waiting_on_both.mark_submitted(0, mid.reference, request_ids=["request"])
    waiting_on_both.mark_submitted(0, high.reference, request_ids=["request"])
    waiting_on_both.mark_finished(0, mid.reference, queued_dependent_experiments=[])
    assert not waiting_on_both.has_free_batch_slot()
    waiting_on_both.mark_finished(0, high.reference, queued_dependent_experiments=[])
    assert waiting_on_both.has_free_batch_slot()

    submitted_early = EntitySubmissionTracker(measurement_space=space, batch_size=1)
    submitted_early.mark_submitted(0, mid.reference, request_ids=["request"])
    submitted_early.mark_submitted(0, high.reference, request_ids=["request"])
    submitted_early.mark_finished(0, mid.reference, queued_dependent_experiments=[])
    submitted_early.mark_submitted(0, dependent.reference, request_ids=["request"])
    assert submitted_early.has_free_batch_slot()


def test_mark_submitted_with_no_request_finishes_the_experiment() -> None:
    """A provider that creates no measurement request frees the slot for its dependent."""

    provider = _experiment("a")
    dependent = _experiment("b", provider)
    space = measurement_space_from_experiments(provider, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(
        entity_index=0,
        experiment_reference=provider.reference,
        request_ids=[],
    )
    assert tracker.has_free_batch_slot()


def test_mark_submitted_with_request_ids_keeps_the_dependent_waiting() -> None:
    """A submitted provider that created a request keeps the slot until it finishes."""

    provider = _experiment("a")
    dependent = _experiment("b", provider)
    space = measurement_space_from_experiments(provider, dependent)
    tracker = EntitySubmissionTracker(measurement_space=space, batch_size=1)

    tracker.mark_submitted(
        entity_index=0,
        experiment_reference=provider.reference,
        request_ids=["request-0"],
    )
    assert not tracker.has_free_batch_slot()
