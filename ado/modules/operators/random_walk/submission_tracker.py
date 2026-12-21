# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tracking of the entities that occupy a random walk batch."""

from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpace
from ado.schema.reference import ExperimentReference


class EntitySubmissionTracker:
    """Tracks which entities form the current batch.

    The tracker is created with the measurement space whose experiments are
    applied to each sampled entity, and the maximum number of entities in the
    batch. Callers identify each sampled entity by an index.

    Each experiment to be applied to an entity is unqueued, queued, submitted,
    or finished. An experiment is unqueued until it is reported with
    ``mark_queued``, ``mark_submitted``, or ``mark_finished``. A finished
    experiment will not be submitted again. ``mark_finished`` also records the
    dependent experiments that were queued because the experiment finished, and
    ``mark_queued`` returns a submitted experiment to queued.

    An unqueued experiment is abandoned when it depends on other experiments
    and each of them has either finished without listing it in
    ``queued_dependent_experiments``, or is itself abandoned. For example, if
    C needs B and B needs A, and A finishes without listing B, then B and C
    are both abandoned.

    An entity is in the batch while it has an experiment that is queued, or
    unqueued and not abandoned.

    ``entities_awaiting_submission_count`` returns the number of entities in
    the batch and ``has_free_batch_slot`` returns whether it is smaller than
    the batch size.

    Args:
        measurement_space: Experiments applied to each sampled entity.
        batch_size: Maximum number of entities in the batch.
    """

    def __init__(self, measurement_space: MeasurementSpace, batch_size: int) -> None:
        self._measurement_space = measurement_space
        self._batch_size = batch_size
        self._submitted: dict[int, set[ExperimentReference]] = {}
        self._finished: dict[int, set[ExperimentReference]] = {}
        self._queued: dict[int, set[ExperimentReference]] = {}
        self._awaiting_submission: dict[int, bool] = {}
        self._dirty: set[int] = set()

    def mark_queued(
        self, entity_index: int, experiment_reference: ExperimentReference
    ) -> None:
        """Record that an experiment for entity_index has been queued.

        If the experiment was previously recorded as being submitted
        it is moved back to queued state.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment placed on the queue.
        """

        self._start_tracking_entity(entity_index)
        self._queued[entity_index].add(experiment_reference)
        self._submitted[entity_index].discard(experiment_reference)
        self._dirty.add(entity_index)

    def mark_finished(
        self,
        entity_index: int,
        experiment_reference: ExperimentReference,
        queued_dependent_experiments: list[ExperimentReference],
    ) -> None:
        """Record that an experiment for entity_index has finished.

        Each experiment in queued_dependent_experiments is recorded as queued
        for entity_index, as with ``mark_queued``.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment that succeeded, exhausted retries, or
                created no measurement request.
            queued_dependent_experiments: Dependent experiments queued because
                experiment_reference finished.
        """

        self._start_tracking_entity(entity_index)
        self._finished[entity_index].add(experiment_reference)
        for dependent_reference in queued_dependent_experiments:
            self.mark_queued(entity_index, dependent_reference)
        self._dirty.add(entity_index)

    def mark_submitted(
        self,
        entity_index: int,
        experiment_reference: ExperimentReference,
        request_ids: list[str],
    ) -> None:
        """Record an experiment for entity_index has been submitted for execution.

        If the submission has no request_id it is assumed the experiment failed at
        submission time and it is also marked as finished with no queued
        dependent experiments.

        Args:
            entity_index: Index of the sampled entity.
            experiment_reference: Experiment passed to the actuator.
            request_ids: Identifiers of the measurement requests that were created.
        """

        self._start_tracking_entity(entity_index)
        self._submitted[entity_index].add(experiment_reference)
        self._queued[entity_index].discard(experiment_reference)
        self._dirty.add(entity_index)

        if len(request_ids) == 0:
            self.mark_finished(
                entity_index, experiment_reference, queued_dependent_experiments=[]
            )

    def entities_awaiting_submission_count(self) -> int:
        """Return how many tracked entities are in the batch.

        Recomputes that status only for entities whose queued, submitted, or
        finished experiments changed since the last count.

        Returns:
            The number of entities with an experiment that is queued, or
            unqueued and not abandoned.
        """

        for entity_index in self._dirty:
            submitted = self._submitted[entity_index]
            queued = self._queued[entity_index]
            awaiting_submission = False
            for experiment in self._measurement_space.experiments:
                if experiment.reference in submitted:
                    continue
                if experiment.reference in queued or not self._is_abandoned(
                    entity_index, experiment
                ):
                    awaiting_submission = True
                    break
            self._awaiting_submission[entity_index] = awaiting_submission
        self._dirty.clear()
        return sum(self._awaiting_submission.values())

    def has_free_batch_slot(self) -> bool:
        """Return whether the batch can take another entity.

        Returns:
            True when fewer entities than the batch size are in the batch.
        """

        return self.entities_awaiting_submission_count() < self._batch_size

    def _start_tracking_entity(self, entity_index: int) -> None:
        """Start tracking an entity.

        The first call creates the queued, submitted, and finished sets for
        entity_index. Later calls keep those sets.

        Args:
            entity_index: Index of the sampled entity.
        """

        self._submitted.setdefault(entity_index, set())
        self._finished.setdefault(entity_index, set())
        self._queued.setdefault(entity_index, set())

    def _is_abandoned(
        self,
        entity_index: int,
        experiment: Experiment,
        seen: frozenset[ExperimentReference] | None = None,
    ) -> bool:
        """Return whether an unqueued experiment is abandoned for entity_index.

        Args:
            entity_index: Index of the sampled entity.
            experiment: Experiment that is not queued or submitted.
            seen: Experiments already being resolved.

        Returns:
            True when experiment depends on other experiments and each of them
            has either finished without listing it in
            ``queued_dependent_experiments``, or is itself abandoned.
        """

        if seen is None:
            seen = frozenset()
        if experiment.reference in seen:
            return True

        required_references = experiment.references_of_required_input_experiments
        if len(required_references) == 0:
            return False

        visiting = seen | {experiment.reference}
        finished = self._finished[entity_index]
        submitted = self._submitted[entity_index]
        queued = self._queued[entity_index]
        for required_reference in required_references:
            providers = [
                candidate
                for candidate in self._measurement_space.experiments
                if candidate.actuatorIdentifier == required_reference.actuatorIdentifier
                and candidate.identifier == required_reference.experimentIdentifier
            ]
            for provider in providers:
                if provider.reference in finished:
                    continue
                if (
                    provider.reference in submitted
                    or provider.reference in queued
                    or not self._is_abandoned(entity_index, provider, visiting)
                ):
                    return False
        return True
