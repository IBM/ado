# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Random pilot sampling and forest leaf counts for a finite candidate pool."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from scipy.sparse import csr_matrix
    from sklearn.ensemble import RandomForestRegressor

    from ado.core.discoveryspace.space import Entity
    from ado.schema.observed_property import ObservedProperty


class ForestSamplingState(ABC):
    """Track sampled candidates and the forest leaves they occupy.

    Args:
        features: Feature matrix with one row per candidate.
        initial_measured_indices: Row indices of candidates with prior measurements.
        initial_labels: Prior measured values in the same order as the indices.
        pilot_size: Labelled candidates to reach with random draws, counting prior
            measurements, before forest-based selection.
        seed: Random seed for candidate selection.
    """

    def __init__(
        self,
        features: np.ndarray | csr_matrix,
        initial_measured_indices: list[int],
        initial_labels: list[float],
        *,
        pilot_size: int,
        seed: int | None,
    ) -> None:
        self.features = features
        self.n_candidates = features.shape[0]
        self.measured_indices = list(initial_measured_indices)
        self.measured_labels = list(initial_labels)
        self._is_measured = np.zeros(self.n_candidates, dtype=bool)
        self._is_measured[self.measured_indices] = True
        self._rng = np.random.default_rng(seed)
        self._pilot_size = pilot_size
        self.forest: RandomForestRegressor | None = None
        self._leaf_assignments: np.ndarray | None = None
        self._sample_leaf_counts: np.ndarray | None = None

    @cached_property
    def _pilot_indices(self) -> Iterator[int]:
        """Draw the missing pilot indices once, when selection first needs them.

        Returns:
            An iterator over the random candidate indices still to be measured.
        """
        remaining = min(self._pilot_size, self.n_candidates) - self._is_measured.sum()
        if remaining <= 0:
            return iter(())
        unmeasured = np.flatnonzero(~self._is_measured)
        indices = self._rng.choice(unmeasured, size=remaining, replace=False)
        return iter(indices.tolist())

    def select_next(self) -> int | None:
        """Draw from the pilot, then select from the remaining candidates.

        Returns:
            The index of the next candidate, or None when all are measured.
        """
        if (index := next(self._pilot_indices, None)) is not None:
            return index
        unmeasured = np.flatnonzero(~self._is_measured)
        return self._select_after_pilot(unmeasured) if unmeasured.size else None

    @abstractmethod
    def _select_after_pilot(self, unmeasured: np.ndarray) -> int:
        """Choose an unmeasured candidate using the operator's scoring rule.

        Args:
            unmeasured: Indices of the candidates that have not been measured.

        Returns:
            The index of the chosen candidate.
        """

    def record_measurement(self, index: int, label: float) -> None:
        """Record a new target value and update its leaf count in each fitted tree.

        Args:
            index: Row index of the measured candidate.
            label: The measured target value.
        """
        if self._is_measured[index]:
            return
        self._is_measured[index] = True
        self.measured_indices.append(index)
        self.measured_labels.append(label)
        if self._sample_leaf_counts is not None:
            leaves = self._leaf_assignments[index]
            self._sample_leaf_counts[np.arange(len(leaves)), leaves] += 1

    def fit_forest(self, forest: RandomForestRegressor) -> np.ndarray:
        """Fit the forest and update the leaf counts of the measured candidates.

        Args:
            forest: The forest to fit on the measured candidates.

        Returns:
            The leaf counts of the full candidate pool, one row per tree.
        """
        labels = np.asarray(self.measured_labels, dtype=float)
        forest.fit(self.features[self.measured_indices], labels)
        self.forest = forest
        self._leaf_assignments = forest.apply(self.features).astype(np.int32)
        histogram_size = int(self._leaf_assignments.max()) + 1
        pool_counts = np.zeros((forest.n_estimators, histogram_size), dtype=float)
        self._sample_leaf_counts = np.zeros_like(pool_counts)
        for tree_index, leaves in enumerate(self._leaf_assignments.T):
            pool_counts[tree_index] = np.bincount(leaves, minlength=histogram_size)
            self._sample_leaf_counts[tree_index] = np.bincount(
                leaves[self.measured_indices], minlength=histogram_size
            )
        return pool_counts

    def sample_with_feedback(
        self,
        entities: list[Entity],
        target: ObservedProperty,
        read_label: Callable[[str], int | float | None],
    ) -> Iterator[list[Entity]]:
        """Yield one entity and record its target before selecting the next.

        Args:
            entities: The candidate entities, in feature-matrix row order.
            target: The observed property whose measurement is the label.
            read_label: Reads the measured target value for an entity identifier.

        Yields:
            A single-entity batch for each selected candidate.

        Raises:
            ValueError: If an entity has no finite target measurement.
        """
        while (index := self.select_next()) is not None:
            entity = entities[index]
            yield [entity]

            label = read_label(entity.identifier)
            if label is None:
                raise ValueError(
                    f"Missing finite target measurement for '{target}' "
                    f"on entity {entity.identifier}"
                )
            self.record_measurement(index, label)
