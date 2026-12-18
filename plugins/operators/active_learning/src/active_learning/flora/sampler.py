# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Finite-pool FLORA selection using pointwise disagreement between forest trees."""

import logging
import math
from collections.abc import AsyncGenerator, Generator
from typing import TYPE_CHECKING

import numpy as np
import ray
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestRegressor

from active_learning.flora.parameters import FLORAOperatorParameters
from active_learning.forest_sampling import ForestSamplingState
from active_learning.pkh.data import (
    candidate_coordinates,
    candidate_entities,
    encode_feature_matrix,
    feature_frame,
    measured_labels,
    validate_candidate_space,
    validate_target_output,
    walk_measurement_labels,
)
from ado.core.discoveryspace.samplers import BaseSampler
from ado.core.discoveryspace.space import DiscoverySpace, Entity

if TYPE_CHECKING:
    from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager

logger = logging.getLogger(__name__)

# Separate deterministic streams keep forest refits independent of tie-breaking draws.
# The constants are the ASCII tags "FORE" and "TIES".
FOREST_SEED_STREAM = 0x464F5245
TIE_BREAK_SEED_STREAM = 0x54494553


class FLORASelectionState(ForestSamplingState):
    """Select entities by their estimated one-label reduction in forest disagreement.

    Initialize the random pilot and independent forest and tie-breaking streams.

    Args:
        features: Feature matrix with one row per candidate.
        initial_measured_indices: Row indices of candidates with prior measurements.
        initial_labels: Prior measured values in the same order as the indices.
        params: The FLORA parameters.
    """

    def __init__(
        self,
        features: np.ndarray | csr_matrix,
        *,
        initial_measured_indices: list[int],
        initial_labels: list[float],
        params: FLORAOperatorParameters,
    ) -> None:
        super().__init__(
            features,
            initial_measured_indices,
            initial_labels,
            pilot_size=params.pilotSize,
            seed=params.seed,
        )
        self.params = params
        self._next_refit_label_count = 0
        self._forest_rng = np.random.default_rng(
            None if params.seed is None else [params.seed, FOREST_SEED_STREAM]
        )
        self._tie_rng = np.random.default_rng(
            None if params.seed is None else [params.seed, TIE_BREAK_SEED_STREAM]
        )

    def fit_forest_and_histograms(self) -> None:
        """Fit a forest with a new seed and average tree disagreement in each leaf.

        Schedule the next refit for when the labels grow from ``n`` to
        ``n + ceil(n / ln(n + 1))``.
        """
        forest = RandomForestRegressor(
            n_estimators=self.params.nEstimators,
            min_samples_leaf=self.params.minSamplesLeaf,
            max_features=self.params.maxFeatures,
            criterion=self.params.criterion,
            random_state=int(self._forest_rng.integers(np.iinfo(np.int32).max)),
            n_jobs=self.params.nJobs,
        )
        self._pool_leaf_counts = self.fit_forest(forest)
        prediction_variance = np.var(
            [tree.predict(self.features) for tree in forest.estimators_], axis=0
        )
        self._mean_leaf_disagreement = np.zeros_like(self._pool_leaf_counts)
        for tree_index, leaf_indices in enumerate(self._leaf_assignments.T):
            pool_counts = self._pool_leaf_counts[tree_index]
            total_disagreement = np.bincount(
                leaf_indices, weights=prediction_variance, minlength=len(pool_counts)
            )
            np.divide(
                total_disagreement,
                pool_counts,
                out=self._mean_leaf_disagreement[tree_index],
                where=pool_counts > 0,
            )
        measured_count = len(self.measured_indices)
        self._next_refit_label_count = measured_count + math.ceil(
            measured_count / math.log(measured_count + 1)
        )
        logger.info("FLORA forest refit with %d measurements", measured_count)

    def _select_after_pilot(self, unmeasured: np.ndarray) -> int:
        """Select the candidate with the largest mean one-label gain over the trees.

        First refit the forest when none exists or the labels have reached the
        refit schedule. Draw uniformly with the seeded tie-breaking generator when
        several candidates have exactly the largest gain.

        Args:
            unmeasured: Indices of the candidates that have not been measured.

        Returns:
            The index of the selected candidate.
        """
        if len(self.measured_indices) >= self._next_refit_label_count:
            self.fit_forest_and_histograms()
        measured_leaf_counts = self._sample_leaf_counts
        coverage_gain = np.divide(
            self._pool_leaf_counts,
            measured_leaf_counts * (measured_leaf_counts + 1),
            out=np.zeros_like(measured_leaf_counts),
            where=measured_leaf_counts > 0,
        )
        # Each candidate reaches a fitted leaf containing at least one training label.
        leaf_gain = (
            self._mean_leaf_disagreement / self.n_candidates * (coverage_gain + 1)
        )
        candidate_leaves = self._leaf_assignments[unmeasured]
        scores = leaf_gain[np.arange(self.params.nEstimators), candidate_leaves].mean(
            axis=1
        )
        best_candidates = unmeasured[scores == scores.max()]
        return int(self._tie_rng.choice(best_candidates))


class FLORASampleSelector(BaseSampler):
    """ADO sample selector that feeds each measurement back to FLORA.

    Args:
        params: FLORA configuration for the sampling run.
    """

    def __init__(self, params: FLORAOperatorParameters) -> None:
        self.params = params

    @classmethod
    def samplerCompatibleWithDiscoverySpaceRemote(
        cls,
        remoteDiscoverySpace: "DiscoverySpaceManager",
    ) -> bool:
        """Verify that the discovery space is finite and compatible.

        Args:
            remoteDiscoverySpace: The remote manager of the discovery space.

        Returns:
            True if the entity space is a finite grid FLORA can sample.
        """
        entity_space = ray.get(remoteDiscoverySpace.entitySpace.remote())
        try:
            validate_candidate_space(entity_space)
        except ValueError:
            return False
        return True

    @classmethod
    def parameters_model(cls) -> type[FLORAOperatorParameters]:
        """Return the FLORA parameter model.

        Returns:
            The parameter model class.
        """
        return FLORAOperatorParameters

    def entityIterator(
        self,
        discoverySpace: DiscoverySpace,
        batchsize: int = 1,
    ) -> Generator[list[Entity], None, None]:
        """Require the remote iterator for live measurement feedback.

        Args:
            discoverySpace: The space to sample, unused.
            batchsize: The batch size, unused.

        Raises:
            NotImplementedError: Always, as only ``remoteEntityIterator`` is supported.
        """
        raise NotImplementedError(
            "FLORASampleSelector only supports remoteEntityIterator"
        )

    async def remoteEntityIterator(
        self,
        remoteDiscoverySpace: "DiscoverySpaceManager",
        batchsize: int = 1,
    ) -> AsyncGenerator[list[Entity], None]:
        """Request one entity at a time so each measurement informs the next choice.

        Args:
            remoteDiscoverySpace: The remote manager of the discovery space.
            batchsize: The batch size, which must be 1.

        Returns:
            An async generator of single-entity batches.

        Raises:
            ValueError: If ``batchsize`` is not 1.
        """
        if batchsize != 1:
            raise ValueError(
                f"FLORASampleSelector requires batchsize=1, got {batchsize}"
            )

        walk = ray.get_runtime_context().current_actor
        operation_id = await walk.operationIdentifier.remote()
        return self._entity_stream(remoteDiscoverySpace, operation_id)

    async def _entity_stream(
        self,
        remote_discovery_space: "DiscoverySpaceManager",
        operation_id: str,
    ) -> AsyncGenerator[list[Entity], None]:
        """Yield candidates by their estimated one-label gain in forest disagreement.

        Args:
            remote_discovery_space: The remote manager of the discovery space.
            operation_id: Identifier of the walk that measures the candidates.

        Yields:
            A single-entity batch for each selected candidate.
        """
        discovery_space: DiscoverySpace = (
            await remote_discovery_space.discoverySpace.remote()
        )
        target = validate_target_output(self.params.targetOutput, discovery_space)
        entities = candidate_entities(discovery_space)
        existing_labels = measured_labels(discovery_space, target, entities)
        if len(existing_labels) == len(entities):
            return
        initial_indices = []
        initial_labels = []
        for index, entity in enumerate(entities):
            if (label := existing_labels.get(entity.identifier)) is not None:
                initial_indices.append(index)
                initial_labels.append(label)

        state = FLORASelectionState(
            encode_feature_matrix(
                feature_frame(discovery_space, candidate_coordinates(entities))
            ),
            initial_measured_indices=initial_indices,
            initial_labels=initial_labels,
            params=self.params,
        )

        def read_label(identifier: str) -> int | float | None:
            """Read the current walk's result for the selected entity.

            Args:
                identifier: The identifier of the selected entity.

            Returns:
                The finite target value, or None if the walk produced none.
            """
            return walk_measurement_labels(
                discovery_space, target, operation_id, entity_identifier=identifier
            ).get(identifier)

        for batch in state.sample_with_feedback(entities, target, read_label):
            yield batch
