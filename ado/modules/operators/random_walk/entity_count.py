# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Resolution of the number of entities a random walk samples."""

import enum
import typing
from typing import Literal

from ado.modules.operators.random_walk.parameters import FilterModeEnum
from ado.modules.operators.random_walk.sampler import (
    BaseSamplerConfiguration,
    CustomSamplerConfiguration,
    is_selector_sampler,
)
from ado.schema.entityspace import EntitySpaceRepresentation


class AllCountSource(enum.Enum):
    """Describes what value was used when ``all`` was requested for number of entities.

    Attributes:
        MATCHING_ENTITIES: The number of matching entities in the sample store was used.
        ENTITY_SPACE: The size of the entity space was used.
        SAMPLE_STORE: The number of entities in the sample store was used.
    """

    MATCHING_ENTITIES = "the number of matching entities in the sample store"
    ENTITY_SPACE = "the size of the entity space"
    SAMPLE_STORE = "the number of entities in the sample store"


class NumberEntitiesResolution(typing.NamedTuple):
    """Number of entities a walk will try to sample, and where an ``all`` count came from.

    Attributes:
        count: The number of entities the walk will try to sample.
        source: What the count was derived from if ``all`` was requested, otherwise None.
    """

    count: int
    source: AllCountSource | None


def resolve_number_entities_to_sample(
    number_entities: int | Literal["all"],
    sampler_config: BaseSamplerConfiguration | CustomSamplerConfiguration,
    entity_space: EntitySpaceRepresentation | None,
    matching_entity_count: int | None,
    sample_store_entity_count: int,
    filter_mode: FilterModeEnum,
) -> NumberEntitiesResolution:
    """Resolve the number of entities a walk will try to sample.

    Args:
        number_entities: Requested count, or ``all``.
        sampler_config: Sampler configuration for the walk.
        entity_space: Entity space of the discovery space, if one is defined.
        matching_entity_count: Number of sample-store entities that match the
            space. Required for a selector. ``None`` for other samplers.
        sample_store_entity_count: Number of entities in the sample store.
        filter_mode: Filter applied to sampled entities.

    Returns:
        The number of entities to sample. ``source`` describes where an ``all``
        count came from, and is ``None`` when a numeric count was requested.

    Raises:
        ValueError: If ``all`` cannot be resolved, a selector is missing
            ``matching_entity_count``, or the requested count exceeds the entity
            space size or, for an unfiltered selector, the number of matching
            entities.
    """

    if is_selector_sampler(sampler_config) and matching_entity_count is None:
        raise ValueError("matching_entity_count is required for a selector sampler.")

    # matching_entity_count is guaranteed non-None for selectors at this point;
    # for non-selectors it is unused, so 0 is a safe sentinel.
    effective_matching = (
        matching_entity_count if matching_entity_count is not None else 0
    )

    if number_entities == "all":
        if is_selector_sampler(sampler_config):
            resolved, source = effective_matching, AllCountSource.MATCHING_ENTITIES
        elif entity_space is None:
            resolved, source = sample_store_entity_count, AllCountSource.SAMPLE_STORE
        elif not entity_space.isDiscreteSpace:
            raise ValueError(
                "Cannot specify 'all' for number of entities to sample "
                "for a non-discrete space."
            )
        else:
            try:
                resolved = entity_space.size
            except AttributeError as error:
                raise ValueError(
                    "Cannot specify 'all' for number of entities to sample "
                    "for a space with unbounded dimensions."
                ) from error
            source = AllCountSource.ENTITY_SPACE
    else:
        resolved, source = number_entities, None

    if entity_space is not None and entity_space.isDiscreteSpace:
        try:
            size = entity_space.size
        except AttributeError:
            size = None  # unbounded discrete space — no upper-bound check
        if size is not None and size < resolved:
            raise ValueError(
                f"Requested number of entities to sample ({resolved}) is greater than "
                f"{AllCountSource.ENTITY_SPACE.value} ({size}). "
                f"Use 'all' to sample every entity."
            )
    elif entity_space is None and sample_store_entity_count < resolved:
        raise ValueError(
            f"Requested number of entities to sample ({resolved}) is greater than "
            f"{AllCountSource.SAMPLE_STORE.value} ({sample_store_entity_count}). "
            f"Use 'all' to sample every entity."
        )

    if (
        is_selector_sampler(sampler_config)
        and filter_mode == FilterModeEnum.noFilter
        and effective_matching < resolved
    ):
        raise ValueError(
            f"Requested number of entities to sample ({resolved}) is greater than "
            f"{AllCountSource.MATCHING_ENTITIES.value} ({effective_matching}). "
            f"Use 'all' to sample every matching entity, or set a filter."
        )

    return NumberEntitiesResolution(count=resolved, source=source)
