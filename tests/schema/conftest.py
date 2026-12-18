# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import pytest

from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
from ado.schema.result import ValidMeasurementResult


@pytest.fixture
def add_observed_property_value() -> Callable[[Entity, ObservedProperty, float], None]:
    """A function that adds a measurement of one observed property to an entity.

    Returns:
        A function taking the entity, the observed property and the measured value,
        which adds a valid measurement result holding that value to the entity.
    """

    def _add_observed_property_value(
        entity: Entity, observed_property: ObservedProperty, value: float
    ) -> None:
        entity.add_measurement_result(
            ValidMeasurementResult(
                entityIdentifier=entity.identifier,
                measurements=[
                    ObservedPropertyValue(value=value, property=observed_property)
                ],
            )
        )

    return _add_observed_property_value
