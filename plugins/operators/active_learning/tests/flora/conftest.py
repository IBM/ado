# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Finite discovery spaces for FLORA selection and export tests."""

from collections.abc import Callable
from pathlib import Path

import pytest

from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entity import Entity
from ado.schema.entityspace import EntitySpaceRepresentation
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpace, MeasurementSpaceConfiguration
from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
from ado.schema.property import ConcretePropertyDescriptor, ConstitutiveProperty
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.schema.result import ValidMeasurementResult
from ado.utilities.location import SQLiteStoreConfiguration


@pytest.fixture
def make_flora_space(
    tmp_path: Path,
) -> Callable[[list[ConstitutiveProperty]], DiscoverySpace]:
    """Build finite spaces over one SQLite store per test.

    Args:
        tmp_path: Directory that holds the SQLite store.

    Returns:
        A factory that takes constitutive properties and returns the space.
    """
    location = SQLiteStoreConfiguration(
        path=str(tmp_path / "flora.db"), database="flora"
    )
    store = SQLSampleStore(identifier="labels", storageLocation=location, parameters={})

    def create(properties: list[ConstitutiveProperty]) -> DiscoverySpace:
        """Use one experiment with a reserved name and overlapping target names.

        Args:
            properties: The constitutive properties of the entity space.

        Returns:
            The discovery space.
        """
        experiment = Experiment(
            identifier="selected",
            actuatorIdentifier="test",
            requiredProperties=tuple(properties),
            targetProperties=[
                ConcretePropertyDescriptor(identifier=name)
                for name in ("self", "is_predicted", "selected-self")
            ],
        )
        return DiscoverySpace(
            entitySpace=EntitySpaceRepresentation(constitutiveProperties=properties),
            measurementSpace=MeasurementSpace(
                MeasurementSpaceConfiguration(experiments=[experiment])
            ),
            sample_store=store,
            project_context=ProjectContext(project="flora", metadataStore=location),
        )

    return create


@pytest.fixture
def record_flora_measurement() -> Callable[
    [DiscoverySpace, Entity, str, ObservedProperty, float], None
]:
    """Store a measurement with its originating operation in the SQLite catalog.

    Returns:
        A function recording one measurement.
    """

    def record(
        space: DiscoverySpace,
        entity: Entity,
        operation_id: str,
        target: ObservedProperty,
        value: float,
    ) -> None:
        """Write one successful result for the specified operation and property.

        Args:
            space: The space to write to.
            entity: The measured entity.
            operation_id: Identifier of the operation that made the measurement.
            target: The observed property that was measured.
            value: The measured value.
        """
        space.addMeasurement(
            MeasurementRequest(
                operation_id=operation_id,
                requestIndex=0,
                experimentReference=target.experimentReference,
                entities=[entity],
                status=MeasurementRequestStateEnum.SUCCESS,
                measurements=(
                    ValidMeasurementResult(
                        entityIdentifier=entity.identifier,
                        measurements=[
                            ObservedPropertyValue(property=target, value=value)
                        ],
                    ),
                ),
            )
        )

    return record


@pytest.fixture
def categorical_space(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> DiscoverySpace:
    """Label four of six entities, with a sibling and a foreign-operation distractor.

    The space has three numeric categories and two kinds. Entities
    ``(a, 0)``, ``(a, 1)``, ``(a, 2)`` and ``(b, 0)`` carry the target.

    Args:
        make_flora_space: Factory for finite discovery spaces.
        record_flora_measurement: Function writing one measurement to the catalog.

    Returns:
        A space whose entities are partly measured.
    """
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier="kind", propertyDomain=PropertyDomain(values=["a", "b"])
            ),
            ConstitutiveProperty(
                identifier="level",
                propertyDomain=PropertyDomain(
                    values=[0, 1, 2],
                    variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
                ),
            ),
        ]
    )
    target, _, sibling = space.measurementSpace.observedProperties
    labelled = [(("a", 0), 0.0), (("a", 1), 1.0), (("a", 2), 2.0), (("b", 0), 4.0)]
    entities = {
        (kind, level): space.entitySpace.entity_for_point(
            {"kind": kind, "level": level}
        )
        for kind in ("a", "b")
        for level in (0, 1, 2)
    }
    space.sample_store.addEntities(list(entities.values()))
    for point, value in labelled:
        record_flora_measurement(space, entities[point], "prior-walk", target, value)
    record_flora_measurement(space, entities[("b", 1)], "prior-walk", sibling, 999.0)
    return space
