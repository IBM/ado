# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Finite discovery spaces, measurements and child walks for the FLORA tests."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
import ray

from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.config import (
    DiscoveryOperationConfiguration,
    DiscoveryOperationEnum,
    DiscoveryOperationResourceConfiguration,
    OperatorReference,
)
from ado.core.operation.operation import OperationOutput
from ado.core.operation.resource import OperationResource
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.modules.actuators.measurement_queue import MeasurementQueue
from ado.modules.operators.discovery_space_manager import DiscoverySpaceManager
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
        tmp_path: Directory holding the SQLite store.

    Returns:
        A factory taking constitutive properties and returning the space.
    """
    location = SQLiteStoreConfiguration(
        path=str(tmp_path / "flora.db"), database="flora"
    )
    store = SQLSampleStore(identifier="labels", storageLocation=location, parameters={})

    def create(properties: list[ConstitutiveProperty]) -> DiscoverySpace:
        """Use one experiment with a reserved name and overlapping target names.

        Args:
            properties: Constitutive properties of the entity space.

        Returns:
            The discovery space over the properties.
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
def make_flora_child_random_walk_operation_output() -> Callable[
    [DiscoverySpace], OperationOutput
]:
    """Create outputs of the RandomWalk operation that FLORA runs as its child.

    Returns:
        A factory taking a discovery space and returning a RandomWalk output for it.
    """

    def create(space: DiscoverySpace) -> OperationOutput:
        """Create a RandomWalk output whose operation takes the space as input.

        Args:
            space: The space the RandomWalk operation samples.

        Returns:
            The RandomWalk output.
        """
        return OperationOutput(
            operation=OperationResource(
                operationType=DiscoveryOperationEnum.EXPLORE,
                operatorIdentifier="random_walk",
                config=DiscoveryOperationResourceConfiguration(
                    inputs={"discoverySpace": space.reference},
                    operation=DiscoveryOperationConfiguration(
                        module=OperatorReference(
                            operatorName="random_walk",
                            operationType=DiscoveryOperationEnum.EXPLORE,
                        )
                    ),
                ),
            )
        )

    return create


@pytest.fixture
def start_discovery_space_manager() -> Iterator[
    Callable[[DiscoverySpace], DiscoverySpaceManager]
]:
    """Start Ray discovery space managers and stop them, and their queues, afterwards.

    Yields:
        A function taking a space and returning a running manager that serves it.
    """
    with ExitStack() as cleanup:

        def start(space: DiscoverySpace) -> DiscoverySpaceManager:
            """Start a manager and its measurement queue for the space.

            Args:
                space: The space to serve.

            Returns:
                The running discovery space manager.
            """
            queue = MeasurementQueue()
            cleanup.callback(queue.shutdown, force=True)
            manager = DiscoverySpaceManager.remote(space=space, queue=queue)
            cleanup.callback(ray.kill, manager)
            return manager

        yield start


@pytest.fixture
def partially_measured_space(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> DiscoverySpace:
    """Label four of six entities, and give a fifth only a sibling property.

    The space has two kinds and three categorical levels. Entities ``(a, 0)``,
    ``(a, 1)``, ``(a, 2)`` and ``(b, 0)`` carry the target, and ``(b, 1)`` carries
    only the sibling output ``selected-self``.

    Args:
        make_flora_space: Factory of finite spaces over one SQLite store.
        record_flora_measurement: Function writing one measurement of a given
            operation to the catalog.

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
    point = space.entitySpace.entity_for_point
    for (kind, level), value in [(("a", 0), 0.0), (("a", 1), 1.0), (("a", 2), 2.0)]:
        record_flora_measurement(
            space, point({"kind": kind, "level": level}), "prior-walk", target, value
        )
    record_flora_measurement(
        space, point({"kind": "b", "level": 0}), "prior-walk", target, 4.0
    )
    record_flora_measurement(
        space, point({"kind": "b", "level": 1}), "prior-walk", sibling, 999.0
    )
    return space
