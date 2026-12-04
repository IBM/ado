# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pytest

from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.schema.constraint import PropertyConstraint
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpaceConfiguration
from ado.schema.property import ConstitutiveProperty


@pytest.fixture
def constrained_space_configuration(
    requiredProperties: list[ConstitutiveProperty],
    constrained_parameterizable_experiment: Experiment,
) -> DiscoverySpaceConfiguration:
    """A space over constrained_parameterizable_experiment with one user constraint.

    The user constraint requires test_req2 to be at least test_req3.

    Args:
        requiredProperties: Constitutive properties that form the entity space.
        constrained_parameterizable_experiment: Experiment declared by the space.
            Its constraints are not stored on the configuration.

    Returns:
        The discovery space configuration.
    """

    return DiscoverySpaceConfiguration(
        entitySpace=requiredProperties,
        experiments=MeasurementSpaceConfiguration(
            experiments=[constrained_parameterizable_experiment]
        ),
        constraints=[
            PropertyConstraint.model_validate(
                {
                    "name": "req2_at_least_req3",
                    "require": {
                        "left": {"propertyIdentifier": "test_req2"},
                        "operator": "ge",
                        "right": {"propertyIdentifier": "test_req3"},
                    },
                }
            )
        ],
    )
