# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import pytest

from ado.schema.experiment import Experiment
from ado.schema.property import AbstractPropertyDescriptor, ConstitutiveProperty


@pytest.fixture
def make_experiment_with_required_properties(
    actuator_identifier: str,
) -> Callable[[str, list[ConstitutiveProperty]], Experiment]:
    """A factory for experiments that require the given constitutive properties.

    Args:
        actuator_identifier: Identifier of the actuator the experiments belong to.

    Returns:
        A function creating an experiment from an identifier and the
        constitutive properties it requires.
    """

    def create_experiment(
        identifier: str, required_properties: list[ConstitutiveProperty]
    ) -> Experiment:
        """Creates an experiment requiring the given constitutive properties.

        Args:
            identifier: The identifier of the experiment.
            required_properties: The constitutive properties the experiment
                requires.

        Returns:
            An experiment of the fixture's actuator with one target property,
            "<identifier>_measurable", that requires required_properties.
        """
        return Experiment(
            actuatorIdentifier=actuator_identifier,
            identifier=identifier,
            targetProperties=[
                AbstractPropertyDescriptor(identifier=f"{identifier}_measurable")
            ],
            requiredProperties=tuple(required_properties),
        )

    return create_experiment
