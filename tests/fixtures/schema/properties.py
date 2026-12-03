# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT


import pytest

from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import (
    AbstractPropertyDescriptor,
    ConstitutiveProperty,
    ConstitutivePropertyDescriptor,
)
from ado.schema.reference import ExperimentReference


@pytest.fixture
def abstract_property_descriptor() -> AbstractPropertyDescriptor:
    """Return an AbstractPropertyDescriptor for use in tests.

    Returns:
        An AbstractPropertyDescriptor.
    """
    return AbstractPropertyDescriptor(identifier="test_prop")


@pytest.fixture
def observed_property(
    abstract_property_descriptor: AbstractPropertyDescriptor,
) -> ObservedProperty:
    """Return an ObservedProperty for use in tests.

    Args:
        abstract_property_descriptor: Abstract property descriptor targeted by the observed property.

    Returns:
        An ObservedProperty.
    """
    return ObservedProperty(
        targetProperty=abstract_property_descriptor,
        experimentReference=ExperimentReference(
            experimentIdentifier="test_exp", actuatorIdentifier="test_act"
        ),
    )


@pytest.fixture
def constitutive_property_descriptor() -> ConstitutivePropertyDescriptor:
    """Return a ConstitutivePropertyDescriptor for use in tests.

    Returns:
        A ConstitutivePropertyDescriptor.
    """
    return ConstitutivePropertyDescriptor(identifier="my_conc_prop")


@pytest.fixture
def target_property_list() -> list[str]:
    return ["pka", "wall_time", "ld50"]


@pytest.fixture
def abstract_properties(
    target_property_list: list[str],
) -> list[AbstractPropertyDescriptor]:
    return [AbstractPropertyDescriptor(identifier=t) for t in target_property_list]


@pytest.fixture
def constitutive_property_list() -> list[str]:
    return ["number-carbons", "is-ionic", "total-electrons"]


@pytest.fixture
def constitutive_properties(
    constitutive_property_list: list[str],
) -> list[ConstitutiveProperty]:
    return [ConstitutiveProperty(identifier=t) for t in constitutive_property_list]


@pytest.fixture(scope="module")
def requiredProperties() -> list[ConstitutiveProperty]:

    return [
        ConstitutiveProperty(
            identifier="test_req1",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
                values=["X", "Y", "W"],
            ),
        ),
        ConstitutiveProperty(
            identifier="test_req2",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
                domainRange=[0, 20],
                interval=1,
            ),
        ),
        ConstitutiveProperty(
            identifier="test_req3",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
                values=[2, 4, 5, 6, 8],
            ),
        ),
    ]
