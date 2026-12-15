# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import json
import math
import random
from decimal import Decimal

import numpy as np
import pydantic
import pytest

from ado.schema.domain import (
    ProbabilityFunction,
    ProbabilityFunctionsEnum,
    PropertyDomain,
    ScaledDiscreteDomainRange,
    VariableTypeEnum,
    _internal_range_values,
    _to_scaled_int,
    intersect_with_binary_domain,
)


def test_comparison_with_non_domain() -> None:
    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])
    assert discretePropertyDomain != "somestring", (
        "PropertyDomain evaluate equal to a string"
    )
    assert discretePropertyDomain != ["a"], "PropertyDomain evaluate equal to a list"
    assert discretePropertyDomain != 3, "PropertyDomain evaluate equal to an int"


def test_probability_function_equivalanece() -> None:

    uniform = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM, parameters={"a": "0", "b": 5}
    )
    uniform2 = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM, parameters={"a": "0", "b": 5}
    )

    # Compare identical
    assert uniform == uniform, "ProbabilityFunction instance not equal to itself"
    assert uniform2 == uniform, "Identical probability function instances not equal"

    # Compare with same id, same number parameters, different parameters
    uniform2 = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM, parameters={"a": "0", "b": 4}
    )
    assert uniform2 != uniform, (
        "ProbabilityFunctions with different parameter values evaluate as equal"
    )

    uniform2 = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM, parameters={"a": "0", "c": 4}
    )
    assert uniform2 != uniform, (
        "ProbabilityFunctions with different parameter names evaluate as equal"
    )

    # Compare with different ids
    normal = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.NORMAL, parameters={"mu": "0", "sigma": 8}
    )
    assert normal != uniform, (
        "Normal probability distribution evaluates equal to uniform"
    )

    # Compare with same id different number of parameters
    uniform2 = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM,
        parameters={"a": "0", "c": 4, "b": 3},
    )
    assert uniform != uniform2

    uniform = ProbabilityFunction(identifier=ProbabilityFunctionsEnum.UNIFORM)
    uniform2 = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.UNIFORM, parameters={"a": "0", "b": 5}
    )
    assert uniform != uniform2, (
        "ProbabilityFunction without parameters evaluates equal to one with parameters"
    )

    # Compare against non probability
    assert uniform != ["a", "b"]


def test_valid_property_domains() -> None:

    # Test that variableType of domain is assigned properly given valid inputs

    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])

    assert (
        continuousPropertyDomain.variableType
        == VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )

    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])

    assert (
        discretePropertyDomain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    )

    discretePropertyDomainNoRange = PropertyDomain(interval=1)

    assert (
        discretePropertyDomain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    )

    discretePropertyDomainFloatRange = PropertyDomain(
        domainRange=[0.0, 1.0], interval=0.2
    )

    assert (
        discretePropertyDomainFloatRange.variableType
        == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    )

    categoricalPropertyDomain = PropertyDomain(values=["A", "B", 3])

    assert (
        categoricalPropertyDomain.variableType
        == VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE
    )

    domains = [
        continuousPropertyDomain,
        discretePropertyDomain,
        discretePropertyDomainNoRange,
        discretePropertyDomainFloatRange,
        categoricalPropertyDomain,
    ]
    for d in domains:
        assert d == d

    # Test valueInDomain

    assert continuousPropertyDomain.valueInDomain(-11) is False
    assert continuousPropertyDomain.valueInDomain(-10) is True
    assert continuousPropertyDomain.valueInDomain(1) is True
    assert continuousPropertyDomain.valueInDomain(0.5) is True
    assert (
        continuousPropertyDomain.valueInDomain(10) is False
    )  # Range is exclusive of upper bound
    assert discretePropertyDomain.valueInDomain(-11) is False
    assert discretePropertyDomain.valueInDomain(-10) is True
    assert discretePropertyDomain.valueInDomain(1) is True
    assert discretePropertyDomain.valueInDomain(0.5) is False
    assert (
        discretePropertyDomain.valueInDomain(10) is False
    )  # Range is exclusive of upper bound
    assert discretePropertyDomainNoRange.valueInDomain(-110) is True
    assert discretePropertyDomainNoRange.valueInDomain(-10) is True
    assert discretePropertyDomainNoRange.valueInDomain(1) is True
    # An unbounded discrete domain is a zero-anchored grid
    assert discretePropertyDomainNoRange.valueInDomain(100) is True
    assert discretePropertyDomainFloatRange.valueInDomain(0.0) is True
    assert discretePropertyDomainFloatRange.valueInDomain(0.2) is True
    assert discretePropertyDomainFloatRange.valueInDomain(0.4) is True
    assert discretePropertyDomainFloatRange.valueInDomain(0.6) is True
    assert discretePropertyDomainFloatRange.valueInDomain(0.8) is True
    # Upper bound exclusive
    assert discretePropertyDomainFloatRange.valueInDomain(1.0) is False
    # Off-step
    assert discretePropertyDomainFloatRange.valueInDomain(0.3) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.1) is False
    # Off-step close to valid values
    assert discretePropertyDomainFloatRange.valueInDomain(0.19) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.21) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.01) is False
    # Off-step float values close to valid points are not in domain
    assert discretePropertyDomainFloatRange.valueInDomain(0.2 + 1e-4) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.2 - 1e-4) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.2 + 1e-7) is False
    assert discretePropertyDomainFloatRange.valueInDomain(0.2 - 1e-7) is False
    # Out of range
    assert discretePropertyDomainFloatRange.valueInDomain(-0.2) is False
    assert discretePropertyDomainFloatRange.valueInDomain(1.2) is False
    assert categoricalPropertyDomain.valueInDomain("A") is True
    assert categoricalPropertyDomain.valueInDomain(3) is True
    assert categoricalPropertyDomain.valueInDomain("F") is False
    assert categoricalPropertyDomain.valueInDomain(4) is False

    # Test that we can discriminate the different domains

    assert discretePropertyDomainNoRange != discretePropertyDomain
    assert categoricalPropertyDomain != continuousPropertyDomain
    assert discretePropertyDomain != continuousPropertyDomain
    assert discretePropertyDomainNoRange != continuousPropertyDomain
    assert categoricalPropertyDomain != discretePropertyDomain

    # Test that initialising a domain with inconsistent data raises an error

    import pydantic

    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
            interval=1,
        )

    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
            domainRange=[1, 10],
        )

    # Test that DISCRETE values with a range have either values or an interval
    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
            domainRange=[1, 10],
        )

    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
            values=["A", "B"],
        )

    # Test that values with no type get correct type - use an interval with a non-unit step
    domain = PropertyDomain(values=list(range(0, 10, 2)))
    assert domain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE

    # Test that DISCRETE values with no-range but with values do not get a range assigned
    assert domain.domainRange is None

    # Test that valueInDomain for DISCRETE variables with values works as expected

    assert domain.valueInDomain(-1) is False
    assert domain.valueInDomain(10) is False
    assert domain.valueInDomain(11) is False
    assert domain.valueInDomain(9) is False
    assert domain.valueInDomain(8) is True

    # Test that values with no type get correct type -  use an interval with a unit step

    domain = PropertyDomain(values=list(range(10)))
    assert domain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE

    # Test that DISCRETE values with no-range but with values DO NOT get a range assigned
    assert domain.domainRange is None  # * because range(0,10) = (0,1,2,3,4,5,6,7,8,9)

    # Test that valueInDomainf for DISCRETE variables with values works as expected

    assert domain.valueInDomain(-1) is False
    assert domain.valueInDomain(10) is False
    assert domain.valueInDomain(9) is True
    assert domain.valueInDomain(8) is True

    # Test that if the values are not numeric integers that the type if CATEGORICAL

    domain = PropertyDomain(values=["A", "B", "C"])
    assert domain.variableType == VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE
    assert domain.domainRange is None

    # Test that if discrete variables is initialised with domainRange and values
    # (a) The domainRange is compatible
    # (b) the domainRange is not used
    # This behaviour is for backwards compatibility for models serialised where the domainRange was calculated

    # Compatible - the passed range includes all the values
    d = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=list(range(10)),
        domainRange=[-2, 11],
    )
    assert d.domainRange is None

    # Incompatible - the passed range does not include all the values
    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
            values=[e / 10 for e in range(10)],
            domainRange=[0.2, 1.1],
        )

    # Test that discrete variables with values should not have interval
    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(
            variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
            values=list(range(10)),
            interval=2,
        )


def test_categorical_and_continuous_property_is_subdomain() -> None:
    """Tests the issubdomain method of PropertyDomain works"""

    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])
    assert (
        continuousPropertyDomain.variableType
        == VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )

    categoricalPropertyDomain = PropertyDomain(values=["A", "B", 3])
    assert (
        categoricalPropertyDomain.variableType
        == VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE
    )

    # Test identity
    assert continuousPropertyDomain.model_copy().isSubDomain(continuousPropertyDomain)
    assert categoricalPropertyDomain.model_copy().isSubDomain(categoricalPropertyDomain)

    # Test  subdomains
    # We can test detection of non subdomain by inverting the tests

    # Categorical

    categoricalSubDomain = PropertyDomain(values=["A", "B"])

    assert categoricalSubDomain.isSubDomain(categoricalPropertyDomain)
    assert not categoricalPropertyDomain.isSubDomain(categoricalSubDomain)

    # Continuous

    continuousSubdomain = PropertyDomain(domainRange=[-9, 9])
    assert continuousSubdomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(continuousSubdomain)

    # Test against a non-bounded continuous domain
    continuousPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )
    assert continuousSubdomain.isSubDomain(continuousPropertyDomain)


def test_unknown_property_is_subdomain() -> None:
    """Tests isSubDomain works when one or other of the domains is UNKNOWN_VARIABLE_TYPE"""

    # UNKNOWN_VARIABLE_TYPE cannot be a subdomain of any other variable type
    # All other variable types are subdomains of UNKNOWN_VARIABLE_TYPE (including itself)

    unknownPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE
    )

    # Test identity
    assert unknownPropertyDomain.model_copy().isSubDomain(unknownPropertyDomain)

    # Test continuous
    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])
    assert continuousPropertyDomain.isSubDomain(unknownPropertyDomain)
    assert not unknownPropertyDomain.isSubDomain(continuousPropertyDomain)

    # Test Categorical
    categoricalSubDomain = PropertyDomain(values=["A", "B"])
    assert categoricalSubDomain.isSubDomain(unknownPropertyDomain)
    assert not unknownPropertyDomain.isSubDomain(categoricalSubDomain)

    # Test Discrete
    discretePropertyDomain = PropertyDomain(domainRange=[1, 10], interval=1)
    assert discretePropertyDomain.isSubDomain(unknownPropertyDomain)
    assert not unknownPropertyDomain.isSubDomain(discretePropertyDomain)

    # Test Binary
    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
    )
    assert binaryPropertyDomain.isSubDomain(unknownPropertyDomain)
    assert not unknownPropertyDomain.isSubDomain(binaryPropertyDomain)


def test_discrete_property_is_subdomain_for_domain_range() -> None:
    """Tests the issubdomain method of PropertyDomain works
    for discrete properties where otherDomain is defined with domainRange"""

    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])
    discretePropertyDomainCopy = PropertyDomain(interval=1, domainRange=[-10, 10])
    discretePropertyDomainNoRange = PropertyDomain(interval=1)
    discretePropertyDomainNoRangeCopy = PropertyDomain(interval=1)
    assert (
        discretePropertyDomainNoRange.variableType
        == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    )

    # Test identity
    assert discretePropertyDomain.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomainNoRange.isSubDomain(discretePropertyDomainNoRange)
    assert discretePropertyDomainCopy.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomainNoRangeCopy.isSubDomain(discretePropertyDomainNoRange)

    # Test against unbounded domain

    assert discretePropertyDomainNoRange.isSubDomain(discretePropertyDomain) is False
    assert discretePropertyDomain.isSubDomain(discretePropertyDomainNoRange) is True

    # Test  subdomains
    # We can test detection of non subdomain by inverting the tests

    # Discrete

    # A- Domain v Value

    discretePropertySubDomain = PropertyDomain(values=[7, 8, 9])
    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    # Specific case where a value is at the max of range - which should be excluded
    discretePropertySubDomain = PropertyDomain(values=[7, 8, 9, 10])
    assert not discretePropertySubDomain.isSubDomain(discretePropertyDomain)

    # B- Domain v Domain

    discretePropertySubDomain = PropertyDomain(interval=2, domainRange=[-10, 10])
    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    discretePropertySubDomain = PropertyDomain(interval=1, domainRange=[-9, 10])
    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    # Test specific case of interval not a mod of the other
    discretePropertyDomain = PropertyDomain(interval=2, domainRange=[-10, 10])

    discretePropertySubDomain = PropertyDomain(interval=3, domainRange=[-10, 10])
    assert not discretePropertySubDomain.isSubDomain(discretePropertyDomain)


@pytest.mark.parametrize(
    ("test_domain", "outer_domain", "expected"),
    [
        # Float interval that is an exact multiple of the enclosing step —
        # the primary regression case: 0.3 % 0.1 != 0 in float arithmetic.
        (
            PropertyDomain(interval=0.3, domainRange=[0.0, 0.6]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 1.0]),
            True,
        ),
        # Equal float intervals — identity case.
        (
            PropertyDomain(interval=0.1, domainRange=[0.0, 0.5]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 1.0]),
            True,
        ),
        # Tested step is not a multiple of enclosing step.
        (
            PropertyDomain(interval=0.25, domainRange=[0.0, 1.0]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 2.0]),
            False,
        ),
        # Tested step is smaller than enclosing step.
        (
            PropertyDomain(interval=0.05, domainRange=[0.0, 1.0]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 2.0]),
            False,
        ),
        # Divisibility passes but lower bounds are misaligned, so values do not
        # form a subset of the enclosing grid.
        (
            PropertyDomain(interval=0.3, domainRange=[0.05, 0.65]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 1.0]),
            False,
        ),
        # Mixed int/float: int step is a multiple of float step.
        (
            PropertyDomain(interval=1, domainRange=[0.0, 3.0]),
            PropertyDomain(interval=0.5, domainRange=[0.0, 4.0]),
            True,
        ),
        # Mixed int/float: float step is not a multiple of int step.
        (
            PropertyDomain(interval=0.5, domainRange=[0.0, 3.0]),
            PropertyDomain(interval=1, domainRange=[0.0, 4.0]),
            False,
        ),
    ],
)
def test_float_discrete_subdomain_divisibility(
    test_domain: PropertyDomain,
    outer_domain: PropertyDomain,
    expected: bool,
) -> None:
    """Tests isSubDomain for float discrete range domains where subdomain
    correctness depends on exact interval divisibility.

    Args:
        test_domain: Property domain under test.
        outer_domain: Enclosing property domain.
        expected: Expected result of the operation under test.
    """
    assert test_domain.isSubDomain(outer_domain) == expected


@pytest.mark.parametrize(
    ("test_domain", "outer_domain", "expected"),
    [
        # Single-element integer domain {4} whose value lands on the enclosing grid
        # {0,2,4,6,8}: subset even though the intervals are not multiples of each other.
        (
            PropertyDomain(interval=3, domainRange=[4, 5]),
            PropertyDomain(interval=2, domainRange=[0, 10]),
            True,
        ),
        # Single-element float domain {0.4} whose value lands on the enclosing grid
        # {0.0,0.1,...,0.9}: subset even though the intervals are not multiples of each other.
        (
            PropertyDomain(interval=0.3, domainRange=[0.4, 0.7]),
            PropertyDomain(interval=0.1, domainRange=[0.0, 1.0]),
            True,
        ),
        # Multi-element domain {0,3,6} where some values fall between enclosing grid
        # points {0,2,4,6,8}: not a subset.
        (
            PropertyDomain(interval=3, domainRange=[0, 9]),
            PropertyDomain(interval=2, domainRange=[0, 10]),
            False,
        ),
        # Domain {-10,-7,...,8} whose values are offset from the enclosing grid
        # {-10,-8,...,8}: not a subset.
        (
            PropertyDomain(interval=3, domainRange=[-10, 10]),
            PropertyDomain(interval=2, domainRange=[-10, 10]),
            False,
        ),
        # Empty range has no elements, so it is a subset of any range.
        (
            PropertyDomain(interval=1, domainRange=[0, 0]),
            PropertyDomain(interval=1, domainRange=[0, 10]),
            True,
        ),
        # Tested range extends beyond the enclosing range's last element.
        (
            PropertyDomain(interval=2, domainRange=[0, 11]),
            PropertyDomain(interval=1, domainRange=[0, 9]),
            False,
        ),
    ],
)
def test_discrete_subdomain_non_divisible_but_values_align(
    test_domain: PropertyDomain,
    outer_domain: PropertyDomain,
    expected: bool,
) -> None:
    """Tests isSubDomain for discrete range domains where the intervals are not
    multiples of each other but the test domain values align with the enclosing grid.

    Args:
        test_domain: Property domain under test.
        outer_domain: Enclosing property domain.
        expected: Expected result of the operation under test.
    """
    assert test_domain.isSubDomain(outer_domain) == expected


def test_discrete_property_is_subdomain_for_values() -> None:
    """Tests the issubdomain method of PropertyDomain works
    for discrete properties where otherDomain is defined with values and interval"""

    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])

    discretePropertyDomainNoRange = PropertyDomain(interval=1)

    # Test identity
    assert discretePropertyDomain.model_copy().isSubDomain(
        discretePropertyDomainNoRange
    )

    # C - Value v Value
    discretePropertyDomain = PropertyDomain(values=[1, 2, 3, 6, 7, 10])
    discretePropertySubDomain = PropertyDomain(values=[1, 2, 3, 6])

    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    # B- Value v Domain

    discretePropertyDomain = PropertyDomain(values=[2, 4, 6, 8, 10])

    discretePropertySubDomain = PropertyDomain(domainRange=[2, 11], interval=2)

    # In this case both sides should be equal
    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    discretePropertySubDomain = PropertyDomain(domainRange=[2, 9], interval=2)

    assert discretePropertySubDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(discretePropertySubDomain)

    discretePropertySubDomain = PropertyDomain(domainRange=[2, 9], interval=3)

    assert not discretePropertySubDomain.isSubDomain(discretePropertyDomain)


def test_discrete_property_is_subdomain_of_continuous() -> None:
    """Tests the issubdomain method of PropertyDomain works
    for discrete properties where otherDomain is defined as a continuous domain"""

    # A - Domain v Domain

    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])

    continuousPropertyDomain = PropertyDomain(
        domainRange=[-10, 10],
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
    )

    assert discretePropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(discretePropertyDomain)

    # B - Values v Domain

    discretePropertyDomain = PropertyDomain(values=[1, 2, 3, 6, 7, 9])

    assert discretePropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(discretePropertyDomain)

    # Make the values invalid

    discretePropertyDomain = PropertyDomain(values=[1, 2, 3, 6, 7, 10])

    assert not discretePropertyDomain.isSubDomain(continuousPropertyDomain)

    # C - Domain v No bounds

    discretePropertyDomain = PropertyDomain(interval=1, domainRange=[-10, 10])

    continuousPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )

    assert discretePropertyDomain.isSubDomain(continuousPropertyDomain)

    # C - Values v No bounds

    discretePropertyDomain = PropertyDomain(values=[2, 4, 6, 8, 10])

    continuousPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )

    assert discretePropertyDomain.isSubDomain(continuousPropertyDomain)


def test_unbounded_continuous_is_not_subdomain_of_bounded_continuous() -> None:
    """An unbounded continuous domain is not contained in a bounded one"""

    bounded = PropertyDomain(domainRange=[0, 10])
    unbounded = PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE)

    assert not unbounded.isSubDomain(bounded)
    assert bounded.isSubDomain(unbounded)
    assert unbounded.isSubDomain(unbounded)


def test_binary_property_is_subdomain_of_discrete() -> None:
    """Tests the issubdomain method of PropertyDomain works
    for binary properties where otherDomain is defined as a discrete domain

    A.isSubDomain(B) means that A is a subdomain of B"""

    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
    )
    discretePropertyDomain = PropertyDomain(values=[0, 1])
    assert binaryPropertyDomain.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomain.isSubDomain(binaryPropertyDomain)

    # 1 is not included if range is [0,1] - closed upper bound
    discretePropertyDomain = PropertyDomain(domainRange=[0, 1], interval=1)
    assert not binaryPropertyDomain.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomain.isSubDomain(binaryPropertyDomain)

    discretePropertyDomain = PropertyDomain(domainRange=[0, 2], interval=1)
    assert binaryPropertyDomain.isSubDomain(discretePropertyDomain)

    discretePropertyDomain = PropertyDomain(values=[0, 1, 2])
    assert binaryPropertyDomain.isSubDomain(discretePropertyDomain)
    assert not discretePropertyDomain.isSubDomain(binaryPropertyDomain)

    # This is a strange case but since below values are all numbers that will be mapped to discrete domain
    discretePropertyDomain = PropertyDomain(values=[True, False, 0, 1])
    assert (
        discretePropertyDomain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    )
    assert binaryPropertyDomain.isSubDomain(discretePropertyDomain)
    # Although all the values in the discrete domain are in the binary domain,
    # the discrete domain is not a subdomain of the binary domain because the binary domain is size 2
    assert not discretePropertyDomain.isSubDomain(binaryPropertyDomain)

    discretePropertyDomain = PropertyDomain(values=[1])
    assert not binaryPropertyDomain.isSubDomain(discretePropertyDomain)
    assert discretePropertyDomain.isSubDomain(binaryPropertyDomain)


def test_binary_property_is_subdomain_of_categorical() -> None:
    """Tests the issubdomain method of PropertyDomain works
    for binary properties where otherDomain is defined as a categorical domain"""

    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
    )
    categoricalPropertyDomain = PropertyDomain(values=[True, False])
    assert binaryPropertyDomain.isSubDomain(categoricalPropertyDomain)
    assert categoricalPropertyDomain.isSubDomain(binaryPropertyDomain)

    categoricalPropertyDomain = PropertyDomain(values=[True, False, "George"])
    assert (
        categoricalPropertyDomain.variableType
        == VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE
    )
    assert binaryPropertyDomain.isSubDomain(categoricalPropertyDomain)
    # Although all the values in the categorical domain are in the binary domain,
    # the categorical domain is not a subdomain of the binary domain because the binary domain is size 2
    assert not categoricalPropertyDomain.isSubDomain(binaryPropertyDomain)

    categoricalPropertyDomain = PropertyDomain(values=[True])
    assert not binaryPropertyDomain.isSubDomain(categoricalPropertyDomain)
    assert categoricalPropertyDomain.isSubDomain(binaryPropertyDomain)


def test_binary_property_is_subdomain_of_continuous() -> None:

    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
    )
    continuousPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )
    assert binaryPropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(binaryPropertyDomain)

    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])
    assert binaryPropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(binaryPropertyDomain)

    continuousPropertyDomain = PropertyDomain(domainRange=[0, 1])
    # Since the range is closed on upper value 1 is not included
    assert not binaryPropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(binaryPropertyDomain)

    # Now one is included
    continuousPropertyDomain = PropertyDomain(domainRange=[0, 1.1])
    assert binaryPropertyDomain.isSubDomain(continuousPropertyDomain)

    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 0])
    assert not binaryPropertyDomain.isSubDomain(continuousPropertyDomain)
    assert not continuousPropertyDomain.isSubDomain(binaryPropertyDomain)


def test_domain_sizes() -> None:

    import math

    import numpy as np

    # Continuous var is inf size
    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])
    assert continuousPropertyDomain.size == math.inf
    continuousPropertyDomain = PropertyDomain()
    assert continuousPropertyDomain.size == math.inf

    # Discrete var with no range is inf
    discretePropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=2
    )
    assert discretePropertyDomain.size == math.inf

    # Discrete var with range and interval is len(arange())
    discretePropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[-9, 19],
        interval=2,
    )
    assert discretePropertyDomain.size == len(np.arange(-9, 19, 2))

    # Discerte var with values is len(values)
    discretePropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[1, 2, 4, 8, 16, 32],
    )
    assert discretePropertyDomain.size == 6

    # Binary var is 2
    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
    )
    assert binaryPropertyDomain.size == 2

    # Unknown is inf
    unknownPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE,
    )
    assert unknownPropertyDomain.size == math.inf


def test_range_in_rich_print() -> None:

    from ado.utilities.rich import render_to_string

    # Continuous
    continuousPropertyDomain = PropertyDomain(domainRange=[-10, 10])
    output = render_to_string(continuousPropertyDomain)
    assert "Range" in output, (
        "Expected continuous domain with range to output Range in rich print"
    )

    # Discrete
    discretePropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[-9, 19],
        interval=2,
    )
    output = render_to_string(discretePropertyDomain)
    assert "Range" in output, (
        "Expected discrete domain with range to output Range in rich print"
    )

    # Discrete
    discretePropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[1, 2, 4, 8, 16, 32],
    )
    output = render_to_string(discretePropertyDomain)
    assert "Range" not in output, (
        "Expected discrete domain with values NOT to output a Range in rich print"
    )

    # Binary
    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
    )
    output = render_to_string(binaryPropertyDomain)
    assert "Range" not in output, (
        "Expected binary domain NOT to output Range in rich print"
    )

    # Categorical
    categoricalPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE, values=[1, 2, 3, 4]
    )
    output = render_to_string(categoricalPropertyDomain)
    assert "Range" not in output, (
        "Expected categorical domain with numeric values NOT to output Range in rich print"
    )

    # Unknown
    unknownPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE, values=[1, 2, 3, 4]
    )
    output = render_to_string(categoricalPropertyDomain)
    assert (
        unknownPropertyDomain.variableType is VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    ), (
        "Expected UNKNOWN variable type to be converted to DISCRETE as the input values match a discrete variable"
    )
    assert "Range" not in output


def test_value_in_domain() -> None:

    # continuous variable with no range - everything is in domain
    continuousPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )
    assert continuousPropertyDomain.valueInDomain(1e20)
    assert continuousPropertyDomain.valueInDomain(-1.6e-16)
    assert continuousPropertyDomain.valueInDomain(math.pi)
    assert continuousPropertyDomain.valueInDomain(3)
    assert not continuousPropertyDomain.valueInDomain([1, 2])
    assert not continuousPropertyDomain.valueInDomain("3")

    # unknown variable  - everything is in domain
    unknownPropertyDomain = PropertyDomain()
    assert unknownPropertyDomain.variableType == VariableTypeEnum.UNKNOWN_VARIABLE_TYPE
    assert unknownPropertyDomain.valueInDomain(1e20)
    assert unknownPropertyDomain.valueInDomain(-1.6e-16)
    assert unknownPropertyDomain.valueInDomain(math.pi)
    assert unknownPropertyDomain.valueInDomain(3)
    assert unknownPropertyDomain.valueInDomain([1, 2])
    assert unknownPropertyDomain.valueInDomain("3")
    assert unknownPropertyDomain.valueInDomain([1, 2, "MA"])

    binaryPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
    )
    assert binaryPropertyDomain.valueInDomain(True)
    assert binaryPropertyDomain.valueInDomain(False)
    assert binaryPropertyDomain.valueInDomain(1)
    assert binaryPropertyDomain.valueInDomain(0)
    assert not binaryPropertyDomain.valueInDomain(-1)
    assert not binaryPropertyDomain.valueInDomain(2)

    categoricalPropertyDomain = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=["A100", "T4", 1.0],
    )
    assert categoricalPropertyDomain.valueInDomain("A100")
    assert categoricalPropertyDomain.valueInDomain("T4")
    assert categoricalPropertyDomain.valueInDomain(1.0)
    assert not categoricalPropertyDomain.valueInDomain("1.0")
    assert not categoricalPropertyDomain.valueInDomain(2.0)
    assert not categoricalPropertyDomain.valueInDomain("A10")

    assert categoricalPropertyDomain.values == ["A100", "T4", 1.0]


def test_property_domain_minimization_is_correct(
    property_domain_all_types: PropertyDomain,
) -> None:
    from ado.cli.utils.pydantic.constants import minimize_output_context

    current_model = property_domain_all_types
    minimized_model = current_model.model_dump_json(context=minimize_output_context)
    reloaded_model = PropertyDomain.model_validate(json.loads(minimized_model))
    assert reloaded_model == current_model


def test_float_behaviour_discrete_variable_sub_domain() -> None:
    """Test sub_domain behaviour for domains with discrete variables that include floats

    floating point arithmetic introduces very rounding issues that should be handled
    """

    d1 = PropertyDomain(values=[0.1, 0.2, 0.3])
    d4 = PropertyDomain(values=[0.1, 0.2, 0.4])
    d2 = PropertyDomain(interval=0.1, domainRange=[0.1, 0.4])
    d3 = PropertyDomain(domainRange=[0.1, 0.4])

    assert d1.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    assert d2.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    assert d3.variableType == VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE

    # This tests that the range [0.1,0.4] with interval 0.1 translates to [0.1,0.2,0.3]
    # This tests that (a) float addition of 0.1 to the range is correctly rounded c.f. 0.2+0.1 is not 0.3 in python
    # This tests that the upper bound of the range is closed i.e. 0.4 is not included (would be with arange())
    assert d1.isSubDomain(d2), (
        "Expected value set [0.1,0.2,0.3] to be a subdomain of range [0.1,0.4] with interval 0.1"
    )
    assert set(d1.values) == set(d2.domain_values), (
        "Expected domain with range [0.1,0.4] and interval 0.1 had values [0.1,0.2,0.3]"
    )

    # This tests that the d1 values is correctly identified as a subdomain of a continuous domain
    # This would fail if the range associated with d1 values was not correctly bounded
    assert d1.isSubDomain(d3), (
        "Expected value set [0.1,0.2,0.3] to be a subdomain of continuous var with range [0.1,0.4]"
    )

    # Another test on the bounds
    assert not d4.isSubDomain(d1), (
        "Expected value set [0.1,0.2,0.4] to not be a subdomain of range [0.1,0.4] with interval 0.1"
    )
    assert not d4.isSubDomain(d3), (
        "Expected value set [0.1,0.2,0.4] to not be a subdomain of continuous var with range [0.1,0.4]"
    )


def test_float_behaviour_discrete_variable_value_in_domain() -> None:

    d1 = PropertyDomain(values=[0.1, 0.2, 0.3])
    d2 = PropertyDomain(interval=0.1, domainRange=[0.1, 0.4])
    d3 = PropertyDomain(domainRange=[0.1, 0.4])

    assert d1.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    assert d2.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE
    assert d3.variableType == VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE

    assert d1.valueInDomain(0.3)
    assert d3.valueInDomain(0.3)
    assert d2.valueInDomain(0.3)

    assert not d2.valueInDomain(0.4)
    assert not d3.valueInDomain(0.4)
    assert not d1.valueInDomain(0.4)


def test_domain_values() -> None:

    # Test the same intervals and ranges given as int or float give same values
    d1 = PropertyDomain(interval=4, domainRange=[1, 128])
    d2 = PropertyDomain(interval=4.0, domainRange=[1.0, 128.0])

    assert d1.domain_values == d2.domain_values, (
        "The same values passed as ints or floats to PropertyDomain should give same domain_values"
    )
    assert 128 not in d1.domain_values, "Expected the upper bound to not be included"

    d1 = PropertyDomain(values=[0.1, 0.3])
    d2 = PropertyDomain(interval=0.2, domainRange=[0.1, 0.4])

    assert d1.domain_values == d2.domain_values
    assert d1.domain_values == [0.1, 0.3]

    d1 = PropertyDomain(values=[0.1, 0.2, 0.3])
    d2 = PropertyDomain(interval=0.1, domainRange=[0.1, 0.4])

    assert d1.domain_values == d2.domain_values

    # Test continuous variables raise ValueError when domain_values is called
    with pytest.raises(
        ValueError,
        match="Cannot generate domain values for continuous, unknown or open categorical variables",
    ):
        PropertyDomain(  # noqa: B018
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
        ).domain_values

    # Test unknown variables raise ValueError when domain_values is called
    with pytest.raises(
        ValueError,
        match="Cannot generate domain values for continuous, unknown or open categorical variables",
    ):
        PropertyDomain(  # noqa: B018
            variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE
        ).domain_values

    # Test 0 is in domain values of discrete var of range [0,1]
    d = PropertyDomain(domainRange=[0, 1], interval=1)
    assert d.domain_values == [0]


@pytest.mark.parametrize(
    ("interval", "value", "expected"),
    [
        (2, 4, True),
        (2, -4, True),
        (2, 0, True),
        (2, 4.0, True),
        (2, 1, False),
        (2, 3.0, False),
        (2, True, False),
        (2, False, True),
        (2, np.bool_(True), False),
        (2, np.bool_(False), True),
        (1, 0, True),
        (1, 1, True),
        (1, -10, True),
        (1, 1.5, False),
        (1, "a", False),
        (1, float("nan"), False),
        (1, float("inf"), False),
        (1, float("-inf"), False),
        (1, True, True),
        (1, False, True),
        (1, np.bool_(True), True),
        (1, np.bool_(False), True),
        (0.1, 0.3, True),
        (0.1, 0.35, False),
        (0.5, 1.5, True),
        (0.5, 1.2, False),
        (0.5, -1.5, True),
    ],
)
def test_unbounded_discrete_domain_value_in_domain(
    interval: float, value: object, expected: bool
) -> None:
    domain = PropertyDomain(interval=interval)
    assert domain.valueInDomain(value) is expected


@pytest.mark.parametrize("value", ["a", "3", None, [1, 2], {"a": 1}, object()])
def test_is_multiple_of_discrete_domain_interval_rejects_non_numeric_value(
    value: object,
) -> None:
    """Test that _is_multiple_of_discrete_domain_interval raises ValueError for non-number-like values.

    Args:
        value: Value under test.
    """
    from ado.schema.domain import _is_multiple_of_discrete_domain_interval

    with pytest.raises(ValueError, match="value must be a number"):
        _is_multiple_of_discrete_domain_interval(value, 1)


def test_domain_values_raises_for_unbounded_discrete_domain() -> None:
    with pytest.raises(ValueError, match="unbounded discrete"):
        _ = PropertyDomain(interval=1).domain_values


def test_is_subdomain_of_unbounded_discrete_domain() -> None:
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)

    # Crash sites: unbounded discrete domains have no domainRange
    assert PropertyDomain(values=[1]).isSubDomain(PropertyDomain(interval=1)) is True
    assert (
        PropertyDomain(interval=1).isSubDomain(PropertyDomain(values=[1, 2])) is False
    )
    assert binary.isSubDomain(PropertyDomain(interval=1)) is True

    # interval=2 cases
    assert (
        PropertyDomain(domainRange=[-1, 3], interval=2).isSubDomain(
            PropertyDomain(interval=2)
        )
        is False
    )
    assert (
        PropertyDomain(domainRange=[0, 6], interval=2).isSubDomain(
            PropertyDomain(interval=2)
        )
        is True
    )
    assert (
        PropertyDomain(domainRange=[1, 2], interval=3).isSubDomain(
            PropertyDomain(interval=2)
        )
        is False
    )
    assert (
        PropertyDomain(domainRange=[2, 3], interval=3).isSubDomain(
            PropertyDomain(interval=2)
        )
        is True
    )
    assert (
        PropertyDomain(values=[-1, 1]).isSubDomain(PropertyDomain(interval=2)) is False
    )
    assert PropertyDomain(values=[2, 4]).isSubDomain(PropertyDomain(interval=2)) is True
    assert binary.isSubDomain(PropertyDomain(interval=2)) is False

    # interval=0.5 cases
    assert (
        PropertyDomain(domainRange=[-1.5, 2.0], interval=0.5).isSubDomain(
            PropertyDomain(interval=0.5)
        )
        is True
    )
    assert (
        PropertyDomain(domainRange=[-1.2, 2.0], interval=0.5).isSubDomain(
            PropertyDomain(interval=0.5)
        )
        is False
    )
    assert (
        PropertyDomain(values=[-0.5, 1.0, 1.5]).isSubDomain(
            PropertyDomain(interval=0.5)
        )
        is True
    )
    assert (
        PropertyDomain(values=[-0.5, 1.2]).isSubDomain(PropertyDomain(interval=0.5))
        is False
    )

    # decimal interval cases
    assert (
        PropertyDomain(interval=0.3).isSubDomain(PropertyDomain(interval=0.1)) is True
    )
    assert (
        PropertyDomain(interval=0.35).isSubDomain(PropertyDomain(interval=0.1)) is False
    )
    assert (
        PropertyDomain(domainRange=[0.0, 0.6], interval=0.3).isSubDomain(
            PropertyDomain(interval=0.1)
        )
        is True
    )
    assert (
        PropertyDomain(domainRange=[0.05, 0.65], interval=0.3).isSubDomain(
            PropertyDomain(interval=0.1)
        )
        is False
    )

    # Neighbouring combinations that must not change
    assert PropertyDomain(values=[1]).isSubDomain(PropertyDomain(values=[1, 2])) is True
    assert binary.isSubDomain(PropertyDomain(values=[0, 1])) is True
    assert (
        PropertyDomain(domainRange=[0, 5], interval=1).isSubDomain(
            PropertyDomain(interval=1)
        )
        is True
    )
    assert PropertyDomain(interval=2).isSubDomain(PropertyDomain(interval=1)) is True
    assert (
        PropertyDomain(interval=1).isSubDomain(
            PropertyDomain(domainRange=[0, 5], interval=1)
        )
        is False
    )
    assert PropertyDomain(interval=1).isSubDomain(binary) is False


@pytest.mark.parametrize(
    ("test_domain", "outer_domain", "expected"),
    [
        # values: every value is a multiple of k
        (PropertyDomain(values=[2, 4, 6]), PropertyDomain(interval=2), True),
        (PropertyDomain(values=[2, 3, 6]), PropertyDomain(interval=2), False),
        (PropertyDomain(values=[-4, 0, 8]), PropertyDomain(interval=2), True),
        (PropertyDomain(values=[-1, 1]), PropertyDomain(interval=2), False),
        (PropertyDomain(values=[0.2, 0.4]), PropertyDomain(interval=0.2), True),
        (PropertyDomain(values=[0.2, 0.5]), PropertyDomain(interval=0.2), False),
        # range with more than one value: lower bound and interval are both multiples of k
        (
            PropertyDomain(domainRange=[0, 6], interval=2),
            PropertyDomain(interval=2),
            True,
        ),
        (
            PropertyDomain(domainRange=[-1, 3], interval=2),
            PropertyDomain(interval=2),
            False,
        ),
        (
            PropertyDomain(domainRange=[2, 10], interval=4),
            PropertyDomain(interval=2),
            True,
        ),
        (
            PropertyDomain(domainRange=[2, 10], interval=3),
            PropertyDomain(interval=2),
            False,
        ),
        (
            PropertyDomain(domainRange=[1, 9], interval=4),
            PropertyDomain(interval=2),
            False,
        ),
        (
            PropertyDomain(domainRange=[0.0, 0.6], interval=0.3),
            PropertyDomain(interval=0.1),
            True,
        ),
        (
            PropertyDomain(domainRange=[0.05, 0.65], interval=0.3),
            PropertyDomain(interval=0.1),
            False,
        ),
        # range with a single value: that value is a multiple of k
        (
            PropertyDomain(domainRange=[2, 3], interval=3),
            PropertyDomain(interval=2),
            True,
        ),
        (
            PropertyDomain(domainRange=[1, 2], interval=3),
            PropertyDomain(interval=2),
            False,
        ),
        (
            PropertyDomain(domainRange=[0.4, 0.7], interval=0.3),
            PropertyDomain(interval=0.1),
            True,
        ),
        (
            PropertyDomain(domainRange=[0.35, 0.6], interval=0.3),
            PropertyDomain(interval=0.1),
            False,
        ),
        # unbounded interval=i: i is a multiple of k
        (PropertyDomain(interval=4), PropertyDomain(interval=2), True),
        (PropertyDomain(interval=3), PropertyDomain(interval=2), False),
        (PropertyDomain(interval=1), PropertyDomain(interval=2), False),
        (PropertyDomain(interval=0.3), PropertyDomain(interval=0.1), True),
        (PropertyDomain(interval=0.35), PropertyDomain(interval=0.1), False),
        # BINARY: 0 and 1 are multiples of k (i.e. 1 is a multiple of k)
        (
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(interval=1),
            True,
        ),
        (
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(interval=2),
            False,
        ),
        (
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(interval=0.5),
            True,
        ),
        (
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(interval=0.3),
            False,
        ),
        # Non-discrete / non-binary types against unbounded discrete domain
        (
            PropertyDomain(domainRange=[0.0, 1.0]),
            PropertyDomain(interval=1),
            False,
        ),
        (
            PropertyDomain(values=["a", "b"]),
            PropertyDomain(interval=1),
            False,
        ),
        (
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
                values=["a", 2],
            ),
            PropertyDomain(interval=1),
            False,
        ),
        (
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
                values=["a"],
            ),
            PropertyDomain(interval=1),
            False,
        ),
    ],
)
def test_is_subdomain_of_unbounded_discrete_domain_rules(
    test_domain: PropertyDomain,
    outer_domain: PropertyDomain,
    expected: bool,
) -> None:
    """Checks isSubDomain against an enclosing unbounded discrete domain.

    Args:
        test_domain: The domain whose containment is tested.
        outer_domain: The enclosing unbounded discrete domain.
        expected: The expected result of test_domain.isSubDomain(outer_domain).
    """
    assert test_domain.isSubDomain(outer_domain) == expected


def test_open_categorical_variable_type_property_domain() -> None:
    import math

    import pydantic

    from ado.schema.domain import PropertyDomain, VariableTypeEnum

    d = PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE)
    # Type is set
    assert d.variableType == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    # valueInDomain always True
    assert d.valueInDomain("anything") is True
    assert d.valueInDomain(1234) is True
    assert d.valueInDomain([1, 2, 3]) is True
    # size is inf
    assert d.size == math.inf
    # domain_values raises ValueError
    with pytest.raises(
        ValueError,
        match="Cannot generate domain values for continuous, unknown or open categorical variables",
    ):
        _ = d.domain_values
    # isSubDomain only for open categorical
    d2 = PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE)
    assert d.isSubDomain(d2)
    # Not a subdomain of categorical
    d3 = PropertyDomain(values=["a", "b"])
    assert not d.isSubDomain(d3)
    # But categorical can be subdomain of open categorical
    assert d3.isSubDomain(d)

    # Check d.isSubDomain(OTHER) behaviour

    # Open categorical is not a subdomain of any other domain except UNKNOWN_VARIABLE_TYPE
    assert d.isSubDomain(
        PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    )
    # Open categorical is not a subdomain of continuous
    assert not d.isSubDomain(
        PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE)
    )
    # Open categorical is not a subdomain of discrete
    assert not d.isSubDomain(
        PropertyDomain(variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1)
    )

    # Check OTHER.isSubDomain(d) behaviour

    # Continuous is not a subdomain of open categorical
    assert not PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    ).isSubDomain(d)
    # Discrete with no bounds is not a subdomain of open categorical
    assert not PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
    ).isSubDomain(d)
    # Discrete with bounds is a subdomain of open categorical
    assert PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[0, 2],
        interval=1,
    ).isSubDomain(d)
    # Unknown is not a subdomain of open categorical
    assert not PropertyDomain(
        variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE
    ).isSubDomain(d)

    # Test serialization retains variable type
    dump = d.model_dump()
    assert dump["variableType"] == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    dser = PropertyDomain.model_validate(dump)
    assert dser.variableType == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE

    # Test values can be passed for open categorical
    d = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        values=["a", "b", "c"],
    )
    assert d.values == ["a", "b", "c"]
    assert d.variableType == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    # Test domain range cannot be passed for open categorical
    with pytest.raises(
        pydantic.ValidationError, match="1 validation error for PropertyDomain"
    ):
        d = PropertyDomain(
            variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
            domainRange=[0, 1],
        )
    # Test interval cannot be passed for open categorical
    with pytest.raises(
        pydantic.ValidationError, match="1 validation error for PropertyDomain"
    ):
        d = PropertyDomain(
            variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE, interval=1
        )

    # Test serialization retains variable type and values
    dump = d.model_dump()
    assert dump["variableType"] == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    assert dump["values"] == ["a", "b", "c"]
    dser = PropertyDomain.model_validate(dump)
    assert dser.variableType == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    assert dser.values == ["a", "b", "c"]


def test_binary_variable_type_with_invalid_single_true_value() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects single True value"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[True]
        )


def test_binary_variable_type_with_invalid_single_false_value() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects single False value"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[False]
        )


def test_binary_variable_type_with_invalid_single_numeric_one() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects single numeric value 1"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[1])


def test_binary_variable_type_with_invalid_single_numeric_zero() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects single numeric value 0"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[0])


def test_binary_variable_type_with_invalid_numeric_values() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects invalid numeric values like [2, 3]"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[2, 3]
        )


def test_binary_variable_type_with_invalid_string_values() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects string values"""
    with pytest.raises(
        ValueError,
        match="BINARY_VARIABLE_TYPE should not have values specified",
    ):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=["yes", "no"]
        )


def test_binary_variable_type_with_valid_boolean_values() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [False, True] for backwards compatibility"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[False, True]
    )
    assert domain.values == [False, True]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_valid_reversed_boolean_values() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [True, False] for backwards compatibility"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[True, False]
    )
    assert domain.values == [True, False]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_valid_numeric_values_zero_one() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [0, 1] for backwards compatibility (0==False, 1==True)"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[0, 1]
    )
    assert domain.values == [0, 1]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_valid_reversed_numeric_values() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [1, 0] for backwards compatibility (0==False, 1==True)"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[1, 0]
    )
    assert domain.values == [1, 0]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_valid_float_values() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [0.0, 1.0] for backwards compatibility (0.0==False, 1.0==True)"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[0.0, 1.0]
    )
    assert domain.values == [0.0, 1.0]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_valid_reversed_float_values() -> None:
    """Test that BINARY_VARIABLE_TYPE accepts [1.0, 0.0] for backwards compatibility (0.0==False, 1.0==True)"""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[1.0, 0.0]
    )
    assert domain.values == [1.0, 0.0]
    assert domain.domain_values == [False, True]


def test_binary_variable_type_with_no_values() -> None:
    """Test that BINARY_VARIABLE_TYPE with no values defaults to [False, True]"""
    domain = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    assert domain.values is None
    assert domain.domain_values == [False, True]


def test_binary_variable_type_rejects_interval() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects interval specification"""
    with pytest.raises(
        ValueError, match="A BINARY_VARIABLE_TYPE must not have interval specified"
    ):
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, interval=1)


def test_binary_variable_type_rejects_domain_range() -> None:
    """Test that BINARY_VARIABLE_TYPE rejects domainRange specification"""
    with pytest.raises(
        ValueError, match="A BINARY_VARIABLE_TYPE must not have domainRange specified"
    ):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, domainRange=[0, 1]
        )


def test_binary_variable_type_error_message_suggests_discrete() -> None:
    """Test that error message suggests using DISCRETE_VARIABLE_TYPE"""
    with pytest.raises(ValueError, match="use DISCRETE_VARIABLE_TYPE"):
        PropertyDomain(
            variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE, values=[True]
        )


def test_scaled_discrete_range_contains_matches_internal_range_values() -> None:
    """Test that ScaledDiscreteDomainRange.contains exactly matches list membership in _internal_range_values."""

    test_ranges = [
        (0, 10, 1),
        (0, 10, 2),
        (1, 9, 3),
        (-5, 5, 2),
        (0.0, 1.0, 0.2),
        (0.0, 1.0, 0.1),
        (0.1, 0.4, 0.1),
        (-1.5, 1.5, 0.5),
        (0.0, 1.0, 0.33),
        (-1.4285714286, -0.9285714286, 0.1),
        (-0.3333333333, 0.0666666667, 0.1),
    ]

    test_values = [
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        10,
        11,
        -1.5,
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
        1.2,
        0.2 + 1e-4,
        0.2 - 1e-4,
        0.2 + 1e-7,
        0.2 - 1e-7,
        0.1 + 0.2,
        True,
        False,
        np.bool(True),
        np.bool(False),
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
        "42",
        None,
        [1],
        {"a": 1},
        np.int64(1),
        np.float64(0.2),
    ]

    for lo, hi, step in test_ranges:
        ref = _internal_range_values(lo, hi, step)
        for v in test_values:
            expected = v in ref
            actual = ScaledDiscreteDomainRange.from_unscaled(lo, hi, step).contains(
                value=v
            )
            assert actual == expected, (
                f"Range ({lo}, {hi}, {step}) with value {v!r}: "
                f"expected {expected}, got {actual}"
            )


def test_domain_range_rejects_high_precision_float_bounds() -> None:
    """Test that domainRange bounds with more than 10 decimal places are rejected."""
    with pytest.raises(ValueError, match="10 decimal places"):
        PropertyDomain(domainRange=[-1 / 7, -1 / 7 + 0.5])


def test_interval_rejects_high_precision_float_interval() -> None:
    """Test that an interval with more than 10 decimal places is rejected."""
    with pytest.raises(ValueError, match="10 decimal places"):
        PropertyDomain(domainRange=[0, 1], interval=1 / 3)


def test_domain_accepts_float_values_within_supported_decimal_precision() -> None:
    """Test that float bounds and intervals with at most 10 decimal places are accepted."""
    domain = PropertyDomain(domainRange=[-0.1428571429, 0.3571428571], interval=0.1)
    assert domain.domainRange == [-0.1428571429, 0.3571428571]
    assert domain.interval == 0.1


def test_valueinDomain_accepts_all_domain_values_float_range() -> None:
    """Test that valueInDomain accepts every element of domain_values for a non-round float range."""
    domain = PropertyDomain(domainRange=[-1.4285714286, -0.9285714286], interval=0.1)
    assert len(domain.domain_values) > 0
    for v in domain.domain_values:
        assert domain.valueInDomain(v) is True


def test_discrete_variable_large_range_value_in_domain_performance() -> None:
    """Test that valueInDomain for DISCRETE_VARIABLE_TYPE with huge range is O(1) and instantaneous."""
    domain = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[0, 2147483647],
        interval=1,
    )

    assert domain.valueInDomain(0) is True
    assert domain.valueInDomain(42) is True
    assert domain.valueInDomain(1000000) is True
    assert domain.valueInDomain(2147483646) is True
    # Upper bound is exclusive
    assert domain.valueInDomain(2147483647) is False
    # Lower bound boundary
    assert domain.valueInDomain(-1) is False
    # Non-integer with interval 1
    assert domain.valueInDomain(42.5) is False
    assert domain.valueInDomain(1000000.4) is False
    assert domain.valueInDomain(1000000.5) is False
    # Boolean equality in list membership: True == 1, False == 0 (which are in [0, 2147483647))
    assert domain.valueInDomain(True) is True
    assert domain.valueInDomain(False) is True
    # Non-numeric / NaN
    assert domain.valueInDomain("42") is False
    assert domain.valueInDomain(float("nan")) is False


def test_valueInDomain_with_np_bool() -> None:
    """Test that np.bool values are handled consistently across all variable types in valueInDomain."""
    # CONTINUOUS with domainRange: np.bool(True)==1, np.bool(False)==0 are numeric
    cont_with_range = PropertyDomain(domainRange=[0, 2])
    assert cont_with_range.valueInDomain(np.bool(True)) is True
    assert cont_with_range.valueInDomain(np.bool(False)) is True

    # CONTINUOUS without domainRange: any numeric value accepted
    cont_no_range = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )
    assert cont_no_range.valueInDomain(np.bool(True)) is True
    assert cont_no_range.valueInDomain(np.bool(False)) is True

    # DISCRETE with domainRange: np.bool(True)==1, np.bool(False)==0
    disc_with_range = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[0, 2],
        interval=1,
    )
    assert disc_with_range.valueInDomain(np.bool(True)) is True
    assert disc_with_range.valueInDomain(np.bool(False)) is True

    # DISCRETE with explicit values
    disc_with_values = PropertyDomain(values=[0, 1, 2])
    assert disc_with_values.valueInDomain(np.bool(True)) is True
    assert disc_with_values.valueInDomain(np.bool(False)) is True

    # BINARY
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    assert binary.valueInDomain(np.bool(True)) is True
    assert binary.valueInDomain(np.bool(False)) is True

    # CATEGORICAL
    categorical = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=[True, False],
    )
    assert categorical.valueInDomain(np.bool(True)) is True
    assert categorical.valueInDomain(np.bool(False)) is True

    # UNKNOWN
    unknown = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    assert unknown.valueInDomain(np.bool(True)) is True
    assert unknown.valueInDomain(np.bool(False)) is True

    # OPEN_CATEGORICAL
    open_cat = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )
    assert open_cat.valueInDomain(np.bool(True)) is True
    assert open_cat.valueInDomain(np.bool(False)) is True


def test_property_domain_with_np_bool_values_classified_as_discrete() -> None:
    """A PropertyDomain whose values are all np.bool scalars should be classified as DISCRETE.

    NumPy scalar types (np.generic subclasses) are numeric but are not instances of
    numbers.Number, so they must be recognised as numeric values when auto-detecting
    the variable type.
    """
    domain = PropertyDomain(values=[np.bool(True), np.bool(False)])
    assert domain.variableType == VariableTypeEnum.DISCRETE_VARIABLE_TYPE


def test_categorical_domain_with_numeric_values_and_domain_range_is_accepted() -> None:
    """A CATEGORICAL domain with numeric values and a domainRange must not raise.

    When values are present, domainRange is silently discarded by the
    range_requirements validator, so supplying both is a valid combination.
    """
    domain = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=[1, 2, 3],
        domainRange=[1, 4],
    )
    assert domain.variableType == VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE
    assert domain.values == [1, 2, 3]
    # domainRange is nullified by range_requirements when values are present
    assert domain.domainRange is None


# ---------------------------------------------------------------------------
# Tests for PropertyDomain.overlaps()
# ---------------------------------------------------------------------------


def test_overlaps_continuous_with_continuous() -> None:
    """overlaps() between two continuous domains"""
    d1 = PropertyDomain(domainRange=[0, 10])
    d2 = PropertyDomain(domainRange=[5, 15])
    d3 = PropertyDomain(domainRange=[10, 20])  # shares no point with d1 ([0,10))
    unbounded = PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE)

    assert d1.overlaps(d2), "overlapping ranges should overlap (d1→d2)"
    assert d2.overlaps(d1), "overlapping ranges should overlap (d2→d1)"
    assert not d1.overlaps(d3), "[0,10) ∩ [10,20) should be empty"
    assert not d3.overlaps(d1), "[10,20) ∩ [0,10) should be empty"
    assert d1.overlaps(unbounded), "bounded overlaps unbounded"
    assert unbounded.overlaps(d1), "unbounded overlaps bounded"


def test_overlaps_continuous_with_discrete() -> None:
    """overlaps() between continuous and discrete domains"""
    cont = PropertyDomain(domainRange=[0, 10])
    disc_inside = PropertyDomain(values=[2, 4, 6])
    disc_outside = PropertyDomain(values=[10, 12])  # 10 is excluded from [0,10)
    disc_unbounded = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
    )

    assert cont.overlaps(disc_inside)
    assert disc_inside.overlaps(cont)
    assert not cont.overlaps(disc_outside)
    assert not disc_outside.overlaps(cont)
    assert cont.overlaps(disc_unbounded)
    assert disc_unbounded.overlaps(cont)


def test_overlaps_continuous_with_binary() -> None:
    """overlaps() between continuous and binary domains"""
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    cont_contains_binary = PropertyDomain(domainRange=[-1, 2])  # contains 0 and 1
    cont_missing_one = PropertyDomain(domainRange=[0, 1])  # 0 in, 1 excluded
    cont_no_binary = PropertyDomain(domainRange=[-5, -1])

    assert cont_contains_binary.overlaps(binary)
    assert binary.overlaps(cont_contains_binary)
    assert cont_missing_one.overlaps(binary), "0 is in [0,1)"
    assert not cont_no_binary.overlaps(binary)


def test_overlaps_continuous_with_categorical() -> None:
    """Continuous and categorical domains overlap if a categorical number or boolean is in the continuous domain"""
    cont = PropertyDomain(domainRange=[0, 10])
    unbounded_cont = PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
    )
    non_numeric_cat = PropertyDomain(values=["A", "B"])
    assert not cont.overlaps(non_numeric_cat)
    assert not non_numeric_cat.overlaps(cont)
    assert not unbounded_cont.overlaps(non_numeric_cat)

    for overlapping_cat in (
        PropertyDomain(values=["A", 3]),
        PropertyDomain(values=["A", True]),
    ):
        assert cont.overlaps(overlapping_cat)
        assert overlapping_cat.overlaps(cont)
        assert unbounded_cont.overlaps(overlapping_cat)

    out_of_range_cat = PropertyDomain(values=["A", 10, 11])
    assert not cont.overlaps(out_of_range_cat)
    assert not out_of_range_cat.overlaps(cont)


def test_overlaps_continuous_with_unknown_and_open_cat() -> None:
    """UNKNOWN and OPEN_CATEGORICAL always overlap continuous"""
    cont = PropertyDomain(domainRange=[0, 10])
    unknown = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    open_cat = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )

    assert cont.overlaps(unknown)
    assert unknown.overlaps(cont)
    assert cont.overlaps(open_cat)
    assert open_cat.overlaps(cont)


def test_overlaps_discrete_with_discrete() -> None:
    """overlaps() between two discrete domains"""
    d1 = PropertyDomain(values=[1, 2, 3])
    d2 = PropertyDomain(values=[3, 4, 5])  # shares 3
    d3 = PropertyDomain(values=[4, 5, 6])  # no intersection with d1
    unbounded1 = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
    )
    unbounded2 = PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=2
    )

    assert d1.overlaps(d2), "shared value 3 → overlap (d1→d2)"
    assert d2.overlaps(d1), "shared value 3 → overlap (d2→d1)"
    assert not d1.overlaps(d3)
    assert not d3.overlaps(d1)
    assert unbounded1.overlaps(unbounded2), "unbounded discrete domains overlap"
    assert unbounded1.overlaps(d1), "unbounded discrete overlaps bounded"


def test_overlaps_discrete_with_categorical() -> None:
    """overlaps() between discrete and categorical domains"""
    disc = PropertyDomain(values=[1, 2, 3])
    cat_shared = PropertyDomain(values=[3, "X"])  # 3 is shared
    cat_no_shared = PropertyDomain(values=["X", "Y"])

    assert disc.overlaps(cat_shared)
    assert cat_shared.overlaps(disc)
    assert not disc.overlaps(cat_no_shared)
    assert not cat_no_shared.overlaps(disc)


def test_overlaps_discrete_with_binary() -> None:
    """overlaps() between discrete and binary domains"""
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    disc_with_zero = PropertyDomain(values=[0, 5])
    disc_with_one = PropertyDomain(values=[1, 5])
    disc_no_binary = PropertyDomain(values=[2, 3])

    assert disc_with_zero.overlaps(binary)
    assert binary.overlaps(disc_with_zero)
    assert disc_with_one.overlaps(binary)
    assert binary.overlaps(disc_with_one)
    assert not disc_no_binary.overlaps(binary)
    assert not binary.overlaps(disc_no_binary)


def test_overlaps_categorical_with_categorical() -> None:
    """overlaps() between two categorical domains"""
    c1 = PropertyDomain(values=["A", "B", "C"])
    c2 = PropertyDomain(values=["C", "D"])  # shares C
    c3 = PropertyDomain(values=["D", "E"])  # no intersection

    assert c1.overlaps(c2)
    assert c2.overlaps(c1)
    assert not c1.overlaps(c3)
    assert not c3.overlaps(c1)


def test_overlaps_categorical_with_binary() -> None:
    """overlaps() between categorical and binary domains"""
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    cat_has_zero = PropertyDomain(values=[0, "X"])
    cat_no_binary = PropertyDomain(values=["X", "Y"])

    assert cat_has_zero.overlaps(binary)
    assert binary.overlaps(cat_has_zero)
    assert not cat_no_binary.overlaps(binary)
    assert not binary.overlaps(cat_no_binary)


def test_overlaps_binary_with_binary() -> None:
    """Two binary domains always overlap (both are {0,1})"""
    b1 = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    b2 = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    assert b1.overlaps(b2)
    assert b2.overlaps(b1)


def test_overlaps_unknown_always_true() -> None:
    """UNKNOWN domains overlap with everything"""
    unknown = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    others = [
        PropertyDomain(domainRange=[0, 10]),
        PropertyDomain(values=[1, 2, 3]),
        PropertyDomain(values=["A", "B"]),
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
        PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE),
        PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE),
    ]
    for other in others:
        assert unknown.overlaps(other), f"UNKNOWN should overlap {other.variableType}"
        assert other.overlaps(unknown), f"{other.variableType} should overlap UNKNOWN"


def test_overlaps_open_categorical_always_true() -> None:
    """OPEN_CATEGORICAL domains overlap with everything"""
    open_cat = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )
    others = [
        PropertyDomain(domainRange=[0, 10]),
        PropertyDomain(values=[1, 2, 3]),
        PropertyDomain(values=["A", "B"]),
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
        PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE),
        PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE),
    ]
    for other in others:
        assert open_cat.overlaps(other), f"OPEN_CAT should overlap {other.variableType}"
        assert other.overlaps(open_cat), f"{other.variableType} should overlap OPEN_CAT"


# ---------------------------------------------------------------------------
# Consistency of PropertyDomain.overlaps() and PropertyDomain.intersection()
# ---------------------------------------------------------------------------

_CONSISTENCY_UNBOUNDED_GRID_STEPS = (1, 2, 4, 0.1)

CONSISTENCY_DOMAINS = [
    # Continuous
    pytest.param(PropertyDomain(domainRange=[0, 10]), id="cont-0-10"),
    pytest.param(PropertyDomain(domainRange=[5, 15]), id="cont-5-15"),
    pytest.param(PropertyDomain(domainRange=[10, 20]), id="cont-10-20"),
    pytest.param(PropertyDomain(domainRange=[-5, -1]), id="cont-neg"),
    pytest.param(PropertyDomain(domainRange=[0, 1]), id="cont-0-1"),
    pytest.param(PropertyDomain(domainRange=[1, 3]), id="cont-1-3"),
    pytest.param(PropertyDomain(domainRange=[0.05, 1]), id="cont-0.05-1"),
    pytest.param(
        PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE),
        id="cont-unbounded",
    ),
    # Discrete with explicit values
    pytest.param(PropertyDomain(values=[1, 2, 3]), id="values-1-2-3"),
    pytest.param(PropertyDomain(values=[3, 4, 5]), id="values-3-4-5"),
    pytest.param(PropertyDomain(values=[4, 5, 6]), id="values-4-5-6"),
    pytest.param(PropertyDomain(values=[0, 5]), id="values-0-5"),
    pytest.param(PropertyDomain(values=[10, 11]), id="values-10-11"),
    pytest.param(PropertyDomain(values=[0, 1]), id="values-0-1"),
    pytest.param(PropertyDomain(values=[True, False]), id="values-bool"),
    # Discrete grids
    pytest.param(PropertyDomain(domainRange=[0, 20], interval=2), id="grid-0-20-2"),
    pytest.param(PropertyDomain(domainRange=[1, 20], interval=2), id="grid-1-20-2"),
    pytest.param(PropertyDomain(domainRange=[3, 30], interval=6), id="grid-3-30-6"),
    pytest.param(PropertyDomain(domainRange=[4, 40], interval=6), id="grid-4-40-6"),
    pytest.param(PropertyDomain(domainRange=[0, 10], interval=1), id="grid-0-10-1"),
    pytest.param(PropertyDomain(domainRange=[10, 20], interval=1), id="grid-10-20-1"),
    pytest.param(PropertyDomain(domainRange=[0, 1], interval=0.1), id="grid-0-1-0.1"),
    *[
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=step
            ),
            id=f"grid-unbounded-{step}",
        )
        for step in _CONSISTENCY_UNBOUNDED_GRID_STEPS
    ],
    # Categorical
    pytest.param(PropertyDomain(values=["a", "b", "c"]), id="cat-a-b-c"),
    pytest.param(PropertyDomain(values=["b", "c", "d"]), id="cat-b-c-d"),
    pytest.param(PropertyDomain(values=["x"]), id="cat-x"),
    pytest.param(PropertyDomain(values=["a", 3]), id="cat-a-3"),
    pytest.param(PropertyDomain(values=["a", 10, 11]), id="cat-a-10-11"),
    pytest.param(PropertyDomain(values=["a", True]), id="cat-a-true"),
    pytest.param(PropertyDomain(values=[True, False, "x"]), id="cat-bool-x"),
    pytest.param(PropertyDomain(values=[0, "x"]), id="cat-0-x"),
    pytest.param(PropertyDomain(values=[3, "a", "b"]), id="cat-3-a-b"),
    # Binary, unknown and open categorical
    pytest.param(
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
        id="binary",
    ),
    pytest.param(
        PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE),
        id="unknown",
    ),
    pytest.param(
        PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE),
        id="open-categorical",
    ),
    pytest.param(
        PropertyDomain(
            values=["a"], variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
        ),
        id="open-categorical-with-values",
    ),
]

# Points used to compare domains by membership. They cover the integers, the
# halves and the tenths around every bound and grid above, booleans, and strings.
CONSISTENCY_PROBE_POINTS = [
    *range(-6, 42),
    *[step / 2 for step in range(-12, 84)],
    *[step / 10 for step in range(-10, 31)],
    0.05,
    True,
    False,
    "a",
    "b",
    "c",
    "d",
    "x",
    "A",
]


def probe_membership(domain: PropertyDomain, point: object) -> bool:
    """Returns whether point is in domain, treating incomparable types as outside

    Args:
        domain: The domain to test membership in.
        point: The point to test.

    Returns:
        True if the point is in the domain.
    """
    try:
        return domain.valueInDomain(point)
    except TypeError:
        return False


@pytest.mark.parametrize("first", CONSISTENCY_DOMAINS)
def test_overlaps_and_intersection_agree_for_every_domain_pair(
    first: PropertyDomain,
) -> None:
    """overlaps() is True exactly when intersection() returns a domain

    Domains overlap exactly when they share a probe point. The intersection
    contains exactly the probe points that are in both domains, and
    intersection() returns None for domains that do not overlap. Every probe
    point of a domain that isSubDomain() reports as a subdomain is in the other
    domain.

    Args:
        first: The first domain of the pairs tested.
    """
    for second in [parameter.values[0] for parameter in CONSISTENCY_DOMAINS]:
        overlaps = first.overlaps(second)
        assert second.overlaps(first) is overlaps, f"{first} vs {second}"

        shares_probe_point = any(
            probe_membership(first, point) and probe_membership(second, point)
            for point in CONSISTENCY_PROBE_POINTS
        )
        assert overlaps == shares_probe_point, f"{first} vs {second}"

        if first.isSubDomain(second):
            assert all(
                probe_membership(second, point)
                for point in CONSISTENCY_PROBE_POINTS
                if probe_membership(first, point)
            ), f"{first} is not a subdomain of {second}"

        for left, right in [(first, second), (second, first)]:
            result = left.intersection(right)
            assert (result is not None) == shares_probe_point, f"{left} vs {right}"
            if result is None:
                continue

            assert PropertyDomain.model_validate(result.model_dump()) == result
            for point in CONSISTENCY_PROBE_POINTS:
                assert probe_membership(result, point) == (
                    probe_membership(left, point) and probe_membership(right, point)
                ), f"{point!r} in {left} intersect {right} = {result}"


def test_overlaps_of_identifier_domains_matches_intersection() -> None:
    """Identifier domains overlap only if equal, or with UNKNOWN domains"""
    identifier = PropertyDomain(
        values=["identifier-1"], variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE
    )
    other_identifier = PropertyDomain(
        values=["identifier-2"], variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE
    )
    unknown = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    non_identifier_domains = [
        PropertyDomain(domainRange=[0, 10]),
        PropertyDomain(values=["identifier-1"]),
        PropertyDomain(variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE),
    ]

    assert identifier.overlaps(identifier)
    assert identifier.overlaps(unknown)
    assert unknown.overlaps(identifier)
    assert not identifier.overlaps(other_identifier)
    assert not other_identifier.overlaps(identifier)
    assert identifier.intersection(other_identifier) is None
    assert other_identifier.intersection(identifier) is None
    for domain in non_identifier_domains:
        assert not identifier.overlaps(domain)
        assert not domain.overlaps(identifier)
        assert identifier.intersection(domain) is None
        assert domain.intersection(identifier) is None


# ---------------------------------------------------------------------------
# Tests for ScaledDiscreteDomainRange.intersection() and PropertyDomain.intersection()
# ---------------------------------------------------------------------------


def test_scaled_discrete_domain_range_intersection_aligns_offset_grids() -> None:
    """The intersection of offset grids is the grid of shared values"""
    # [1, 4, 7, ..., 28] and [2, 7, 12, ..., 27] share 7 and 22
    first = ScaledDiscreteDomainRange.from_unscaled(lower=1, upper=30, interval=3)
    second = ScaledDiscreteDomainRange.from_unscaled(lower=2, upper=30, interval=5)
    expected = ScaledDiscreteDomainRange.from_unscaled(lower=7, upper=30, interval=15)

    assert first.intersection(second) == expected
    assert second.intersection(first) == expected


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param((0, 20, 2), (1, 20, 2), id="interleaved-grids"),
        pytest.param((0, 10, 1), (10, 20, 1), id="adjacent-windows"),
        pytest.param((0, 0, 1), (0, 10, 1), id="empty-range"),
    ],
)
def test_scaled_discrete_domain_range_intersection_is_none_when_disjoint(
    first: tuple[int, int, int], second: tuple[int, int, int]
) -> None:
    """Ranges with no shared element have no intersection

    Args:
        first: The lower bound, upper bound and interval of the first range.
        second: The lower bound, upper bound and interval of the second range.
    """
    first_range = ScaledDiscreteDomainRange.from_unscaled(
        lower=first[0], upper=first[1], interval=first[2]
    )
    second_range = ScaledDiscreteDomainRange.from_unscaled(
        lower=second[0], upper=second[1], interval=second[2]
    )

    assert first_range.intersection(second_range) is None
    assert second_range.intersection(first_range) is None
    assert not first_range.overlaps(second_range)


def test_intersection_of_equal_domains_returns_self() -> None:
    """Equal domains, including identifier domains, intersect to the first domain"""
    first = PropertyDomain(domainRange=[0, 10])
    second = PropertyDomain(domainRange=[0, 10])

    assert first.intersection(second) is first

    first_identifier = PropertyDomain(
        values=["identifier-1"], variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE
    )
    second_identifier = PropertyDomain(
        values=["identifier-1"], variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE
    )

    assert first_identifier.intersection(second_identifier) is first_identifier


def test_intersection_with_unknown_domain_returns_other_domain() -> None:
    """UNKNOWN is the identity of the intersection, including for identifiers"""
    unknown = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    identifier = PropertyDomain(
        values=["identifier-1"], variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE
    )
    others = [
        PropertyDomain(domainRange=[0, 10]),
        PropertyDomain(values=["A", "B"]),
        identifier,
    ]

    for other in others:
        assert unknown.intersection(other) is other
        assert other.intersection(unknown) is other


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(domainRange=[5, 15]),
            PropertyDomain(domainRange=[5, 10]),
            id="continuous-continuous",
        ),
        pytest.param(
            PropertyDomain(values=["a", "b", "c"]),
            PropertyDomain(values=["b", "c", "d"]),
            PropertyDomain(values=["b", "c"]),
            id="categorical-categorical",
        ),
        pytest.param(
            PropertyDomain(values=[1, 2, 3, 4]),
            PropertyDomain(values=[3, 4, 5]),
            PropertyDomain(values=[3, 4]),
            id="explicit-explicit",
        ),
        pytest.param(
            PropertyDomain(values=[1, 2, 3, 4, 5, 6]),
            PropertyDomain(domainRange=[0, 10], interval=2),
            PropertyDomain(values=[2, 4, 6]),
            id="explicit-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 100], interval=6),
            PropertyDomain(domainRange=[0, 100], interval=4),
            PropertyDomain(domainRange=[0, 100], interval=12),
            id="grid-grid-lcm-interval",
        ),
        pytest.param(
            PropertyDomain(domainRange=[1, 30], interval=3),
            PropertyDomain(domainRange=[2, 30], interval=5),
            PropertyDomain(domainRange=[7, 30], interval=15),
            id="grid-grid-offset-lattice",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 30], interval=3),
            PropertyDomain(domainRange=[0, 12], interval=2),
            PropertyDomain(domainRange=[0, 12], interval=6),
            id="grid-grid-different-upper-bounds",
        ),
        pytest.param(
            PropertyDomain(domainRange=[4, 40], interval=6),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=4
            ),
            PropertyDomain(domainRange=[4, 40], interval=12),
            id="bounded-grid-unbounded-grid",
        ),
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=0.1
            ),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=0.25
            ),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=0.5
            ),
            id="unbounded-unbounded-float-lcm",
        ),
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=2
            ),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=3
            ),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=6
            ),
            id="unbounded-unbounded-int-lcm",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0.5, 10]),
            PropertyDomain(domainRange=[0, 20], interval=3),
            PropertyDomain(domainRange=[3, 10], interval=3),
            id="continuous-bounded-grid-rounds-lower-up-to-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0.5, 30]),
            PropertyDomain(domainRange=[0, 20], interval=3),
            PropertyDomain(domainRange=[3, 20], interval=3),
            id="continuous-bounded-grid-clips-upper-to-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[3, 20]),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=4
            ),
            PropertyDomain(domainRange=[4, 20], interval=4),
            id="continuous-unbounded-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[-5, 5]),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=3
            ),
            PropertyDomain(domainRange=[-3, 5], interval=3),
            id="continuous-unbounded-grid-negative-lower",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0.05, 1]),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=0.1
            ),
            PropertyDomain(domainRange=[0.1, 1], interval=0.1),
            id="continuous-unbounded-float-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(values=[2, 4, 12]),
            PropertyDomain(values=[2, 4]),
            id="continuous-explicit",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(values=["a", 3, 5, 12, True]),
            PropertyDomain(values=[3, 5, 1]),
            id="continuous-categorical-keeps-numbers-and-booleans-as-integers",
        ),
        pytest.param(
            PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE),
            PropertyDomain(values=["a", 4, True]),
            PropertyDomain(values=[4, 1]),
            id="unbounded-continuous-categorical",
        ),
        pytest.param(
            PropertyDomain(values=[0, 1, 2]),
            PropertyDomain(values=[True, False, "a"]),
            PropertyDomain(values=[1, 0]),
            id="explicit-categorical-booleans",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10], interval=2),
            PropertyDomain(values=["a", 2, 3, 4, True]),
            PropertyDomain(values=[2, 4]),
            id="grid-categorical",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 1]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[0]),
            id="continuous-binary-only-zero",
        ),
        pytest.param(
            PropertyDomain(domainRange=[1, 5]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[1]),
            id="continuous-binary-only-one",
        ),
        pytest.param(
            PropertyDomain(values=[0, 5]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[0]),
            id="explicit-binary",
        ),
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=2
            ),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[0]),
            id="unbounded-grid-binary",
        ),
        pytest.param(
            PropertyDomain(values=[1, "x"]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[1]),
            id="categorical-binary-only-one",
        ),
        pytest.param(
            PropertyDomain(values=[False, "x"]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            PropertyDomain(values=[0]),
            id="categorical-binary-false-counts-as-zero",
        ),
    ],
)
def test_intersection_of_non_nested_domains(
    first: PropertyDomain, second: PropertyDomain, expected: PropertyDomain
) -> None:
    """Non-nested domains intersect to the domain of their common points

    Args:
        first: The first domain to intersect.
        second: The second domain to intersect.
        expected: The expected intersection.
    """
    result = first.intersection(second)

    assert first.overlaps(second)
    assert second.overlaps(first)
    assert result == expected
    assert second.intersection(first) == expected
    assert PropertyDomain.model_validate(result.model_dump()) == result


def test_intersection_of_binary_with_domains_containing_both_values_is_binary() -> None:
    """A domain containing 0 and 1 intersects binary to binary"""
    binary = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    others = [
        PropertyDomain(domainRange=[-1, 2]),
        PropertyDomain(values=[0, 1, 5]),
        PropertyDomain(values=[0, 1, "x"]),
        binary,
    ]

    for other in others:
        for result in (binary.intersection(other), other.intersection(binary)):
            assert result.variableType == VariableTypeEnum.BINARY_VARIABLE_TYPE

    for other in others[:-1]:
        result = intersect_with_binary_domain(other, ProbabilityFunction())
        assert result == binary


def test_intersection_of_open_categorical_with_enumerable_domains_returns_them() -> (
    None
):
    """Open categorical contains every enumerable domain"""
    open_categorical = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )
    others = [
        PropertyDomain(domainRange=[0, 10], interval=2),
        PropertyDomain(values=["A", "B"]),
        PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
    ]

    for other in others:
        assert open_categorical.intersection(other) == other
        assert other.intersection(open_categorical) == other

    other_open_categorical = PropertyDomain(
        values=["A"], variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )
    assert (
        open_categorical.intersection(other_open_categorical).variableType
        == VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )


@pytest.mark.parametrize(
    "unconstrained_variable_type",
    [
        VariableTypeEnum.UNKNOWN_VARIABLE_TYPE,
        VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
    ],
)
@pytest.mark.parametrize(
    "other_domain_arguments",
    [
        pytest.param({"domainRange": [0, 10]}, id="continuous"),
        pytest.param({"domainRange": [0, 10], "interval": 2}, id="grid"),
        pytest.param({"values": [1, 2]}, id="explicit"),
        pytest.param({"values": ["a", "b"]}, id="categorical"),
        pytest.param(
            {"variableType": VariableTypeEnum.BINARY_VARIABLE_TYPE}, id="binary"
        ),
    ],
)
def test_intersection_with_unconstrained_domain_keeps_probability_function(
    unconstrained_variable_type: VariableTypeEnum, other_domain_arguments: dict
) -> None:
    """UNKNOWN and OPEN_CATEGORICAL domains return the other domain unchanged

    Args:
        unconstrained_variable_type: The variable type of the unconstrained domain.
        other_domain_arguments: The arguments of the other domain, which has a
            non-default probability function.
    """
    unconstrained = PropertyDomain(variableType=unconstrained_variable_type)
    other = PropertyDomain(
        **other_domain_arguments,
        probabilityFunction=ProbabilityFunction(
            identifier=ProbabilityFunctionsEnum.NORMAL, parameters={"mean": 5}
        ),
    )

    assert unconstrained.intersection(other) is other
    assert other.intersection(unconstrained) is other
    assert unconstrained.overlaps(other)
    assert other.overlaps(unconstrained)


@pytest.mark.parametrize(
    "numeric_domain",
    [
        pytest.param(PropertyDomain(domainRange=[0, 10]), id="continuous"),
        pytest.param(
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
            ),
            id="unbounded-grid",
        ),
    ],
)
def test_intersection_of_open_categorical_with_numeric_domain_returns_numeric_domain(
    numeric_domain: PropertyDomain,
) -> None:
    """Open categorical does not constrain domains that are not enumerable

    Args:
        numeric_domain: A domain that cannot be enumerated.
    """
    open_categorical = PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE
    )

    assert open_categorical.overlaps(numeric_domain)
    assert open_categorical.intersection(numeric_domain) == numeric_domain
    assert numeric_domain.intersection(open_categorical) == numeric_domain


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(domainRange=[10, 20]),
            id="continuous-continuous",
        ),
        pytest.param(
            PropertyDomain(values=["a"]),
            PropertyDomain(values=["b"]),
            id="categorical-categorical",
        ),
        pytest.param(
            PropertyDomain(values=[1, 2]),
            PropertyDomain(values=[3]),
            id="explicit-explicit",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 20], interval=2),
            PropertyDomain(domainRange=[1, 20], interval=2),
            id="grid-grid-interleaved",
        ),
        pytest.param(
            PropertyDomain(domainRange=[3, 30], interval=6),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=4
            ),
            id="bounded-grid-unbounded-grid",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(domainRange=[10, 20], interval=1),
            id="continuous-grid-outside-bounds",
        ),
        pytest.param(
            PropertyDomain(domainRange=[1, 3]),
            PropertyDomain(
                variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=4
            ),
            id="continuous-unbounded-grid-without-multiple",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(values=[10, 11]),
            id="continuous-explicit",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10]),
            PropertyDomain(values=["a", 10]),
            id="continuous-categorical",
        ),
        pytest.param(
            PropertyDomain(domainRange=[0, 10], interval=2),
            PropertyDomain(values=["a", 3]),
            id="grid-categorical",
        ),
        pytest.param(
            PropertyDomain(domainRange=[2, 5]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            id="continuous-binary",
        ),
        pytest.param(
            PropertyDomain(values=[2, 3]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            id="explicit-binary",
        ),
        pytest.param(
            PropertyDomain(values=["x"]),
            PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE),
            id="categorical-binary",
        ),
    ],
)
def test_intersection_of_disjoint_domains_is_none(
    first: PropertyDomain, second: PropertyDomain
) -> None:
    """Domains with no common point have no intersection

    Args:
        first: The first domain to intersect.
        second: The second domain to intersect.
    """
    assert first.intersection(second) is None
    assert second.intersection(first) is None


def test_intersection_probability_function_handling() -> None:
    """Subdomains and overlapping domains keep a shared probability function or reset it."""
    normal = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.NORMAL, parameters={"mean": 5}
    )
    other_normal = ProbabilityFunction(
        identifier=ProbabilityFunctionsEnum.NORMAL, parameters={"mean": 7}
    )

    # A subdomain with the same probability function is preserved
    outer_same = PropertyDomain(domainRange=[0, 10], probabilityFunction=normal)
    inner_same = PropertyDomain(domainRange=[2, 5], probabilityFunction=normal)
    assert outer_same.intersection(inner_same) is inner_same
    assert inner_same.intersection(outer_same) is inner_same

    # A subdomain with a differing probability function resets to the default
    outer = PropertyDomain(domainRange=[0, 10])
    inner = PropertyDomain(domainRange=[2, 5], probabilityFunction=normal)
    assert outer.intersection(inner).probabilityFunction == ProbabilityFunction()
    assert inner.intersection(outer).probabilityFunction == ProbabilityFunction()

    # Identical ranges with differing probability functions reset to the default
    same_range_first = PropertyDomain(domainRange=[0, 10], probabilityFunction=normal)
    same_range_second = PropertyDomain(
        domainRange=[0, 10], probabilityFunction=other_normal
    )
    assert (
        same_range_first.intersection(same_range_second).probabilityFunction
        == ProbabilityFunction()
    )
    assert (
        same_range_second.intersection(same_range_first).probabilityFunction
        == ProbabilityFunction()
    )

    # A new domain keeps a probability function shared by both parents
    first = PropertyDomain(domainRange=[0, 10], probabilityFunction=normal)
    second = PropertyDomain(domainRange=[5, 15], probabilityFunction=normal)
    assert first.intersection(second).probabilityFunction == normal

    # A new domain resets differing probability functions to the default
    differing = PropertyDomain(domainRange=[5, 15], probabilityFunction=other_normal)
    assert first.intersection(differing).probabilityFunction == ProbabilityFunction()
    assert (
        first.intersection(PropertyDomain(domainRange=[5, 15])).probabilityFunction
        == ProbabilityFunction()
    )


# ---------------------------------------------------------------------------
# Tests for PropertyDomain.compact_representation
# ---------------------------------------------------------------------------


def test_compact_representation_continuous_with_range() -> None:
    """Continuous domain with a range renders as [lo, hi)."""
    domain = PropertyDomain(domainRange=[270, 300])
    assert domain.compact_representation() == "[270, 300)"


def test_compact_representation_continuous_no_range() -> None:
    """Continuous domain without a range renders as a hyphen placeholder."""
    domain = PropertyDomain(variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE)
    assert domain.compact_representation() == "-"


def test_compact_representation_discrete_range_and_interval() -> None:
    """Discrete domain with range + interval renders as [lo, hi) @ step."""
    domain = PropertyDomain(domainRange=[0, 20], interval=5)
    assert domain.compact_representation() == "[0, 20) @ 5"


def test_compact_representation_discrete_explicit_values_no_truncation() -> None:
    """Discrete domain with explicit numeric values renders full list."""
    domain = PropertyDomain(values=[0, 1, 5])
    assert domain.compact_representation() == "[0, 1, 5]"


def test_compact_representation_discrete_explicit_values_truncated() -> None:
    """Discrete domain truncates in the middle, showing first and last items."""
    domain = PropertyDomain(values=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    result = domain.compact_representation(max_items=3)
    # max_items=3 → head=ceil(3/2)=2, tail=1 → [0, 1, ..., 9] (+7 more)
    assert result == "[0, 1, ..., 9] (+7 more)"


def test_compact_representation_categorical_full() -> None:
    """Categorical domain with string values renders quoted full list."""
    domain = PropertyDomain(values=["A", "B", "C"])
    assert domain.compact_representation() == "['A', 'B', 'C']"


def test_compact_representation_categorical_truncated() -> None:
    """Categorical domain truncates in the middle, showing first and last items."""
    domain = PropertyDomain(values=["A", "B", "C", "D", "E"])
    result = domain.compact_representation(max_items=3)
    # max_items=3 → head=ceil(3/2)=2, tail=1 → ['A', 'B', ..., 'E'] (+2 more)
    assert result == "['A', 'B', ..., 'E'] (+2 more)"


def test_compact_representation_open_categorical() -> None:
    """Open-categorical domain with values renders as a list."""
    domain = PropertyDomain(
        values=["X", "Y"],
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
    )
    assert domain.compact_representation() == "['X', 'Y']"


def test_compact_representation_binary() -> None:
    """Binary domain renders as ['False', 'True']."""
    domain = PropertyDomain(variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE)
    assert domain.compact_representation() == "['False', 'True']"


def test_compact_representation_identifier() -> None:
    """Identifier domain renders its identifier value."""
    domain = PropertyDomain(
        values=["identifier-1"],
        variableType=VariableTypeEnum.IDENTIFIER_VARIABLE_TYPE,
    )
    assert domain.compact_representation() == "['identifier-1']"


def test_compact_representation_unknown() -> None:
    """Unknown domain renders as a hyphen placeholder."""
    domain = PropertyDomain(variableType=VariableTypeEnum.UNKNOWN_VARIABLE_TYPE)
    assert domain.compact_representation() == "-"


# ---------------------------------------------------------------------------
# Tests for _internal_range_values
# ---------------------------------------------------------------------------


def test_internal_range_values_integer_path_returns_native_int() -> None:
    """Elements must be native Python int, not numpy.int64."""
    values = _internal_range_values(0, 10, 1)
    for v in values:
        assert type(v) is int, f"Expected native int, got {type(v)}"


def test_internal_range_values_float_path_returns_native_float() -> None:
    """Elements must be native Python float, not numpy.float64."""
    values = _internal_range_values(0.0, 1.0, 0.1)
    for v in values:
        assert type(v) is float, f"Expected native float, got {type(v)}"


def test_internal_range_values_integer_upper_bound_excluded() -> None:
    """Upper bound must not appear in the result (half-open interval)."""
    values = _internal_range_values(0, 10, 1)
    assert 10 not in values
    assert values == list(range(10))


def test_internal_range_values_float_upper_bound_excluded() -> None:
    """Upper bound must not appear even when float arithmetic hits it exactly."""
    # 0.1 * 4 == 0.4 in IEEE 754, so the last step lands exactly on the upper bound.
    values = _internal_range_values(0.1, 0.4, 0.1)
    assert 0.4 not in values
    assert values == pytest.approx([0.1, 0.2, 0.3])


def test_internal_range_values_single_element() -> None:
    """When the range spans exactly one step, only the lower bound is returned."""
    assert _internal_range_values(5, 6, 1) == [5]
    assert _internal_range_values(0.5, 1.0, 0.5) == [0.5]


def test_internal_range_values_large_integer_step() -> None:
    """Interval larger than the range still produces only the lower bound."""
    assert _internal_range_values(0, 5, 10) == [0]


def test_internal_range_values_negative_lower_bound() -> None:
    """Negative lower bounds are handled correctly."""
    values = _internal_range_values(-3, 3, 1)
    assert values == [-3, -2, -1, 0, 1, 2]
    assert 3 not in values


def test_internal_range_values_integer_list_not_in_domain() -> None:
    """Regression: numpy.int64 elements falsely reported a list as in-domain.

    With the old list(np.arange(...)), np.int64(1) == [1] returned array([True]),
    which is truthy, so `[1] in range_values` was True.  With .tolist() the
    elements are native int and `int(1) == [1]` is False.
    """
    values = _internal_range_values(0, 10, 1)
    assert [1] not in values, (
        "A Python list [1] must not compare equal to the integer 1 in the range"
    )


def test_internal_range_values_float_list_not_in_domain() -> None:
    """Same numpy scalar regression for the float path."""
    values = _internal_range_values(0.0, 1.0, 0.1)
    assert [0.5] not in values, (
        "A Python list [0.5] must not compare equal to the float 0.5 in the range"
    )


def test_internal_range_values_exact_upper_equal_to_lower() -> None:
    """When lower == upper no values fall in the half-open interval."""
    values = _internal_range_values(5, 5, 1)
    # floor((5-5)/1) + 1 == 1, values == [5], last == upper → strip → []
    assert values == []


def test_internal_range_values_non_unit_float_interval() -> None:
    """Non-trivial float step with a non-unit multiplier."""
    values = _internal_range_values(0.0, 1.0, 0.25)
    assert values == pytest.approx([0.0, 0.25, 0.5, 0.75])
    assert 1.0 not in values


def test_internal_range_values_int_interval_does_not_skip_values() -> None:
    """Integer path with a step >1 must not skip values inside the range."""
    values = _internal_range_values(0, 10, 2)
    assert values == [0, 2, 4, 6, 8]


def test_internal_range_values_mixed_int_float_uses_float_path() -> None:
    """Mixing int lower/upper with a float interval must trigger the float path."""
    values = _internal_range_values(0, 1, 0.5)
    for v in values:
        assert type(v) is float, f"Expected float, got {type(v)}"
    assert values == pytest.approx([0.0, 0.5])


@pytest.mark.parametrize("invalid_interval", [0, -1, 0.0, -0.5])
def test_property_domain_rejects_non_positive_interval(
    invalid_interval: float,
) -> None:
    """Test that PropertyDomain rejects zero and negative interval values.

    Args:
        invalid_interval: Non-positive interval value.
    """
    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(domainRange=[0, 10], interval=invalid_interval)

    with pytest.raises(pydantic.ValidationError):
        PropertyDomain(interval=invalid_interval)


@pytest.mark.parametrize("valid_interval", [1, 2, 0.5, 0.1])
def test_property_domain_accepts_positive_interval(valid_interval: float) -> None:
    """Test that PropertyDomain accepts positive integer and float intervals.

    Args:
        valid_interval: Positive interval value.
    """
    domain = PropertyDomain(domainRange=[0, 10], interval=valid_interval)
    assert domain.interval == valid_interval

    domain_no_range = PropertyDomain(interval=valid_interval)
    assert domain_no_range.interval == valid_interval


@pytest.mark.parametrize("invalid_interval", [0, -1, 0.0, -0.5])
def test_internal_range_values_rejects_non_positive_interval(
    invalid_interval: float,
) -> None:
    """Test that _internal_range_values raises ValueError for non-positive intervals.

    Args:
        invalid_interval: Non-positive interval value.
    """
    with pytest.raises(ValueError, match="interval must be greater than 0"):
        _internal_range_values(0, 10, invalid_interval)


@pytest.mark.parametrize("invalid_interval", [0, -1, 0.0, -0.5])
def test_value_in_domain_rejects_non_positive_interval(
    invalid_interval: float,
) -> None:
    """Test that valueInDomain raises ValueError for non-positive intervals.

    Args:
        invalid_interval: Non-positive interval value.
    """
    domain = PropertyDomain.model_construct(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[0, 10],
        interval=invalid_interval,
    )

    with pytest.raises(ValueError, match="interval must be greater than 0"):
        domain.valueInDomain(3)

    # Raised even when an early return would otherwise apply
    with pytest.raises(ValueError, match="interval must be greater than 0"):
        domain.valueInDomain("not a number")


def test_internal_range_values_float_upper_bound_excluded_one_ulp_above() -> None:
    """All returned values are strictly less than upper when accumulated float arithmetic lands one ULP above it."""
    lower = -2.0
    upper = np.nextafter(-0.5, -1.0)  # one ULP below -0.5
    interval = 0.1

    result = _internal_range_values(float(lower), float(upper), interval)
    assert all(v < upper for v in result), (
        f"All values must be strictly less than upper={upper!r}, "
        f"but last element was {result[-1]!r}"
    )


def test_internal_range_values_float_rounding_excludes_upper_bound() -> None:
    """Test that float values rounding to the upper bound are excluded from range values."""
    negative_range_values = _internal_range_values(-1.3, -0.7, 0.6)
    assert negative_range_values == [-1.3]
    assert -0.7 not in negative_range_values

    negative_range_domain = PropertyDomain(domainRange=[-1.3, -0.7], interval=0.6)
    assert negative_range_domain.domain_values == [-1.3]
    assert negative_range_domain.size == 1

    positive_range_values = _internal_range_values(0.0, 3.6, 0.6)
    assert positive_range_values == pytest.approx([0.0, 0.6, 1.2, 1.8, 2.4, 3.0])
    assert 3.6 not in positive_range_values


# ---------------------------------------------------------------------------
# Tests for the exact scaled-integer discrete domain helpers
# ---------------------------------------------------------------------------


def _exact_range_ints(lower: float, upper: float, interval: float) -> list[int]:
    """Enumerates the scaled integer elements of [lower, upper) one by one.

    Args:
        lower: Lower bound of the range.
        upper: Upper bound of the range.
        interval: Step between consecutive values of the range.

    Returns:
        The scaled integer elements of the range, in ascending order.
    """
    scaled_lower, scaled_upper, scaled_interval = (
        int(Decimal(repr(x)).scaleb(10)) for x in (lower, upper, interval)
    )
    return list(range(scaled_lower, scaled_upper, scaled_interval))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        *[
            (sign * round(3 / 10**places, places), sign * 3 * 10 ** (10 - places))
            for places in range(1, 11)
            for sign in (1, -1)
        ],
        (1, 10**10),
        (-2, -2 * 10**10),
        (0.1, 10**9),
        (1e-8, 100),
        (1e12, 10**22),
        (123456.7890123456, 1234567890123456),
        (True, 10**10),
        (False, 0),
        (np.bool_(True), 10**10),
        (np.int64(3), 3 * 10**10),
        (np.float64(0.25), 25 * 10**8),
    ],
)
def test_to_scaled_int(value: object, expected: int) -> None:
    """Ints, floats, booleans and NumPy scalars scale to a native int.

    Args:
        value: Value under test.
        expected: Expected result of the operation under test.
    """
    result = _to_scaled_int(value)
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("value", ["1", float("nan"), float("inf"), 0.1 + 0.2, 1 / 3])
def test_to_scaled_int_rejects_unsupported(
    value: object,
) -> None:
    """Non-numbers, non-finite floats and floats beyond 10 decimal places raise ValueError.

    Args:
        value: Value under test.
    """
    with pytest.raises(ValueError):  # noqa: PT011
        _to_scaled_int(value)


@pytest.mark.parametrize(
    ("lower", "upper", "interval", "size"),
    [
        (0, 10, 1, 10),
        (0, 10, 3, 4),
        (5, 5, 1, 0),
        (6, 5, 1, 0),
        (0, 5, 10, 1),
        (-3, 3, 1, 6),
        (0.1, 0.4, 0.1, 3),
        (-1.3, -0.7, 0.6, 1),
        (0.0, 3.6, 0.6, 6),
        (0, 1, 0.5, 2),
        (0.0, 1e-8, 1e-9, 10),
    ],
)
def test_scaled_discrete_range_size(
    lower: float,
    upper: float,
    interval: float,
    size: int,
) -> None:
    """Size calculation is exact, and 0 for empty ranges.

    Args:
        lower: Lower bound of the range.
        upper: Upper bound of the range.
        interval: Step between consecutive values of the range.
        size: Expected number of elements in the range.
    """
    assert ScaledDiscreteDomainRange.from_unscaled(lower, upper, interval).size == size


def test_discrete_domain_range_helpers_match_exact_enumeration() -> None:
    """The helpers agree with enumerating the scaled range element by element."""
    rnd = random.Random(1)  # noqa: S311
    for _ in range(3000):
        decimal_places = rnd.choice([1, 2, 3, 5, 10])
        lower = round(rnd.randint(-3000, 3000) / 10**decimal_places, decimal_places)
        interval = round(rnd.randint(1, 400) / 10**decimal_places, decimal_places)
        upper = round(
            lower + rnd.randint(-100, 4000) / 10**decimal_places, decimal_places
        )
        expected = _exact_range_ints(lower, upper, interval)
        assert ScaledDiscreteDomainRange.from_unscaled(
            lower, upper, interval
        ).size == len(expected)
        members = set(expected)
        for raw in (lower, upper, lower + interval, upper - interval):
            candidate = round(raw, decimal_places)
            scaled = _to_scaled_int(candidate)
            assert ScaledDiscreteDomainRange.from_unscaled(
                lower, upper, interval
            ).contains(value=candidate) == (scaled in members)


@pytest.mark.parametrize("magnitude", [1e-8, 1e-3, 1.0, 1e5, 1e7, 1e9, 1e12])
def test_discrete_domain_range_helpers_large_and_small_magnitudes(
    magnitude: float,
) -> None:
    """The helpers are exact for magnitudes from 1e-8 to 1e12.

    Args:
        magnitude: Magnitude used for the lower bound and the interval of the range.
    """
    lower = interval = magnitude
    upper = lower + 5 * interval
    assert ScaledDiscreteDomainRange.from_unscaled(lower, upper, interval).size == 5
    scaled_range = ScaledDiscreteDomainRange.from_unscaled(lower, upper, interval)
    assert scaled_range.contains(value=round(3 * magnitude, 10))
    assert not scaled_range.contains(value=upper)


def test_scaled_discrete_range_contains_scaled_value() -> None:
    """contains accepts a value already in scaled integer coordinates."""
    scaled_range = ScaledDiscreteDomainRange.from_unscaled(0.1, 0.4, 0.1)
    assert scaled_range.contains(scaled_value=3_000_000_000) is True
    assert scaled_range.contains(scaled_value=4_000_000_000) is False
    assert scaled_range.contains(scaled_value=2_500_000_000) is False
    assert scaled_range.contains(scaled_value=0) is False


def test_scaled_discrete_range_contains_requires_exactly_one_argument() -> None:
    """contains raises ValueError unless exactly one keyword argument is given."""
    scaled_range = ScaledDiscreteDomainRange.from_unscaled(0, 10, 1)
    with pytest.raises(ValueError, match="Exactly one of value and scaled_value"):
        scaled_range.contains()
    with pytest.raises(ValueError, match="Exactly one of value and scaled_value"):
        scaled_range.contains(value=1, scaled_value=10_000_000_000)
    with pytest.raises(TypeError):
        scaled_range.contains(1)  # type: ignore[misc]


def test_size_and_value_in_domain_for_large_float_ranges() -> None:
    """size and valueInDomain handle ranges too large to materialise."""
    domain = PropertyDomain(domainRange=[0.0, 1000.0], interval=0.0001)
    assert domain.size == 10_000_000
    assert domain.valueInDomain(999.9999) is True
    assert domain.valueInDomain(1000.0) is False
    assert domain.valueInDomain(0.00005) is False

    assert PropertyDomain(domainRange=[5, 5], interval=1).size == 0
    assert PropertyDomain(domainRange=[0, 2147483647], interval=1).size == 2147483647


def _random_range(rnd: random.Random) -> tuple[float, float, float]:
    """Generates a random (lower, upper, interval) with at most 3 decimal places.

    Args:
        rnd: Random number generator used to draw the values.

    Returns:
        A tuple of the lower bound, upper bound and interval.
    """
    decimal_places = rnd.choice([1, 1, 2, 3])
    interval = round(rnd.randint(1, 30) / 10**decimal_places, decimal_places)
    lower = round(rnd.randint(-300, 300) / 10**decimal_places, decimal_places)
    upper = round(lower + rnd.randint(1, 400) / 10**decimal_places, decimal_places)
    return (lower, upper, interval)


def test_range_vs_range_subset_and_overlap_match_set_semantics() -> None:
    """Range-vs-range subset and overlap agree with set operations on the generated values."""
    rnd = random.Random(3)  # noqa: S311
    for _ in range(3000):
        tested, enclosing = _random_range(rnd), _random_range(rnd)
        if rnd.random() < 0.5:
            start = round(enclosing[0] + rnd.randint(0, 20) * enclosing[2], 3)
            step = round(enclosing[2] * rnd.randint(1, 4), 3)
            end = round(start + rnd.randint(1, 200) * enclosing[2] / 3, 3)
            tested = (start, end, step)
        if tested[1] <= tested[0]:
            continue
        tested_values = set(_internal_range_values(*tested))
        enclosing_values = set(_internal_range_values(*enclosing))
        assert ScaledDiscreteDomainRange.from_unscaled(*tested).is_subdomain_of(
            ScaledDiscreteDomainRange.from_unscaled(*enclosing)
        ) == (tested_values <= enclosing_values), (tested, enclosing)
        assert ScaledDiscreteDomainRange.from_unscaled(*tested).overlaps(
            ScaledDiscreteDomainRange.from_unscaled(*enclosing)
        ) == (not tested_values.isdisjoint(enclosing_values)), (tested, enclosing)


def test_property_domain_scaled_discrete_domain_range(
    property_domain_explicit_discrete_with_domain_range_and_interval: PropertyDomain,
) -> None:
    """A discrete domain with a range and interval exposes its scaled range.

    The domain is recreated from its scaled range.

    Args:
        property_domain_explicit_discrete_with_domain_range_and_interval: Fixture providing a discrete property domain defined by a domain range and an interval.
    """
    domain = property_domain_explicit_discrete_with_domain_range_and_interval
    scaled_range = domain.scaled_discrete_domain_range()
    assert scaled_range == ScaledDiscreteDomainRange.from_unscaled(5, 12, 2)
    assert scaled_range.size == 4
    assert (
        PropertyDomain.from_scaled_discrete_domain_range(
            scaled_range, domain.probabilityFunction
        )
        == domain
    )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "property_domain_explicit_discrete_with_interval",
        "property_domain_explicit_discrete_with_values",
        "property_domain_explicit_continuous_with_domain_range",
        "property_domain_explicit_categorical",
        "property_domain_explicit_binary",
    ],
)
def test_property_domain_scaled_discrete_domain_range_rejects_other_domains(
    fixture_name: str, request: pytest.FixtureRequest
) -> None:
    """Domains not defined by a discrete range and interval raise ValueError.

    Args:
        fixture_name: Name of the fixture providing the domain under test.
        request: Pytest fixture request used to look up fixtures by name.
    """
    domain: PropertyDomain = request.getfixturevalue(fixture_name)
    with pytest.raises(ValueError, match="scaled discrete domain range"):
        domain.scaled_discrete_domain_range()


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 10, 2), (1, 10, 2), False),
        ((0, 10, 2), (4, 20, 3), True),
        ((0, 4, 2), (4, 20, 3), False),
        ((0, 0, 1), (0, 10, 1), False),
        ((0.0, 1.0, 0.2), (0.1, 1.0, 0.3), True),
        ((0.0, 1.0, 0.25), (0.1, 1.0, 0.25), False),
        ((0, 10, 3), (0.5, 10, 0.5), True),
    ],
)
def test_scaled_discrete_range_overlaps(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
    expected: bool,
) -> None:
    """ScaledDiscreteDomainRange.overlaps is symmetric on int, float and mixed ranges.

    Args:
        first: First (lower, upper, interval) range.
        second: Second (lower, upper, interval) range.
        expected: Expected result of the operation under test.
    """
    first_range = ScaledDiscreteDomainRange.from_unscaled(*first)
    second_range = ScaledDiscreteDomainRange.from_unscaled(*second)
    assert first_range.overlaps(second_range) is expected
    assert second_range.overlaps(first_range) is expected


def test_scaled_discrete_range_model_lifecycle() -> None:
    """A ScaledDiscreteDomainRange survives create -> dump -> create from dump.

    It also round-trips through to_unscaled and from_unscaled, preserving the
    float or int type of the unscaled bounds.
    """
    original = ScaledDiscreteDomainRange.from_unscaled(0.1, 0.4, 0.1)
    # Access the derived attributes so they are cached on the instance
    assert original.size == 3
    assert original.last == 3_000_000_000

    dumped = original.model_dump()
    assert dumped == {
        "lower": 1_000_000_000,
        "upper": 4_000_000_000,
        "interval": 1_000_000_000,
    }

    restored = ScaledDiscreteDomainRange(**dumped)
    assert restored == original
    assert ScaledDiscreteDomainRange.model_validate_json(
        original.model_dump_json()
    ) == (original)
    assert restored.size == original.size
    assert restored.last == original.last
    assert original.to_unscaled() == (0.1, 0.4, 0.1)
    assert all(isinstance(value, float) for value in original.to_unscaled())
    assert ScaledDiscreteDomainRange.from_unscaled(*original.to_unscaled()) == original
    whole_number_bounds = ScaledDiscreteDomainRange.from_unscaled(
        0, 10, 2
    ).to_unscaled()
    assert whole_number_bounds == (0, 10, 2)
    assert all(isinstance(value, int) for value in whole_number_bounds)


def test_scaled_discrete_range_empty_has_no_last_element() -> None:
    """An empty range has size 0 and no last element."""
    empty = ScaledDiscreteDomainRange.from_unscaled(5, 5, 1)
    assert empty.size == 0
    assert empty.last is None


def test_subdomain_values_vs_range_and_range_vs_values() -> None:
    """isSubDomain between values-based and range-based domains."""
    float_range = PropertyDomain(domainRange=[0.0, 1.0], interval=0.1)
    assert PropertyDomain(values=[0.1, 0.3, 0.9]).isSubDomain(float_range)
    assert not PropertyDomain(values=[0.1, 0.35]).isSubDomain(float_range)
    assert not PropertyDomain(values=[0.1, 1.0]).isSubDomain(float_range)

    values_domain = PropertyDomain(values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    assert PropertyDomain(domainRange=[0.0, 1.0], interval=0.2).isSubDomain(
        values_domain
    )
    assert not PropertyDomain(domainRange=[0.0, 1.0], interval=0.1).isSubDomain(
        values_domain
    )
    assert PropertyDomain(domainRange=[1.0, 1.0], interval=0.1).isSubDomain(
        values_domain
    )
    assert not PropertyDomain(domainRange=[0.0, 5.0], interval=0.1).isSubDomain(
        PropertyDomain(values=[0.0])
    )


def test_overlaps_range_vs_values() -> None:
    """overlaps between range-based and values-based discrete domains."""
    float_range = PropertyDomain(domainRange=[0.0, 1.0], interval=0.1)
    assert float_range.overlaps(PropertyDomain(values=[5, 0.3]))
    assert PropertyDomain(values=[5, 0.3]).overlaps(float_range)
    assert not float_range.overlaps(PropertyDomain(values=[1.0, 0.35]))
    assert not PropertyDomain(values=[1.0, 0.35]).overlaps(float_range)


def test_overlaps_and_subdomain_range_vs_binary_and_categorical() -> None:
    """overlaps and isSubDomain for range-defined discrete against binary and categorical."""
    large_range = PropertyDomain(domainRange=[0.0, 1000.0], interval=0.0001)
    binary_domain = PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
    )
    assert large_range.overlaps(binary_domain)
    assert binary_domain.overlaps(large_range)

    non_overlapping_range = PropertyDomain(domainRange=[2.0, 10.0], interval=1.0)
    assert not non_overlapping_range.overlaps(binary_domain)
    assert not binary_domain.overlaps(non_overlapping_range)

    cat_domain = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=[0.5, "red", "blue"],
    )
    assert large_range.overlaps(cat_domain)
    assert cat_domain.overlaps(large_range)

    non_overlapping_cat = PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=[0.00005, "red", "blue"],
    )
    assert not large_range.overlaps(non_overlapping_cat)
    assert not non_overlapping_cat.overlaps(large_range)

    # Large range is not a subdomain of categorical
    assert not large_range.isSubDomain(cat_domain)
    # Small range that is a subset
    assert PropertyDomain(domainRange=[0.5, 0.6], interval=0.1).isSubDomain(cat_domain)
