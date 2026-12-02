# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import re

import numpy.random
import pytest

from ado.modules.actuators.registry import ActuatorRegistry
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpace
from ado.schema.observed_property import ObservedPropertyValue
from ado.schema.property import (
    ConstitutivePropertyDescriptor,
)
from ado.schema.property_value import ConstitutivePropertyValue
from ado.schema.reference import ExperimentReference
from ado.schema.result import ValidMeasurementResult


def test_parameterized_reference_equality(
    parameterized_references: list[ExperimentReference],
) -> None:

    for r in parameterized_references:
        assert r == r
        assert r != r.model_copy(update={"actuatorIdentifier": "changed"})


def test_experiment_reference_matching(
    experiment: Experiment, experiment_reference: ExperimentReference
) -> None:
    assert experiment.reference == experiment_reference


def test_reference_of_parameterizable_experiment_has_no_parameters(
    mock_parameterizable_experiment: Experiment,
) -> None:

    assert mock_parameterizable_experiment.reference.parameterization is None


def test_create_parameterizable_experiment_reference_with_parameters(
    global_registry: ActuatorRegistry,
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    import copy

    ### Test we can create a valid experiment reference with parameters
    ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    ### Test creation fails if parameters are not valid parameters

    # Test parameterization with duplicate property fails on validation
    with pytest.raises(
        ValueError,
        match="The parameterization contains multiple values for same property",
    ):
        ExperimentReference(
            actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
            experimentIdentifier=mock_parameterizable_experiment.identifier,
            parameterization=customParameterization + customParameterization[:1],
        ).validate_parameterization()

    # Test parameterization with incorrectly named property fails on validation
    incorrectParameterization = copy.deepcopy(customParameterization)
    pv = incorrectParameterization[0]
    incorrectParameterization[0] = ConstitutivePropertyValue(
        value=pv.value, property=ConstitutivePropertyDescriptor(identifier="tes_opt1")
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "parameterized properties not in optionalProperties list. Missing: ['tes_opt1']"
        ),
    ):
        ExperimentReference(
            actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
            experimentIdentifier=mock_parameterizable_experiment.identifier,
            parameterization=incorrectParameterization,
        ).validate_parameterization()

    # Test parameterization with same values as default fails on validation
    incorrectParameterization = copy.deepcopy(customParameterization)
    incorrectParameterization[0] = (
        mock_parameterizable_experiment.defaultParameterization[0]
    )
    with pytest.raises(
        ValueError,
        match=f"Custom parameterization for property {incorrectParameterization[0].property.identifier} "
        f"with value {incorrectParameterization[0].value} has same value as default parameterization: "
        f"{mock_parameterizable_experiment.defaultParameterization[0]}",
    ):
        ExperimentReference(
            actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
            experimentIdentifier=mock_parameterizable_experiment.identifier,
            parameterization=incorrectParameterization,
        ).validate_parameterization()


def test_parameterized_experiment_reference_equality(
    global_registry: ActuatorRegistry,
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    ref2 = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    # Test that two references with same parameterization are equal
    assert ref == ref2

    # Test that two references to same experiment one with and one without parameterization are different
    assert ref != mock_parameterizable_experiment.reference

    # Test that two references to same experiment with different parameterization options are different
    ref2 = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization[:1],
    )

    assert ref != ref2


def test_parameterized_experiment_retrieval_from_registry(
    global_registry: ActuatorRegistry,
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    # Test we can retrieve the experiment from the registry using its own reference
    assert global_registry.experimentForReference(
        mock_parameterizable_experiment.reference
    )

    # Test we can retrieve the experiment from the registry using a parameterized reference to it

    ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    assert global_registry.experimentForReference(ref)


def test_entity_property_values_from_experiment_reference_parameterized(
    global_registry: ActuatorRegistry,
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test that Entity.propertyValuesFromExperimentReference works for parameterized experiments.

    Args:
        global_registry: The global actuator registry.
        mock_parameterizable_experiment: Mock parameterizable experiment fixture.
        customParameterization: List of custom constitutive property values.
    """

    # 1. Create the parameterized experiment
    # 2. Create an entity with the required constitutive properties
    # 3. Add property values for a parameterized experiment

    #
    # 1. Create an experiment references
    #

    # Parameterized Experiment Reference - values for this experiment will be added to entity
    parameterized_ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    # Reference to base (non-parameterized) experiment - for testing
    base_ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
    )

    # A different parameterized version of the base experiment - for testing
    different_parameterized_ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization[:-1],
    )

    #
    # Part 2: Creating an entity with required constitutive properties
    #

    # Create a measurement space with the parameterized experiment reference
    ms = MeasurementSpace.measurementSpaceFromExperimentReferences([parameterized_ref])

    # Create an entity space compatible with the measurement space
    es = ms.compatibleEntitySpace()
    from ado.core.discoveryspace.samplers import (
        ExplicitEntitySpaceGridSampleGenerator,
        WalkModeEnum,
    )

    # Sample an entity from the entity space
    s = ExplicitEntitySpaceGridSampleGenerator(mode=WalkModeEnum.RANDOM)
    entity = None
    for e in s.entitySpaceIterator(es):
        entity = e[0]
        break

    #
    # 3. Add property values for a parameterized experiment
    #

    #  Get the actual parameterized experiment from the parameterized reference
    exp = ms.experimentForReference(parameterized_ref)

    # Add a measurement
    values = []
    for op in exp.observedProperties:
        pv = ObservedPropertyValue(
            property=op, value=numpy.random.default_rng().random()
        )
        values.append(pv)

    entity.add_measurement_result(
        result=ValidMeasurementResult(
            entityIdentifier=entity.identifier, measurements=values
        )
    )

    #
    # Tests
    #

    print(f"Added values for {parameterized_ref}")
    print(
        f"Testing we do not retrieve values for {base_ref} or {different_parameterized_ref}"
    )

    assert len(entity.propertyValuesFromExperimentReference(parameterized_ref)) > 0, (
        f"Expected entity to have values for observed properties of parameterized experiment {parameterized_ref} but it has None"
    )

    assert len(entity.propertyValuesFromExperimentReference(parameterized_ref)) == len(
        exp.observedProperties
    ), (
        f"Expected entity to have {len(exp.observedProperties)} values for observed properties of parameterized "
        f"experiment {parameterized_ref} but it has {len(entity.propertyValuesFromExperimentReference(parameterized_ref))}"
    )

    assert len(entity.propertyValuesFromExperimentReference(base_ref)) == 0, (
        f"Entity had values added for {parameterized_ref}. It should not return any values when given base experiment reference {base_ref}"
    )

    assert (
        len(entity.propertyValuesFromExperimentReference(different_parameterized_ref))
        == 0
    ), (
        f"Entity had values added for {parameterized_ref}. It should not return any values when given base experiment reference {different_parameterized_ref}"
    )


def test_experiment_reference_equality_non_reference() -> None:

    ref = ExperimentReference(experimentIdentifier="test", actuatorIdentifier="test")
    assert ref != "test.test"


def test_reference_parameterization_order_is_irrelevant(
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        experimentVersion="1.2.3",
        parameterization=customParameterization,
    )
    reversed_ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        experimentVersion="1.2.3",
        parameterization=list(reversed(customParameterization)),
    )

    assert ref == reversed_ref
    assert hash(ref) == hash(reversed_ref)
    assert len({ref, reversed_ref}) == 1
    assert (
        ref.major_version_parameterized_experiment_identifier
        == reversed_ref.major_version_parameterized_experiment_identifier
    )
    assert (
        ref.fully_qualified_parameterized_experiment_identifier
        == reversed_ref.fully_qualified_parameterized_experiment_identifier
    )
    assert str(ref) == str(reversed_ref)
    assert reversed_ref.parameterization == sorted(
        customParameterization, key=lambda v: v.property.identifier
    )


def test_reference_reversed_parameterization_lifecycle(
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=list(reversed(customParameterization)),
    )

    dumped = ref.model_dump()

    assert ExperimentReference.model_validate(dumped) == ref
    assert ExperimentReference.model_validate_json(ref.model_dump_json()) == ref


def test_reference_none_and_empty_parameterization_are_equal() -> None:
    """Test that references with None and empty parameterization compare equal and produce equal hashes."""
    none_ref = ExperimentReference(
        actuatorIdentifier="test", experimentIdentifier="exp", parameterization=None
    )
    empty_ref = ExperimentReference(
        actuatorIdentifier="test", experimentIdentifier="exp", parameterization=[]
    )

    assert none_ref == empty_ref
    assert hash(none_ref) == hash(empty_ref)
    assert len({none_ref, empty_ref}) == 1


def test_reference_equality_uses_values_not_string_encoding(
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test that references with equal parameterization values of different types compare equal.

    Args:
        customParameterization: List of custom constitutive property values.
    """
    int_valued = [
        v.model_copy(update={"value": -1})
        if v.property.identifier == "test_opt2"
        else v
        for v in customParameterization
    ]
    float_valued = [
        v.model_copy(update={"value": -1.0})
        if v.property.identifier == "test_opt2"
        else v
        for v in customParameterization
    ]
    ref_int = ExperimentReference(
        actuatorIdentifier="test",
        experimentIdentifier="exp",
        parameterization=int_valued,
    )
    ref_float = ExperimentReference(
        actuatorIdentifier="test",
        experimentIdentifier="exp",
        parameterization=float_valued,
    )

    assert ref_int == ref_float
    assert hash(ref_int) == hash(ref_float)
    assert len({ref_int, ref_float}) == 1


def test_reference_equality_list_valued_and_colliding_string_values() -> None:
    """Test reference equality and hashing with list values and distinct strings."""
    descriptor = ConstitutivePropertyDescriptor(identifier="p")

    def reference_with(value: object) -> ExperimentReference:
        """Create an ExperimentReference with a single parameterized property value.

        Args:
            value: The property value to parameterize with.

        Returns:
            An ExperimentReference parameterized with the given value.
        """
        return ExperimentReference(
            actuatorIdentifier="test",
            experimentIdentifier="exp",
            parameterization=[
                ConstitutivePropertyValue(value=value, property=descriptor)
            ],
        )

    assert reference_with([1, 2]) == reference_with([1, 2])
    assert hash(reference_with([1, 2])) == hash(reference_with([1, 2]))
    assert reference_with([1, 2]) != reference_with([2, 1])
    assert reference_with("a-b.c") != reference_with("a.b-c")
    assert len({reference_with("a-b.c"), reference_with("a.b-c")}) == 2


def test_reference_different_minor_equal_different_major_not_equal(
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test reference equality and hashing across same and different major versions.

    Args:
        customParameterization: List of custom constitutive property values.
    """

    def reference_with(version: str) -> ExperimentReference:
        """Create an ExperimentReference with the specified experiment version.

        Args:
            version: The experiment version string.

        Returns:
            An ExperimentReference with the given experiment version.
        """
        return ExperimentReference(
            actuatorIdentifier="test",
            experimentIdentifier="exp",
            experimentVersion=version,
            parameterization=customParameterization,
        )

    assert reference_with("1.0.0") == reference_with("1.2.3")
    assert hash(reference_with("1.0.0")) == hash(reference_with("1.2.3"))
    assert reference_with("1.0.0") != reference_with("2.0.0")
