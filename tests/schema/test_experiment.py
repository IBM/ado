# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import re
from typing import Any

import pydantic
import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core.discoveryspace.samplers import sample_random_entity_from_space
from ado.modules.actuators.catalog import ExperimentCatalog
from ado.modules.actuators.registry import (
    ActuatorRegistry,
)
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entity import Entity
from ado.schema.experiment import (
    Experiment,
    ParameterizedExperiment,
)
from ado.schema.measurementspace import (
    MeasurementSpace,
    MeasurementSpaceConfiguration,
)
from ado.schema.observed_property import (
    ObservedPropertyValue,
)
from ado.schema.property import (
    AbstractProperty,
    AbstractPropertyDescriptor,
    ConstitutiveProperty,
    ConstitutivePropertyDescriptor,
    MeasuredPropertyTypeEnum,
)
from ado.schema.property_value import (
    ConstitutivePropertyValue,
    CustomBytes,
)
from ado.schema.reference import (
    ExperimentReference,
    check_parameterization_validity,
)
from ado.schema.result import ValidMeasurementResult
from ado.utilities.output import pydantic_model_as_yaml
from ado.utilities.support import get_experiment_input_values

# test experiment from concrete property identifiers
# Property Retrieval
# Validation
# test alternate routes in set_parameterized_identifier validator
#  - Test an invalid parameteriation
#


def experiment_equality_non_experiment(experiment: Experiment) -> None:
    """Utility function for use in tests

    Args:
        experiment: Fixture providing the experiment under test.
    """

    assert experiment != "string"
    assert experiment != experiment.model_dump()


def experiment_is_hashable(experiment: Experiment) -> None:
    """Utility function for use in tests

    Args:
        experiment: Fixture providing the experiment under test.
    """

    # Check the instance can be used as dict key
    # Hash-ability is based on actuator identifier
    d = {experiment: "value"}

    ## Copy the experiment and use it
    experimentCopy = experiment.model_copy(deep=True)
    assert d[experimentCopy] == "value"
    d[experimentCopy] = "3"
    assert len(d) == 1

    ## Copy the experiment changing the actuator id and use it - check the length of the dict is two
    test = experiment.model_copy(update={"actuatorIdentifier": "random"}, deep=True)
    assert test.actuatorIdentifier == "random"
    assert not d.get(test)
    d[test] = 4
    assert len(d) == 2


def test_parameterizable_experiment_equality_experiment_same_id_different_actuator(
    parameterizable_experiment: Experiment,
) -> None:

    cp = parameterizable_experiment.model_copy(
        update={"actuatorIdentifier": "randomstring"}
    )
    assert parameterizable_experiment.reference != cp.reference
    assert parameterizable_experiment != cp


def test_parameterized_experiment_equality_experiment_same_id_different_actuator(
    parameterized_experiment: ParameterizedExperiment,
) -> None:

    assert parameterized_experiment != parameterized_experiment.model_copy(
        update={"actuatorIdentifier": "randomstring"}
    )


def test_parameterizable_experiment_equality_non_experiment(
    parameterizable_experiment: Experiment,
) -> None:

    experiment_equality_non_experiment(parameterizable_experiment)


def test_parameterized_experiment_equality_non_experiment(
    parameterized_experiment: ParameterizedExperiment,
) -> None:

    experiment_equality_non_experiment(parameterized_experiment)


def test_parameterizable_experiment_is_hashable(
    parameterizable_experiment: Experiment,
) -> None:

    experiment_is_hashable(parameterizable_experiment)


def test_parameterized_experiment_is_hashable(
    parameterized_experiment: ParameterizedExperiment,
) -> None:

    experiment_is_hashable(parameterized_experiment)


def test_experiment_and_parameterized_experiment_equality_is_symmetric(
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Base and parameterized experiments must never compare equal.

    ParameterizedExperiment.__eq__ only accepts other ParameterizedExperiment
    instances. Experiment.__eq__ must reject ParameterizedExperiment too so
    equality is symmetric and safe for sets and dicts.

    Args:
        mock_parameterizable_experiment: Fixture providing a parameterizable experiment with required and optional properties.
        customParameterization: Fixture providing a custom parameterization of the experiment's optional properties.
    """
    base_exp = mock_parameterizable_experiment
    param_exp = ParameterizedExperiment(
        parameterization=customParameterization,
        **base_exp.model_dump(),
    )

    forward = base_exp == param_exp
    reverse = param_exp == base_exp
    assert forward == reverse, (
        f"asymmetric equality: base == param is {forward!r}, "
        f"param == base is {reverse!r}"
    )
    assert not Experiment.__eq__(base_exp, param_exp)
    assert not forward
    assert not reverse
    assert len({base_exp, param_exp}) == 2


def test_parameterized_experiment_base_equality_methods(
    parameterized_experiment: ParameterizedExperiment, global_registry: ActuatorRegistry
) -> None:

    base_exp = global_registry.experimentForReference(
        parameterized_experiment.reference
    )

    assert parameterized_experiment.has_same_base_as_experiment_reference(
        base_exp.reference
    )
    assert base_exp.has_same_base_as_experiment_reference(
        parameterized_experiment.reference
    )

    assert parameterized_experiment.has_same_base_as_experiment(base_exp)
    assert base_exp.has_same_base_as_experiment(parameterized_experiment)


def test_parameterized_experiment_rich_print(
    parameterized_experiment: ParameterizedExperiment, global_registry: ActuatorRegistry
) -> None:

    from rich.console import Console

    # Requesting global_registry fixture to ensure the experiments are added to the registry for testing
    Console().print(parameterized_experiment)


def test_experiment_observed_properties(
    experiment: Experiment,
    expected_observed_property_identifiers: list[str],
    target_property_list: list[str],
) -> None:
    """Test that the observed properties created by an experiment are as expected

    Args:
        experiment: Fixture providing the experiment under test.
        expected_observed_property_identifiers: Expected identifiers of the experiment's observed properties.
        target_property_list: Fixture providing the identifiers of the target properties.
    """

    for op in experiment.observedProperties:
        assert op.identifier in expected_observed_property_identifiers

    for ident in expected_observed_property_identifiers:
        assert experiment.hasObservedPropertyWithIdentifier(ident)

    # Test Property retrieval

    #
    # via Observed Property (or observed property id)
    #

    assert experiment.hasObservedPropertyWithIdentifier(
        expected_observed_property_identifiers[0]
    )
    assert not experiment.hasObservedPropertyWithIdentifier("made_up_identifier")
    assert experiment.hasObservedProperty(experiment.observedProperties[0])

    #
    # via Target Property (or target property id)
    #

    op = experiment.observedPropertyForTargetIdentifier(target_property_list[0])
    assert op
    assert op.targetProperty.identifier == target_property_list[0]

    assert experiment.hasTargetPropertyWithIdentifier(target_property_list[0])
    assert experiment.hasTargetProperty(
        AbstractProperty(identifier=target_property_list[-1])
    )
    assert not experiment.hasTargetProperty(
        AbstractProperty(identifier="random_string")
    )

    #
    # Via virtual observed property id
    #

    assert experiment.virtualObservedPropertyFromIdentifier(
        f"{expected_observed_property_identifiers[0]}-mean"
    )
    assert experiment.virtualObservedPropertyFromIdentifier(
        f"{target_property_list[0]}-mean"
    )
    assert not experiment.virtualObservedPropertyFromIdentifier("randomstring-mean")

    with pytest.raises(
        ValueError,
        match=re.escape(
            "randomstring-not-a-virtual-property-id is not a valid virtual property identifier"
        ),
    ):
        experiment.virtualObservedPropertyFromIdentifier(
            "randomstring-not-a-virtual-property-id"
        )


@pytest.fixture
def experimentWithOptions(
    experimentRawNoOptional: dict[str, Any],
    optionalProperties: list[ConstitutivePropertyValue],
    defaultParameterization: list[ConstitutivePropertyValue],
) -> Experiment:

    return Experiment(
        optionalProperties=tuple(optionalProperties),
        defaultParameterization=tuple(defaultParameterization),
        **experimentRawNoOptional,
    )


def test_create_experiment_with_optional_params(
    experimentRawNoOptional: dict,
    optionalProperties: list[ConstitutiveProperty],
    defaultParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test we can create an experiment with optional parameters

    Args:
        experimentRawNoOptional: Fixture providing the experiment as a dictionary without optional properties or default parameterization.
        optionalProperties: Fixture providing the experiment's optional constitutive properties.
        defaultParameterization: Fixture providing the default parameterization of the experiment's optional properties.
    """

    Experiment(
        optionalProperties=tuple(optionalProperties),
        defaultParameterization=tuple(defaultParameterization),
        **experimentRawNoOptional,
    )

    # Test creating optional properties without default parameterization fails

    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=tuple(optionalProperties),
            **experimentRawNoOptional,
        )

    # Test specifying default parameterization without options fails
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            defaultParameterization=tuple(defaultParameterization),
            **experimentRawNoOptional,
        )

    # Test default parameterization with missing/incorrect properties fails
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=tuple(optionalProperties),
            defaultParameterization=tuple(defaultParameterization[:-2]),
            **experimentRawNoOptional,
        )

    # Test default parameterization with duplicate values for a property fails
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=tuple(optionalProperties),
            defaultParameterization=tuple(
                defaultParameterization + defaultParameterization[:1]
            ),
            **experimentRawNoOptional,
        )

    # Test adding optional properties with same id fails
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=tuple(optionalProperties + optionalProperties[:1]),
            defaultParameterization=tuple(defaultParameterization),
            **experimentRawNoOptional,
        )

    # Test default parameterization with value not in default options domain fails
    import copy

    incorrectParameterization = copy.deepcopy(defaultParameterization)
    incorrectParameterization[0].value = "D"
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=tuple(optionalProperties),
            defaultParameterization=tuple(incorrectParameterization),
            **experimentRawNoOptional,
        )

    # Test adding optional properties with same name as required property fails
    baseExp = Experiment.model_validate(experimentRawNoOptional)
    print(baseExp.requiredProperties)
    with pytest.raises(pydantic.ValidationError):
        Experiment(
            optionalProperties=(*optionalProperties, baseExp.requiredProperties[0]),
            defaultParameterization=(
                *defaultParameterization,
                ConstitutivePropertyValue(
                    value="X", property=baseExp.requiredProperties[0].descriptor()
                ),
            ),
            **experimentRawNoOptional,
        )


def test_get_experiment_optional_parameter_value(
    experimentWithOptions: Experiment,
    defaultParameterization: list[ConstitutivePropertyValue],
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    #  Test valueForProperty returns the default parameterized values
    for pv in defaultParameterization:
        assert (
            experimentWithOptions.valueForOptionalProperty(pv.property.identifier).value
            == pv.value
        )

    # Test asking for non-optional property raises ValueError
    with pytest.raises(
        ValueError,
        match=f"Experiment {experimentWithOptions.identifier} has no optional property RandomString",
    ):
        experimentWithOptions.valueForOptionalProperty("RandomString")

    #  Test valueForProperty returns the correct parameterized values we set
    p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=customParameterization
    )
    for pv in customParameterization:
        assert p.valueForOptionalProperty(pv.property.identifier).value == pv.value

    # Test we can provide only a subset of values in custom parameterization
    # ParameterizedExperiment should return the default value for those not specified
    p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(),
        parameterization=customParameterization[1:],
    )

    assert (
        p.valueForOptionalProperty(defaultParameterization[0].property.identifier).value
        == defaultParameterization[0].value
    )
    for pv in customParameterization[1:]:
        assert p.valueForOptionalProperty(pv.property.identifier).value == pv.value

    # Test asking for non-optional property raises ValueError
    with pytest.raises(ValueError, match="No optional property called RandomString"):
        p.valueForOptionalProperty("RandomString")


def test_is_valid_experiment_parameterization(
    experimentWithOptions: Experiment,
    defaultParameterization: list[ConstitutivePropertyValue],
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    assert experimentWithOptions.isValidParameterization(defaultParameterization)
    assert experimentWithOptions.isValidParameterization(customParameterization)

    values = [
        ConstitutivePropertyValue(
            value="D", property=ConstitutivePropertyDescriptor(identifier="test_opt1")
        ),
        ConstitutivePropertyValue(
            value=-3, property=ConstitutivePropertyDescriptor(identifier="test_opt2")
        ),
        ConstitutivePropertyValue(
            value=5.78, property=ConstitutivePropertyDescriptor(identifier="test_opt3")
        ),
    ]

    # This value is not in the domain of test_opt1 optional property so it should cause failure
    assert not experimentWithOptions.isValidParameterization(values)

    # Remove a parameterization
    assert not experimentWithOptions.isValidParameterization(values[:-1])

    # Rename a parameter e.g. due to misspelling
    values[0] = ConstitutivePropertyValue(
        value="C", property=ConstitutivePropertyDescriptor(identifier="test_op1")
    )

    assert not experimentWithOptions.isValidParameterization(values)


def test_experiment_rich_print(experiment: Experiment) -> None:

    from rich.console import Console

    Console().print(experiment)


def test_experiment_rich_print_includes_fully_qualified_identifier() -> None:
    """__rich__ displays actuator.FQ identifier and version when set."""
    from io import StringIO

    from rich.console import Console

    experiment = Experiment(
        actuatorIdentifier="test_actuator",
        identifier="solve_mip",
        targetProperties=[],
        version="1.2.3",
    )
    output = StringIO()
    Console(file=output, width=120).print(experiment)
    rendered = output.getvalue()
    assert "test_actuator.solve_mip@1.2.3" in rendered
    assert "Version:" in rendered
    assert "1.2.3" in rendered


def test_experiment_constraints_lifecycle(
    constrained_parameterizable_experiment: Experiment,
) -> None:
    """Test constraints survive model dump and YAML load.

    Args:
        constrained_parameterizable_experiment: Fixture providing a parameterizable experiment that has a property constraint.
    """
    from_dump = Experiment.model_validate(
        constrained_parameterizable_experiment.model_dump()
    )
    assert from_dump.model_dump() == constrained_parameterizable_experiment.model_dump()
    assert from_dump.constraints == constrained_parameterizable_experiment.constraints

    from_yaml = Experiment.model_validate(
        yaml.load(
            pydantic_model_as_yaml(constrained_parameterizable_experiment),
            Loader=SafeLoader,
        )
    )
    assert from_yaml.model_dump() == constrained_parameterizable_experiment.model_dump()
    assert from_yaml.constraints == constrained_parameterizable_experiment.constraints


def test_parameterized_reference_keeps_experiment_constraints(
    constrained_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test resolving a parameterized reference keeps and renders constraints.

    Args:
        constrained_parameterizable_experiment: Fixture providing a parameterizable experiment that has a property constraint.
        customParameterization: Fixture providing a custom parameterization of the experiment's optional properties.
    """
    from io import StringIO

    from rich.console import Console

    catalog = ExperimentCatalog(
        experiments={
            constrained_parameterizable_experiment.identifier: (
                constrained_parameterizable_experiment
            )
        }
    )
    reference = ExperimentReference(
        actuatorIdentifier=constrained_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=constrained_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    resolved = catalog.experimentForReference(reference, resolve=True)

    assert isinstance(resolved, ParameterizedExperiment)
    assert resolved.constraints == constrained_parameterizable_experiment.constraints

    output = StringIO()
    Console(file=output, width=120).print(resolved)
    rendered = output.getvalue()
    assert "Constraints:" in rendered
    assert "x_needs_non_negative_opt2" in rendered
    assert "require" in rendered


def test_experiment_rejects_constraint_on_property_it_does_not_take(
    constrained_parameterizable_experiment: Experiment,
) -> None:
    """Test a constraint on a property the experiment does not take is rejected.

    Args:
        constrained_parameterizable_experiment: Fixture providing a parameterizable experiment that has a property constraint.
    """
    experiment_without_optional_properties = (
        constrained_parameterizable_experiment.model_dump()
    )
    experiment_without_optional_properties.pop("optionalProperties")
    experiment_without_optional_properties.pop("defaultParameterization")

    with pytest.raises(pydantic.ValidationError, match="test_opt2"):
        Experiment.model_validate(experiment_without_optional_properties)


def test_experiment_rich_print_includes_constraints(
    constrained_parameterizable_experiment: Experiment,
) -> None:
    """Test rendering an experiment includes its constraints.

    Args:
        constrained_parameterizable_experiment: Fixture providing a parameterizable experiment that has a property constraint.
    """
    from io import StringIO

    from rich.console import Console

    output = StringIO()
    Console(file=output, width=120).print(constrained_parameterizable_experiment)
    rendered = output.getvalue()
    assert "Constraints:" in rendered
    assert "x_needs_non_negative_opt2" in rendered
    assert "require" in rendered


def test_measurement_types(experiment: Experiment) -> None:
    """Test that created experiments have the correct measurements types

    Args:
        experiment: Fixture providing the experiment under test.
    """

    assert (
        experiment.observedProperties[0].propertyType
        == MeasuredPropertyTypeEnum.MEASURED_PROPERTY_TYPE
    )


def test_retrieve_parameterizable_experiment(
    global_registry: ActuatorRegistry, mock_parameterizable_experiment: Experiment
) -> None:

    assert global_registry.experimentForReference(
        mock_parameterizable_experiment.reference
    )


def test_parameterized_experiment_serialize_deserialize(
    global_registry: ActuatorRegistry,
    mock_parameterizable_experiment: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    ref = ExperimentReference(
        actuatorIdentifier=mock_parameterizable_experiment.actuatorIdentifier,
        experimentIdentifier=mock_parameterizable_experiment.identifier,
        parameterization=customParameterization,
    )

    ser = ref.model_dump()
    print(ser)
    ExperimentReference.model_validate(ser)


def test_create_parameterized_experiment(
    experimentWithOptions: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
    global_registry: ActuatorRegistry,
) -> None:

    import copy

    p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=customParameterization
    )

    param_copy = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=customParameterization
    )

    assert experimentWithOptions == experimentWithOptions
    assert p != experimentWithOptions
    assert p == p
    assert p == param_copy
    assert (
        p.major_version_parameterized_identifier
        == param_copy.major_version_parameterized_identifier
    )
    assert p.identifier == param_copy.identifier

    # To test the reference we have to add the experiment to the registry
    global_registry.catalogForActuatorIdentifier(
        experimentWithOptions.actuatorIdentifier
    ).addExperiment(experimentWithOptions)

    assert (
        p.reference.major_version_parameterized_experiment_identifier
        == param_copy.reference.major_version_parameterized_experiment_identifier
    )

    # Check the parameterized experiments id is as expected.
    # We construct it here as it's expected to be done
    pstr = "-".join(
        [f"{v.property.identifier}.{v.value}" for v in customParameterization]
    )
    assert (
        p.major_version_parameterized_identifier
        == f"{experimentWithOptions.identifier}-{pstr}"
    )

    # Test parameterization with duplicate property fails
    with pytest.raises(
        ValueError,
        match="The parameterization contains multiple values for same property",
    ):
        ParameterizedExperiment(
            **experimentWithOptions.model_dump(),
            parameterization=customParameterization + customParameterization[:1],
        )

    # Test parameterization with incorrectly named property fails
    incorrectParameterization = copy.deepcopy(customParameterization)
    pv = incorrectParameterization[0]
    incorrectParameterization[0] = ConstitutivePropertyValue(
        value=pv.value, property=ConstitutivePropertyDescriptor(identifier="tes_opt1")
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"parameterized properties not in optionalProperties list. "
            f"Missing: {[incorrectParameterization[0].property.identifier]}"
        ),
    ):
        ParameterizedExperiment(
            **experimentWithOptions.model_dump(),
            parameterization=incorrectParameterization,
        )

    # Test parameterization with same values as default fails
    incorrectParameterization = copy.deepcopy(customParameterization)
    incorrectParameterization[0] = experimentWithOptions.defaultParameterization[0]
    with pytest.raises(
        ValueError,
        match=f"Default value {experimentWithOptions.defaultParameterization[0].value} "
        f"for property {incorrectParameterization[0].property.identifier} is the same as the custom value, "
        f"{incorrectParameterization[0].value}",
    ):
        ParameterizedExperiment(
            **experimentWithOptions.model_dump(),
            parameterization=incorrectParameterization,
        )


def test_parameterized_experiment_parameterization_order_is_irrelevant(
    experimentWithOptions: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=customParameterization
    )
    reversed_p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(),
        parameterization=list(reversed(customParameterization)),
    )

    assert p == reversed_p
    assert hash(p) == hash(reversed_p)
    assert str(p) == str(reversed_p)
    assert (
        p.major_version_parameterized_identifier
        == reversed_p.major_version_parameterized_identifier
    )
    assert p.reference == reversed_p.reference
    assert str(p.reference) == str(reversed_p.reference)
    assert reversed_p.parameterization == sorted(
        customParameterization, key=lambda v: v.property.identifier
    )


def test_parameterized_experiment_equality_uses_values_not_string_encoding(
    experimentWithOptions: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test that parameterizations with equal values of different Python types compare equal.

    Args:
        experimentWithOptions: Fixture providing an experiment that has optional properties.
        customParameterization: Fixture providing a custom parameterization of the experiment's optional properties.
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

    p_int = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=int_valued
    )
    p_float = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=float_valued
    )

    assert p_int == p_float
    assert hash(p_int) == hash(p_float)
    assert len({p_int, p_float}) == 1


def test_parameterized_experiment_different_values_are_not_equal(
    experimentWithOptions: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test that parameterizations with different values compare unequal and remain distinct in sets.

    Args:
        experimentWithOptions: Fixture providing an experiment that has optional properties.
        customParameterization: Fixture providing a custom parameterization of the experiment's optional properties.
    """

    other = [
        v.model_copy(update={"value": 1}) if v.property.identifier == "test_opt2" else v
        for v in customParameterization
    ]
    p = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=customParameterization
    )
    p_other = ParameterizedExperiment(
        **experimentWithOptions.model_dump(), parameterization=other
    )

    assert p != p_other
    assert len({p, p_other}) == 2


def test_parameterized_experiment_minor_version_is_irrelevant_major_is_not(
    experimentWithOptions: Experiment,
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """Test equality and hashing of parameterized experiments across same and different major versions.

    Args:
        experimentWithOptions: Fixture providing an experiment that has optional properties.
        customParameterization: Fixture providing a custom parameterization of the experiment's optional properties.
    """

    base = experimentWithOptions.model_dump()
    base["version"] = "1.0.0"
    same_major = {**base, "version": "1.2.3"}
    different_major = {**base, "version": "2.0.0"}

    p = ParameterizedExperiment(**base, parameterization=customParameterization)
    p_same_major = ParameterizedExperiment(
        **same_major, parameterization=customParameterization
    )
    p_different_major = ParameterizedExperiment(
        **different_major, parameterization=customParameterization
    )

    assert p == p_same_major
    assert hash(p) == hash(p_same_major)
    assert p != p_different_major


# Missing:
# - Test a ValueError is raised if the experiment has a required observed property and
#   the Entity doesn't have a value for it
# - Testing when there are multiple observed property values for the required observed property
# - Testing a Entity that doesn't have the correct ConstitutiveProperties
def test_experiment_property_values_from_entity(
    entity_for_parameterized_experiment: tuple[Entity, ParameterizedExperiment],
) -> None:
    """Test Experiment.propertyValuesFromEntity works

    Args:
        entity_for_parameterized_experiment: Fixture providing an entity and the parameterized experiment it is compatible with.
    """

    entity: Entity = entity_for_parameterized_experiment[0]
    exp: ParameterizedExperiment = entity_for_parameterized_experiment[1]

    # Get the input property values for the experiment from the entity - including required and optional
    params = exp.propertyValuesFromEntity(entity)

    # Construct "params" from source data for comparison to propertyValuesFromEntity
    expectedValues = {
        c.property.identifier: c.value for c in exp.defaultParameterization
    }
    expectedValues.update(
        {c.property.identifier: c.value for c in exp.parameterization}
    )
    expectedValues.update(
        {c.property.identifier: c.value for c in entity.constitutive_property_values}
    )

    def reduction(
        values: list[ObservedPropertyValue],
    ) -> (
        int
        | float
        | list
        | str
        | CustomBytes
        | list[int | float | list | str | CustomBytes | None]
        | None
    ):

        return values[0].value if len(values) == 1 else [v.value for v in values]

    expectedValues.update(
        {
            c.identifier: reduction(
                entity.valuesForObservedPropertyIdentifier(c.identifier)
            )
            for c in exp.requiredObservedProperties
        }
    )

    assert set(expectedValues.keys()) == set(params.keys())
    for k in expectedValues:
        assert expectedValues[k] == params[k], (
            f"Expected value for {k}: {expectedValues[k]} does not match returned value {params[k]}"
        )

    other_values = get_experiment_input_values(entity=entity, experiment=exp)
    assert expectedValues == other_values

    if len(exp.requiredObservedProperties) > 0:
        # Test behaviour if there are multiple measurements for the observed property
        # Check assumption that there is only 1 measurement result
        assert entity.measurement_results
        assert len(entity.measurement_results) == 1
        # We expect 3 was set in the fixture
        assert entity.measurement_results[0].measurements[0].value == 3

        # Add a new value for same property
        pv = (
            entity.measurement_results[0]
            .measurements[0]
            .model_copy(update={"value": 4})
        )
        entity.add_measurement_result(
            ValidMeasurementResult(
                measurements=[pv], entityIdentifier=entity.identifier
            )
        )
        params = exp.propertyValuesFromEntity(entity)
        assert len(params[pv.property.identifier]) == 2

    ## Test some error cases
    if len(exp.requiredObservedProperties) > 0:
        # Test that if the entity doesn't have the required observed property an exception is raised
        entity_copy = Entity(
            identifier=entity.identifier,
            constitutive_property_values=entity.constitutive_property_values,
        )
        with pytest.raises(
            ValueError,
            match=(
                rf"Entity {re.escape(str(entity.identifier))} \(.*\) has no value for required observed property "
                "test_parameterizable_experiment-measurable_one"
            ),
        ):
            exp.propertyValuesFromEntity(entity_copy)

    if len(exp.requiredConstitutiveProperties) > 0:
        # Test that if the entity doesn't have a required constitutive property an exception is raised
        entity_copy = Entity(
            identifier=entity.identifier,
            constitutive_property_values=entity.constitutive_property_values[:1],
            measurement_results=entity.measurement_results,
        )
        with pytest.raises(
            ValueError,
            match=rf"Entity {re.escape(str(entity.identifier))} \(.*\) has no value for "
            "required constitutive property",
        ):
            exp.propertyValuesFromEntity(entity_copy)


def test_property_values_from_entity_uses_values_from_any_parameterization(
    parameterizable_experiments: list[Experiment],
    parameterized_experiments: list[ParameterizedExperiment],
) -> None:
    """A required observed property takes the values measured by any parameterization or version of its experiment.

    Args:
        parameterizable_experiments: Base experiments: a provider, an independent
            experiment, and a dependent of the provider.
        parameterized_experiments: Parameterizations of parameterizable_experiments.
    """

    provider = parameterizable_experiments[0]
    dependent = parameterizable_experiments[2]
    parameterized_provider = parameterized_experiments[0]
    versioned_provider = Experiment(**{**provider.model_dump(), "version": "2.0.0"})
    entity = sample_random_entity_from_space(
        MeasurementSpace(
            configuration=MeasurementSpaceConfiguration(experiments=[dependent])
        ).compatibleEntitySpace()
    )

    def add_provider_value(experiment: Experiment, value: int) -> None:
        """Add a value of experiment's first observed property to entity.

        Args:
            experiment: The experiment that measured the value.
            value: The measured value.
        """
        entity.add_measurement_result(
            ValidMeasurementResult(
                entityIdentifier=entity.identifier,
                measurements=[
                    ObservedPropertyValue(
                        value=value, property=experiment.observedProperties[0]
                    )
                ],
            )
        )

    add_provider_value(parameterized_provider, 3)
    assert (
        dependent.propertyValuesFromEntity(entity, target=True)["measurable_one"] == 3
    )

    add_provider_value(versioned_provider, 4)
    assert sorted(
        dependent.propertyValuesFromEntity(entity, target=True)["measurable_one"]
    ) == [3, 4]


def test_parameterized_experiment_reference_validation_detects_invalid_cases(
    test_actuator_catalog: ExperimentCatalog,
) -> None:

    # Test creating a parameterized reference for an experiment that doesn't exist
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Failed validating parameterization. Cannot find experiment nonexistent from actuator test in catalog"
        ),
    ):
        ExperimentReference(
            experimentIdentifier="nonexistent",
            actuatorIdentifier="test",
            parameterization=[
                ConstitutivePropertyValue(
                    value=3, property=ConstitutivePropertyDescriptor(identifier="test")
                )
            ],
        ).validate_parameterization()

    # Test trying to parameterize a non-parameterizable experiment
    # Register a bare experiment with only targetProperties (no parameterizable properties)
    bare_exp = Experiment(
        actuatorIdentifier="test",
        identifier="bare-experiment",
        targetProperties=[AbstractPropertyDescriptor(identifier="score")],
    )
    test_actuator_catalog.addExperiment(bare_exp)

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Experiment reference test.bare-experiment-test.3 specifies custom parameterization "
            "but the referenced experiment has no parameterizable properties."
        ),
    ):
        ExperimentReference(
            experimentIdentifier="bare-experiment",
            actuatorIdentifier="test",
            parameterization=[
                ConstitutivePropertyValue(
                    value=3, property=ConstitutivePropertyDescriptor(identifier="test")
                )
            ],
        ).validate_parameterization()


def test_validate_parameterization_function_with_none_values(
    optionalProperties: list[ConstitutiveProperty],
    defaultParameterization: list[ConstitutivePropertyValue],
    customParameterization: list[ConstitutivePropertyValue],
) -> None:

    # Initial check it works as intended
    check_parameterization_validity(
        parameterizableProperties=optionalProperties,
        defaultParameterization=defaultParameterization,
        customParameterization=customParameterization,
    )

    with pytest.raises(
        ValueError,
        match="Passed None for parameterizableProperties to check_parameterization_validity",
    ):
        # None parameterization properties should raise ValueError
        check_parameterization_validity(
            parameterizableProperties=None,  # type: ignore[assignment]
            defaultParameterization=defaultParameterization,
            customParameterization=customParameterization,
        )

    with pytest.raises(
        ValueError,
        match="Passed None for customParameterization to check_parameterization_validity",
    ):
        # None parameterization properties should raise ValueError
        check_parameterization_validity(
            parameterizableProperties=optionalProperties,
            defaultParameterization=defaultParameterization,
            customParameterization=None,  # type: ignore[assignment]
        )

    # None default parametrization is allowed
    check_parameterization_validity(
        parameterizableProperties=optionalProperties,
        defaultParameterization=None,
        customParameterization=customParameterization,
    )


# Required so we can test fields are readonly without causing pycharm to flag the test assignments as errors
def assert_field_is_readonly(
    instance: Any,  # noqa: ANN401
    field: str,
    value: Any,  # noqa: ANN401
) -> None:
    with pytest.raises(pydantic.ValidationError):
        setattr(instance, field, value)


def test_parameterized_experiment_fields_immutable(
    mock_parameterizable_experiment: Experiment,
) -> None:
    """Test we cannot change requiredProperties, optionalProperties, defaultParameterization, or constraints.

    Either by reassigning or modifying the container via a reference to the field.

    Args:
        mock_parameterizable_experiment: Fixture providing a parameterizable experiment with required and optional properties.
    """

    test_property_value = ConstitutivePropertyValue(
        value="C", property=ConstitutivePropertyDescriptor(identifier="test_opt1")
    )

    # default parameterization

    assert_field_is_readonly(
        mock_parameterizable_experiment, field="defaultParameterization", value=[]
    )

    assert (
        test_property_value
        != mock_parameterizable_experiment.defaultParameterization[0]
    )

    defaults = mock_parameterizable_experiment.defaultParameterization
    with pytest.raises(TypeError):
        # Suppress pycharm error as, if there is no bug, it can detect this is an error
        defaults[0] = test_property_value  # type: ignore[assignment]
    assert (
        mock_parameterizable_experiment.defaultParameterization[0]
        != test_property_value
    )

    # optional properties

    assert_field_is_readonly(
        mock_parameterizable_experiment, field="optionalProperties", value=[]
    )

    test_property = ConstitutiveProperty(identifier="test_opt_fake")

    assert test_property != mock_parameterizable_experiment.optionalProperties[0]

    optional_properties = mock_parameterizable_experiment.optionalProperties
    with pytest.raises(TypeError):
        # Suppress pycharm error as, if there is no bug, it can detect this is an error
        optional_properties[0] = test_property  # type: ignore[assignment]
    assert mock_parameterizable_experiment.optionalProperties[0] != test_property

    # required properties
    # the test experiment has no required properties

    assert_field_is_readonly(
        mock_parameterizable_experiment, field="requiredProperties", value=[]
    )

    assert len(mock_parameterizable_experiment.requiredProperties) == 3

    required_properties = mock_parameterizable_experiment.requiredProperties
    with pytest.raises(AttributeError):
        # Suppress pycharm error as, if there is no bug, it can detect this is an error
        required_properties.append(test_property)  # type: ignore[assignment]
    assert len(mock_parameterizable_experiment.requiredProperties) == 3

    # constraints

    assert_field_is_readonly(
        mock_parameterizable_experiment, field="constraints", value=()
    )
    constraints = mock_parameterizable_experiment.constraints
    with pytest.raises(TypeError):
        constraints[0] = None  # type: ignore[index]


def test_cannot_set_parameterized_experiment_identifier_for_experiment(
    parameterizable_experiment: Experiment,
) -> None:
    # Create a new value for one of the properties
    test_property_value = ConstitutivePropertyValue(
        value="C", property=ConstitutivePropertyDescriptor(identifier="test_opt1")
    )
    with pytest.raises(pydantic.ValidationError):
        ParameterizedExperiment(
            identifier=parameterizable_experiment.identifier,
            actuatorIdentifier=parameterizable_experiment.actuatorIdentifier,
            parameterization=[test_property_value],
            parameterizedIdentifier="some-identifier",
        )


def test_experiment_provides_requirements(
    mock_parameterizable_experiment_with_required_observed: Experiment,
    mock_parameterizable_experiment: Experiment,
    mock_parameterizable_experiment_no_required: Experiment,
) -> None:
    """Test the method experimentProvidesRequirements

    Args:
        mock_parameterizable_experiment_with_required_observed: Fixture providing a parameterizable experiment with a required observed property.
        mock_parameterizable_experiment: Fixture providing a parameterizable experiment with required and optional properties.
        mock_parameterizable_experiment_no_required: Fixture providing a parameterizable experiment with no required properties.
    """

    # The "with_required_observed" experiment is constructed to require the mock_parameterizable_experiment
    assert mock_parameterizable_experiment_with_required_observed.experimentProvidesRequirements(
        mock_parameterizable_experiment
    )
    # it doesn't require the "no_required" experiment
    assert not mock_parameterizable_experiment_with_required_observed.experimentProvidesRequirements(
        mock_parameterizable_experiment_no_required
    )

    # try with an experiment that doesn't have requirements - always returns False
    assert (
        not mock_parameterizable_experiment_no_required.experimentProvidesRequirements(
            mock_parameterizable_experiment
        )
    )


def test_experiment_provides_requirements_ignores_version() -> None:
    """exactMatch=False matches on base experiment name regardless of version."""
    from ado.schema.property import AbstractPropertyDescriptor

    prerequisite = Experiment(
        actuatorIdentifier="test_actuator",
        identifier="solve_mip",
        targetProperties=[AbstractPropertyDescriptor(identifier="bound")],
        version="1.0.0",
    )
    dependent = Experiment(
        actuatorIdentifier="test_actuator",
        identifier="analyze_mip",
        requiredProperties=(prerequisite.observedProperties[0],),
        targetProperties=[AbstractPropertyDescriptor(identifier="analysis")],
        version="1.0.0",
    )
    candidate = Experiment(
        actuatorIdentifier="test_actuator",
        identifier="solve_mip",
        targetProperties=[AbstractPropertyDescriptor(identifier="bound")],
        version="2.0.0",
    )
    assert dependent.experimentProvidesRequirements(candidate, exactMatch=False)


@pytest.fixture(scope="module")
def nevergrad_opt_3d_test_func_experiment() -> Experiment:
    # Define required constitutive properties (x0, x1, x2, all continuous)
    required_props = [
        ConstitutiveProperty(
            identifier="x0",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
            ),
        ),
        ConstitutiveProperty(
            identifier="x1",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
            ),
        ),
        ConstitutiveProperty(
            identifier="x2",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
            ),
        ),
    ]
    # Optional property: name (categorical)
    optional_props = (
        ConstitutiveProperty(
            identifier="name",
            propertyDomain=PropertyDomain(
                variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
                values=["rosenbrock", "griewank", "sphere"],
            ),
        ),
    )
    default_param = (
        ConstitutivePropertyValue(
            value="rosenbrock",
            property=ConstitutivePropertyDescriptor(identifier="name"),
        ),
    )
    return Experiment(
        actuatorIdentifier="custom_experiments",
        identifier="nevergrad_opt_3d_test_func",
        targetProperties=[],
        requiredProperties=tuple(required_props),
        optionalProperties=optional_props,
        defaultParameterization=default_param,
    )


def entity_with_props(props: list[ConstitutivePropertyValue]) -> Entity:
    return Entity(constitutive_property_values=tuple(props))


def test_validate_entity_required_only(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value=2.5, property=ConstitutivePropertyDescriptor(identifier="x2")
        ),
    ]
    entity = entity_with_props(props)
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is True


def test_validate_entity_with_optional_valid(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value=2.5, property=ConstitutivePropertyDescriptor(identifier="x2")
        ),
        ConstitutivePropertyValue(
            value="sphere", property=ConstitutivePropertyDescriptor(identifier="name")
        ),
    ]
    entity = entity_with_props(props)
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is True


def test_validate_entity_with_optional_invalid(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value=2.5, property=ConstitutivePropertyDescriptor(identifier="x2")
        ),
        ConstitutivePropertyValue(
            value="foobar", property=ConstitutivePropertyDescriptor(identifier="name")
        ),
    ]
    entity = entity_with_props(props)
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is False


def test_validate_entity_missing_required(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    # missing x2
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
    ]
    entity = entity_with_props(props)
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is False


def test_validate_entity_missing_required_with_optional_valid(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    # missing x2 but valid name
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value="griewank", property=ConstitutivePropertyDescriptor(identifier="name")
        ),
    ]
    entity = entity_with_props(props)
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is False


def test_validate_entity_additional_property_strict_optional_false(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value=2.5, property=ConstitutivePropertyDescriptor(identifier="x2")
        ),
        ConstitutivePropertyValue(
            value=10, property=ConstitutivePropertyDescriptor(identifier="test")
        ),
    ]
    entity = entity_with_props(props)
    # Default: strict_optional=False, extra property is fine
    assert nevergrad_opt_3d_test_func_experiment.validate_entity(entity) is True


def test_validate_entity_additional_property_strict_optional_true(
    nevergrad_opt_3d_test_func_experiment: Experiment,
) -> None:
    props = [
        ConstitutivePropertyValue(
            value=0.5, property=ConstitutivePropertyDescriptor(identifier="x0")
        ),
        ConstitutivePropertyValue(
            value=1.5, property=ConstitutivePropertyDescriptor(identifier="x1")
        ),
        ConstitutivePropertyValue(
            value=2.5, property=ConstitutivePropertyDescriptor(identifier="x2")
        ),
        ConstitutivePropertyValue(
            value=10, property=ConstitutivePropertyDescriptor(identifier="test")
        ),
    ]
    entity = entity_with_props(props)
    assert (
        nevergrad_opt_3d_test_func_experiment.validate_entity(
            entity, disallow_extra_properties=True
        )
        is False
    )
