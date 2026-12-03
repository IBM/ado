# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import base64
import json
import typing

import pydantic
import pytest

from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
from ado.schema.property import ConstitutiveProperty, ConstitutivePropertyDescriptor
from ado.schema.property_value import (
    ConstitutivePropertyValue,
    PropertyValue,
    ValueTypeEnum,
)


@pytest.fixture
def python_type_value_examples() -> dict[type, tuple[ValueTypeEnum, typing.Any]]:

    return {
        float: (ValueTypeEnum.NUMERIC_VALUE_TYPE, 3.0),
        int: (ValueTypeEnum.NUMERIC_VALUE_TYPE, 1),
        type(None): (ValueTypeEnum.NUMERIC_VALUE_TYPE, None),
        str: (ValueTypeEnum.STRING_VALUE_TYPE, "string"),
        list: (ValueTypeEnum.VECTOR_VALUE_TYPE, [0, "a", 10]),
        bytes: (ValueTypeEnum.BLOB_VALUE_TYPE, b"PNG\r89\n\x1a\n\x00\x00"),
    }


@pytest.fixture(params=[int, float, str, bytes, list, type(None)])
def value_example(
    python_type_value_examples: dict[type, tuple[ValueTypeEnum, typing.Any]],
    request: pytest.FixtureRequest,
) -> tuple[ValueTypeEnum, typing.Any]:

    return python_type_value_examples[request.param]


@pytest.fixture(params=[int, float, str, bytes, list, type(None)])
def test_value_example(
    python_type_value_examples: dict[type, tuple[ValueTypeEnum, typing.Any]],
    request: pytest.FixtureRequest,
) -> tuple[ValueTypeEnum, typing.Any]:

    return python_type_value_examples[request.param]


@pytest.fixture(params=[int, float, str, bytes, list, type(None)])
def property_value(
    request: pytest.FixtureRequest,
) -> tuple[ConstitutivePropertyValue, type]:
    """Returns PropertyValue instance of different types.

    Note: Does not set the valueType field explicitly in order to test that it is detected correctly

    Args:
        request: Pytest fixture request containing the value type parameter.

    Returns:
        A tuple of the constitutive property value and the Python type of its value.

    Raises:
        ValueError: If the fixture request parameter is not a recognized type.
    """

    prop = ConstitutiveProperty(identifier="cons_prop")
    if request.param is int:
        val = ConstitutivePropertyValue(value=3, property=prop.descriptor())
    elif request.param is float:
        val = ConstitutivePropertyValue(value=3.0, property=prop.descriptor())
    elif request.param is str:
        val = ConstitutivePropertyValue(value="string", property=prop.descriptor())
    elif request.param is bytes:
        val = ConstitutivePropertyValue(
            value=b"PNG\r89\n\x1a\n\x00\x00",
            property=prop.descriptor(),
        )
    elif request.param is list:
        val = ConstitutivePropertyValue(value=[0, "a", 10], property=prop.descriptor())
    elif request.param is type(None):
        val = ConstitutivePropertyValue(value=None, property=prop.descriptor())
    else:
        raise ValueError(f"Unexpected param {request.param}")

    return val, request.param


def test_property_value_preserves_value_type(
    property_value: tuple[PropertyValue, type],
) -> None:
    """Test that PropertyValue preserved the type of the value added to it.

    For example that if the value is an int its not returned as a float

    Args:
        property_value: Fixture returning a property value and its Python type.
    """

    val, value_type = property_value

    assert isinstance(val.value, value_type), (
        f"PropertyValue did not store a {value_type} value as {value_type}. Instead returned {type(val.value)}"
    )


def test_property_value_preserves_value_type_after_json_serialization(
    property_value: tuple[ConstitutivePropertyValue, type],
) -> None:
    """Test that PropertyValue preserved the type of the value added to it after it is dumped as json and re-read.

    For example that if the value is an int its not returned as a float

    Args:
        property_value: Fixture returning a property value and its Python type.
    """

    import json

    val, value_type = property_value

    ser = val.model_dump_json()
    dser = ConstitutivePropertyValue.model_validate(json.loads(ser))

    assert isinstance(dser.value, value_type), (
        f"PropertyValue did not store a {value_type} value as {value_type}. Instead returned {type(val.value)}"
    )


def test_property_value_preserves_value_type_after_serialization(
    property_value: tuple[ConstitutivePropertyValue, type],
) -> None:
    """Test that PropertyValue preserved the type of the value added to it after it is dumped and re-read.

    For example that if the value is an int its not returned as a float

    Args:
        property_value: Fixture returning a property value and its Python type.
    """

    val, value_type = property_value

    ser = val.model_dump()
    dser = ConstitutivePropertyValue.model_validate(ser)

    assert isinstance(dser.value, value_type), (
        f"PropertyValue did not store a {value_type} value as {value_type}. Instead returned {type(val.value)}"
    )


def test_property_value_checks_value_type(
    value_example: tuple[ValueTypeEnum, typing.Any],
    test_value_example: tuple[ValueTypeEnum, typing.Any],
) -> None:
    """Tests if PropertyValue validates the type of the value against the valueType field.

    Args:
        value_example: Tuple of value type enum and example value.
        test_value_example: Tuple of test value type enum and test value.
    """

    prop = ConstitutiveProperty(identifier="cons_prop")
    example_type, example_value = value_example
    ConstitutivePropertyValue(
        value=example_value, property=prop.descriptor(), valueType=example_type
    )

    # Check against the other example values.
    # Values with the same type are fine, values of different types should fail
    test_type, test_value = test_value_example
    if test_type is not example_type:
        if (
            type(test_value) is str and example_type is ValueTypeEnum.NUMERIC_VALUE_TYPE
        ) or (
            type(test_value) is list
            and example_type is ValueTypeEnum.NUMERIC_VALUE_TYPE
        ):
            with pytest.raises(pydantic.ValidationError):
                ConstitutivePropertyValue(
                    value=test_value, property=prop.descriptor(), valueType=example_type
                )
        else:
            with pytest.raises(pydantic.ValidationError):
                ConstitutivePropertyValue(
                    value=test_value, property=prop.descriptor(), valueType=example_type
                )
    else:
        ConstitutivePropertyValue(
            value=test_value, property=prop.descriptor(), valueType=example_type
        )


def test_base64_string_with_blob_type_converted_to_bytes() -> None:

    prop = ConstitutiveProperty(identifier="cons_prop")
    raw = b"PNG\r89\n\x1a\n\x00\x00"
    val = ConstitutivePropertyValue(
        value=base64.b64encode(raw).decode("ascii"),
        property=prop.descriptor(),
        valueType=ValueTypeEnum.BLOB_VALUE_TYPE,
    )

    assert val.value == raw, (
        "Base64 string value with type BLOB_VALUE_TYPE was not decoded to bytes"
    )


def test_non_base64_string_with_blob_type_is_rejected() -> None:

    prop = ConstitutiveProperty(identifier="cons_prop")
    with pytest.raises(pydantic.ValidationError):
        ConstitutivePropertyValue(
            value="not base64!",
            property=prop.descriptor(),
            valueType=ValueTypeEnum.BLOB_VALUE_TYPE,
        )


@pytest.mark.parametrize(
    "raw",
    [
        b"hello",
        b"a\\nb",
        b"\xff\xfe\x00\x01",
        b"",
        bytes(range(256)),
    ],
    ids=["ascii", "backslash", "non-utf8", "empty", "all-byte-values"],
)
def test_blob_value_json_roundtrip(raw: bytes) -> None:
    """Arbitrary bytes survive JSON serialization, including non-UTF-8 bytes.

    Args:
        raw: Raw bytes to test for JSON serialization roundtrip.
    """

    prop = ConstitutiveProperty(identifier="cons_prop")
    val = ConstitutivePropertyValue(value=raw, property=prop.descriptor())

    dumped_json = val.model_dump_json()
    assert json.loads(dumped_json)["value"] == base64.b64encode(raw).decode("ascii")
    assert ConstitutivePropertyValue.model_validate_json(dumped_json).value == raw

    dumped_json_mode = val.model_dump(mode="json")
    restored = ConstitutivePropertyValue.model_validate(dumped_json_mode)
    assert restored.value == raw
    assert restored.valueType == ValueTypeEnum.BLOB_VALUE_TYPE


def test_blob_value_python_dump_keeps_bytes() -> None:

    prop = ConstitutiveProperty(identifier="cons_prop")
    val = ConstitutivePropertyValue(value=b"\xff\x00", property=prop.descriptor())

    assert val.model_dump()["value"] == b"\xff\x00"


def test_type_detection(property_value: tuple[PropertyValue, type]) -> None:
    """Test the value has type correct seto.

    Args:
        property_value: Fixture returning a property value and its Python type.
    """

    val, value_type = property_value
    if value_type in [int, float]:
        assert val.valueType == ValueTypeEnum.NUMERIC_VALUE_TYPE
    elif value_type is str:
        assert val.valueType == ValueTypeEnum.STRING_VALUE_TYPE
    elif value_type is list:
        assert val.valueType == ValueTypeEnum.VECTOR_VALUE_TYPE
    elif value_type is bytes:
        assert val.valueType == ValueTypeEnum.BLOB_VALUE_TYPE
    elif value_type is type(None):
        # Treating None as a Numeric type currently
        assert val.valueType == ValueTypeEnum.NUMERIC_VALUE_TYPE
    else:
        pytest.fail(f"Test of value type {value_type} with value {val} not implemented")


def test_uncertain_property_value(
    property_value: tuple[ConstitutivePropertyValue, type],
) -> None:
    """Test the uncertain property works.

    Args:
        property_value: Fixture returning a property value and its Python type.
    """

    val, _value_type = property_value
    assert val.isUncertain() is False

    uncertain_val = ConstitutivePropertyValue(
        uncertainty=True, **val.model_dump(exclude_defaults=True)
    )
    assert uncertain_val.isUncertain() is True


# ---------------------------------------------------------------------------
# Tests for PropertyValue.compact_representation
# ---------------------------------------------------------------------------


def test_compact_representation_numeric_scalar(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Numeric scalar renders as a plain string.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value=3.14, property=constitutive_property_descriptor
    )
    assert val.compact_representation() == "3.14"


def test_compact_representation_none(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """None renders as 'None'.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value=None, property=constitutive_property_descriptor
    )
    assert val.compact_representation() == "None"


def test_compact_representation_string(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """String scalar renders without extra quoting.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value="capped_493_188_req013327_seed0.mst",
        property=constitutive_property_descriptor,
    )
    assert val.compact_representation() == "capped_493_188_req013327_seed0.mst"


def test_compact_representation_vector_full(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Vector value renders as a bracket-enclosed list.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value=[0, 1, 2], property=constitutive_property_descriptor
    )
    assert val.compact_representation() == "[0, 1, 2]"


def test_compact_representation_vector_truncated(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Vector value truncates in the middle, showing first and last items.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value=[0, 1, 2, 3, 4, 5, 6, 7], property=constitutive_property_descriptor
    )
    result = val.compact_representation(max_items=3)
    # max_items=3 → head=ceil(3/2)=2, tail=1 → [0, 1, ..., 7] (+5 more)
    assert result == "[0, 1, ..., 7] (+5 more)"


def test_compact_representation_vector_max_items_none(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Passing max_items=None shows full vector without truncation.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    val = ConstitutivePropertyValue(
        value=list(range(20)), property=constitutive_property_descriptor
    )
    result = val.compact_representation(max_items=None)
    expected = "[" + ", ".join(str(i) for i in range(20)) + "]"
    assert result == expected


def test_compact_representation_blob(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Blob value renders as <blob N bytes>.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    data = b"PNG\r89\n\x1a\n"
    val = ConstitutivePropertyValue(
        valueType="BLOB_VALUE_TYPE",
        value=data,
        property=constitutive_property_descriptor,
    )
    assert val.compact_representation() == f"<blob {len(data)} bytes>"


def test_observed_property_value_unsupported_value_type(
    observed_property: ObservedProperty,
) -> None:
    """Constructing ObservedPropertyValue with an unsupported value type raises exactly one error.

    Args:
        observed_property: Observed property fixture.
    """
    with pytest.raises(pydantic.ValidationError) as exc_info:
        ObservedPropertyValue(value={"a": 1}, property=observed_property)

    errors = exc_info.value.errors()
    assert len(errors) == 1, f"Expected exactly 1 error, got {len(errors)}: {errors}"
    error_message = str(errors[0]["msg"])
    assert "'dict'" in error_message, (
        f"Error message does not mention 'dict': {error_message}"
    )
    assert "test_prop" in error_message, (
        f"Error message does not include property identifier: {error_message}"
    )
    assert "Accepted types" in error_message, (
        f"Error message does not list accepted types: {error_message}"
    )


@pytest.mark.parametrize("value", [42, 3.14, "hello", [1, 2], b"bytes", None, True])
def test_observed_property_value_valid_value_types(
    value: object,
    observed_property: ObservedProperty,
) -> None:
    """ObservedPropertyValue accepts all supported value types without error.

    Args:
        value: Value to test.
        observed_property: Observed property fixture.
    """
    ObservedPropertyValue(value=value, property=observed_property)


@pytest.mark.parametrize("value", [42, 3.14, "hello", [1, 2], b"bytes", None])
def test_observed_property_value_lifecycle(
    value: object,
    observed_property: ObservedProperty,
) -> None:
    """ObservedPropertyValue round-trips correctly through model_dump / model_validate.

    Args:
        value: Value to test.
        observed_property: Observed property fixture.
    """
    observed_property_value = ObservedPropertyValue(
        value=value, property=observed_property
    )
    reloaded = ObservedPropertyValue.model_validate(
        observed_property_value.model_dump()
    )
    assert reloaded == observed_property_value, (
        f"Round-trip mismatch for value {value!r}"
    )


@pytest.mark.parametrize(
    "value", [42, 3.14, "hello", [1, 2], [1, [2, 3]], b"bytes", None]
)
def test_constitutive_property_value_is_hashable(
    value: object,
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Test that ConstitutivePropertyValue produces an integer hash for supported value types.

    Args:
        value: Value to test.
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    constitutive_property_value = ConstitutivePropertyValue(
        value=value, property=constitutive_property_descriptor
    )
    assert isinstance(hash(constitutive_property_value), int)


def test_constitutive_property_value_equal_values_have_equal_hash(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Test that equal ConstitutivePropertyValues produce equal hashes.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    first = ConstitutivePropertyValue(
        value=1, property=constitutive_property_descriptor
    )
    second = ConstitutivePropertyValue(
        value=1.0, property=constitutive_property_descriptor, uncertainty=0.1
    )
    assert first == second
    assert hash(first) == hash(second)

    first_list = ConstitutivePropertyValue(
        value=[1, [2, 3]], property=constitutive_property_descriptor
    )
    second_list = ConstitutivePropertyValue(
        value=[1.0, [2, 3.0]], property=constitutive_property_descriptor
    )
    assert first_list == second_list
    assert hash(first_list) == hash(second_list)


def test_constitutive_property_value_different_values_in_set(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Test that distinct ConstitutivePropertyValues remain separate entries in a set.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    other_descriptor = ConstitutivePropertyDescriptor(identifier="other")
    values = [
        ConstitutivePropertyValue(value=1, property=constitutive_property_descriptor),
        ConstitutivePropertyValue(value=1.0, property=constitutive_property_descriptor),
        ConstitutivePropertyValue(value=2, property=constitutive_property_descriptor),
        ConstitutivePropertyValue(value=1, property=other_descriptor),
        ConstitutivePropertyValue(value=[1], property=constitutive_property_descriptor),
    ]
    assert len(set(values)) == 4


def test_constitutive_property_value_set_equality_is_order_independent(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Test that sets of ConstitutivePropertyValues compare equal regardless of order.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    other_descriptor = ConstitutivePropertyDescriptor(identifier="other")
    first = ConstitutivePropertyValue(
        value=[1, 2], property=constitutive_property_descriptor
    )
    second = ConstitutivePropertyValue(value="a", property=other_descriptor)
    assert {first, second} == {second, first}


def test_constitutive_property_value_hash_lifecycle(
    constitutive_property_descriptor: ConstitutivePropertyDescriptor,
) -> None:
    """Test that hash and equality are preserved across serialization round-trip.

    Args:
        constitutive_property_descriptor: Constitutive property descriptor fixture.
    """
    original = ConstitutivePropertyValue(
        value=[1, [2, 3]], property=constitutive_property_descriptor
    )
    reloaded = ConstitutivePropertyValue.model_validate(original.model_dump())
    assert reloaded == original
    assert hash(reloaded) == hash(original)
