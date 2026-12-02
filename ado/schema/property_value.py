# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import base64
import binascii
import enum
import logging
import numbers
import typing
from typing import Annotated, Any

import numpy as np
import pydantic
from pydantic import PlainSerializer, WithJsonSchema

from ado.schema.property import (
    ConstitutiveProperty,
    ConstitutivePropertyDescriptor,
    Property,
    PropertyDescriptor,
)
from ado.utilities.output import format_elided_list

logger = logging.getLogger("property_value")


class ValueTypeEnum(enum.StrEnum):
    """Types of property values.

    Attributes:
        NUMERIC_VALUE_TYPE: The value is a numeric type (bool, int, float).
        VECTOR_VALUE_TYPE: The value is a 1-D list or vector.
        STRING_VALUE_TYPE: The value is a string.
        BLOB_VALUE_TYPE: The value is a binary blob.
    """

    NUMERIC_VALUE_TYPE = "NUMERIC_VALUE_TYPE"  # the value is a bool,int, float etc.
    VECTOR_VALUE_TYPE = "VECTOR_VALUE_TYPE"  # the value is a 1-D list or vector, possible of mixed other value types
    STRING_VALUE_TYPE = "STRING_VALUE_TYPE"  # the value is a string
    BLOB_VALUE_TYPE = "BLOB_VALUE_TYPE"  # the value is a binary blob


valueTypesDisplayNames = {
    ValueTypeEnum.NUMERIC_VALUE_TYPE: "numeric",
    ValueTypeEnum.STRING_VALUE_TYPE: "string",
    ValueTypeEnum.VECTOR_VALUE_TYPE: "vector",
    ValueTypeEnum.BLOB_VALUE_TYPE: "blob",
}


# A type to help with bytes value type + JSON + structured decoding.
# Structured decoding methods uses the model json schema to constrain value generation
# However these methods do not support fields with "binary" value types in schema
# which is what fields using "bytes" type will be annotated with
# Using this annotated type for a model field will cause its json schema not
# to use binary, but instead specify it is a base64 string.
# Bytes are serialized to base64 strings in JSON mode so that arbitrary
# (non UTF-8) bytes can be dumped.
CustomBytes = Annotated[
    bytes,
    WithJsonSchema(
        # keep it as a plain string; add an optional hint for consumers
        {"type": "string", "contentEncoding": "base64"},
    ),
    PlainSerializer(
        lambda value: base64.b64encode(value).decode("ascii"),
        return_type=str,
        when_used="json",
    ),
]


class PropertyValue(pydantic.BaseModel):
    """Represents the value of a property.

    Attributes:
        valueType: The type of the value. If not set it is set based on the value.
        value: The measured value.
        property: The Property with the value.
        uncertainty: The uncertainty in the measured value. Can be None.
    """

    valueType: Annotated[
        ValueTypeEnum | None,
        pydantic.Field(
            description="The type of the value. If not set it is set based on the value."
        ),
    ] = None
    value: Annotated[
        int | float | list | str | CustomBytes | None,
        pydantic.Field(description="The measured value."),
    ]
    property: Annotated[
        PropertyDescriptor | ConstitutivePropertyDescriptor,
        pydantic.Field(description="The Property with the value"),
    ]
    uncertainty: Annotated[
        float | None,
        pydantic.Field(
            description="The uncertainty in the measured value. Can be None"
        ),
    ] = None

    @pydantic.model_validator(mode="before")
    @classmethod
    def validate_value_type_supported(
        cls,
        data: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Validate that the value type is supported.

        Args:
            data: The raw model input data.

        Returns:
            The data unchanged when the value type is supported.

        Raises:
            ValueError: When ``value`` is not one of the supported types
                (``int``, ``float``, ``str``, ``list``, ``bytes``, or ``None``).
        """
        if not isinstance(data, dict):
            return data

        raw_value = data.get("value")
        if not isinstance(
            raw_value, (numbers.Real, np.bool_, list, str, bytes, type(None))
        ):
            raw_property = data.get("property")
            property_identifier = getattr(raw_property, "identifier", None) or (
                raw_property.get("identifier")
                if isinstance(raw_property, dict)
                else None
            )

            property_error_prefix = (
                f"Property '{property_identifier}': " if property_identifier else ""
            )
            raise ValueError(
                f"{property_error_prefix}unsupported value type '{type(raw_value).__name__}'. "
                f"Accepted types: int, float, str, list, bytes, None."
            )

        return data

    @pydantic.field_validator("property", mode="before")
    def convert_property_to_descriptor(
        cls, value: PropertyDescriptor | ConstitutivePropertyDescriptor
    ) -> PropertyDescriptor:

        if isinstance(value, Property):
            value = value.descriptor()

        return value

    @pydantic.field_validator("value")
    def check_value_type(
        cls,
        value: float | list | str | CustomBytes | None,
        context: pydantic.ValidationInfo,
    ) -> int | float | list | str | CustomBytes | None:

        valueType = context.data.get("valueType")
        if valueType:
            if valueType == ValueTypeEnum.NUMERIC_VALUE_TYPE:
                if type(value) not in {float, int} and value is not None:
                    raise ValueError(
                        f"ValueType was numeric but value was of type {type(value)}"
                    )
            elif valueType == ValueTypeEnum.STRING_VALUE_TYPE:
                if not isinstance(value, str):
                    raise ValueError(
                        f"ValueType was string but Value was of type {type(value)}"
                    )
            elif valueType == ValueTypeEnum.BLOB_VALUE_TYPE:
                # If type is BLOB but value is string we need to decode it from base64.
                # This is because bytes are serialized in JSON as base64 strings and if we
                # dump a byte value to JSON and then try to read it, it will fail validation unless we do this
                # Why not use pydantic.Base64Bytes as byte type as this has a build in decoder?
                # Because value is a union with string, pydantic can't tell if a string is encoded bytes or a string
                if isinstance(value, str):
                    try:
                        value = base64.b64decode(value, validate=True)
                    except (binascii.Error, ValueError) as error:
                        raise ValueError(
                            "ValueType was Blob but Value was a string that is not valid base64"
                        ) from error
                else:
                    if not isinstance(value, bytes):
                        raise ValueError(
                            f"ValueType was Blob but Value was of type {type(value)} and not bytes"
                        )
            elif valueType == ValueTypeEnum.VECTOR_VALUE_TYPE:
                if not isinstance(value, list):
                    raise ValueError(
                        f"ValueType was Vector but Value was of type {type(value)} and not a list"
                    )
            else:  # pragma: nocover
                raise ValueError(
                    f"No validation available for values of type {valueType}. This is an internal error. "
                )

        return value

    @pydantic.model_validator(mode="after")
    def set_value_type(self) -> "PropertyValue":

        if self.valueType is None:
            if type(self.value) in [float, int, type(None)]:
                self.valueType = ValueTypeEnum.NUMERIC_VALUE_TYPE
            elif isinstance(self.value, str):
                self.valueType = ValueTypeEnum.STRING_VALUE_TYPE
            elif isinstance(self.value, bytes):
                self.valueType = ValueTypeEnum.BLOB_VALUE_TYPE
            elif isinstance(self.value, list):
                self.valueType = ValueTypeEnum.VECTOR_VALUE_TYPE
        return self

    def __str__(self) -> str:
        return f"value-{self.property}:{self.value}"

    def __repr__(self) -> str:
        return f"value-{self.property}:{self.value}"

    def __eq__(self, other: object) -> bool:  # noqa: ANN401

        return bool(
            isinstance(other, PropertyValue)
            and self.property == other.property
            and self.value == other.value
        )

    def isUncertain(self) -> bool:

        return self.uncertainty is not None

    def compact_representation(self, max_items: int | None = None) -> str:
        """Return a compact string representation of this property value.

        Args:
            max_items: Maximum number of items to show for vector values before
                truncating with a ``(+N more)`` suffix.  Pass ``None`` to
                disable truncation.

        Returns:
            A compact string such as ``3600``, ``some_file.mst``,
            ``[0, 1, 2]``, ``[0, 1, ..., 7] (+5 more)``, or
            ``<blob 42 bytes>``.
        """
        if self.valueType == ValueTypeEnum.BLOB_VALUE_TYPE:
            n = len(self.value) if self.value is not None else 0
            return f"<blob {n} bytes>"

        if self.valueType == ValueTypeEnum.VECTOR_VALUE_TYPE:
            items: list = self.value if self.value is not None else []
            return format_elided_list(items, max_items)

        # NUMERIC_VALUE_TYPE and STRING_VALUE_TYPE — scalar
        return str(self.value)


def _hashable_value(value: object) -> object:
    """Convert a property value into a hashable equivalent.

    Args:
        value: A property value; lists (including nested lists) are converted to tuples.

    Returns:
        The value with all lists recursively replaced by tuples.
    """
    if isinstance(value, list):
        return tuple(_hashable_value(item) for item in value)
    return value


class ConstitutivePropertyValue(PropertyValue):
    """Represents the value of a constitutive property.

    Attributes:
        property: The ConstitutiveProperty with the value.
    """

    property: Annotated[
        ConstitutivePropertyDescriptor,
        pydantic.Field(description="The ConstitutiveProperty with the value"),
    ]

    def __hash__(self) -> int:
        """Compute the hash based on property identifier and value.

        Returns:
            The integer hash value.
        """
        return hash((self.property.identifier, _hashable_value(self.value)))


def constitutive_property_values_from_point(
    point: dict, properties: list[ConstitutiveProperty | ConstitutivePropertyDescriptor]
) -> list[ConstitutivePropertyValue]:
    """Given a dict of {property id:property value}, and the Property instances, returns the PropertyValue instances

    Args:
        point: A mapping from property identifiers to values.
        properties: The properties or property descriptors to construct values for.

    Returns:
        A list of ConstitutivePropertyValue instances, one per property, in the order of properties.
    """

    return [
        ConstitutivePropertyValue(value=point[c.identifier], property=c)
        for c in properties
    ]


def validate_point_against_properties(
    point: dict[str, typing.Any],
    constitutive_properties: list[ConstitutiveProperty],
    allow_partial_matches: bool = False,
    verbose: bool = False,
) -> bool:
    """point is valid if all its keys have a constitutive_property with
    a matching identifier and all its values are in the domain of this
    property. If allow_partial_matches is False an additional condition is that
    every key in point has a matching property AND vice versa

    Params:
        point: A dictionary whose keys are property identifiers and values are values for those properties
        constitutive_properties: A list of ConstitutiveProperty instances to validate the point against
        allow_partial_matches: If True a point is valid if all its points have matching properties, even if
            there are more constitutive properties
        verbose: If True print reasons that point is not valid to stderr

    Returns:
        - True if point is compatible with space otherwise false
    """

    import sys

    constitutive_property_identifiers_for_point = set(point.keys())
    constitutive_property_identifiers_for_validation_set = {
        cp.identifier for cp in constitutive_properties
    }

    matching_constitutive_property_identifiers = (
        constitutive_property_identifiers_for_point.intersection(
            constitutive_property_identifiers_for_validation_set
        )
    )

    # If we don't allow partial matches, all properties must match
    if not allow_partial_matches and len(
        matching_constitutive_property_identifiers
    ) != len(constitutive_property_identifiers_for_validation_set):
        if verbose:
            print(
                f"The point does not contain all the constitutive properties in the validation set.\n "
                f"Missing properties: {constitutive_property_identifiers_for_validation_set - matching_constitutive_property_identifiers}.\n"
                f"Properties in validation set: {constitutive_property_identifiers_for_validation_set}.\n "
                f"Point properties matching validation set: {matching_constitutive_property_identifiers}.\n",
                file=sys.stderr,
            )
        return False

    # If we allow partial matches, all properties for the point must
    # match
    if len(matching_constitutive_property_identifiers) != len(
        constitutive_property_identifiers_for_point
    ):
        if verbose:
            print(
                f"The point contains properties not in the validation set.\n "
                f"Point properties not in validation set: {constitutive_property_identifiers_for_point - matching_constitutive_property_identifiers}.\n"
                f"Point properties in validation set: {matching_constitutive_property_identifiers}.\n ",
                file=sys.stderr,
            )
        return False

    # Once we have checked that the identifiers match, we must
    # check that the values specified by the point are in the domain
    # of the constitutive properties.
    for constitutive_property in constitutive_properties:
        if (
            constitutive_property.identifier
            not in matching_constitutive_property_identifiers
        ):
            continue

        if not constitutive_property.propertyDomain.valueInDomain(
            point[constitutive_property.identifier]
        ):
            if verbose:
                print(
                    f"Value {point[constitutive_property.identifier]} for property {constitutive_property.identifier} "
                    "is not in the domain of the matching constitutive property in the validation set "
                    f" ({constitutive_property.propertyDomain})",
                    file=sys.stderr,
                )
            return False

    return True
