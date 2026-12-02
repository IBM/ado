# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import abc
import enum
import typing
import uuid
from typing import Annotated

import pydantic

from ado.schema.observed_property import (
    ObservedProperty,
    ObservedPropertyValue,
)
from ado.schema.reference import ExperimentReference
from ado.schema.virtual_property import (
    VirtualObservedProperty,
)

if typing.TYPE_CHECKING:  # pragma: nocover
    import pandas as pd


class MeasurementResultStateEnum(enum.StrEnum):
    """States of a measurement result.

    Attributes:
        VALID: Measurement result is valid.
        INVALID: Measurement result is invalid.
        INTERMEDIATE: Measurement result is intermediate.
    """

    VALID = "Valid"
    INVALID = "Invalid"
    INTERMEDIATE = "Intermediate"


class MeasurementResult(pydantic.BaseModel):
    """Base class for measurement results.

    Attributes:
        uid: A unique identifier for this MeasurementResult.
        entityIdentifier: The unique identifier of the entity.
        metadata: Metadata about the MeasurementResult.
    """

    uid: Annotated[
        str,
        pydantic.Field(
            default_factory=lambda: str(uuid.uuid4()),
            frozen=True,
            min_length=36,
            max_length=36,
            description="A unique identifier for this MeasurementResult",
        ),
    ]

    entityIdentifier: Annotated[
        str, pydantic.Field(description="The unique identifier of the entity")
    ]

    metadata: Annotated[
        dict,
        pydantic.Field(
            default_factory=dict, description="Metadata about the MeasurementResult"
        ),
    ]

    def __eq__(self, other: "MeasurementResult") -> bool:
        return self.uid == other.uid

    @abc.abstractmethod
    def series_representation(
        self,
        output_format: typing.Literal["target", "observed"],
        virtual_target_property_identifiers: list[str] | None = None,
    ) -> "pd.Series": ...


class ValidMeasurementResult(MeasurementResult):
    """Used to record a valid measurement.

    Attributes:
        measurements: A list of the observed property values measured. Cannot
            be empty.
    """  # noqa: DOC601, DOC603

    measurements: Annotated[
        list[ObservedPropertyValue],
        pydantic.Field(
            description="A list of the observed property values measured. Cannot be empty"
        ),
    ]

    model_config = pydantic.ConfigDict(extra="forbid")

    @pydantic.model_serializer
    def serialize_to_custom_format(self, _info: pydantic.SerializationInfo) -> dict:
        """Serialize with compressed format to eliminate redundant ExperimentReference.

        The compressed format extracts the common ExperimentReference (which is
        guaranteed to be the same for all measurements by the validator) and
        stores it once at the top level, rather than repeating it in each
        ObservedPropertyValue.

        This significantly reduces serialized size, with greater compression
        as the number of measurements increases.

        Args:
            _info: Serialization settings and metadata from Pydantic.

        Returns:
            A dictionary with the result's uid, entityIdentifier, metadata, the
            shared experimentReference and the serialized measurements.
        """
        # Get serialization settings from info
        mode = _info.mode
        exclude_none = _info.exclude_none
        exclude_unset = _info.exclude_unset
        exclude_defaults = _info.exclude_defaults
        by_alias = _info.by_alias

        # Dump ObservedPropertyValue excluding only property.experimentReference
        # Pass through the exclude settings to nested model_dump calls
        measurements_dump = [
            m.model_dump(
                mode=mode,
                exclude={"property": {"experimentReference"}},
                by_alias=by_alias,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_none=exclude_none,
            )
            for m in self.measurements
        ]

        result = {
            "uid": self.uid,
            "entityIdentifier": self.entityIdentifier,
            "metadata": self.metadata,
            "experimentReference": self.experimentReference.model_dump(
                mode=mode,
                by_alias=by_alias,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_none=exclude_none,
            ),
            "measurements": measurements_dump,
        }

        # Apply exclude_none to top-level fields if requested
        if exclude_none:
            result = {k: v for k, v in result.items() if v is not None}

        # Apply exclude_defaults: remove empty metadata dicts (default is empty dict)
        if exclude_defaults and result.get("metadata") == {}:
            result.pop("metadata", None)

        return result

    @pydantic.model_validator(mode="before")
    @classmethod
    def deserialize_from_custom_format(cls, data: dict) -> dict:
        """Handle both old (redundant) and new (compressed) serialization formats.

        Old format: measurements is a list of ObservedPropertyValue with full property
        New format: experimentReference at top level, measurements simplified

        This validator ensures backward compatibility - old serialized data can
        still be deserialized correctly.

        Args:
            data: Raw input dictionary to be deserialized into a model instance.

        Returns:
            The input data, with the top-level experimentReference moved into each
            measurement's property if it was in the compressed format.
        """
        if not isinstance(data, dict):
            return data

        # Check if this is the new compressed format
        if "experimentReference" in data and "measurements" in data:
            measurements_list = data.get("measurements", [])

            # New format detection: measurements have 'property' but without experimentReference
            if (
                measurements_list
                and isinstance(measurements_list[0], dict)
                and "property" in measurements_list[0]
                and "experimentReference" not in measurements_list[0]["property"]
            ):
                # New compressed format - add experimentReference to each measurement's property
                exp_ref = data["experimentReference"]
                for m in measurements_list:
                    m["property"]["experimentReference"] = exp_ref

                # Remove top-level experimentReference as it's now in each measurement
                data.pop("experimentReference", None)

        return data

    @pydantic.field_validator("measurements")
    def validate_measurements(
        cls, value: list[ObservedPropertyValue]
    ) -> list[ObservedPropertyValue]:

        if len(value) == 0:
            raise ValueError(
                "A valid measurement result must included at least on measured value - none given"
            )

        refs = list({v.property.experimentReference for v in value})

        if len(refs) > 1:
            raise ValueError(
                f"All measurements in a results set must be made by the same experiment - "
                f"However {len(refs)} experiments detected: {refs}"
            )

        return value

    @property
    def experimentReference(self) -> ExperimentReference:

        # All the PropertyValues should have the same reference as it's checked on init
        return self.measurements[0].property.experimentReference

    def series_representation(
        self,
        output_format: typing.Literal["target", "observed"],
        virtual_target_property_identifiers: list[str] | None = None,
    ) -> "pd.Series":

        import pandas as pd

        supported_formats = {"target", "observed"}
        if output_format not in supported_formats:
            raise ValueError(
                f"The only supported series representation output formats are {supported_formats}"
            )

        rep = {
            "identifier": self.entityIdentifier,
            "experiment_id": str(self.experimentReference),
            "valid": True,
        }

        for measurement in self.measurements:
            key = (
                f"{measurement.property.targetProperty.identifier}"
                if output_format == "target"
                else measurement.property.identifier
            )

            rep[key] = measurement.value

        if virtual_target_property_identifiers:
            observed_properties = [
                p.property
                for p in self.measurements
                if isinstance(p.property, ObservedProperty)
            ]
            for property_identifier in virtual_target_property_identifiers:
                virtual_observed_properties = VirtualObservedProperty.from_observed_properties_matching_identifier(
                    observed_properties=observed_properties,
                    identifier=property_identifier,
                )

                if not virtual_observed_properties:
                    continue

                for virtual_observed_property in virtual_observed_properties:  # type: VirtualObservedProperty
                    if output_format == "target":
                        rep[
                            virtual_observed_property.virtualTargetPropertyIdentifier
                        ] = virtual_observed_property.aggregate_from_observed_properties(
                            self.measurements
                        )
                    else:
                        rep[virtual_observed_property.identifier] = (
                            virtual_observed_property.aggregate_from_observed_properties(
                                self.measurements
                            )
                        )

        return pd.Series(rep)


class InvalidMeasurementResult(MeasurementResult):
    """Used to record an invalid measurement.

    Attributes:
        experimentReference: Reference to the experiment that attempted the
            measurement.
        reason: A string describing why the measurement was deemed invalid.
    """  # noqa: DOC601, DOC603

    experimentReference: Annotated[
        ExperimentReference,
        pydantic.Field(
            description="Reference to the experiment that attempted the measurement"
        ),
    ]
    reason: Annotated[
        str,
        pydantic.Field(
            description="A string describing why the measurement was deemed invalid"
        ),
    ]

    model_config = pydantic.ConfigDict(extra="forbid")

    def series_representation(
        self,
        output_format: typing.Literal["target", "observed"],
        virtual_target_property_identifiers: list[str] | None = None,
    ) -> "pd.Series":

        import pandas as pd

        return pd.Series(
            {
                "identifier": self.entityIdentifier,
                "experiment_id": str(self.experimentReference),
                "valid": False,
                "reason": self.reason,
            },
        )


class IntermediateMeasurementResult(ValidMeasurementResult):
    """Used to record a measurement obtained before an experiment completed.

    Attributes:
        isIntermediate: Marks the measurements as obtained before the experiment
            completed. Always True.
    """

    isIntermediate: Annotated[
        typing.Literal[True],
        pydantic.Field(
            description="Marks the measurements as obtained before the experiment completed. Always True"
        ),
    ] = True

    @pydantic.model_serializer
    def serialize_to_custom_format(self, _info: pydantic.SerializationInfo) -> dict:
        """Serialize with the compressed format of ValidMeasurementResult and the isIntermediate flag.

        The isIntermediate flag is always included, also when exclude_defaults
        is set, as it identifies the dump as an IntermediateMeasurementResult.

        Args:
            _info: The pydantic serialization settings.

        Returns:
            The compressed representation of the result with the isIntermediate
            flag set to True.
        """

        result = super().serialize_to_custom_format(_info)
        result["isIntermediate"] = self.isIntermediate
        return result

    def series_representation(
        self,
        output_format: typing.Literal["target", "observed"],
        virtual_target_property_identifiers: list[str] | None = None,
    ) -> "pd.Series":
        """Return the intermediate measurement result as a pandas Series.

        Args:
            output_format: Whether to key the measured values by target property
                identifier ("target") or observed property identifier ("observed").
            virtual_target_property_identifiers: Identifiers of virtual target
                properties to aggregate from the measurements.

        Returns:
            The series representation of ValidMeasurementResult with the "valid"
            field set to False.
        """

        representation = super().series_representation(
            output_format=output_format,
            virtual_target_property_identifiers=virtual_target_property_identifiers,
        )
        representation["valid"] = False
        return representation


class DuplicateMeasurementResultError(ValueError):
    """Raised when duplicate measurement results are encountered."""


def measurement_result_type_discriminator(
    result: (
        dict
        | ValidMeasurementResult
        | InvalidMeasurementResult
        | IntermediateMeasurementResult
    ),
) -> str:
    """Return the tag of the measurement result type of a result.

    Args:
        result: A measurement result instance or its dictionary representation.

    Returns:
        "Valid", "Invalid" or "Intermediate".

    Raises:
        ValueError: If the measurement result type cannot be determined.
    """

    # IntermediateMeasurementResult subclasses ValidMeasurementResult,
    # so it is checked first
    if isinstance(result, IntermediateMeasurementResult):
        return "Intermediate"
    if isinstance(result, ValidMeasurementResult):
        return "Valid"
    if isinstance(result, InvalidMeasurementResult):
        return "Invalid"
    if isinstance(result, dict):
        if result.get("isIntermediate", None):
            return "Intermediate"
        if result.get("measurements", None):
            return "Valid"
        if result.get("reason", None):
            return "Invalid"

    raise ValueError(
        f"Unable to determine measurement result type for result: {result}"
    )


MeasurementResultType = Annotated[
    Annotated[ValidMeasurementResult, pydantic.Tag("Valid")]
    | Annotated[InvalidMeasurementResult, pydantic.Tag("Invalid")]
    | Annotated[IntermediateMeasurementResult, pydantic.Tag("Intermediate")],
    pydantic.Discriminator(measurement_result_type_discriminator),
]
