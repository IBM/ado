# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for how TRIM counts unmeasured targetOutputs in the no-priors operation."""

import pytest

from ado.core.discoveryspace.space import DiscoverySpace
from tests.fixtures.samplestore.result_types import OperationWithEachResultType

pytest.importorskip("autogluon")

from trim.trim_pydantic import (  # noqa: E402
    MissingTargetMeasurementMode,
    MissingTargetMeasurements,
    TrimSamplerParametersInternal,
)
from trim.trim_sampler import TrimSampleSelector  # noqa: E402

# The valid result of operation_with_each_result_type measures this property
TARGET_OUTPUT = "wallClockRuntime"
DEFAULT_VALUE = -1.0


def build_sampler(
    operation_id: str,
    mode: MissingTargetMeasurementMode,
) -> TrimSampleSelector:
    """Create a TrimSampleSelector reading its no-priors results from an operation.

    Args:
        operation_id: Identifier of the operation acting as the no-priors operation.
        mode: How the sampler handles measurements without the targetOutput.

    Returns:
        The sampler.
    """
    return TrimSampleSelector(
        TrimSamplerParametersInternal(
            targetOutput=TARGET_OUTPUT,
            missingTargetMeasurements=MissingTargetMeasurements(
                mode=mode, defaultValue=DEFAULT_VALUE
            ),
            numberEntitiesIterativeModeling=1,
            noPriorsOperationId=operation_id,
        )
    )


def test_intermediate_and_invalid_results_are_unmeasured_target_outputs(
    ml_multi_cloud_space: DiscoverySpace,
    operation_with_each_result_type: OperationWithEachResultType,
) -> None:
    """Invalid and intermediate results count as unmeasured; the valid result does not.

    The intermediate result holds a measurement of the targetOutput, so only
    its type marks it as unmeasured.

    Args:
        ml_multi_cloud_space: Fixture returning a discovery space over the ml-multi-cloud example.
        operation_with_each_result_type: Fixture storing an operation with one valid, one invalid and one intermediate result.
    """
    sampler = build_sampler(
        operation_with_each_result_type.operation_id,
        MissingTargetMeasurementMode.Skip,
    )

    total_unmeasured = sampler.handle_unmeasured_targetOutputs_from_no_priors(
        ml_multi_cloud_space, train_target_cols=[TARGET_OUTPUT]
    )

    assert total_unmeasured == 2


def test_default_injected_for_entities_of_intermediate_and_invalid_results(
    ml_multi_cloud_space: DiscoverySpace,
    operation_with_each_result_type: OperationWithEachResultType,
) -> None:
    """InjectDefaultValue adds one default row for the entity of each unmeasured result.

    Args:
        ml_multi_cloud_space: Fixture returning a discovery space over the ml-multi-cloud example.
        operation_with_each_result_type: Fixture storing an operation with one valid, one invalid and one intermediate result.
    """
    sampler = build_sampler(
        operation_with_each_result_type.operation_id,
        MissingTargetMeasurementMode.InjectDefaultValue,
    )
    constitutive_property_identifiers = [
        property_descriptor.identifier
        for property_descriptor in ml_multi_cloud_space.entitySpace.constitutiveProperties
    ]

    total_unmeasured = sampler.handle_unmeasured_targetOutputs_from_no_priors(
        ml_multi_cloud_space,
        train_target_cols=[*constitutive_property_identifiers, TARGET_OUTPUT],
    )

    assert total_unmeasured == 2
    injected_defaults = sampler.injected_defaults
    assert injected_defaults is not None
    assert len(injected_defaults) == 2
    assert set(injected_defaults[TARGET_OUTPUT]) == {DEFAULT_VALUE}

    unmeasured_entities = ml_multi_cloud_space.sample_store.get_entities(
        identifiers={
            operation_with_each_result_type.invalid_result.entityIdentifier,
            operation_with_each_result_type.intermediate_result.entityIdentifier,
        },
        require_measurements=False,
    )
    expected_rows = [
        {
            value.property.identifier: value.value
            for value in entity.constitutive_property_values
        }
        for entity in unmeasured_entities
    ]
    injected_rows = injected_defaults[constitutive_property_identifiers].to_dict(
        orient="records"
    )
    assert len(expected_rows) == 2

    # Entities are returned in no fixed order and dictionaries compare equal
    # regardless of key order, so sort on the sorted items of each row
    def row_sort_key(row: dict) -> list[tuple]:
        """Return the items of a row sorted by property identifier.

        Args:
            row: A mapping of property identifier to value.

        Returns:
            The items of the row ordered by property identifier.
        """
        return sorted(row.items())

    assert sorted(injected_rows, key=row_sort_key) == sorted(
        expected_rows, key=row_sort_key
    )
