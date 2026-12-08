# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Target labels and one-hot feature matrices for FLORA's finite pool."""

import json
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

from ado.core.discoveryspace.space import DiscoverySpace, Entity
from ado.schema.domain import VariableTypeEnum
from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
from ado.schema.result import ValidMeasurementResult

# SQLite accepts at least 999 bind parameters per statement on older builds.
_IDENTIFIER_CHUNK_SIZE = 500


def target_label(
    measurements: Iterable[ObservedPropertyValue], target: ObservedProperty
) -> float | None:
    """Average all measurements of the exact observed property.

    Args:
        measurements: The measured values of one entity or result.
        target: The observed property to read.

    Returns:
        The mean measurement, or None if there is none.

    Raises:
        ValueError: If a measurement is not a finite scalar.
    """
    values = [value.value for value in measurements if value.property == target]
    if not values:
        return None
    try:
        labels = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        labels = None
    if labels is None or labels.ndim != 1 or not np.isfinite(labels).all():
        raise ValueError(
            f"Target '{target.identifier}' requires finite scalar measurements."
        )
    return float(labels.mean())


def measured_labels(
    discovery_space: DiscoverySpace,
    target: ObservedProperty,
    entities: list[Entity],
) -> dict[str, float]:
    """Refresh and return the mean target of each measured candidate.

    Args:
        discovery_space: The space whose sample store holds the measurements.
        target: The observed property to read.
        entities: The candidate pool.

    Returns:
        The label of each measured candidate, keyed by entity identifier.
    """
    labels = {}
    for start in range(0, len(entities), _IDENTIFIER_CHUNK_SIZE):
        identifiers = {
            entity.identifier
            for entity in entities[start : start + _IDENTIFIER_CHUNK_SIZE]
        }
        for entity in discovery_space.sample_store.get_entities(
            identifiers=identifiers, require_measurements=True, refresh=True
        ):
            if (
                label := target_label(entity.observedPropertyValues, target)
            ) is not None:
                labels[entity.identifier] = label
    return labels


def walk_measurement_labels(
    discovery_space: DiscoverySpace,
    target: ObservedProperty,
    operation_id: str,
    *,
    entity_identifier: str | None = None,
) -> dict[str, float | None]:
    """Read the walk's targets, with None for results lacking the target.

    Args:
        discovery_space: The space whose sample store holds the results.
        target: The observed property to read.
        operation_id: Identifier of the walk operation.
        entity_identifier: Restrict the results to this entity when given.

    Returns:
        The target value of each entity measured by the walk, keyed by identifier.
    """
    filters = (
        [{"entityIdentifier": json.dumps(entity_identifier)}]
        if entity_identifier is not None
        else None
    )
    labels = {}
    for result in discovery_space.sample_store.measurement_results_for_operation(
        operation_id, filters=filters
    ):
        labels.setdefault(result.entityIdentifier, None)
        if isinstance(result, ValidMeasurementResult) and (
            (label := target_label(result.measurements, target)) is not None
        ):
            labels[result.entityIdentifier] = label
    return labels


def encode_forest_features(
    frame: pd.DataFrame, *, categories: dict[str, pd.CategoricalDtype]
) -> np.ndarray:
    """Encode raw rows with the same category levels and column order used at fit time.

    Args:
        frame: The raw feature rows.
        categories: The category levels of each categorical column at fit time.

    Returns:
        The numeric feature matrix.

    Raises:
        ValueError: If a row has an unknown category, or the features are complex
            or not finite.
    """
    for column, dtype in categories.items():
        values = frame[column]
        if (values.notna() & ~values.isin(dtype.categories)).any():
            raise ValueError(f"Unknown category in feature '{column}'.")
    encoded = pd.get_dummies(
        frame.astype(categories), columns=list(categories), dummy_na=True, dtype=float
    )
    features = encoded.to_numpy()
    if np.iscomplexobj(features):
        raise ValueError("FLORA features must be real numbers.")
    features = np.asarray(features, dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("FLORA features must be finite.")
    return features


def encode_feature_matrix(
    discovery_space: DiscoverySpace, entities: list[Entity]
) -> tuple[pd.DataFrame, np.ndarray, ColumnTransformer]:
    """One-hot encode declared categories, including numeric levels and missing values.

    Args:
        discovery_space: The space that defines the feature columns.
        entities: The candidate entities to encode.

    Returns:
        The raw feature frame, the encoded feature matrix and the fitted encoder.
    """
    properties = discovery_space.entitySpace.constitutiveProperties
    frame = pd.DataFrame(
        [entity.seriesRepresentation(constitutiveOnly=True) for entity in entities],
        columns=[prop.identifier for prop in properties],
    )
    declared = (
        prop.identifier
        for prop in properties
        if prop.propertyDomain.variableType
        in (
            VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
            VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        )
    )
    categories = list(
        dict.fromkeys([*declared, *frame.select_dtypes(exclude="number")])
    )
    frame[categories] = frame[categories].astype("category")
    encoder = ColumnTransformer(
        [
            (
                "features",
                FunctionTransformer(
                    encode_forest_features,
                    kw_args={"categories": frame[categories].dtypes.to_dict()},
                ),
                frame.columns.tolist(),
            )
        ]
    )
    features = np.ascontiguousarray(encoder.fit_transform(frame), dtype=float)
    return frame, features, encoder
