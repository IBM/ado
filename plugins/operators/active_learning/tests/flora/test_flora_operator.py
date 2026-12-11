# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's label reading, feature encoding, predictor export and operator checks."""

import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from active_learning.flora.data import (
    encode_feature_matrix,
    encode_forest_features,
    measured_labels,
    target_label,
    walk_measurement_labels,
)
from active_learning.flora.operator import PredictorExport, _finalize_model, flora
from active_learning.flora.parameters import FLORAParameters
from active_learning.pkh.data import candidate_entities, validate_target_output

from ado.core.discoveryspace.space import DiscoverySpace
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
from ado.schema.property import ConstitutiveProperty


def _values(target: ObservedProperty, *values: float) -> list[ObservedPropertyValue]:
    """Wrap values as measurements of one observed property.

    Args:
        target: The observed property that was measured.
        *values: The measured values.

    Returns:
        One measurement per value.
    """
    return [ObservedPropertyValue(property=target, value=value) for value in values]


def test_target_label_averages_only_the_exact_property_and_rejects_non_finite(
    categorical_space: DiscoverySpace,
) -> None:
    """Repeated measurements are averaged, siblings are ignored and bad values raise.

    Args:
        categorical_space: Space with an exact target and a sibling property.
    """
    target, _, sibling = categorical_space.measurementSpace.observedProperties
    assert target_label([], target) is None
    assert target_label(_values(sibling, 5.0), target) is None
    assert (
        target_label([*_values(target, 1.0, 4.0), *_values(sibling, 99)], target) == 2.5
    )
    with pytest.raises(ValueError, match="finite scalar"):
        target_label(_values(target, 1.0, np.nan), target)


def test_measured_labels_use_only_the_exact_target(
    categorical_space: DiscoverySpace,
) -> None:
    """A sibling property of the same experiment does not become a label.

    Args:
        categorical_space: Space with four of six entities labelled.
    """
    target = validate_target_output("self", categorical_space)
    entities = candidate_entities(categorical_space)
    labels = measured_labels(categorical_space, target, entities)
    by_point = {
        (
            entity.constitutive_property_values[0].value,
            entity.constitutive_property_values[1].value,
        ): labels.get(entity.identifier)
        for entity in entities
    }
    assert by_point == {
        ("a", 0): 0.0,
        ("a", 1): 1.0,
        ("a", 2): 2.0,
        ("b", 0): 4.0,
        ("b", 1): None,
        ("b", 2): None,
    }


def test_walk_labels_are_scoped_to_the_operation(
    categorical_space: DiscoverySpace,
    record_flora_measurement: Callable[
        [DiscoverySpace, Entity, str, ObservedProperty, float], None
    ],
) -> None:
    """Only the walk's own results count, and a missing target is reported as None.

    Args:
        categorical_space: Space with four of six entities labelled.
        record_flora_measurement: Function writing one measurement to the catalog.
    """
    target, _, sibling = categorical_space.measurementSpace.observedProperties
    entity = categorical_space.entitySpace.entity_for_point({"kind": "b", "level": 1})
    other = categorical_space.entitySpace.entity_for_point({"kind": "b", "level": 2})
    record_flora_measurement(categorical_space, entity, "walk", sibling, 17)
    record_flora_measurement(categorical_space, entity, "another-walk", target, 999)
    record_flora_measurement(categorical_space, other, "walk", target, 6.0)
    assert walk_measurement_labels(categorical_space, target, "walk") == {
        entity.identifier: None,
        other.identifier: 6.0,
    }
    assert walk_measurement_labels(
        categorical_space, target, "walk", entity_identifier=other.identifier
    ) == {other.identifier: 6.0}


def test_forest_features_one_hot_levels_and_reject_unknown_category() -> None:
    """Categories keep their fit-time columns, with a column for missing values."""
    categories = {"kind": pd.CategoricalDtype(["a", "b"])}
    frame = pd.DataFrame({"kind": ["b", None], "size": [1.0, 2.0]})
    encoded = encode_forest_features(frame, categories=categories)
    # Columns: size, kind=a, kind=b, kind=missing.
    assert encoded.tolist() == [[1.0, 0.0, 1.0, 0.0], [2.0, 0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="Unknown category in feature 'kind'"):
        encode_forest_features(
            pd.DataFrame({"kind": ["c"], "size": [1.0]}), categories=categories
        )


def test_numeric_categories_have_no_ordered_distance(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Declared numeric categories are equally distant in the encoded feature space.

    Args:
        make_flora_space: Factory for finite discovery spaces.
    """
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier="kind",
                propertyDomain=PropertyDomain(
                    values=[10, 20, 30, 40],
                    variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
                ),
            ),
            ConstitutiveProperty(
                identifier="count", propertyDomain=PropertyDomain(values=[0, 1])
            ),
        ]
    )
    frame, features, encoder = encode_feature_matrix(space, candidate_entities(space))
    same_count = features[frame["count"] == 0]
    assert np.square(same_count[1:] - same_count[0]).sum(axis=1).tolist() == [
        2.0,
        2.0,
        2.0,
    ]
    reordered = frame.iloc[[6, 0]].loc[:, ["count", "kind"]]
    np.testing.assert_array_equal(encoder.transform(reordered), features[[6, 0]])


@pytest.mark.parametrize("backend", ["random_forest", "autogluon"])
def test_saved_predictor_reproduces_the_predicted_rows(
    categorical_space: DiscoverySpace, tmp_path: Path, backend: str
) -> None:
    """Reload the saved predictor and compare it with the written predictions.

    Args:
        categorical_space: Space with four of six entities labelled.
        tmp_path: Directory for the predictor output.
        backend: The final predictor backend.
    """
    settings = None
    if backend == "autogluon":
        pytest.importorskip("autogluon.tabular")
        settings = {"timeLimit": 10, "hyperparameters": {"RF": {"n_estimators": 3}}}
    parameters = FLORAParameters(
        targetOutput="self",
        numberEntities=1,
        nEstimators=3,
        finalPredictor=backend,
        autoGluon=settings,
    )
    target = validate_target_output("self", categorical_space)
    sampled = categorical_space.entitySpace.entity_for_point({"kind": "b", "level": 0})
    export = PredictorExport(
        categorical_space, target, parameters, tmp_path, {sampled.identifier}
    )
    _finalize_model(export, parameters)
    table = pd.read_csv(tmp_path / "combined_predictions.csv")
    assert table.loc[~table.is_predicted, "self"].tolist() == [0, 1, 2, 4]
    unmeasured = table.loc[table.is_predicted]
    assert unmeasured.kind.tolist() == ["b", "b"]
    if backend == "autogluon":
        from autogluon.tabular import TabularPredictor

        model = TabularPredictor.load(str(tmp_path / "autogluon"))
        assert model.problem_type == "regression"
    else:
        with (tmp_path / "model.pkl").open("rb") as model_file:
            model = pickle.load(model_file)  # noqa: S301 - reload this test's model
    assert model.predict(unmeasured[["kind", "level"]]).tolist() == pytest.approx(
        unmeasured["self"].tolist()
    )


def test_export_requires_the_sampled_target_and_a_complete_budget(
    categorical_space: DiscoverySpace, tmp_path: Path
) -> None:
    """Fail when a sampled entity has no label or the budget is not met.

    Args:
        categorical_space: Space with four of six entities labelled.
        tmp_path: Directory for the predictor output.
    """
    target = validate_target_output("self", categorical_space)
    unlabelled = categorical_space.entitySpace.entity_for_point(
        {"kind": "b", "level": 1}
    )
    parameters = FLORAParameters(targetOutput="self", numberEntities=1)
    with pytest.raises(ValueError, match="Missing finite target measurements"):
        PredictorExport(
            categorical_space, target, parameters, tmp_path, {unlabelled.identifier}
        )
    with pytest.raises(ValueError, match="budget is incomplete"):
        PredictorExport(categorical_space, target, parameters, tmp_path, set())


def test_autogluon_requires_four_labels(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """AutoGluon needs enough labels for its training and validation sets.

    Args:
        make_flora_space: Factory for finite discovery spaces.
    """
    pytest.importorskip("autogluon.tabular")
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier="kind", propertyDomain=PropertyDomain(values=["b"])
            )
        ]
    )
    parameters = FLORAParameters(
        targetOutput="self", numberEntities=1, finalPredictor="autogluon"
    )
    with pytest.raises(ValueError, match=r"at least 4.*at most 1"):
        flora.__wrapped__(space, parameters=parameters)


def test_flora_rejects_unsupported_spaces_before_sampling(
    make_flora_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Spaces with an unbounded domain fail before any measurement.

    Args:
        make_flora_space: Factory for finite discovery spaces.
    """
    space = make_flora_space(
        [
            ConstitutiveProperty(
                identifier="x",
                propertyDomain=PropertyDomain(
                    variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
                ),
            )
        ]
    )
    with pytest.raises(ValueError, match="finite"):
        flora.__wrapped__(
            space, parameters=FLORAParameters(targetOutput="self", numberEntities=1)
        )
