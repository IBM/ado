# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Model selection and refitting for PKH's final predictions."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from active_learning.pkh.parameters import PKHParameters

from ado.core.discoveryspace.space import DiscoverySpace
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty

pytest.importorskip("autogluon.tabular")

from active_learning.pkh.autogluon import (  # noqa: E402
    predict_unmeasured,
    validate_knn_prediction,
)
from active_learning.pkh.data import (  # noqa: E402
    candidate_coordinates,
    candidate_entities,
    feature_frame,
)
from active_learning.pkh.operator import pkh  # noqa: E402


def test_winning_ensemble_refits_on_all_measured_rows() -> None:
    """PKH fills missing rows in grid order using the best-scoring ensemble."""
    frame = pd.DataFrame({"x": range(160)})
    labels = frame["x"].astype(float) ** 2
    labels.iloc[[15, 145]] = np.nan
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=2,
        finalPredictor="autogluon",
        autoGluon={
            "hyperparameters": {"RF": {"n_estimators": 10}, "XT": {"n_estimators": 10}}
        },
    )
    values, metadata = predict_unmeasured(frame, labels, "y", parameters)
    assert metadata["predictor"].startswith("WeightedEnsemble")
    assert int(metadata["predictorTrainingRows"]) == 158
    low, high = values
    assert 0 <= low < high <= labels.max()


def test_predictions_use_full_data_refit() -> None:
    """Include validation rows as neighbors when predicting after the refit."""
    coordinates = np.arange(8, dtype=float)
    frame = pd.DataFrame({"x": np.concatenate((coordinates, coordinates + 0.1))})
    labels = frame["x"].where(frame.index < len(coordinates)) ** 2
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=len(coordinates),
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"KNN": {"n_neighbors": 1}}},
    )
    values, _ = predict_unmeasured(frame, labels, "y", parameters)
    np.testing.assert_array_equal(values, coordinates**2)


def test_default_preset_selects_a_predictor() -> None:
    """Predict missing labels using the model candidates from the preset."""
    frame = pd.DataFrame({"x": range(17)})
    labels = frame["x"].astype(float).mask(frame.index == 16)
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=1,
        finalPredictor="autogluon",
        autoGluon={"timeLimit": 10},
    )
    assert parameters.prediction_hyperparameters() is None
    values, metadata = predict_unmeasured(frame, labels, "y", parameters)
    assert values.shape == (1,)
    assert np.isfinite(values).all()
    assert metadata["predictor"].endswith("_FULL")


@pytest.mark.parametrize(
    ("additional_models", "message"),
    [({}, "criterion"), ({"XT": {"n_estimators": 2}}, "fitted 1 of 2 requested")],
)
def test_requested_model_fit_failure(
    additional_models: dict[str, dict[str, int]], message: str
) -> None:
    """Report a failed fit even when another requested model was trained."""
    frame = pd.DataFrame({"x": range(9)})
    labels = frame["x"].astype(float).mask(frame.index == 8)
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=1,
        finalPredictor="autogluon",
        autoGluon={
            "hyperparameters": {"RF": {"criterion": "invalid"}, **additional_models}
        },
    )
    with pytest.raises(ValueError, match=message):
        predict_unmeasured(frame, labels, "y", parameters)


def test_missing_ensemble_leaves_scored_models_eligible() -> None:
    """Predict with a scored regressor when the variants have disjoint validation rows."""
    frame = pd.DataFrame({"x": range(13)})
    labels = frame["x"].astype(float)
    labels.iloc[-1] = np.nan
    variants = {}
    for family, held_out, remaining in (
        ("RF", list(range(6)), list(range(6, 12))),
        ("XT", list(range(6, 12)), list(range(6))),
    ):
        variants[family] = {
            "n_estimators": 5,
            "ag_args_ensemble": {
                "num_folds": 2,
                "max_sets": 1,
                "fold_fitting_strategy": "sequential_local",
                "custom_splits": [(remaining, held_out[:3]), (remaining, held_out[3:])],
            },
        }
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=1,
        finalPredictor="autogluon",
        autoGluon={"presets": "best_quality", "hyperparameters": variants},
    )
    values, metadata = predict_unmeasured(frame, labels, "y", parameters)
    assert metadata["predictor"] in {
        "RandomForest_BAG_L1_FULL",
        "ExtraTrees_BAG_L1_FULL",
    }
    [value] = values
    assert 0 <= value <= labels.max()


def test_validation_tie_uses_stable_model_order() -> None:
    """Prefer a single model and break base-model ties by name."""
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 1.4]})
    labels = pd.Series([0.0, 10.0, 0.0, 0.0, np.nan])
    first_model = {"n_estimators": 250, "max_depth": 1}
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=4,
        finalPredictor="autogluon",
        autoGluon={
            "hyperparameters": {
                "RF": [
                    first_model,
                    {"n_estimators": 10, "max_depth": 9},
                ]
            }
        },
    )
    values, metadata = predict_unmeasured(frame, labels, "y", parameters)
    assert metadata["predictor"] == "RandomForest_FULL"
    reference = PKHParameters(
        targetOutput="y",
        numberEntities=4,
        autoGluon={"hyperparameters": {"RF": first_model}},
    )
    expected, _ = predict_unmeasured(frame, labels, "y", reference)
    np.testing.assert_allclose(values, expected)


@pytest.mark.parametrize(
    ("preset", "coordinates", "variant", "message"),
    [
        ("medium_quality", range(5), {}, "2 available training rows"),
        ("best_quality", range(6), {}, "4 available training rows"),
        (
            "best_quality",
            range(6),
            {
                "ag_args_ensemble": {
                    "use_child_oof": True,
                    "custom_splits": None,
                    "num_folds": 0,
                }
            },
            "4 available training rows",
        ),
        *(
            (
                "best_quality",
                range(6),
                {"ag_args_ensemble": override},
                "KNN uses the preset's default validation",
            )
            for override in (
                {"use_child_oof": False},
                {"custom_splits": []},
                {"num_folds": 2},
            )
        ),
        *(
            (
                "medium_quality",
                range(5),
                {"n_neighbors": count},
                "n_neighbors must be a positive integer",
            )
            for count in (1.5, True, 0)
        ),
        (
            "medium_quality",
            range(5),
            {"ag_args_ensemble": []},
            "ag_args_ensemble must be a mapping",
        ),
        ("medium_quality", "abcdefghijk", {}, "numeric feature"),
    ],
)
def test_knn_preflight_rejects_infeasible_settings(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    preset: str,
    coordinates: range | str,
    variant: dict,
    message: str,
) -> None:
    """Reject infeasible KNN settings through PKH before dispatching any measurement."""
    space = make_pkh_space(
        [
            ConstitutiveProperty(
                identifier="x", propertyDomain=PropertyDomain(values=list(coordinates))
            )
        ]
    )
    parameters = PKHParameters(
        targetOutput="self",
        numberEntities=len(coordinates) - 1,
        finalPredictor="autogluon",
        autoGluon={"presets": preset, "hyperparameters": {"KNN": variant}},
    )
    with pytest.raises(ValueError, match=message):
        pkh.__wrapped__(space, parameters=parameters)


def test_knn_can_use_binary_coordinates(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Fit with a binary feature and categorical coordinates."""
    space = make_pkh_space(
        [
            ConstitutiveProperty(
                identifier="group",
                propertyDomain=PropertyDomain(values=["a", "b", "c", "d"]),
            ),
            ConstitutiveProperty(
                identifier="flag",
                propertyDomain=PropertyDomain(
                    variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE
                ),
            ),
        ]
    )
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=6,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"KNN": {"n_neighbors": 2}}},
    )
    frame = feature_frame(space, candidate_coordinates(candidate_entities(space)))
    labels = frame["flag"].astype(float).mask(frame["group"] == 3)
    validate_knn_prediction(parameters, parameters.numberEntities, space.entitySpace)
    values, _ = predict_unmeasured(frame, labels, "y", parameters)
    np.testing.assert_allclose(values, frame.loc[labels.isna(), "flag"].to_numpy())


def test_bagged_refit_reports_retained_training_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bagging accepts the largest PKH seed and reports the copied fold's size."""
    frame = pd.DataFrame({"x": range(40)})
    labels = frame["x"].astype(float)
    labels.iloc[-1] = np.nan
    parameters = PKHParameters(
        targetOutput="y",
        numberEntities=1,
        seed=2**32 - 1,
        finalPredictor="autogluon",
        autoGluon={
            "presets": "best_quality",
            "hyperparameters": {
                "DUMMY": {
                    "ag_args_ensemble": {"fold_fitting_strategy": "sequential_local"}
                }
            },
        },
    )
    _, metadata = predict_unmeasured(frame, labels, "y", parameters)
    rows = int(metadata["predictorTrainingRows"])
    assert 0 < rows < 39
    assert f"{rows} of 39 measured rows" in caplog.text
