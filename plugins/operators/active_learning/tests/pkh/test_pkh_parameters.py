# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Test PKH's configuration constraints and optional dependencies."""

from importlib.util import find_spec

import pytest
from active_learning.pkh.parameters import PKHParameters

BASE_PARAMETERS = {"targetOutput": "y", "numberEntities": 4}


@pytest.mark.parametrize(
    ("variants", "expected"),
    [
        ({"depth": 2}, {"depth": 2, "allow_const_label": True}),
        (
            [{"allow_const_label": False}, {"depth": 2}],
            [{"allow_const_label": False}, {"depth": 2, "allow_const_label": True}],
        ),
    ],
)
def test_catboost_settings_survive_serialization(
    variants: dict | list[dict], expected: dict | list[dict]
) -> None:
    """Supply the constant-target default and preserve an explicit override."""
    parameters = PKHParameters(
        **BASE_PARAMETERS,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"CAT": variants}, "timeLimit": 15},
    )
    restored = PKHParameters.model_validate(parameters.model_dump(by_alias=True))
    assert restored == parameters
    assert restored.prediction_hyperparameters() == {"CAT": expected}


@pytest.mark.parametrize(
    ("final_predictor", "hyperparameters", "message"),
    [
        ("random_forest", {"CAT": {}}, "random_forest"),
        ("autogluon", {"ENS_WEIGHTED": {}}, "ENS_WEIGHTED"),
        ("random_forest", {"RF": {"ag_args": []}}, "RF.*ag_args must be a mapping"),
        (
            "random_forest",
            {"RF": [{}, {"ag_args": {"model_type": "XT"}}]},
            r"RF.*ag_args\.model_type",
        ),
        (
            "random_forest",
            {"RF": {"ag_args": {"problem_types": ["binary"]}}},
            "RF.*regression",
        ),
        (
            "random_forest",
            {"RF": {"ag_args": {"problem_types": "regression"}}},
            "RF.*regression",
        ),
        ("random_forest", {"RF": {"ag_args": {"valid_base": False}}}, "RF.*base model"),
    ],
)
def test_rejects_invalid_configuration(
    final_predictor: str, hyperparameters: dict, message: str
) -> None:
    """Require base regressors suitable for the selected predictor mode."""
    with pytest.raises(ValueError, match=message):
        PKHParameters(
            **BASE_PARAMETERS,
            finalPredictor=final_predictor,
            autoGluon={"hyperparameters": hyperparameters},
        )


def test_missing_backend_fails_preflight() -> None:
    """A missing optional backend is reported before PKH starts measurements."""
    pytest.importorskip("autogluon.tabular")
    if find_spec("interpret") is not None:
        pytest.skip("interpret is installed")
    parameters = PKHParameters(
        **BASE_PARAMETERS,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"EBM": {}}},
    )
    with pytest.raises(ValueError, match="interpret"):
        parameters.validate_autogluon_installation()
