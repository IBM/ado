# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Test PKH's configuration constraints and optional dependencies."""

import sys

import pytest
from active_learning.pkh.parameters import PKHOperatorParameters

BASE_PARAMETERS = {"targetOutput": "y", "numberEntities": 4}


@pytest.mark.parametrize(
    ("variants", "expected"),
    [
        ({"depth": 2}, [{"depth": 2, "allow_const_label": True}]),
        (
            [{"allow_const_label": False}, {"depth": 2}],
            [{"allow_const_label": False}, {"depth": 2, "allow_const_label": True}],
        ),
    ],
)
def test_catboost_settings_survive_serialization(
    variants: dict | list[dict], expected: list[dict]
) -> None:
    """Supply the constant-target default and preserve an explicit override.

    Args:
        variants: CatBoost variants as configured.
        expected: Variants expected after validation.
    """
    parameters = PKHOperatorParameters(
        **BASE_PARAMETERS,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"CAT": variants}, "timeLimit": 15},
    )
    restored = PKHOperatorParameters.model_validate(parameters.model_dump())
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
    """Require base regressors suitable for the selected predictor mode.

    Args:
        final_predictor: The final predictor mode.
        hyperparameters: AutoGluon hyperparameters by model family.
        message: Fragment of the expected error message.
    """
    with pytest.raises(ValueError, match=message):
        PKHOperatorParameters(
            **BASE_PARAMETERS,
            finalPredictor=final_predictor,
            autoGluon={"hyperparameters": hyperparameters},
        )


def test_missing_backend_fails_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a configured family's missing backend before PKH starts measuring.

    Args:
        monkeypatch: Pytest fixture used to make catboost unimportable.
    """
    monkeypatch.setitem(sys.modules, "catboost", None)
    parameters = PKHOperatorParameters(
        **BASE_PARAMETERS,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"CAT": {}}},
    )
    with pytest.raises(ValueError, match="could not load catboost"):
        parameters.validate_autogluon_installation()
