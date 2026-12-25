# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's parameter lifecycle and final predictor checks."""

import pytest
from active_learning.flora.parameters import FLORAOperatorParameters
from pydantic import ValidationError


def test_parameters_survive_storage() -> None:
    """Parameters stored as JSON recreate an equal model."""
    parameters = FLORAOperatorParameters(
        targetOutput="ph",
        numberEntities=8,
        seed=None,
        finalPredictor="autogluon",
        autoGluon={"hyperparameters": {"RF": {"n_estimators": 3}, "KNN": [{}]}},
    )
    stored = parameters.model_dump_json()
    restored = FLORAOperatorParameters.model_validate_json(stored)
    assert restored == parameters


def test_parameters_check_the_final_predictor_when_created() -> None:
    """Reject final predictor settings before the operation starts."""
    with pytest.raises(ValidationError, match="random_forest accepts only RF"):
        FLORAOperatorParameters(
            targetOutput="ph",
            numberEntities=8,
            autoGluon={"hyperparameters": {"CAT": {}}},
        )
