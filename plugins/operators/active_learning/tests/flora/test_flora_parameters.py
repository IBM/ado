# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""FLORA's parameter validation."""

import pytest
from active_learning.flora.parameters import FLORAAutoGluonParameters, FLORAParameters
from pydantic import ValidationError


@pytest.mark.parametrize(
    "overrides",
    [
        {"epochLength": 3},
        {"seed": None},
        {"pilotSize": 5.0},
        {"autoGluon": {"timeLimit": 5}},
    ],
)
def test_parameters_reject_settings_flora_does_not_accept(
    overrides: dict[str, object],
) -> None:
    """FLORA schedules its own refits, requires a seeded integer pilot and a backend.

    Args:
        overrides: Settings that FLORA does not accept.
    """
    with pytest.raises(ValidationError):
        FLORAParameters(targetOutput="response", numberEntities=3, **overrides)


def test_parameters_round_trip() -> None:
    """Dumped parameters recreate an equal model."""
    parameters = FLORAParameters(targetOutput="response", numberEntities=3, seed=7)
    assert FLORAParameters(**parameters.model_dump()) == parameters


def test_autogluon_defaults_and_aliases() -> None:
    """Selecting AutoGluon fills its defaults and serializes AutoGluon's names."""
    pytest.importorskip("autogluon.tabular")
    parameters = FLORAParameters(
        targetOutput="response", numberEntities=5, finalPredictor="autogluon"
    )
    assert parameters.autoGluon == FLORAAutoGluonParameters()
    assert parameters.autoGluon.model_dump(by_alias=True, exclude_none=True) == {
        "presets": "medium_quality",
        "time_limit": 60.0,
        "num_cpus": 1,
    }
    with pytest.raises(ValidationError):
        FLORAAutoGluonParameters(timeLimit=float("inf"))
    with pytest.raises(ValidationError):
        FLORAAutoGluonParameters(numCpus=1.0)
