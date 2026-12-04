# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from titration_custom_experiments.experiments import titrate_strong_acid


@pytest.mark.parametrize(
    ("configuration", "equivalent_configuration"),
    [
        ((np.float64(0.1), np.float64(0.2), 10), (0.1, 0.2, 10.0)),
        ((0.1, 0.2, 0), (0.1, 0.2, -0.0)),
    ],
    ids=["numeric-types", "signed-zero"],
)
def test_titration_noise_is_independent_of_numeric_input_types(
    configuration: tuple[float, float, float],
    equivalent_configuration: tuple[float, float, float],
) -> None:
    """Equivalent integer, float and signed-zero inputs give the same pH.

    Args:
        configuration: Acid concentration, base concentration and base volume.
        equivalent_configuration: The same inputs with different numeric types.
    """
    reading = titrate_strong_acid(*configuration)["ph"]
    assert titrate_strong_acid(*equivalent_configuration)["ph"] == reading


def test_titration_noise_has_meter_standard_deviation() -> None:
    """Readings at equivalence scatter with the meter noise."""
    readings = [
        titrate_strong_acid(concentration, concentration, 25.0)["ph"]
        for concentration in np.linspace(0.02, 0.2, 128)
    ]
    assert np.std(readings, ddof=1) == pytest.approx(0.05, abs=0.015)


@pytest.mark.parametrize(
    ("volume_ml", "expected_ph"), [(0.0, 1.0), (25.0, 7.0), (50.0, 12.52)]
)
def test_ph_across_equivalence(volume_ml: float, expected_ph: float) -> None:
    """Equal acid and base concentrations reach equivalence at 25 mL.

    Args:
        volume_ml: Volume of base added, in millilitres.
        expected_ph: The pH expected at that volume.
    """
    reading = titrate_strong_acid(0.1, 0.1, volume_ml)
    assert reading["ph"] == pytest.approx(expected_ph, abs=0.2)
