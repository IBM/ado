# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import Any

import pytest

from ado.modules.actuators import custom_experiments
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty


@pytest.fixture
def isolated_custom_experiment_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove custom experiments registered during the test when it ends.

    Loads the shared custom experiment catalog, including experiments from
    entry points, then replaces the catalog's experiment dictionary and the
    registered-function dictionary with copies. Monkeypatch restores the
    originals at teardown.

    Args:
        monkeypatch: Pytest monkeypatch fixture for the requesting test.
    """
    custom_experiments.CustomExperiments.catalog()
    catalog = custom_experiments._custom_experiments_catalog
    monkeypatch.setattr(catalog, "_experiments", dict(catalog._experiments))
    monkeypatch.setattr(
        custom_experiments,
        "_custom_experiment_functions",
        dict(custom_experiments._custom_experiment_functions),
    )


@pytest.fixture
def observed_input_experiments(
    isolated_custom_experiment_registry: None,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return an upstream experiment and a downstream experiment using its output.

    The downstream experiment requires the constitutive property ``input_value``
    and the upstream experiment's ``upstream_value`` output, and returns their
    sum as ``total``. Both are removed from the custom experiment registry when
    the test ends.

    Args:
        isolated_custom_experiment_registry: Fixture that removes the
            experiments registered here when the test ends.

    Returns:
        Tuple of ``(upstream, downstream)`` decorated experiment functions.
    """

    @custom_experiments.custom_experiment(
        output_property_identifiers=["upstream_value"]
    )
    def observed_input_upstream_exp(input_value: float) -> dict[str, float]:
        """Measure ten times the constitutive input.

        Args:
            input_value: Value of the constitutive input.

        Returns:
            Dictionary with ``upstream_value`` set to ten times ``input_value``.
        """
        return {"upstream_value": input_value * 10}

    upstream_value = (
        observed_input_upstream_exp._experiment.observedPropertyForTargetIdentifier(
            "upstream_value"
        )
    )
    input_value = ConstitutiveProperty(
        identifier="input_value",
        propertyDomain=PropertyDomain(
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE
        ),
    )

    @custom_experiments.custom_experiment(
        output_property_identifiers=["total"],
        required_properties=[input_value, upstream_value],
    )
    def observed_input_downstream_exp(
        input_value: float, upstream_value: float
    ) -> dict[str, float]:
        """Sum the constitutive input and the upstream measurement.

        Args:
            input_value: Value of the constitutive input.
            upstream_value: Value measured by the upstream experiment.

        Returns:
            Dictionary with ``total`` set to ``input_value + upstream_value``.
        """
        return {"total": input_value + upstream_value}

    return observed_input_upstream_exp, observed_input_downstream_exp
