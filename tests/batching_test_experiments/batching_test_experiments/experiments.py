# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Provider and dependent experiments for the random-walk batching run.

The experiments run in the actuator process. The two independent experiments
finish before ``submit`` returns, so a random walk can handle the fast
completion while the provider is still recorded as submitted.
"""

from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty

level = ConstitutiveProperty(
    identifier="level",
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1],
    ),
)


@custom_experiment(
    required_properties=[level],
    output_property_identifiers=["fast_value"],
    use_ray=False,
)
def batching_fast(level: int) -> dict[str, int]:
    """Return the constitutive level as fast_value.

    Args:
        level: Constitutive input of the sampled entity.

    Returns:
        A dictionary with ``fast_value`` set to ``level``.
    """

    return {"fast_value": level}


@custom_experiment(
    required_properties=[level],
    output_property_identifiers=["provider_value"],
    use_ray=False,
)
def batching_provider(level: int) -> dict[str, int]:
    """Return the constitutive level as provider_value.

    Args:
        level: Constitutive input of the sampled entity.

    Returns:
        A dictionary with ``provider_value`` set to ``level``.
    """

    return {"provider_value": level}


_provider_value = batching_provider._experiment.observedPropertyForTargetIdentifier(
    "provider_value"
)


@custom_experiment(
    required_properties=[_provider_value],
    output_property_identifiers=["dependent_value"],
    use_ray=False,
)
def batching_dependent(provider_value: int) -> dict[str, int]:
    """Return one more than the provider measurement.

    Args:
        provider_value: Value measured by ``batching_provider``.

    Returns:
        A dictionary with ``dependent_value`` set to ``provider_value + 1``.
    """

    return {"dependent_value": provider_value + 1}
