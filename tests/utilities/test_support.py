# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from ado.core.discoveryspace.samplers import sample_random_entity_from_space
from ado.schema.experiment import Experiment, ParameterizedExperiment
from ado.schema.measurementspace import MeasurementSpace
from ado.schema.observed_property import ObservedPropertyValue
from ado.schema.property_value import ConstitutivePropertyValue
from ado.schema.request import MeasurementRequest
from ado.schema.result import ValidMeasurementResult
from ado.utilities.support import prepare_dependent_experiment_input


def test_prepare_dependent_experiment_input_keeps_only_results_of_the_space(
    measurement_space_from_multiple_parameterized_experiments: MeasurementSpace,
    parameterizable_experiments: list[Experiment],
    parameterized_experiments: list[ParameterizedExperiment],
    customParameterization: list[ConstitutivePropertyValue],
) -> None:
    """The prepared entity has the request's result and the other results of experiments in the space.

    Earlier results of the requested experiment, and results of experiments not in
    the space, are left out.

    Args:
        measurement_space_from_multiple_parameterized_experiments: Measurement space
            of parameterized_experiments.
        parameterizable_experiments: Base experiments: a provider, an independent
            experiment, and a dependent of the provider.
        parameterized_experiments: Parameterizations of parameterizable_experiments.
        customParameterization: Values used to parameterize the experiments.
    """

    space = measurement_space_from_multiple_parameterized_experiments
    provider = parameterized_experiments[0]
    dependent = parameterized_experiments[2]
    provider_outside_space = ParameterizedExperiment(
        parameterization=customParameterization[:1],
        **parameterizable_experiments[0].model_dump(),
    )
    entity = sample_random_entity_from_space(space.compatibleEntitySpace())

    def result_for(experiment: Experiment, value: float) -> ValidMeasurementResult:
        """Create a result of experiment's first observed property for entity.

        Args:
            experiment: The experiment that measured the value.
            value: The measured value.

        Returns:
            The measurement result.
        """

        return ValidMeasurementResult(
            entityIdentifier=entity.identifier,
            measurements=[
                ObservedPropertyValue(
                    value=value, property=experiment.observedProperties[0]
                )
            ],
        )

    for experiment, value in (
        (provider, 5),
        (provider_outside_space, 7),
        (dependent, 11),
    ):
        entity.add_measurement_result(result_for(experiment, value))
    request = MeasurementRequest(
        operation_id="test",
        requestIndex=0,
        experimentReference=provider.reference,
        entities=[entity],
        measurements=(result_for(provider, 3),),
    )

    prepared_inputs = prepare_dependent_experiment_input(request, space)

    assert [prepared.experimentReference for prepared in prepared_inputs] == [
        dependent.reference
    ]
    prepared_entity = prepared_inputs[0].entities[0]
    assert (
        dependent.propertyValuesFromEntity(prepared_entity, target=True)[
            "measurable_one"
        ]
        == 3
    )
    assert [
        value.value
        for value in prepared_entity.propertyValuesFromExperimentReference(
            dependent.reference
        )
    ] == [11]
