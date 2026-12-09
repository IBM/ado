# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the vLLM performance experiment executor."""

import queue
import re
from typing import Any

import pytest
import ray
from ado_actuators.vllm_performance.actuator import VLLMPerformanceTest
from ado_actuators.vllm_performance.actuator_parameters import (
    VLLMPerformanceTestParameters,
)
from ado_actuators.vllm_performance.env_manager import Environment, EnvironmentState
from ado_actuators.vllm_performance.experiment_executor import (
    _create_environment,
    run_resource_and_workload_experiment,
)
from ado_actuators.vllm_performance.k8s import UnsupportedThreadpoolConfigurationError
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
)

from ado.schema.entity import Entity
from ado.schema.property import ConstitutivePropertyDescriptor
from ado.schema.property_value import ConstitutivePropertyValue
from ado.schema.reference import ExperimentReference
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.schema.result import InvalidMeasurementResult


def test_create_environment_rejects_unsupported_threadpool() -> None:
    """A threadpool request on a vLLM image without threadpool support is rejected."""
    parameters = VLLMDeploymentParameters(
        model="test-model",
        image="vllm/vllm-openai:v0.19.0",
        renderer_num_workers=8,
    )
    with pytest.raises(
        UnsupportedThreadpoolConfigurationError,
        match=re.escape("vllm/vllm-openai:v0.19.0"),
    ):
        _create_environment(
            parameters=parameters,
            actuator=VLLMPerformanceTestParameters(),  # type: ignore[call-arg]
            request_id="test-request",
            env_manager=None,  # type: ignore[arg-type]
        )


@pytest.mark.usefixtures("ray_console_queue")
def test_create_environment_requests_environment_for_all_parameters() -> None:
    """The environment definition is the JSON dump of all deployment parameters."""

    @ray.remote
    class RecordingEnvironmentManager:
        """Environment manager that records the definitions it is asked for.

        It starts with no recorded definitions.
        """

        def __init__(self) -> None:
            self.definitions: list[str] = []

        def environment_usage(self) -> dict[str, int]:
            """Report the environment usage.

            Returns:
                A usage dictionary with a maximum of one environment.
            """
            return {"max": 1}

        def get_environment(self, model: str, definition: str) -> Environment:
            """Record the definition and return a ready environment.

            Args:
                model: The model the environment serves.
                definition: The environment definition requested.

            Returns:
                A ready environment for the given model and definition.
            """
            self.definitions.append(definition)
            return Environment(
                model=model, configuration=definition, state=EnvironmentState.READY
            )

        def get_experiment_pvc_name(self) -> None:
            """Return no experiment PVC name."""

        def get_otlp_traces_endpoint(self) -> None:
            """Return no OTLP traces endpoint."""

        def get_definitions(self) -> list[str]:
            """Return the definitions recorded so far.

            Returns:
                The environment definitions requested, in request order.
            """
            return self.definitions

    parameters = VLLMDeploymentParameters(
        model="test-model",
        image="vllm/vllm-openai:v0.31.0",
        n_gpus=2,
        kv_cache_dtype="fp8",
    )
    env_manager = RecordingEnvironmentManager.remote()

    _, definition = _create_environment(
        parameters=parameters,
        actuator=VLLMPerformanceTestParameters(),  # type: ignore[call-arg]
        request_id="test-request",
        env_manager=env_manager,
    )

    assert definition == parameters.model_dump_json()
    assert ray.get(env_manager.get_definitions.remote()) == [definition]
    ray.kill(env_manager)


@pytest.mark.usefixtures("ray_console_queue")
@pytest.mark.parametrize(
    "invalid_values",
    [{"image": ""}, {"n_gpus": "not-a-number"}],
    ids=["empty-image", "non-integer-n_gpus"],
)
def test_invalid_deployment_parameters_are_reported_as_failed_measurement(
    invalid_values: dict[str, Any],
) -> None:
    """An entity with invalid deployment parameters yields an invalid measurement.

    Args:
        invalid_values: Entity values that fail deployment parameter validation.
    """
    entity_values = {"model": "test-model", "request_rate": -1, **invalid_values}
    entity = Entity(
        constitutive_property_values=tuple(
            ConstitutivePropertyValue(
                value=value, property=ConstitutivePropertyDescriptor(identifier=name)
            )
            for name, value in entity_values.items()
        )
    )
    experiment = VLLMPerformanceTest.catalog().experimentForReference(
        ExperimentReference(
            actuatorIdentifier=VLLMPerformanceTest.identifier,
            experimentIdentifier="vllm-bench-deployment",
        ),
        match_on="base",
        resolve=True,
    )
    request = MeasurementRequest(
        operation_id="test-operation",
        requestIndex=0,
        experimentReference=experiment.reference,
        entities=[entity],
        requestid="test-request",
    )
    state_update_queue: queue.Queue = queue.Queue()

    # env_manager is unused: validation fails before an environment is requested
    run_resource_and_workload_experiment._function(
        request=request,
        experiment=experiment,
        state_update_queue=state_update_queue,
        actuator_parameters=VLLMPerformanceTestParameters(),  # type: ignore[call-arg]
        env_manager=None,
        local_port=10000,
    )

    updated_request = state_update_queue.get_nowait()
    assert updated_request.status == MeasurementRequestStateEnum.FAILED
    assert updated_request.measurements is not None
    assert len(updated_request.measurements) == 1
    measurement = updated_request.measurements[0]
    assert isinstance(measurement, InvalidMeasurementResult)
    assert "validation error" in measurement.reason
    assert not measurement.reason.startswith("Unexpected error")
