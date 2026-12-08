# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the vLLM performance experiment executor."""

import re

import pytest
from ado_actuators.vllm_performance.actuator_parameters import (
    VLLMPerformanceTestParameters,
)
from ado_actuators.vllm_performance.experiment_executor import _create_environment
from ado_actuators.vllm_performance.k8s import UnsupportedThreadpoolConfigurationError
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
)


def test_create_environment_rejects_unsupported_threadpool() -> None:
    """A threadpool request on a vLLM image without threadpool support is rejected."""  # noqa: DOC501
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
