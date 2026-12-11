# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the VLLMDeploymentParameters model."""

import re
from typing import Any

import pydantic
import pytest
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
    VLLMDtype,
)


def _entity_values(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    """Build an entity values dict as returned by propertyValuesFromEntity.

    Args:
        **overrides: Values that replace or extend the defaults.

    Returns:
        A dict mixing deployment and benchmark property values.
    """
    values = {
        "model": "test-model",
        "image": "vllm/vllm-openai:v0.31.0",
        "n_gpus": 1,
        "gpu_type": "NVIDIA-A100-80GB-PCIe",
        "n_cpus": 4,
        "memory": "16Gi",
        "max_batch_tokens": 16384,
        "gpu_memory_utilization": 0.9,
        "dtype": "auto",
        "cpu_offload": 0,
        "max_num_seq": 256,
        "renderer_num_workers": 0,
        "reasoning_parser": None,
        "tool_call_parser": None,
        "language_model_only": 0,
        "enable_auto_tool_choice": 0,
        "max_model_len": None,
        "kv_cache_dtype": None,
        "enable_prefix_caching": 0,
        "num_prompts": 500,
        "request_rate": -1,
    }
    values.update(overrides)
    return values


class TestParsingEntityValues:
    """Test parsing entity property values into VLLMDeploymentParameters."""

    def test_entity_values_are_coerced_to_typed_fields(self) -> None:
        """Discrete 0/1 values become bools and dtype strings become VLLMDtype."""
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(
                dtype="bfloat16",
                enable_prefix_caching=1,
                language_model_only=0,
                enforce_eager=1,
                gpu_memory_utilization="0.8",
            )
        )
        assert parameters.dtype is VLLMDtype.BFLOAT16
        assert parameters.enable_prefix_caching is True
        assert parameters.language_model_only is False
        assert parameters.enforce_eager is True
        assert parameters.gpu_memory_utilization == 0.8

    def test_invalid_dtype_is_rejected(self) -> None:
        """A dtype outside the supported vLLM types fails validation."""
        with pytest.raises(pydantic.ValidationError):
            VLLMDeploymentParameters.model_validate(_entity_values(dtype="int3"))

    @pytest.mark.parametrize(
        "field",
        [
            "language_model_only",
            "enable_auto_tool_choice",
            "enable_prefix_caching",
            "skip_tokenizer_init",
            "enforce_eager",
        ],
    )
    @pytest.mark.parametrize("value", [None, 2, "maybe"])
    def test_invalid_flag_value_is_rejected(
        self, field: str, value: int | str | None
    ) -> None:
        """A flag value that is not boolean-like fails validation.

        Args:
            field: The flag field to set.
            value: A value that is not interpretable as a boolean.
        """
        with pytest.raises(pydantic.ValidationError):
            VLLMDeploymentParameters.model_validate(_entity_values(**{field: value}))

    @pytest.mark.parametrize(
        ("value", "expected"), [("1", True), ("true", True), ("0", False)]
    )
    def test_string_flag_value_is_parsed(self, value: str, expected: bool) -> None:
        """A boolean-like string sets the flag.

        Args:
            value: The string flag value.
            expected: The expected flag state.
        """
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(enforce_eager=value)
        )
        assert parameters.enforce_eager is expected

    def test_lifecycle(self) -> None:
        """Create, dump, and recreate from the dump gives an equal model."""
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(
                image=["custom/vllm:latest", "0.19.0"],
                kv_cache_dtype="fp8",
                renderer_num_workers=8,
            )
        )
        assert (
            VLLMDeploymentParameters.model_validate(parameters.model_dump())
            == parameters
        )
        assert (
            VLLMDeploymentParameters.model_validate_json(parameters.model_dump_json())
            == parameters
        )


class TestEnvironmentDefinition:
    """Test that the JSON dump distinguishes every deployment-affecting parameter."""

    @pytest.mark.parametrize(
        ("field", "value", "other_value"),
        [
            ("kv_cache_dtype", "fp8", None),
            ("enable_prefix_caching", 1, 0),
            ("enforce_eager", 1, 0),
            ("skip_tokenizer_init", 1, 0),
            ("io_processor_plugin", "terratorch_segmentation", None),
        ],
    )
    def test_parameter_produces_distinct_definition(
        self,
        field: str,
        value: str | int | None,
        other_value: str | int | None,
    ) -> None:
        """Entities differing only in one parameter must not share an environment.

        Args:
            field: The parameter that differs.
            value: The value for the first entity.
            other_value: The value for the second entity.
        """
        first = VLLMDeploymentParameters.model_validate(
            _entity_values(**{field: value})
        )
        second = VLLMDeploymentParameters.model_validate(
            _entity_values(**{field: other_value})
        )
        assert first.model_dump_json() != second.model_dump_json()

    def test_benchmark_values_do_not_change_definition(self) -> None:
        """Benchmark-only values must not prevent reusing an environment."""
        first = VLLMDeploymentParameters.model_validate(_entity_values(num_prompts=10))
        second = VLLMDeploymentParameters.model_validate(
            _entity_values(num_prompts=1000)
        )
        assert first.model_dump_json() == second.model_dump_json()


class TestThreadpoolRequested:
    """Test the threadpool_requested property derived from renderer_num_workers."""

    @pytest.mark.parametrize(
        ("renderer_num_workers", "expected"),
        [(32, True), ("32", True), (1, True), (0, False), ("0", False), (None, False)],
    )
    def test_threadpool_requested(
        self, renderer_num_workers: int | str | None, expected: bool
    ) -> None:
        """Only a positive renderer_num_workers requests a threadpool.

        Args:
            renderer_num_workers: The renderer_num_workers entity value.
            expected: Whether a threadpool is requested.
        """
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(renderer_num_workers=renderer_num_workers)
        )
        assert parameters.threadpool_requested is expected

    def test_without_workers(self) -> None:
        """A missing renderer_num_workers does not request a threadpool."""
        values = _entity_values()
        del values["renderer_num_workers"]
        parameters = VLLMDeploymentParameters.model_validate(values)
        assert parameters.threadpool_requested is False

    @pytest.mark.parametrize("renderer_num_workers", [-1, "-1"])
    def test_negative_workers_are_rejected(
        self, renderer_num_workers: int | str
    ) -> None:
        """A negative renderer_num_workers fails validation.

        Args:
            renderer_num_workers: The renderer_num_workers entity value.
        """
        with pytest.raises(pydantic.ValidationError):
            VLLMDeploymentParameters.model_validate(
                _entity_values(renderer_num_workers=renderer_num_workers)
            )


class TestImage:
    """Test validation of the image field and the values derived from it."""

    @pytest.mark.parametrize(
        ("image", "expected_name"),
        [
            ("vllm/vllm-openai:v0.31.0", "vllm/vllm-openai:v0.31.0"),
            (["custom/vllm:latest", "0.19.0"], "custom/vllm:latest"),
        ],
    )
    def test_image_name(self, image: str | list[str], expected_name: str) -> None:
        """image_name is the string image or the first element of an image pair.

        Args:
            image: The image entity value.
            expected_name: The expected container image name.
        """
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(image=image)
        )
        assert parameters.image_name == expected_name

    @pytest.mark.parametrize(
        "image",
        [
            "",
            3,
            ["custom/vllm:latest"],
            ["custom/vllm:latest", "0.19.0", "x"],
            ["", "0.19.0"],
            ["custom/vllm:latest", ""],
        ],
    )
    def test_invalid_image_is_rejected(self, image: str | int | list[str]) -> None:
        """An invalid image fails validation with a single error.

        An empty image, an image of another type, or an image list that is not
        a [name, version] pair of non-empty strings is reported by the matching
        union member only.

        Args:
            image: The image entity value.
        """
        with pytest.raises(pydantic.ValidationError) as exception_info:
            VLLMDeploymentParameters.model_validate(_entity_values(image=image))
        assert exception_info.value.error_count() == 1

    @pytest.mark.parametrize("image", [3, None])
    def test_image_of_unsupported_type_reports_expected_formats(
        self, image: int | None
    ) -> None:
        """An image that is neither a string nor a list names the accepted formats.

        Args:
            image: The image entity value.
        """
        with pytest.raises(
            pydantic.ValidationError,
            match=re.escape("image must be a string or an [image, vLLM version] pair"),
        ):
            VLLMDeploymentParameters.model_validate(_entity_values(image=image))

    @pytest.mark.parametrize(
        ("image", "expected"),
        [
            ("vllm/vllm-openai:v0.31.0", True),
            ("vllm/vllm-openai:v0.19.0", False),
            ("custom/vllm:not-a-version", True),
            ("my-registry/vllm", True),
            (["custom/vllm:latest", "0.19.0"], False),
            (["custom/vllm:latest", "0.20.0"], True),
        ],
    )
    def test_supports_threadpool(self, image: str | list[str], expected: bool) -> None:
        """Threadpool support follows the vLLM version in the image tag or pair.

        Args:
            image: The image entity value.
            expected: Whether the image supports a threadpool.
        """
        parameters = VLLMDeploymentParameters.model_validate(
            _entity_values(image=image)
        )
        assert parameters.supports_threadpool() is expected
