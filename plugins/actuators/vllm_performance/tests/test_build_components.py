# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for build_components module, specifically renderer_num_workers handling."""

from typing import Any

import pytest
from ado_actuators.vllm_performance.k8s.yaml_support.build_components import (
    ComponentsYaml,
)
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
)


def _get_vllm_args(**kwargs: Any) -> list:  # noqa: ANN401
    """Build a minimal deployment spec and extract the vllm serve args.

    Args:
        **kwargs: Additional deployment parameters.

    Returns:
        The list of arguments passed to the vllm container.
    """
    parameters = VLLMDeploymentParameters(
        model="test-model",
        image="vllm/vllm-openai:v0.31.0",
        n_gpus=1,
        gpu_type="nvidia-tesla-t4",
        n_cpus=4,
        memory="16Gi",
        max_num_seq=256,
        **kwargs,
    )
    result = ComponentsYaml.deployment_yaml(
        k8s_name="test-deployment", parameters=parameters
    )
    containers = result["spec"]["template"]["spec"]["containers"]
    vllm_container = next(
        container for container in containers if container["name"] == "vllm"
    )
    return vllm_container["args"]


class TestRendererNumWorkersInVllmArgs:
    """Test that renderer_num_workers is correctly handled in vLLM serve args."""

    def test_renderer_num_workers_zero_not_in_args(self) -> None:
        """When renderer_num_workers=0, --renderer-num-workers should NOT be in args."""
        args = _get_vllm_args(renderer_num_workers=0)
        assert "--renderer-num-workers" not in args, (
            f"--renderer-num-workers should not be in args when renderer_num_workers=0, "
            f"but found in: {args}"
        )

    def test_renderer_num_workers_none_not_in_args(self) -> None:
        """When renderer_num_workers=None, --renderer-num-workers should NOT be in args."""
        args = _get_vllm_args(renderer_num_workers=None)
        assert "--renderer-num-workers" not in args, (
            f"--renderer-num-workers should not be in args when renderer_num_workers=None, "
            f"but found in: {args}"
        )

    def test_renderer_num_workers_positive_in_args(self) -> None:
        """When renderer_num_workers>0, --renderer-num-workers SHOULD be in args."""
        args = _get_vllm_args(renderer_num_workers=32)
        assert "--renderer-num-workers" in args, (
            f"--renderer-num-workers should be in args when renderer_num_workers=32, "
            f"but not found in: {args}"
        )
        idx = args.index("--renderer-num-workers")
        assert args[idx + 1] == "32", (
            f"Expected renderer_num_workers value to be '32', got '{args[idx + 1]}'"
        )


class TestAgentFlagsInVllmArgs:
    """Test that agent-related vLLM flags are correctly handled in vLLM serve args."""

    def test_reasoning_parser_in_args(self) -> None:
        """When reasoning_parser is set, --reasoning-parser <value> should be in args."""
        args = _get_vllm_args(reasoning_parser="qwen3")
        assert "--reasoning-parser" in args, f"--reasoning-parser not found in: {args}"
        idx = args.index("--reasoning-parser")
        assert args[idx + 1] == "qwen3", f"Expected 'qwen3', got '{args[idx + 1]}'"

    def test_reasoning_parser_none_not_in_args(self) -> None:
        """When reasoning_parser is None, --reasoning-parser should NOT be in args."""
        args = _get_vllm_args(reasoning_parser=None)
        assert "--reasoning-parser" not in args, (
            f"--reasoning-parser found unexpectedly in: {args}"
        )

    def test_tool_call_parser_in_args(self) -> None:
        """When tool_call_parser is set, --tool-call-parser <value> should be in args."""
        args = _get_vllm_args(tool_call_parser="qwen3_coder")
        assert "--tool-call-parser" in args, f"--tool-call-parser not found in: {args}"
        idx = args.index("--tool-call-parser")
        assert args[idx + 1] == "qwen3_coder", (
            f"Expected 'qwen3_coder', got '{args[idx + 1]}'"
        )

    def test_tool_call_parser_none_not_in_args(self) -> None:
        """When tool_call_parser is None, --tool-call-parser should NOT be in args."""
        args = _get_vllm_args(tool_call_parser=None)
        assert "--tool-call-parser" not in args, (
            f"--tool-call-parser found unexpectedly in: {args}"
        )

    def test_language_model_only_in_args(self) -> None:
        """When language_model_only=True, --language-model-only flag should be in args."""
        args = _get_vllm_args(language_model_only=True)
        assert "--language-model-only" in args, (
            f"--language-model-only not found in: {args}"
        )

    def test_language_model_only_false_not_in_args(self) -> None:
        """When language_model_only=False, --language-model-only should NOT be in args."""
        args = _get_vllm_args(language_model_only=False)
        assert "--language-model-only" not in args, (
            f"--language-model-only found unexpectedly in: {args}"
        )

    def test_enable_auto_tool_choice_in_args(self) -> None:
        """When enable_auto_tool_choice=True, --enable-auto-tool-choice flag should be in args."""
        args = _get_vllm_args(enable_auto_tool_choice=True)
        assert "--enable-auto-tool-choice" in args, (
            f"--enable-auto-tool-choice not found in: {args}"
        )

    def test_enable_auto_tool_choice_false_not_in_args(self) -> None:
        """When enable_auto_tool_choice=False, --enable-auto-tool-choice should NOT be in args."""
        args = _get_vllm_args(enable_auto_tool_choice=False)
        assert "--enable-auto-tool-choice" not in args, (
            f"--enable-auto-tool-choice found unexpectedly in: {args}"
        )

    def test_max_model_len_in_args(self) -> None:
        """When max_model_len is set, --max-model-len <value> should be in args."""
        args = _get_vllm_args(max_model_len=262144)
        assert "--max-model-len" in args, f"--max-model-len not found in: {args}"
        idx = args.index("--max-model-len")
        assert args[idx + 1] == "262144", f"Expected '262144', got '{args[idx + 1]}'"

    def test_max_model_len_none_not_in_args(self) -> None:
        """When max_model_len is None, --max-model-len should NOT be in args."""
        args = _get_vllm_args(max_model_len=None)
        assert "--max-model-len" not in args, (
            f"--max-model-len found unexpectedly in: {args}"
        )


class TestNewServerParamsInVllmArgs:
    """Test that kv_cache_dtype and enable_prefix_caching are correctly handled."""

    def test_kv_cache_dtype_in_args(self) -> None:
        """When kv_cache_dtype is set, --kv-cache-dtype <value> should be in args."""
        args = _get_vllm_args(kv_cache_dtype="fp8")
        assert "--kv-cache-dtype" in args, f"--kv-cache-dtype not found in: {args}"
        idx = args.index("--kv-cache-dtype")
        assert args[idx + 1] == "fp8", f"Expected 'fp8', got '{args[idx + 1]}'"

    def test_kv_cache_dtype_none_not_in_args(self) -> None:
        """When kv_cache_dtype is None, --kv-cache-dtype should NOT be in args."""
        args = _get_vllm_args(kv_cache_dtype=None)
        assert "--kv-cache-dtype" not in args, (
            f"--kv-cache-dtype found unexpectedly in: {args}"
        )

    def test_enable_prefix_caching_is_true(self) -> None:
        """When enable_prefix_caching=True, --enable-prefix-caching flag should be in args."""
        args = _get_vllm_args(enable_prefix_caching=True)
        assert "--enable-prefix-caching" in args, (
            f"--enable-prefix-caching not found in: {args}"
        )
        assert "--no-enable-prefix-caching" not in args, (
            f"--no-enable-prefix-caching found unexpectedly in: {args}"
        )

    def test_enable_prefix_caching_is_false(self) -> None:
        """When enable_prefix_caching=False, --enable-prefix-caching should NOT be in args."""
        args = _get_vllm_args(enable_prefix_caching=False)
        assert "--enable-prefix-caching" not in args, (
            f"--enable-prefix-caching found unexpectedly in: {args}"
        )

        assert "--no-enable-prefix-caching" in args, (
            f"--no-enable-prefix-caching found unexpectedly in: {args}"
        )


class TestContainerImage:
    """Test that the vllm container image is rendered from the image parameter."""

    @pytest.mark.parametrize(
        ("image", "expected_image"),
        [
            ("vllm/vllm-openai:v0.31.0", "vllm/vllm-openai:v0.31.0"),
            (["custom/vllm:latest", "0.19.0"], "custom/vllm:latest"),
        ],
        ids=["image-string", "image-version-pair"],
    )
    def test_container_image(self, image: str | list[str], expected_image: str) -> None:
        """The vllm container uses the image name, without the vLLM version of a pair.

        Args:
            image: The image parameter, a string or an [image, vLLM version] pair.
            expected_image: The image expected in the vllm container.
        """
        parameters = VLLMDeploymentParameters(model="test-model", image=image)
        result = ComponentsYaml.deployment_yaml(
            k8s_name="test-deployment", parameters=parameters
        )
        containers = result["spec"]["template"]["spec"]["containers"]
        vllm_container = next(
            container for container in containers if container["name"] == "vllm"
        )
        assert vllm_container["image"] == expected_image


def _deployment_with_non_default_parameters(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """Render a deployment from parameters that differ from every default.

    Args:
        **kwargs: Arguments forwarded to ComponentsYaml.deployment_yaml.

    Returns:
        The deployment yaml as a dictionary.
    """
    parameters = VLLMDeploymentParameters(
        model="org/other-model",
        image="vllm/vllm-openai:v0.31.0",
        n_gpus=2,
        gpu_type="NVIDIA-A100-SXM4-80GB",
        n_cpus=12,
        memory="64Gi",
        max_batch_tokens=8192,
        gpu_memory_utilization=0.75,
        dtype="bfloat16",
        cpu_offload=8,
        max_num_seq=64,
        renderer_num_workers=4,
        io_processor_plugin="terratorch_segmentation",
        skip_tokenizer_init=True,
        enforce_eager=True,
    )
    return ComponentsYaml.deployment_yaml(
        k8s_name="test-deployment", parameters=parameters, **kwargs
    )


class TestDeploymentRenderedFromParameters:
    """Test that every deployment parameter is rendered into the deployment yaml."""

    def test_vllm_serve_args(self) -> None:
        """Each parameter is rendered into the vllm serve arguments."""
        deployment = _deployment_with_non_default_parameters()
        containers = deployment["spec"]["template"]["spec"]["containers"]
        args = next(
            container for container in containers if container["name"] == "vllm"
        )["args"]

        assert args[0] == "org/other-model"
        for flag, expected_value in [
            ("--max-num-batched-tokens", "8192"),
            ("--gpu-memory-utilization", "0.75"),
            ("--cpu-offload-gb", "8"),
            ("--max-num-seq", "64"),
            ("--tensor-parallel-size", "2"),
            ("--dtype", "bfloat16"),
            ("--io-processor-plugin", "terratorch_segmentation"),
            ("--renderer-num-workers", "4"),
            ("--mm-processor-cache-gb", "0"),
        ]:
            assert flag in args, f"{flag} not found in: {args}"
            assert args[args.index(flag) + 1] == expected_value
        for flag in ["--enforce-eager", "--skip-tokenizer-init", "--enable-mm-embeds"]:
            assert flag in args, f"{flag} not found in: {args}"

    def test_pod_resources(self) -> None:
        """The pod requests and limits follow n_cpus, memory and n_gpus."""
        deployment = _deployment_with_non_default_parameters()
        containers = deployment["spec"]["template"]["spec"]["containers"]
        resources = next(
            container for container in containers if container["name"] == "vllm"
        )["resources"]

        expected = {"cpu": "12", "memory": "64Gi", "nvidia.com/gpu": "2"}
        for section in ("requests", "limits"):
            for resource, expected_value in expected.items():
                assert resources[section][resource] == expected_value

    def test_node_selector_and_image_pull_secret(self) -> None:
        """The gpu type, extra node selector and image pull secret are rendered."""
        deployment = _deployment_with_non_default_parameters(
            node_selector={"kubernetes.io/hostname": "node-1"},
            image_pull_secret_name="my-pull-secret",  # noqa: S106
        )
        pod_spec = deployment["spec"]["template"]["spec"]

        assert pod_spec["nodeSelector"] == {
            "nvidia.com/gpu.product": "NVIDIA-A100-SXM4-80GB",
            "kubernetes.io/hostname": "node-1",
        }
        assert pod_spec["imagePullSecrets"] == [{"name": "my-pull-secret"}]
