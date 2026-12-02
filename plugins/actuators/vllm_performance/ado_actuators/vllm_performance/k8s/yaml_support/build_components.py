# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json
import logging
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

import pydantic
import yaml

try:
    from yaml import CSafeDumper as SafeDumper
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeDumper, SafeLoader  # type: ignore[assignment]

PVC_MOUNT_PATH = "/dev/cache"
PVC_NAME = "vllm-support"
logger = logging.getLogger(__name__)

DEFAULT_PVC_TEMPLATE = "pvc.yaml"
DEFAULT_DEPLOYMENT_TEMPLATE = "deployment.yaml"
DEFAULT_SERVICE_TEMPLATE = "service.yaml"


class VLLMDtype(Enum):
    """Data types supported by vLLM.

    Attributes:
        AUTO: Automatically select data type.
        HALF: Half precision float (FP16).
        FLOAT16: 16-bit floating point.
        BFLOAT16: Brain floating point 16.
        FLOAT: Standard single-precision float.
        FLOAT32: 32-bit floating point.
    """

    AUTO = "auto"
    HALF = "half"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT = "float"
    FLOAT32 = "float32"


class ComponentsYaml:
    """
    Build components Yamls class
    """

    @staticmethod
    def get_k8s_name(model: str) -> str:
        """
        convert model for kubernetes usage
        :param model: LLM model

        Returns:
            K8s unique name for a given LLM model.
        """
        m_parts = model.split("/")

        # Making sure the resulting name is not longer than 63 characters as it is
        # the maximum allowed for a name in kubernetes.
        name_prefix = m_parts[-1][: min(len(m_parts[-1]), 25)].rstrip("-")
        return f"vllm-{name_prefix.lower()}-{uuid.uuid4().hex}".replace(".", "-")

    @staticmethod
    def _adjust_file_name(f: str) -> Path:
        """
        Adjust file name to local directory
        :param f: file name

        Returns:
            The file name resolved against the directory of this module.
        """
        parent_path = Path(__file__).parents[0]
        return parent_path / f

    def _get_full_path_from_cwd(f: str) -> Path:
        """
        Adjust file name to cwd
        :param f: file name

        Returns:
            The file name resolved against the current working directory.
        """
        return Path.cwd() / f

    @staticmethod
    def deployment_yaml(
        k8s_name: str,
        model: str,
        gpu_type: str = "NVIDIA-A100-80GB-PCIe",
        node_selector: dict[str, str] | None = None,
        image: str = "vllm/vllm-openai:v0.31.0",
        image_pull_secret_name: str = "",
        n_gpus: int = 1,
        n_cpus: int = 8,
        memory: str = "128Gi",
        max_batch_tokens: int = 16384,
        gpu_memory_utilization: float = 0.9,
        dtype: VLLMDtype = VLLMDtype.AUTO,
        cpu_offload: int = 0,
        max_num_seq: int = 256,
        template: str | None = None,
        claim_name: str | None = None,
        hf_token: str | None = None,
        enforce_eager: bool = False,
        skip_tokenizer_init: bool = False,
        io_processor_plugin: str | None = None,
        otlp_traces_endpoint: pydantic.AnyUrl | None = None,
        renderer_num_workers: int | None = None,
        reasoning_parser: str | None = None,
        tool_call_parser: str | None = None,
        language_model_only: bool = False,
        enable_auto_tool_choice: bool = False,
        max_model_len: int | None = None,
        kv_cache_dtype: str | None = None,
        enable_prefix_caching: bool = False,
    ) -> dict[str, Any]:
        """
        Generate deployment yaml
        :param k8s_name: deployment name
        :param model: model name
        :param gpu_type: gpu type, for example NVIDIA-A100-80GB-PCIe, Tesla-V100-PCIE-16GB, etc.
        :param node_selector: optional node selector
        :param image: image name to use
        :param image_pull_secret_name: name of the image pull secret
        :param n_gpus: number of GPUs to use in VLLM
        :param n_cpus: number of CPUs for VLLM pod
        :param memory: memory for VLLM pod
        :param max_batch_tokens: Vllm parameter - maximum number of batched tokens per iteration
        :param gpu_memory_utilization: VLLM parameter - GPU memory utilization
        :param dtype: VLLM parameter - data type for model weights and activations
        :param cpu_offload: VLLM parameter - the space in GiB to offload to CPU, per GPU
        :param max_num_seq: VLLM parameter - Maximum number of sequences per iteration.
        :param template: template for deployment yaml
        :param claim_name: PVC name
        :param hf_token: huggingface token
        :param enforce_eager: flag to enforce using Pytorch eager mode
        :param skip_tokenizer_init: flag to skip tokenizer initialization in vLLM
        :param io_processor_plugin: name of the IO processor plugin to be used by vLLM
        :param renderer_num_workers: number of renderer workers when threadpool is enabled
        :param reasoning_parser: vLLM reasoning parser to use (e.g. qwen3, deepseek_r1)
        :param tool_call_parser: vLLM tool call parser to use (e.g. qwen3_coder, hermes)
        :param language_model_only: flag to run vLLM in language-model-only mode
        :param enable_auto_tool_choice: flag to enable automatic tool choice in vLLM
        :param max_model_len: maximum number of tokens the model can process and remember at once
        :param kv_cache_dtype: KV cache data type (e.g. fp8, turboquant_k8v4); if None, vLLM default is used
        :param enable_prefix_caching: flag to enable prefix caching in vLLM

        Returns:
            The deployment yaml as a dictionary.

        Raises:
            ValueError: If the deployment yaml template cannot be read or parsed.
        """
        if node_selector is None:
            node_selector = {}

        # read template
        if template is None:
            logger.debug("Using default Deployment template")
            template_file = ComponentsYaml._adjust_file_name(
                DEFAULT_DEPLOYMENT_TEMPLATE
            )
        else:
            template_file = ComponentsYaml._get_full_path_from_cwd(template)
        logger.debug(
            f"Creating Deployment from template file: {template_file.absolute()}"
        )

        try:
            template_data = template_file.read_text()
            deployment_yaml = yaml.load(template_data, Loader=SafeLoader)
        except Exception as exception:
            error_string = f"Exception reading deployment yaml template {exception}"
            logger.error(error_string)
            raise ValueError(error_string) from exception

        # Update metadata
        metadata = deployment_yaml["metadata"]
        metadata["name"] = k8s_name
        metadata["labels"]["app.kubernetes.io/instance"] = k8s_name

        # update spec
        spec = deployment_yaml["spec"]
        # selector
        spec["selector"]["matchLabels"]["app.kubernetes.io/instance"] = k8s_name

        # update template
        d_template = spec["template"]
        # template metadata
        d_template["metadata"]["labels"]["app.kubernetes.io/instance"] = k8s_name

        # update template spec
        spec = d_template["spec"]
        # node selector
        spec["nodeSelector"] = {"nvidia.com/gpu.product": gpu_type}

        if len(node_selector) > 0:
            spec["nodeSelector"].update(node_selector)
        # image pull secret
        if image_pull_secret_name is not None and image_pull_secret_name != "":
            spec["imagePullSecrets"] = [{"name": image_pull_secret_name}]
        # volumes
        if claim_name is not None:
            spec["volumes"].extend(
                [{"name": PVC_NAME, "persistentVolumeClaim": {"claimName": claim_name}}]
            )

        vllm_serve_args = [
            model,
            "--max-num-batched-tokens",
            f"{max_batch_tokens}",
            "--gpu-memory-utilization",
            f"{gpu_memory_utilization}",
            "--cpu-offload-gb",
            f"{cpu_offload}",
            "--max-num-seq",
            f"{max_num_seq}",
            "--tensor-parallel-size",
            f"{n_gpus}",
            "--dtype",
            dtype.value,
        ]

        if enforce_eager:
            vllm_serve_args.append("--enforce-eager")
        if skip_tokenizer_init:
            vllm_serve_args.append("--skip-tokenizer-init")
        if io_processor_plugin is not None:
            vllm_serve_args.append("--io-processor-plugin")
            vllm_serve_args.append(io_processor_plugin)
            vllm_serve_args.append("--enable-mm-embeds")
        if otlp_traces_endpoint is not None:
            vllm_serve_args.append("--otlp-traces-endpoint")
            vllm_serve_args.append(str(otlp_traces_endpoint))
        if renderer_num_workers is not None and renderer_num_workers > 0:
            vllm_serve_args.extend(
                [
                    "--renderer-num-workers",
                    str(renderer_num_workers),
                    "--mm-processor-cache-gb",
                    "0",
                ]
            )
        if reasoning_parser is not None:
            vllm_serve_args.extend(["--reasoning-parser", reasoning_parser])
        if tool_call_parser is not None:
            vllm_serve_args.extend(["--tool-call-parser", tool_call_parser])
        if language_model_only:
            vllm_serve_args.append("--language-model-only")
        if enable_auto_tool_choice:
            vllm_serve_args.append("--enable-auto-tool-choice")
        if max_model_len is not None:
            vllm_serve_args.extend(["--max-model-len", str(max_model_len)])
        if kv_cache_dtype is not None:
            vllm_serve_args.extend(["--kv-cache-dtype", kv_cache_dtype])
        if enable_prefix_caching:
            vllm_serve_args.append("--enable-prefix-caching")
        else:
            vllm_serve_args.append("--no-enable-prefix-caching")

        # container
        container = spec["containers"][0]
        # command + args
        container["command"] = ["vllm", "serve"]
        container["args"] = vllm_serve_args
        # image
        container["image"] = image
        # resources
        requests = container["resources"]["requests"]
        requests["cpu"] = str(n_cpus)
        requests["memory"] = memory
        requests["nvidia.com/gpu"] = str(n_gpus)
        limits = container["resources"]["limits"]
        limits["cpu"] = str(n_cpus)
        limits["memory"] = memory
        limits["nvidia.com/gpu"] = str(n_gpus)

        if container.get("env") is None:
            container["env"] = []
        if hf_token is not None:
            container["env"].append({"name": "HF_TOKEN", "value": hf_token})
        if otlp_traces_endpoint is not None:
            container["env"].append({"name": "OTEL_SERVICE_NAME", "value": k8s_name})
        if claim_name is not None:
            container["env"].extend(
                [
                    {
                        "name": "HOME",
                        "value": "/tmp",  # noqa: S108
                    },
                    {
                        "name": "HF_HOME",
                        "value": f"{PVC_MOUNT_PATH}/transformers_cache",
                    },
                ]
            )
        if logging.root.level == logging.DEBUG:
            container["env"].append({"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"})
        # volume mounts
        if claim_name is not None:
            container["volumeMounts"].extend(
                [
                    {"name": PVC_NAME, "mountPath": PVC_MOUNT_PATH},
                ]
            )

        logger.debug(json.dumps(deployment_yaml, indent=2))
        return deployment_yaml

    @staticmethod
    def service_yaml(k8s_name: str, template: str | None = None) -> dict[str, Any]:
        """
        Generate service yaml for a given model
        :param k8s_name: K8s unique name
        :param template: template for service yaml

        Returns:
            The service yaml as a dictionary.

        Raises:
            ValueError: If the service yaml template cannot be read or parsed.
        """
        # read template
        if template is None:
            logger.debug("Using default Service template")
            template_file = ComponentsYaml._adjust_file_name(DEFAULT_SERVICE_TEMPLATE)
        else:
            template_file = ComponentsYaml._get_full_path_from_cwd(template)
        logger.debug(f"Creating Service from template file: {template_file.absolute()}")

        try:
            template_data = template_file.read_text()
            service_yaml = yaml.load(template_data, Loader=SafeLoader)
        except Exception as exception:
            error_string = f"Exception reading service yaml template {exception}"
            logger.error(error_string)
            raise ValueError(error_string) from exception

        # Update metadata
        metadata = service_yaml["metadata"]
        metadata["name"] = k8s_name
        metadata["labels"]["app.kubernetes.io/instance"] = k8s_name

        # update selector
        service_yaml["spec"]["selector"]["app.kubernetes.io/instance"] = k8s_name
        return service_yaml

    @staticmethod
    def pvc_yaml(pvc_name: str, template: str | None = None) -> dict[str, Any]:
        """
        Generate pvc yaml
        :param pvc_name: name of the PVC claim
        :param template: template for pvc yaml

        Returns:
            The pvc yaml as a dictionary.

        Raises:
            ValueError: If the pvc yaml template cannot be read or parsed.
        """
        # read template
        if template is None:
            logger.debug("Using default PVC template")
            template_file = ComponentsYaml._adjust_file_name(DEFAULT_PVC_TEMPLATE)
        else:
            template_file = ComponentsYaml._get_full_path_from_cwd(template)
        logger.debug(f"Creating PVC from template file: {template_file.absolute()}")

        try:
            template_data = template_file.read_text()
            pvc_yaml = yaml.load(template_data, Loader=SafeLoader)
        except Exception as exception:
            error_string = f"Exception reading pvc yaml template {exception}"
            logger.error(error_string)
            raise ValueError(error_string) from exception

        # Update metadata
        pvc_yaml["metadata"]["name"] = pvc_name
        return pvc_yaml


if __name__ == "__main__":
    t_model = "meta-llama/Llama-3.1-8B-Instruct"
    t_k8s_name = ComponentsYaml.get_k8s_name(model=t_model)
    deployment = ComponentsYaml.deployment_yaml(
        k8s_name=t_k8s_name,
        model=t_model,
        claim_name="vllm-support",
        node_selector={"kubernetes.io/hostname": "cpu16"},
        image="quay.io/dataprep1/data-prep-kit/vllm_image:0.1",
    )
    print(f"Deployment YAML: \n{yaml.dump(deployment, Dumper=SafeDumper)}")
    service = ComponentsYaml.service_yaml(k8s_name=t_k8s_name)
    print(f"Service YAML: \n{yaml.dump(service, Dumper=SafeDumper)}")
    pvc = ComponentsYaml.pvc_yaml(pvc_name="vllm-pvc")
    print(f"PVC YAML: \n{yaml.dump(pvc, Dumper=SafeDumper)}")
