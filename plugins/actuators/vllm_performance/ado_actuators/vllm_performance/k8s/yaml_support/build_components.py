# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import pydantic
import yaml
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
)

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


class ComponentsYaml:
    """
    Build components Yamls class
    """

    @staticmethod
    def get_k8s_name(model: str) -> str:
        """Convert model for kubernetes usage.

        Args:
            model: LLM model.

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
        """Adjust file name to local directory.

        Args:
            f: File name.

        Returns:
            The file name resolved against the directory of this module.
        """
        parent_path = Path(__file__).parents[0]
        return parent_path / f

    @staticmethod
    def _get_full_path_from_cwd(f: str) -> Path:
        """Adjust file name to cwd.

        Args:
            f: File name.

        Returns:
            The file name resolved against the current working directory.
        """
        return Path.cwd() / f

    @staticmethod
    def deployment_yaml(
        k8s_name: str,
        parameters: VLLMDeploymentParameters,
        node_selector: dict[str, str] | None = None,
        image_pull_secret_name: str = "",
        template: str | None = None,
        claim_name: str | None = None,
        hf_token: str | None = None,
        otlp_traces_endpoint: pydantic.AnyUrl | None = None,
    ) -> dict[str, Any]:
        """Generate deployment yaml.

        Args:
            k8s_name: Deployment name.
            parameters: Parameters defining the vLLM deployment.
            node_selector: Optional node selector.
            image_pull_secret_name: Name of the image pull secret.
            template: Template for deployment YAML.
            claim_name: PVC name.
            hf_token: HuggingFace token.
            otlp_traces_endpoint: OpenTelemetry traces endpoint URL.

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
        spec["nodeSelector"] = {"nvidia.com/gpu.product": parameters.gpu_type}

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
            parameters.model,
            "--max-num-batched-tokens",
            f"{parameters.max_batch_tokens}",
            "--gpu-memory-utilization",
            f"{parameters.gpu_memory_utilization}",
            "--cpu-offload-gb",
            f"{parameters.cpu_offload}",
            "--max-num-seq",
            f"{parameters.max_num_seq}",
            "--tensor-parallel-size",
            f"{parameters.n_gpus}",
            "--dtype",
            parameters.dtype.value,
        ]

        if parameters.enforce_eager:
            vllm_serve_args.append("--enforce-eager")
        if parameters.skip_tokenizer_init:
            vllm_serve_args.append("--skip-tokenizer-init")
        if parameters.io_processor_plugin is not None:
            vllm_serve_args.append("--io-processor-plugin")
            vllm_serve_args.append(parameters.io_processor_plugin)
            vllm_serve_args.append("--enable-mm-embeds")
        if otlp_traces_endpoint is not None:
            vllm_serve_args.append("--otlp-traces-endpoint")
            vllm_serve_args.append(str(otlp_traces_endpoint))
        if parameters.threadpool_requested:
            vllm_serve_args.extend(
                [
                    "--renderer-num-workers",
                    str(parameters.renderer_num_workers),
                    "--mm-processor-cache-gb",
                    "0",
                ]
            )
        if parameters.reasoning_parser is not None:
            vllm_serve_args.extend(["--reasoning-parser", parameters.reasoning_parser])
        if parameters.tool_call_parser is not None:
            vllm_serve_args.extend(["--tool-call-parser", parameters.tool_call_parser])
        if parameters.language_model_only:
            vllm_serve_args.append("--language-model-only")
        if parameters.enable_auto_tool_choice:
            vllm_serve_args.append("--enable-auto-tool-choice")
        if parameters.max_model_len is not None:
            vllm_serve_args.extend(["--max-model-len", str(parameters.max_model_len)])
        if parameters.kv_cache_dtype is not None:
            vllm_serve_args.extend(["--kv-cache-dtype", parameters.kv_cache_dtype])
        if parameters.enable_prefix_caching:
            vllm_serve_args.append("--enable-prefix-caching")
        else:
            vllm_serve_args.append("--no-enable-prefix-caching")

        # container
        container = spec["containers"][0]
        # command + args
        container["command"] = ["vllm", "serve"]
        container["args"] = vllm_serve_args
        # image
        container["image"] = parameters.image_name
        # resources
        requests = container["resources"]["requests"]
        requests["cpu"] = str(parameters.n_cpus)
        requests["memory"] = parameters.memory
        requests["nvidia.com/gpu"] = str(parameters.n_gpus)
        limits = container["resources"]["limits"]
        limits["cpu"] = str(parameters.n_cpus)
        limits["memory"] = parameters.memory
        limits["nvidia.com/gpu"] = str(parameters.n_gpus)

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
        """Generate service yaml for a given model.

        Args:
            k8s_name: K8s unique name.
            template: Template for service yaml.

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
        """Generate pvc yaml.

        Args:
            pvc_name: Name of the PVC claim.
            template: Template for pvc yaml.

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
        parameters=VLLMDeploymentParameters(
            model=t_model, image="quay.io/dataprep1/data-prep-kit/vllm_image:0.1"
        ),
        claim_name="vllm-support",
        node_selector={"kubernetes.io/hostname": "cpu16"},
    )
    print(f"Deployment YAML: \n{yaml.dump(deployment, Dumper=SafeDumper)}")
    service = ComponentsYaml.service_yaml(k8s_name=t_k8s_name)
    print(f"Service YAML: \n{yaml.dump(service, Dumper=SafeDumper)}")
    pvc = ComponentsYaml.pvc_yaml(pvc_name="vllm-pvc")
    print(f"PVC YAML: \n{yaml.dump(pvc, Dumper=SafeDumper)}")
