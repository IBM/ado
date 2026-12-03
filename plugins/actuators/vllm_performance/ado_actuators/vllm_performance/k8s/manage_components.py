# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json
import logging
import math
import time
import uuid

import pydantic
from ado_actuators.vllm_performance.k8s import (
    K8sConnectionError,
    K8sDeploymentCreationTimeoutError,
    K8sDeploymentDeletionTimeoutError,
)
from ado_actuators.vllm_performance.k8s.yaml_support.build_components import (
    ComponentsYaml,
    VLLMDtype,
)
from kubernetes import client, config
from kubernetes.client import ApiException, V1Deployment

logger = logging.getLogger(__name__)

# These are the most common reasons for a container failure.
container_waiting_error_reasons = [
    "CrashLoopBackOff",
    "ImagePullBackOff",
    "ErrImagePull",
]


class ComponentsManager:
    """
    This class manages K8s operations

    Args:
        namespace: cluster namespace to use
        in_cluster: flag defining whether we are running in cluster
        verify_ssl: flag to verify SSL (self-signed certificate)
        init_pvc: flag to decide whether to initialize the PVC for the experiment
        pvc_name: the name of the pvc to be created
        pvc_template: the name of the template file for creating PVCs

    Raises:
        K8sConnectionError: If connecting to the Kubernetes cluster fails
        ValueError: If pvc_name is given and the PVC does not exist in the namespace
        Exception: If any other error occurs while connecting to Kubernetes
    """

    def __init__(
        self,
        namespace: str = "discovery-dev",
        in_cluster: bool = True,
        verify_ssl: bool = True,
        init_pvc: bool = False,
        pvc_name: str | None = None,
        pvc_template: str | None = None,
    ) -> None:
        try:
            if in_cluster:
                config.load_incluster_config()
            else:
                config.load_kube_config()
            if not verify_ssl:
                configuration = client.configuration.Configuration.get_default_copy()
                configuration.verify_ssl = False
                client.Configuration.set_default(configuration)
            self.kube_client_V1 = client.CoreV1Api()
            self.kube_client = client.AppsV1Api()
            # this is just to make sure we are authenticated to the cluster
            # and fail immediately otherwise.
            self.kube_client_V1.list_namespaced_pod(namespace=namespace)
        except ApiException as error:
            error_message = "Error connecting to the Kubernetes cluster.\n"
            if in_cluster:
                error_message += "Make sure the service account used for the Ray cluster has sufficient permissions."
            else:
                error_message += "Make sure you are authenticated with the Kubernetes cluster or that you are using a valid kubeconfig."
            logger.critical(error_message)
            raise K8sConnectionError from error
        except Exception as e:
            logger.critical(f"Exception connecting to kubernetes {e}")
            raise

        self.namespace = namespace

        # We do this only once when creating a ComponentsManager in the EnvironmentManager because
        # we want the PVC to be shared by all deployments we are testing with the same operation.
        if init_pvc:
            if pvc_name is None:
                # Make sure the PVC we create has a unique name
                self.pvc_name = f"vllm-support-{uuid.uuid4().hex!s}"
                self.create_pvc(pvc_name=self.pvc_name, template=pvc_template)
                self.pvc_created = True
                logger.debug(f"Created pvc {self.pvc_name} in namespace {namespace}")
            else:
                if not self.check_pvc_exists(pvc_name=pvc_name):
                    error_message = (
                        f"The PVC {pvc_name} does not exist in namespace {namespace}."
                    )
                    logger.error(error_message)
                    raise ValueError(error_message)
                self.pvc_name = pvc_name
                self.pvc_created = False
                logger.debug(f"Reusing pvc {pvc_name} from namespace {namespace}")

    @classmethod
    def verify_k8s_auth(cls, namespace: str) -> bool:
        try:
            version_api = client.VersionApi()
            # Fetch cluster version to verify we are connected to the cluster
            version_info = version_api.get_code()
            api = client.CoreV1Api()
            api.list_namespaced_pod(namespace)
            print("Connected to Kubernetes cluster!")
            print(f"Cluster Version: {version_info.git_version}")
            print(f"Platform: {version_info.platform}")

            return True
        except ApiException:
            print("api exception")
            return False
        except Exception as error:
            print("Failed connecting to the Kubernetes cluster")
            raise K8sConnectionError from error

    def check_pvc_exists(self, pvc_name: str) -> bool:
        """Check if PVC exists.

        Args:
            pvc_name: PVC name.

        Returns:
            True if a PVC with the given name exists in the namespace,
            False otherwise or if the PVC list cannot be retrieved.
        """
        try:
            pvcs = self.kube_client_V1.list_namespaced_persistent_volume_claim(
                namespace=self.namespace
            )
        except ApiException as e:
            logger.error(f"error getting pvc list {e}")
            return False
        return any(pvc.metadata.name == pvc_name for pvc in pvcs.items)

    def delete_pvc(self) -> None:
        """
        Delete service for model
        :param pvc_name: pvc name
        :return: boolean
        """
        try:
            self.kube_client_V1.delete_namespaced_persistent_volume_claim(
                namespace=self.namespace, name=self.pvc_name
            )
        except ApiException as e:
            logger.error(f"error deleting pvc {e}")

        logger.debug(f"Deleted pvc {self.pvc_name} from namespace {self.namespace}")

    def create_pvc(self, pvc_name: str, template: str | None = None) -> None:
        """Create persistent volume claim.

        Args:
            pvc_name: PVC name.
            template: Optional YAML template name.

        Raises:
            ApiException: If the Kubernetes API fails to create the PVC.
        """
        try:
            self.kube_client_V1.create_namespaced_persistent_volume_claim(
                namespace=self.namespace,
                body=ComponentsYaml.pvc_yaml(pvc_name=pvc_name, template=template),
            )
        except ApiException as e:
            logger.error(f"error creating pvc  {e}")
            raise

    def check_service_exists(self, k8s_name: str) -> bool:
        """Check if service for model exists.

        Args:
            k8s_name: Kubernetes service name.

        Returns:
            True if a service with the given name exists in the namespace,
            False otherwise or if the service list cannot be retrieved.
        """
        try:
            svcs = self.kube_client_V1.list_namespaced_service(namespace=self.namespace)
        except ApiException as e:
            logger.error(f"error getting service list {e}")
            return False
        return any(svc.metadata.name == k8s_name for svc in svcs.items)

    def delete_service(
        self, k8s_name: str, suppress_not_found_error: bool = False
    ) -> None:
        """Delete service for model.

        Args:
            k8s_name: Kubernetes service name.
            suppress_not_found_error: Whether to suppress 404 Not Found API errors.

        Raises:
            ApiException: If the deletion fails, unless the service is not found
                and ``suppress_not_found_error`` is set.
        """
        try:
            self.kube_client_V1.delete_namespaced_service(
                namespace=self.namespace,
                name=k8s_name,
            )
        except ApiException as e:
            if e.reason != "Not Found" or not suppress_not_found_error:
                raise e

    def create_service(self, k8s_name: str, template: str | None = None) -> None:
        """Create service for model.

        Args:
            k8s_name: Kubernetes service name.
            template: Optional service YAML template.

        Raises:
            ApiException: If the Kubernetes API fails to create the service.
        """

        # create service
        try:
            self.kube_client_V1.create_namespaced_service(
                namespace=self.namespace,
                body=ComponentsYaml.service_yaml(k8s_name=k8s_name, template=template),
            )
        except ApiException as e:
            logger.error(f"error creating service  {e}")
            raise

    def check_deployment_exist(self, k8s_name: str) -> bool:
        """Check if deployment for model exists.

        Args:
            k8s_name: Kubernetes deployment name.

        Returns:
            True if a deployment with the given name exists in the namespace,
            False otherwise or if the deployment list cannot be retrieved.
        """
        try:
            deployments = self.kube_client.list_namespaced_deployment(
                namespace=self.namespace
            )
        except ApiException as e:
            logger.error(f"error getting deployment list {e}")
            return False
        for deployment in deployments.items:
            if deployment.metadata.name == k8s_name:
                return True
        return False

    def delete_deployment(
        self, k8s_name: str, suppress_not_found_error: bool = False
    ) -> None:
        """Delete deployment for model.

        Args:
            k8s_name: Kubernetes deployment name.
            suppress_not_found_error: Whether to suppress 404 Not Found API errors.

        Raises:
            ApiException: If the deletion fails, unless the deployment is not
                found and ``suppress_not_found_error`` is set.
        """
        try:
            self.kube_client.delete_namespaced_deployment(
                namespace=self.namespace,
                name=k8s_name,
                body=client.V1DeleteOptions(
                    propagation_policy="Foreground", grace_period_seconds=5
                ),
            )
        except ApiException as e:
            if e.reason != "Not Found" or not suppress_not_found_error:
                raise e

    def force_delete_environment(self, k8s_name: str) -> None:
        """Force-delete a deployment and its associated service and pods.

        Deletion order: service first, then pods, then the deployment.
        For the deployment: clears the ``foregroundDeletion`` finalizer via a
        patch and re-issues the delete with ``grace_period_seconds=0``.
        For the service: issues a normal delete, suppressing Not Found errors.
        For pods owned by the deployment: clears finalizers and deletes each
        with ``grace_period_seconds=0``.

        Args:
            k8s_name: Kubernetes name of the deployment.

        Raises:
            ApiException: If a Kubernetes API call fails with an error other
                than Not Found.
        """
        # --- Service ---
        try:
            self.kube_client_V1.delete_namespaced_service(
                namespace=self.namespace,
                name=k8s_name,
            )
        except ApiException as e:
            if e.reason != "Not Found":
                logger.warning(
                    f"force_delete_environment: could not delete service for "
                    f"{k8s_name}: {e}"
                )

        # --- Pods ---
        label_selector = f"app.kubernetes.io/instance={k8s_name}"
        try:
            pods = self.kube_client_V1.list_namespaced_pod(
                namespace=self.namespace,
                label_selector=label_selector,
            )
        except ApiException as e:
            logger.warning(
                f"force_delete_environment: could not list pods for {k8s_name}: {e}"
            )
            pods = None

        if pods:
            for pod in pods.items:
                pod_name = pod.metadata.name
                try:
                    self.kube_client_V1.patch_namespaced_pod(
                        namespace=self.namespace,
                        name=pod_name,
                        body={"metadata": {"finalizers": []}},
                    )
                except ApiException as e:
                    if e.reason != "Not Found":
                        logger.warning(
                            f"force_delete_environment: could not clear finalizers "
                            f"for pod {pod_name}: {e}"
                        )
                try:
                    self.kube_client_V1.delete_namespaced_pod(
                        namespace=self.namespace,
                        name=pod_name,
                        body=client.V1DeleteOptions(grace_period_seconds=0),
                    )
                    logger.debug(
                        f"force_delete_environment: force-deleted pod {pod_name}"
                    )
                except ApiException as e:
                    if e.reason != "Not Found":
                        logger.warning(
                            f"force_delete_environment: could not delete pod "
                            f"{pod_name}: {e}"
                        )

        # --- Deployment ---
        try:
            self.kube_client.patch_namespaced_deployment(
                namespace=self.namespace,
                name=k8s_name,
                body={"metadata": {"finalizers": []}},
            )
        except ApiException as e:
            if e.reason != "Not Found":
                logger.warning(
                    f"force_delete_environment: could not clear finalizers for "
                    f"{k8s_name}: {e}"
                )

        try:
            self.kube_client.delete_namespaced_deployment(
                namespace=self.namespace,
                name=k8s_name,
                body=client.V1DeleteOptions(
                    propagation_policy="Background", grace_period_seconds=0
                ),
            )
        except ApiException as e:
            if e.reason != "Not Found":
                raise

    def create_deployment(
        self,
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
    ) -> None:
        """Create deployment for model.

        Args:
            k8s_name: Kubernetes name.
            model: LLM model name.
            gpu_type: GPU type, for example NVIDIA-A100-80GB-PCIe, Tesla-V100-PCIE-16GB, etc.
            node_selector: Optional node selector.
            image: Image name to use.
            image_pull_secret_name: Name of the image pull secret.
            n_gpus: Number of GPUs to use in vLLM.
            n_cpus: Number of CPUs for vLLM pod.
            memory: Memory for vLLM pod.
            max_batch_tokens: VLLM parameter - maximum number of batched tokens per iteration.
            gpu_memory_utilization: VLLM parameter - GPU memory utilization.
            dtype: VLLM parameter - data type for model weights and activations.
            cpu_offload: VLLM parameter - the space in GiB to offload to CPU, per GPU.
            max_num_seq: VLLM parameter - Maximum number of sequences per iteration.
            template: Template for deployment YAML.
            claim_name: PVC name.
            hf_token: HuggingFace token.
            enforce_eager: Flag to enforce using PyTorch eager mode.
            skip_tokenizer_init: Flag to skip tokenizer initialization in vLLM.
            io_processor_plugin: Name of the IO processor plugin to be used by vLLM.
            otlp_traces_endpoint: OpenTelemetry traces endpoint URL.
            renderer_num_workers: Number of renderer workers when threadpool is enabled.
            reasoning_parser: VLLM reasoning parser to use (e.g. qwen3).
            tool_call_parser: VLLM tool call parser to use (e.g. qwen3_coder).
            language_model_only: Flag to run vLLM in language-model-only mode.
            enable_auto_tool_choice: Flag to enable automatic tool choice in vLLM.
            max_model_len: Maximum number of tokens the model can process and remember at once.
            kv_cache_dtype: KV cache data type (e.g. fp8, turboquant_k8v4); if None, vLLM default is used.
            enable_prefix_caching: Flag to enable prefix caching in vLLM.

        Raises:
            ApiException: If the Kubernetes API fails to create the deployment.
        """
        if node_selector is None:
            node_selector = {}

        # create deployment
        deployment_yaml = ComponentsYaml.deployment_yaml(
            k8s_name=k8s_name,
            model=model,
            gpu_type=gpu_type,
            node_selector=node_selector,
            image=image,
            image_pull_secret_name=image_pull_secret_name,
            n_gpus=n_gpus,
            n_cpus=n_cpus,
            memory=memory,
            max_batch_tokens=max_batch_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            cpu_offload=cpu_offload,
            max_num_seq=max_num_seq,
            template=template,
            claim_name=claim_name,
            hf_token=hf_token,
            skip_tokenizer_init=skip_tokenizer_init,
            io_processor_plugin=io_processor_plugin,
            enforce_eager=enforce_eager,
            otlp_traces_endpoint=otlp_traces_endpoint,
            renderer_num_workers=renderer_num_workers,
            reasoning_parser=reasoning_parser,
            tool_call_parser=tool_call_parser,
            language_model_only=language_model_only,
            enable_auto_tool_choice=enable_auto_tool_choice,
            max_model_len=max_model_len,
            kv_cache_dtype=kv_cache_dtype,
            enable_prefix_caching=enable_prefix_caching,
        )
        logger.debug(json.dumps(deployment_yaml, indent=2))

        try:
            self.kube_client.create_namespaced_deployment(
                namespace=self.namespace,
                body=deployment_yaml,
            )
        except ApiException as e:
            logger.error(f"error creating deployment  {e}")
            raise

    def _is_pod_failed(self, deployment: V1Deployment) -> bool:
        label_selector = ",".join(
            [f"{k}={v}" for k, v in deployment.spec.selector.match_labels.items()]
        )
        pods = self.kube_client_V1.list_namespaced_pod(
            self.namespace, label_selector=label_selector
        )
        # There's really only one pod in our deployments
        for pod in pods.items:
            pod_name = pod.metadata.name
            pod_phase = pod.status.phase

            # Check if pod phase is Failed
            if pod_phase == "Failed":
                logger.warning(f"Pod {pod_name} is Failed")
                return True

            # Check container statuses for errors
            if pod.status.container_statuses:
                for cs in pod.status.container_statuses:
                    if (
                        cs.state.waiting
                        and cs.state.waiting.reason in container_waiting_error_reasons
                    ):
                        logger.warning(
                            f"Container {cs.name} in pod {pod_name} is in error ({cs.state.waiting.reason})"
                        )
                        return True
        return False

    def _deployment_ready(self, k8s_name: str) -> bool:
        """Check whether deployment pod ready.

        Args:
            k8s_name: Kubernetes deployment name.

        Returns:
            True if the deployment has exactly one available replica and
            its pod has not failed, False otherwise or if the deployment
            cannot be read.
        """
        try:
            deployment = self.kube_client.read_namespaced_deployment(
                namespace=self.namespace,
                name=k8s_name,
            )
        except ApiException as e:
            logger.error(f"error getting deployment  {e}")
            return False
        if self._is_pod_failed(deployment=deployment):
            return False
        if deployment.status.available_replicas is None:
            return False
        return deployment.status.available_replicas == 1

    def wait_deployment_ready(
        self, k8s_name: str, check_interval: int = 5, timeout: int = 1200
    ) -> None:
        """Wait for deployment to become ready.

        Args:
            k8s_name: Kubernetes deployment name.
            check_interval: Wait interval in seconds.
            timeout: Timeout in seconds.

        Raises:
            K8sDeploymentCreationTimeoutError: If the deployment is not ready
                within ``timeout`` seconds.
        """
        n_checks = math.ceil(timeout / check_interval)
        for _ in range(n_checks):
            time.sleep(check_interval)
            if self._deployment_ready(k8s_name=k8s_name):
                return
        logger.error("Timed out waiting for deployment to get ready")
        raise K8sDeploymentCreationTimeoutError(
            "Timed out waiting for deployment to get ready"
        )

    def wait_deployment_deleted(
        self, k8s_name: str, check_interval: int = 5, timeout: int = 300
    ) -> None:
        """Wait for a deployment to be fully removed from the Kubernetes API.

        Polls ``check_deployment_exist`` until the object is gone or the
        timeout is reached.

        Args:
            k8s_name: Kubernetes name of the deployment.
            check_interval: Seconds between each poll.
            timeout: Maximum seconds to wait before raising.

        Raises:
            K8sDeploymentDeletionTimeoutError: If the deployment is still
                present after ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        while True:
            if not self.check_deployment_exist(k8s_name=k8s_name):
                logger.debug(f"Deployment {k8s_name} confirmed deleted.")
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(check_interval)
        logger.error(f"Timed out waiting for deployment {k8s_name} to be deleted")
        raise K8sDeploymentDeletionTimeoutError(
            f"Timed out waiting for deployment {k8s_name} to be deleted"
        )


if __name__ == "__main__":
    # model
    t_model = "meta-llama/Llama-3.1-8B-Instruct"
    t_k8s_name = ComponentsYaml.get_k8s_name(model=t_model)
    # manager
    c_manager = ComponentsManager(in_cluster=False, verify_ssl=False)
    # pvc
    c_manager.check_pvc_exists(pvc_name="vllm-support")
    # service
    c_manager.create_service(k8s_name=t_k8s_name, reuse=False)
    # deployment
    c_manager.create_deployment(
        k8s_name=t_k8s_name,
        model="meta-llama/Llama-3.1-8B-Instruct",
        claim_name="vllm-support",
        image="quay.io/dataprep1/data-prep-kit/vllm_image:0.1",
    )
    c_manager.wait_deployment_ready(k8s_name=t_k8s_name)
    logger.info("environment is created")
