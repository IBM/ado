# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import logging

import pydantic
from ado_actuators.vllm_performance.actuator_parameters import (
    VLLMPerformanceTestParameters,
)
from ado_actuators.vllm_performance.k8s import (
    K8sDeploymentCreationTimeoutError,
    K8sDeploymentDeletionTimeoutError,
)
from ado_actuators.vllm_performance.k8s.manage_components import (
    ComponentsManager,
)
from ado_actuators.vllm_performance.k8s.yaml_support.build_components import (
    ComponentsYaml,
)
from ado_actuators.vllm_performance.k8s.yaml_support.deployment_parameters import (
    VLLMDeploymentParameters,
)

logger = logging.getLogger(__name__)


def create_test_environment(
    k8s_name: str,
    parameters: VLLMDeploymentParameters,
    actuator_parameters: VLLMPerformanceTestParameters,
    pvc_name: str,
    otlp_traces_endpoint: pydantic.AnyUrl | None = None,
    check_interval: int = 5,
    timeout: int = 1200,
    deletion_timeout: int = 30,
) -> None:
    """Create test deployment.

    Args:
        k8s_name: Unique K8s name.
        parameters: Parameters defining the vLLM deployment.
        actuator_parameters: Actuator configuration providing the namespace,
            cluster connection, templates, image pull secret, node selector,
            and HuggingFace token.
        pvc_name: Name of the PVC to be used.
        otlp_traces_endpoint: OpenTelemetry traces endpoint URL.
        check_interval: Wait interval in seconds.
        timeout: Timeout in seconds for deployment readiness.
        deletion_timeout: Timeout in seconds for Kubernetes to carry out the deployment deletion.

    Raises:
        Exception: Any error from creating the deployment or service, or from
            waiting for the deployment to become ready, re-raised after the
            created resources are cleaned up.
    """
    logger.info(
        f"Creating environment {k8s_name} in ns {actuator_parameters.namespace}"
    )
    logger.info(f"Deployment parameters: {parameters.model_dump_json()}")
    logger.info(
        f"in_cluster {actuator_parameters.in_cluster}, verify_ssl {actuator_parameters.verify_ssl}, "
        f"image_pull_secret_name {actuator_parameters.image_pull_secret_name}, "
        f"deployment_template {actuator_parameters.deployment_template}, "
        f"service_template {actuator_parameters.service_template}, pvc_name {pvc_name}, "
        f"node selector {actuator_parameters.node_selector}"
    )

    # manager
    c_manager = ComponentsManager(
        namespace=actuator_parameters.namespace,
        in_cluster=actuator_parameters.in_cluster,
        verify_ssl=actuator_parameters.verify_ssl,
    )
    logger.debug("component manager created")

    try:
        # deployment
        c_manager.create_deployment(
            k8s_name=k8s_name,
            parameters=parameters,
            node_selector=actuator_parameters.node_selector,
            image_pull_secret_name=actuator_parameters.image_pull_secret_name,
            template=actuator_parameters.deployment_template,
            claim_name=pvc_name,
            hf_token=actuator_parameters.hf_token,
            otlp_traces_endpoint=otlp_traces_endpoint,
        )

        logger.debug(f"Deployment {k8s_name} created")

        c_manager.wait_deployment_ready(
            k8s_name=k8s_name,
            check_interval=check_interval,
            timeout=timeout,
        )

        logger.info(f"Deployment {k8s_name} ready")

        # service
        c_manager.create_service(
            k8s_name=k8s_name, template=actuator_parameters.service_template
        )
        logger.info(f"Service {k8s_name} created")

    except Exception as e:
        # If the deployment/service creation fail we try to delete the existing
        # resources if created, to make sure we don't re-create existing resources during
        # a retry.
        if isinstance(e, K8sDeploymentCreationTimeoutError):
            logger.debug(f"Creating the {k8s_name} deployment has timed out")
        c_manager.delete_deployment(k8s_name=k8s_name, suppress_not_found_error=True)
        c_manager.delete_service(k8s_name=k8s_name, suppress_not_found_error=True)
        # Wait for the deployment object to disappear before re-raising so that
        # any retry (or the next entity) does not hit a 409 AlreadyExists conflict.
        try:
            c_manager.wait_deployment_deleted(
                k8s_name=k8s_name,
                check_interval=check_interval,
                timeout=deletion_timeout,
            )
        except K8sDeploymentDeletionTimeoutError:
            logger.error(
                f"Timed out waiting for deleted deployment {k8s_name} to disappear."
            )
        raise (e)


if __name__ == "__main__":
    t_model = "meta-llama/Llama-3.1-8B-Instruct"
    create_test_environment(
        k8s_name=ComponentsYaml.get_k8s_name(model=t_model),
        parameters=VLLMDeploymentParameters(
            model=t_model, image="quay.io/dataprep1/data-prep-kit/vllm_image:0.1"
        ),
        actuator_parameters=VLLMPerformanceTestParameters(
            in_cluster=False, verify_ssl=False
        ),
        pvc_name="vllm-support",
    )
