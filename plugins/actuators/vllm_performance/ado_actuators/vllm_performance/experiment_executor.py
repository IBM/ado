# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json
import logging
import subprocess
import time
import traceback
from typing import Any

import ray
from ado_actuators.vllm_performance.actuator_parameters import (
    VLLMPerformanceTestParameters,
)
from ado_actuators.vllm_performance.env_manager import (
    Environment,
    EnvironmentManager,
    EnvironmentState,
)
from ado_actuators.vllm_performance.k8s import (
    InvalidImageStructureError,
    K8sConnectionError,
    K8sEnvironmentCreationError,
    UnsupportedThreadpoolConfigurationError,
    VLLMVersionExtractionError,
)
from ado_actuators.vllm_performance.k8s.create_environment import (
    create_test_environment,
)
from ado_actuators.vllm_performance.k8s.yaml_support.build_components import (
    VLLMDtype,
)
from ado_actuators.vllm_performance.version_utils import VLLMVersionChecker
from ado_actuators.vllm_performance.vllm_performance_test.benchmark_models import (
    BenchmarkParameters,
    BenchmarkResult,
)
from ado_actuators.vllm_performance.vllm_performance_test.execute_benchmark import (
    VLLMBenchmarkError,
    execute_geospatial_benchmark,
    execute_tool_calling_benchmark,
    execute_vllm_benchmark,
)
from ado_actuators.vllm_performance.vllm_performance_test.execute_guidellm_benchmark import (
    execute_guidellm_benchmark,
    execute_guidellm_geospatial_benchmark,
)
from ray.actor import ActorHandle

from ado.modules.actuators.measurement_queue import MeasurementQueue
from ado.modules.operators.console_output import RichConsoleSpinnerMessage
from ado.schema.experiment import Experiment, ParameterizedExperiment
from ado.schema.request import MeasurementRequest
from ado.utilities.support import (
    compute_measurement_status,
    create_measurement_result,
)

logger = logging.getLogger(__name__)


def _is_threadpool_requested(values: dict[str, Any]) -> bool:
    """Determine whether threadpool-related functionality is requested.

    Threadpool is implied whenever renderer_num_workers is explicitly provided
    with an integer positive value. A value of 0 means "no threadpool".

    Args:
        values: Dictionary containing entity parameter values.

    Returns:
        True if threadpool functionality is requested, False otherwise.

    Raises:
        ValueError: If renderer_num_workers is negative.
    """
    renderer_workers = values.get("renderer_num_workers")
    if renderer_workers is None:
        return False

    renderer_workers_int = int(renderer_workers)
    if renderer_workers_int < 0:
        raise ValueError(
            f"renderer_num_workers must be non-negative, got {renderer_workers}"
        )

    return renderer_workers_int != 0


def _build_entity_env(values: dict[str, str]) -> str:
    """Build entity based environment parameters.

    This is the list of entity parameters that define the environment:
        * model name
        * image name
        * number of gpus
        * gpu type
        * number of cpus
        * memory
        * max batch tokens
        * max number of sequences
        * gpu memory utilization
        * data type
        * cpu offload
        * renderer_num_workers
        * reasoning_parser
        * tool_call_parser
        * language_model_only
        * enable_auto_tool_choice
        * max_model_len
        * kv_cache_dtype
        * enable_prefix_caching

    Args:
        values: Experiment values dictionary.

    Returns:
        JSON string defining the environment parameters.
    """
    env_values = {
        "model": values.get("model"),
        "image": values.get("image"),
        "n_gpus": values.get("n_gpus"),
        "gpu_type": values.get("gpu_type"),
        "n_cpus": values.get("n_cpus"),
        "memory": values.get("memory"),
        "max_batch_tokens": values.get("max_batch_tokens"),
        "gpu_memory_utilization": values.get("gpu_memory_utilization"),
        "dtype": values.get("dtype"),
        "cpu_offload": values.get("cpu_offload"),
        "max_num_seq": values.get("max_num_seq"),
        "renderer_num_workers": values.get("renderer_num_workers"),
        "reasoning_parser": values.get("reasoning_parser"),
        "tool_call_parser": values.get("tool_call_parser"),
        "language_model_only": values.get("language_model_only"),
        "enable_auto_tool_choice": values.get("enable_auto_tool_choice"),
        "max_model_len": values.get("max_model_len"),
        "kv_cache_dtype": values.get("kv_cache_dtype"),
        "enable_prefix_caching": values.get("enable_prefix_caching"),
    }
    return json.dumps(env_values)


def _create_environment(
    values: dict[str, str],
    actuator: VLLMPerformanceTestParameters,
    node_selector: dict[str, str],
    request_id: str,
    env_manager: ActorHandle[EnvironmentManager],
    check_interval: int = 5,
    timeout: int = 1200,
) -> tuple[str, str]:
    """Create environment.

    Important: This function will block until env_manager.get_environment
    returns an environment.
    The env_manager will not return an environment until there is one free
    to be used.

    Args:
        values: Entity parameters defining the environment.
        actuator: Actuator configuration parameters.
        node_selector: Kubernetes node selector dictionary.
        request_id: The request identifier associated with this environment.
        env_manager: Environment manager actor handle.
        check_interval: Polling interval in seconds.
        timeout: Timeout in seconds for environment creation and readiness.

    Returns:
        Tuple containing the Kubernetes environment name and the environment definition JSON string.

    Raises:
        InvalidImageStructureError: If the image structure is invalid.
        UnsupportedThreadpoolConfigurationError: If threadpool configuration is unsupported.
        K8sEnvironmentCreationError: If environment creation fails.
        Exception: If waiting for the environment times out or fails.
    """
    from ado.modules.operators.console_output import (
        RichConsoleSpinnerMessage,
    )

    console = ray.get_actor(name="RichConsoleQueue")
    environment_usage = ray.get(env_manager.environment_usage.remote())

    # get model for experiment
    model = values.get("model")

    # create environment definition
    definition = _build_entity_env(values=values)
    console.put.remote(
        message=RichConsoleSpinnerMessage(
            id=request_id,
            label=f"({request_id}) Waiting for deployment environment slot to be available - total slots {environment_usage.get('max')}",
            state="start",
        )
    )
    while True:
        try:
            env: Environment = ray.get(
                env_manager.get_environment.remote(model=model, definition=definition)
            )
        except Exception as e:
            raise e
        if env is not None:
            console.put.remote(
                message=RichConsoleSpinnerMessage(
                    id=request_id,
                    label=f"{request_id} Got environment slot {env.k8s_name}",
                    state="stop",
                )
            )
            break

        # This is to guarantee that the request is next in line as soon as an environment is available
        ray.get(env_manager.wait_for_env.remote())

    error = None
    logger.debug(
        f"Environment state {env.state}, name {env.k8s_name}, definition {definition}"
    )

    start = time.time()

    # We retrieve the PVC name from the actor because it is one to be shared for the whole experiment
    pvc_name = ray.get(env_manager.get_experiment_pvc_name.remote())
    otlp_traces_endpoint = ray.get(env_manager.get_otlp_traces_endpoint.remote())

    match env.state:
        case EnvironmentState.NONE:
            # Environment does not exist, create it
            logger.debug(f"Environment {env.k8s_name} does not exist. Creating it")
            tmout = 1

            # To avoid data corruption we wait if another environment is concurrently downloading the same model for the first time
            ray.get(
                env_manager.wait_deployment_before_starting.remote(
                    env=env, request_id=request_id
                )
            )

            for attempt in range(3):
                console.put.remote(
                    message=RichConsoleSpinnerMessage(
                        id=request_id,
                        label=f"({request_id}) Creating vLLM deployment {env.k8s_name} (attempt {attempt + 1}/3)...",
                        state="start",
                    )
                )
                try:
                    image_value = values.get("image", "")
                    if not image_value:
                        raise InvalidImageStructureError("Image value cannot be empty")
                    logger.info(f"Evaluating image value: {image_value}")
                    if isinstance(image_value, str):
                        try:
                            vllm_version_str = (
                                VLLMVersionChecker.extract_version_from_image(
                                    image_value
                                )
                            )
                        except VLLMVersionExtractionError as e:
                            logger.error(f"Failed to extract version from image: {e}")
                            vllm_version_str = image_value

                        if vllm_version_str is not None:
                            is_threadpool_allowed = (
                                VLLMVersionChecker.supports_threadpool(vllm_version_str)
                            )
                        else:
                            # Assume threadpool is allowed if cannot infer vllm version
                            is_threadpool_allowed = True
                        image_name = image_value
                    elif isinstance(image_value, list):
                        if len(image_value) != 2:
                            raise InvalidImageStructureError(
                                f"Image value as list must have exactly 2 elements "
                                f"[image_name, version], got {len(image_value)} in {image_value}"
                            )
                        is_threadpool_allowed = VLLMVersionChecker.supports_threadpool(
                            image_value[1]
                        )
                        image_name = image_value[0]
                    else:
                        raise InvalidImageStructureError(
                            f"Invalid type for image: {type(image_value)}"
                        )

                    threadpool_requested = _is_threadpool_requested(values)
                    if threadpool_requested and not is_threadpool_allowed:
                        raise UnsupportedThreadpoolConfigurationError(
                            f"Threadpool requested but not supported by image {image_name}"
                        )

                    renderer_num_workers = int(values.get("renderer_num_workers", 0))
                    create_test_environment(
                        k8s_name=env.k8s_name,
                        model=model,
                        in_cluster=actuator.in_cluster,
                        verify_ssl=actuator.verify_ssl,
                        image=image_name,
                        image_pull_secret_name=actuator.image_pull_secret_name,
                        deployment_template=actuator.deployment_template,
                        service_template=actuator.service_template,
                        n_gpus=int(values.get("n_gpus")),
                        gpu_type=values.get("gpu_type"),
                        node_selector=node_selector,
                        n_cpus=int(values.get("n_cpus")),
                        memory=values.get("memory"),
                        max_batch_tokens=int(values.get("max_batch_tokens")),
                        gpu_memory_utilization=float(
                            values.get("gpu_memory_utilization")
                        ),
                        dtype=VLLMDtype(values.get("dtype", "auto")),
                        cpu_offload=int(values.get("cpu_offload")),
                        max_num_seq=int(values.get("max_num_seq")),
                        hf_token=actuator.hf_token,
                        namespace=actuator.namespace,
                        pvc_name=pvc_name,
                        skip_tokenizer_init=values.get("skip_tokenizer_init", 0) == 1,
                        enforce_eager=values.get("enforce_eager", 0) == 1,
                        io_processor_plugin=values.get("io_processor_plugin"),
                        otlp_traces_endpoint=otlp_traces_endpoint,
                        renderer_num_workers=(
                            renderer_num_workers if renderer_num_workers > 0 else None
                        ),
                        reasoning_parser=values.get("reasoning_parser"),
                        tool_call_parser=values.get("tool_call_parser"),
                        language_model_only=values.get("language_model_only", 0) == 1,
                        enable_auto_tool_choice=values.get("enable_auto_tool_choice", 0)
                        == 1,
                        max_model_len=(
                            int(values["max_model_len"])
                            if values.get("max_model_len") is not None
                            else None
                        ),
                        kv_cache_dtype=values.get("kv_cache_dtype"),
                        enable_prefix_caching=values.get("enable_prefix_caching", 0)
                        == 1,
                        check_interval=check_interval,
                        timeout=timeout,
                    )
                    # Update manager
                    env_manager.done_creating.remote(identifier=env.k8s_name)
                    error = None
                    break
                except Exception as e:
                    logger.error(
                        f"Attempt {attempt}. Failed to create test environment {e}"
                    )
                    logger.error(traceback.format_exception(e))
                    error = f"Failed to create test environment {e}"
                    time.sleep(tmout)
                    tmout *= 2

            # Check if error after three attempts
            if error is None:
                console.put.remote(
                    message=RichConsoleSpinnerMessage(
                        id=request_id,
                        label=f"({request_id})  Created vLLM deployment {env.k8s_name}",
                        state="stop",
                    )
                )
                logger.info(
                    f"Created test environment {env.k8s_name} in {time.time() - start} sec"
                )
            else:
                console.put.remote(
                    message=RichConsoleSpinnerMessage(
                        id=request_id,
                        label=f"({request_id}) Failed to create {env.k8s_name}. Aborting.",
                        state="stop",
                    )
                )

                # In case of failure creating the environment deployment we must release any
                # other request with a deployment conflicting with this request's deployment
                # We also need to release the slot for this environment
                ray.get(
                    env_manager.cleanup_failed_deployment.remote(
                        identifier=env.k8s_name
                    )
                )

                raise K8sEnvironmentCreationError(
                    f"Failed to create test environment {env.k8s_name}: {error}"
                )

    return env.k8s_name, definition


def _connect_to_vllm_server(
    k8s_name: str,
    actuator_parameters: VLLMPerformanceTestParameters,
    port: int,
) -> tuple[str, subprocess.Popen | None]:
    """Returns the URL of the vLLM inference server

    Creates a port forward for the inference server if test
    is not running on the cluster with the service

    Parameters:
        k8s_name: The name of the vLLM service
        actuator_parameters: VLLMPerformanceTestParameters instance containing
            namespace and test location (in_cluster or not) information
        port: The local port to use for the port-forward

    Returns:
        A tuple containing
        - The URL of the created vLLM server
        - If a port-forward is created the POpen object for the port-forward
          Otherwise None

    Raises:
        K8sConnectionError: If a port-forward could not be created.
    """

    # create environment
    if not actuator_parameters.in_cluster:
        logger.info("We are running locally connecting to remote cluster")
        logger.info("please make sure that you have executed `oc login`")
        logger.info(
            "We are using ports from 10000 and above to communicate with the cluster, "
            "please make sure that it is not in use"
        )

    if actuator_parameters.in_cluster:
        # we are running in cluster, connect to service directly
        base_url = (
            f"http://{k8s_name}.{actuator_parameters.namespace}.svc.cluster.local:80"
        )
        pf = None
    else:
        # we are running locally. need to do port-forward and connect to the local one
        pf_command_args = [
            "kubectl",
            "port-forward",
            f"svc/{k8s_name}",
            "-n",
            f"{actuator_parameters.namespace}",
            f"{port}:80",
        ]
        try:
            pf = subprocess.Popen(  # noqa: S603 - namespace is sanitized to be RFC1123
                pf_command_args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            # make sure that port forwarding is up
            time.sleep(5)
            # Check if there is a returncode- if there is it means port-forward exited
            if pf.returncode:
                raise K8sConnectionError(
                    f"failed to start port forward to service {k8s_name} - port-forward command exited for unknown reason. Check logs."
                )
        except Exception as e:
            logger.warning(f"failed to start port forward to service {k8s_name} - {e}")
            raise K8sConnectionError(
                f"failed to start port forward to service {k8s_name} - {e}"
            ) from e

        base_url = f"http://localhost:{port}"

    return base_url, pf


@ray.remote
def run_resource_and_workload_experiment(
    request: MeasurementRequest,
    experiment: Experiment | ParameterizedExperiment,
    state_update_queue: MeasurementQueue,
    actuator_parameters: VLLMPerformanceTestParameters,
    node_selector: dict[str, str],
    env_manager: ActorHandle,
    local_port: int,
) -> None:
    """Runs an experiment on a specific compute resource and inference workload configuration.

    This requires spinning up a vLLM instance with the given compute resources.

    Args:
        request: Measurement request.
        experiment: Definition of experiment.
        state_update_queue: Update queue for reporting progress.
        actuator_parameters: Actuator parameters.
        node_selector: Node selector dictionary.
        env_manager: Environment manager actor handle.
        local_port: Local port to use for port forwarding.
    """

    # This function
    # 1. Performs the measurement represented by MeasurementRequest
    # 2. Updates MeasurementRequest with the results of the measurement and status
    # 3. Puts it in the stateUpdateQueue

    # placeholder for measurements
    measurements = []
    current_port = local_port - 1
    console = ray.get_actor(name="RichConsoleQueue")

    # For every entity
    for entity in request.entities:
        port_forward = None
        definition = None
        started_benchmarking = False
        try:
            values = experiment.propertyValuesFromEntity(entity=entity)

            logger.info(f"Creating K8s environment for {entity.identifier}")

            # Will raise an K8sEnvironmentCreationError if the environment could not be created
            k8s_name, definition = _create_environment(
                values=values,
                actuator=actuator_parameters,
                node_selector=node_selector,
                env_manager=env_manager,
                request_id=request.requestid,
            )

            # Will raise an K8sConnectionError if a port-forward was required
            # but could not be created
            current_port += 1
            base_url, port_forward = _connect_to_vllm_server(
                k8s_name, actuator_parameters, current_port
            )

            logger.info(f"Will use vllm server at {base_url}")

            benchmark_parameters = BenchmarkParameters.model_validate(values)
            # In this case the endpoint does not come through the property values and is generated
            # when creating the vLLM deployment
            benchmark_parameters.endpoint = base_url

            started_benchmarking = True
            console.put.remote(
                message=RichConsoleSpinnerMessage(
                    id=request.requestid,
                    label=f"({request.requestid}) Executing benchmark",
                    state="start",
                )
            )
            logger.info(f"Executing experiment: {experiment.identifier}")
            result: BenchmarkResult
            if experiment.identifier in [
                "test-geospatial-deployment-v1",
                "geospatial-vllm-bench-deployment",
                "test-geospatial-deployment-custom-dataset-v1",
                "geospatial-vllm-bench-deployment-custom-dataset",
                "test-geospatial-endpoint-custom-dataset-v1",
                "geospatial-vllm-bench-endpoint-custom-dataset",
            ]:
                logger.info("Using geospatial benchmark for deployment")
                result = execute_geospatial_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                    dataset=benchmark_parameters.dataset,
                )
            elif experiment.identifier in [
                "test-geospatial-deployment-guidellm-v1",
                "geospatial-guidellm-bench-deployment",
                "test-geospatial-deployment-guidellm-custom-dataset-v1",
                "geospatial-guidellm-bench-deployment-custom-dataset",
            ]:
                logger.info("Using GuideLLM geospatial benchmark for deployment")
                result = execute_guidellm_geospatial_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    dataset=benchmark_parameters.dataset,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                )
            elif experiment.identifier in [
                "test-deployment-guidellm-v1",
                "guidellm-bench-deployment",
            ]:
                logger.info("Using GuideLLM benchmark for deployment")
                result = execute_guidellm_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    number_input_tokens=benchmark_parameters.number_input_tokens,
                    max_output_tokens=benchmark_parameters.max_output_tokens,
                    dataset=benchmark_parameters.dataset,
                    burstiness=benchmark_parameters.burstiness,
                )
            elif experiment.identifier == "test-agentic-tool-calling":
                logger.info("Using vLLM BFCL benchmark for deployment")
                result = execute_tool_calling_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    bfcl_categories=benchmark_parameters.bfcl_categories,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                )
            else:
                logger.info("Using vLLM benchmark for deployment")
                result = execute_vllm_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    number_input_tokens=benchmark_parameters.number_input_tokens,
                    max_output_tokens=benchmark_parameters.max_output_tokens,
                    prefix_repetition_prefix_len=benchmark_parameters.prefix_repetition_prefix_len,
                    prefix_repetition_suffix_len=benchmark_parameters.prefix_repetition_suffix_len,
                    prefix_repetition_num_prefixes=benchmark_parameters.prefix_repetition_num_prefixes,
                    prefix_repetition_output_len=benchmark_parameters.prefix_repetition_output_len,
                    ignore_eos=benchmark_parameters.ignore_eos,
                    burstiness=benchmark_parameters.burstiness,
                    dataset=benchmark_parameters.dataset,
                )

        except (
            K8sEnvironmentCreationError,
            K8sConnectionError,
            UnsupportedThreadpoolConfigurationError,
            InvalidImageStructureError,
            VLLMBenchmarkError,
        ) as error:
            logger.error(f"Error running tests for entity {entity.identifier}: {error}")
            measurements.append(
                create_measurement_result(
                    identifier=entity.identifier,
                    measurements=[],
                    error=str(error),
                    reference=request.experimentReference,
                )
            )
        except Exception as error:
            logger.critical(f"Unexpected error for entity {entity.identifier}: {error}")
            measurements.append(
                create_measurement_result(
                    identifier=entity.identifier,
                    measurements=[],
                    error=f"Unexpected error in experiment execution: {error}",
                    reference=request.experimentReference,
                )
            )
        else:
            measured_values = result.to_observed_property_values(experiment=experiment)
            measurements.append(
                create_measurement_result(
                    identifier=entity.identifier,
                    measurements=measured_values,
                    error=None,
                    reference=request.experimentReference,
                )
            )
        finally:
            if started_benchmarking:
                console.put.remote(
                    message=RichConsoleSpinnerMessage(
                        id=request.requestid,
                        label=f"({request.requestid}) Completed benchmark",
                        state="stop",
                    )
                )
            if port_forward is not None:
                port_forward.kill()
            if definition is not None:
                env_manager.done_using.remote(identifier=k8s_name)

    # For multi entity experiments if ONE entity had ValidResults the status must be SUCCESS
    if len(measurements) > 0:
        request.measurements = measurements
    request.status = compute_measurement_status(measurements=measurements)
    logger.debug(f"request status is {request.status}. pushing to update queue")
    # Push the request to the state updates queue
    state_update_queue.put(request, block=False)


@ray.remote
def run_workload_experiment(
    request: MeasurementRequest,
    experiment: Experiment | ParameterizedExperiment,
    state_update_queue: MeasurementQueue,
    actuator_parameters: VLLMPerformanceTestParameters,
) -> None:
    """Runs an experiment with a specific inference workload configuration on a given endpoint.

    The compute resource associated with the end-point is not known.

    Args:
        request: Measurement request.
        experiment: Definition of experiment.
        state_update_queue: Update queue for reporting progress.
        actuator_parameters: Actuator parameters.
    """

    # This function
    # 1. Performs the measurement represented by MeasurementRequest
    # 2. Updates MeasurementRequest with the results of the measurement and status
    # 3. Puts it in the stateUpdateQueue

    # placeholder for measurements
    measurements = []
    # For every entity
    for entity in request.entities:
        measured_values = []
        error = None
        try:
            values = experiment.propertyValuesFromEntity(entity=entity)
            logger.debug(
                f"Values for entity {entity.identifier} and experiment {experiment.identifier} "
                f"experiment type is {type(experiment)} are {json.dumps(values)}"
            )

            benchmark_parameters = BenchmarkParameters.model_validate(values)

            # Will raise VLLMBenchmarkError if there is a problem
            logger.info(f"Executing experiment: {experiment.identifier}")
            result: BenchmarkResult
            if experiment.identifier in [
                "test-geospatial-endpoint-v1",
                "geospatial-vllm-bench-endpoint",
                "test-geospatial-endpoint-custom-dataset-v1",
                "geospatial-vllm-bench-endpoint-custom-dataset",
            ]:
                logger.info("Using geospatial benchmark for endpoint")
                result = execute_geospatial_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                    dataset=benchmark_parameters.dataset,
                )
            elif experiment.identifier in [
                "test-geospatial-endpoint-guidellm-v1",
                "geospatial-guidellm-bench-endpoint",
                "test-geospatial-endpoint-guidellm-custom-dataset-v1",
                "geospatial-guidellm-bench-endpoint-custom-dataset",
            ]:
                logger.info("Using GuideLLM geospatial benchmark for endpoint")
                result = execute_guidellm_geospatial_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    dataset=benchmark_parameters.dataset,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                )
            elif experiment.identifier in [
                "test-endpoint-guidellm-v1",
                "guidellm-bench-endpoint",
            ]:
                logger.info("Using GuideLLM benchmark for endpoint")
                result = execute_guidellm_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    number_input_tokens=benchmark_parameters.number_input_tokens,
                    max_output_tokens=benchmark_parameters.max_output_tokens,
                    dataset=benchmark_parameters.dataset,
                    burstiness=benchmark_parameters.burstiness,
                )
            elif experiment.identifier == "test-agentic-tool-calling":
                logger.info("Using vLLM BFCL benchmark for endpoint")
                result = execute_tool_calling_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    bfcl_categories=benchmark_parameters.bfcl_categories,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    burstiness=benchmark_parameters.burstiness,
                )
            else:
                logger.info("Using vLLM benchmark for endpoint")
                result = execute_vllm_benchmark(
                    base_url=benchmark_parameters.endpoint,
                    model=benchmark_parameters.model,
                    num_prompts=benchmark_parameters.num_prompts,
                    request_rate=benchmark_parameters.request_rate,
                    max_concurrency=benchmark_parameters.max_concurrency,
                    hf_token=actuator_parameters.hf_token,
                    benchmark_retries=actuator_parameters.benchmark_retries,
                    retries_timeout=actuator_parameters.retries_timeout,
                    number_input_tokens=benchmark_parameters.number_input_tokens,
                    max_output_tokens=benchmark_parameters.max_output_tokens,
                    prefix_repetition_prefix_len=benchmark_parameters.prefix_repetition_prefix_len,
                    prefix_repetition_suffix_len=benchmark_parameters.prefix_repetition_suffix_len,
                    prefix_repetition_num_prefixes=benchmark_parameters.prefix_repetition_num_prefixes,
                    prefix_repetition_output_len=benchmark_parameters.prefix_repetition_output_len,
                    ignore_eos=benchmark_parameters.ignore_eos,
                    burstiness=benchmark_parameters.burstiness,
                    dataset=benchmark_parameters.dataset,
                )
        except VLLMBenchmarkError as e:
            error = f"Encountered benchmark error when testing entity {entity.identifier}: {e}"
            logger.error(error)
        except Exception as e:
            error = f"Unexpected error for entity {entity.identifier}: {e}"
            logger.error(error)
        else:
            measured_values = result.to_observed_property_values(experiment=experiment)
            logger.debug(f"measured values {measured_values}")
        finally:
            measurements.append(
                create_measurement_result(
                    identifier=entity.identifier,
                    measurements=measured_values,
                    error=error,
                    reference=request.experimentReference,
                )
            )

    # For multi entity experiments if ONE entity had ValidResults the status must be SUCCESS
    if len(measurements) > 0:
        request.measurements = measurements
    request.status = compute_measurement_status(measurements=measurements)
    logger.debug(f"request status is {request.status}. pushing to update queue")
    # Push the request to the state updates queue
    state_update_queue.put(request, block=False)
