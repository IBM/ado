# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT


import logging
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import ray
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]
from ado_actuators.vllm_performance.actuator_parameters import (
    VLLMPerformanceTestParameters,
)
from ado_actuators.vllm_performance.env_manager import (
    EnvironmentManager,
)
from ado_actuators.vllm_performance.experiment_executor import (
    run_resource_and_workload_experiment,
    run_workload_experiment,
)

from ado.core.actuatorconfiguration.config import GenericActuatorParameters
from ado.modules.actuators.base import (
    ActuatorBase,
)
from ado.modules.actuators.catalog import ExperimentCatalog
from ado.modules.actuators.errors import MissingConfigurationForExperimentError
from ado.modules.actuators.measurement_queue import MeasurementQueue
from ado.modules.operators.orchestrate import CLEANER_ACTOR
from ado.schema.entity import Entity
from ado.schema.experiment import Experiment
from ado.schema.reference import ExperimentReference
from ado.schema.request import MeasurementRequest
from ado.utilities.environment import extract_package_specs_from_job_env

logger = logging.getLogger(__name__)


def _build_ray_runtime_env_with_extra(benchmark_tool: str) -> dict[str, list[Any]]:
    packages = ["ado-core", "ado-vllm-performance", "ray", "vllm", "guidellm"]
    specs = extract_package_specs_from_job_env(packages)

    # Packages in this dict always use the given extras string, overriding the spec.
    # Packages absent from the dict use the extras found in the spec (or none).
    forced_extras: dict[str, str] = {"ado-vllm-performance": benchmark_tool}

    worker_deps = []
    for pkg in packages:
        if pkg in specs:
            source = specs[pkg]["source"]
            pkg_version = specs[pkg].get("version") or ""
        else:
            try:
                pkg_version = f"=={version(pkg)}"
            except PackageNotFoundError:
                logger.debug(
                    f"Package {pkg!r} not in job env and not installed locally, skipping"
                )
                continue
            source = pkg

        raw_extras = forced_extras.get(pkg) or (
            specs[pkg].get("extras") if pkg in specs else None
        )
        extras = f"[{raw_extras}]" if raw_extras else ""

        worker_deps.append(f"{source}{extras}{pkg_version}")

    return {"uv": worker_deps}


# An Actuator must do three things
# 1. Provide a catalog of Experiments it can execute - the catalog method
# 2. Provide a way to run those experiments asynchronously - the submit method
# 3. Provide the results of the experiments - via the Results Queue
class VLLMPerformanceTest(ActuatorBase):
    """Actuator that runs vLLM performance experiments.

    Args:
        queue: Queue where experiment results are put for consumers
        params: This actuators configuration parameters (Note: Soon this will be a model defined by the Actuator)

    Attributes:
        identifier: The user-facing label of the actuator
        parameters_class: The class of the parameters the actuator accepts
    """

    identifier = "vllm_performance"  # The user-facing label you want this actuator to be called by
    parameters_class = (
        VLLMPerformanceTestParameters  # we tell ado what our parameters class is
    )

    @classmethod
    def catalog(
        cls, actuator_configuration: GenericActuatorParameters | None = None
    ) -> ExperimentCatalog:
        """Returns the Experiments your actuator provides.

        Args:
            actuator_configuration: Optional actuator configuration parameters.

        Returns:
            An ExperimentCatalog containing the experiments loaded from the
            YAML files in the experiments directory.

        Raises:
            ValueError: If an experiment definition file is malformed YAML.
        """

        # Loading experiment definitions for yaml files contained in the `experiments` directory.
        # NOTE: Only files can be placed in the experiments directory,
        #       but each file can contain multiple experiment definitions
        curr_path = Path(__file__)
        exp_dir = curr_path.parent / Path("experiments")
        logger.debug(f"Experiments dir {exp_dir.absolute()}")
        experiments = []
        for exp_file in exp_dir.iterdir():
            if exp_file.is_dir():
                continue

            logger.debug(f"Loading experiments from {exp_file.name}")
            try:
                file_data = exp_file.read_text()
                data = yaml.load(file_data, Loader=SafeLoader)
            except yaml.YAMLError as error:
                error_message = f"File {exp_file.name} is a malformed YAML"
                logger.error(error_message)
                raise ValueError(error_message) from error

            experiments.extend([Experiment.model_validate(data[e]) for e in data])

        return ExperimentCatalog(
            catalogIdentifier=cls.identifier,
            experiments={e: e for e in experiments},
        )

    def __init__(
        self,
        queue: MeasurementQueue,
        params: VLLMPerformanceTestParameters,
    ) -> None:
        # Set logging and the ivar self._stateUpdateQueue and self._parameters
        super().__init__(queue=queue, params=params)
        # Set parameters
        self.actuator_parameters = params
        # çreate environment manager actor
        self.env_manager = None

        if self.actuator_parameters.namespace:
            try:
                self.env_manager = EnvironmentManager.remote(
                    namespace=params.namespace,
                    max_concurrent=params.max_environments,
                    in_cluster=params.in_cluster,
                    verify_ssl=params.verify_ssl,
                    pvc_name=params.pvc_name,
                    pvc_template=params.pvc_template,
                    otlp_traces_endpoint=params.otlp_traces_endpoint,
                    free_environment_ttl=params.free_environment_ttl,
                    gc_force_delete=params.gc_force_delete,
                    gc_force_delete_threshold=params.gc_force_delete_threshold,
                )
            except Exception as error:
                self.log.warning(
                    f"Unable to create kubernetes environment manager due to {error}. "
                    f"Will not be able to execute experiments requiring deploying on K8s"
                )
            else:
                # add to clean up
                try:
                    cleaner_handle = ray.get_actor(
                        name=CLEANER_ACTOR, namespace=queue.ray_namespace()
                    )
                    cleaner_handle.add_to_cleanup.remote(handle=self.env_manager)
                except Exception as e:
                    logger.warning(
                        f"Failed to register custom actors for clean up {e}. Make sure you clean it up"
                    )
        else:
            self.log.warning(
                "No namespace set in acutator configuration - will not be able to create deployments"
            )

        # initialize local port
        self.local_port = 10000

    async def submit(
        self,
        entities: list[Entity],
        experimentReference: ExperimentReference,
        requesterid: str,
        requestIndex: int,
    ) -> list[str]:
        """Runs experimentReference on entities

        The result of running the experiment is expected to be returned asynchronously via the stateUpdateQueue
        as a MeasurementRequest instance

        A DeprecatedExperimentError is raised if the experimentReference points to an experiment that is deprecated.

        Args:
            entities: A list of Entity instances representing the entities to be measured
            experimentReference: An ExperimentReference defining the experiment to run on the entities.
                Expected to come from the actuators catalog.
            requesterid: Unique identifier of the requester of this measurement
            requestIndex: The index of this request i.e. this is the ith request by the requester in the current run

        Returns:
            A list with the ids of the experiments it submitted.
            NOTE: An actuator may not submit all entities in one batch.

        Raises:
            MissingConfigurationForExperimentError: If the experiment requires an actuator configuration that is not present.
        """

        # The following steps MUST be done
        # How they are implemented is up to the developer

        # 1. Create MeasurementRequest(s) instances representing the experiments to be performed
        # 2. Asynchronously launch the experiments -> placing their results in the resultsQueue
        # 3. Return the ids of the MeasurementRequests submit to the caller of this function

        # Here we give an example of creating the MeasurementRequests in this method
        # and executing asynchronously via a remote ray function

        # Create MeasurementRequest(s)
        # You can create one for all entities or one for each entity or any split
        # NOTE: ALL must have same requestIndex - this is used to maintain timeseries of requests
        request = MeasurementRequest(
            operation_id=requesterid,
            requestIndex=requestIndex,
            experimentReference=experimentReference,
            entities=entities,
            requestid=str(uuid.uuid4())[:6],  # Create UID as you like
        )

        # Resolve the experiment from the catalog (validates version, deprecation, and parameterization)
        experiment = self.__class__.catalog().experimentForReference(
            request.experimentReference, resolve=True
        )

        # We make sure the tool required for this experiments gets installed in the Ray worker python environment
        # unless developer_mode is enabled
        if self.actuator_parameters.developer_mode:
            ray_options = {}
            logger.info(
                f"Experiment ({experiment.identifier}) - Developer mode enabled, skipping experiment dependencies installation"
            )
        else:
            experiment_id_lower = experiment.identifier.lower()
            required_tool = "guidellm" if "guidellm" in experiment_id_lower else "vllm"

            # Build runtime environment that inherits job packages and adds experiment tool
            experiment_ray_env = _build_ray_runtime_env_with_extra(required_tool)
            ray_options = {"runtime_env": experiment_ray_env}
            logger.debug(
                f"Experiment ({experiment.identifier}) - Ray task environment: {experiment_ray_env}"
            )

        if experiment.identifier in [
            "test-deployment-v1",
            "vllm-bench-deployment",
            "test-deployment-guidellm-v1",
            "guidellm-bench-deployment",
            "test-geospatial-deployment-v1",
            "geospatial-vllm-bench-deployment",
            "test-geospatial-deployment-custom-dataset-v1",
            "geospatial-vllm-bench-deployment-custom-dataset",
            "test-geospatial-deployment-guidellm-v1",
            "geospatial-guidellm-bench-deployment",
            "test-geospatial-deployment-guidellm-custom-dataset-v1",
            "geospatial-guidellm-bench-deployment-custom-dataset",
            "test-agentic-tool-calling",
        ]:
            if not self.env_manager:
                raise MissingConfigurationForExperimentError(
                    f"Actuator configuration did not contain sufficient information for a kubernetes environment manager to be created. "
                    f"Experiment {experiment} requires a kubernetes environment manager to be executable."
                )

            # Execute experiment
            # Note: Here the experiment instance is just passed for convenience since we retrieved it above
            run_resource_and_workload_experiment.options(**ray_options).remote(
                request=request,
                experiment=experiment,
                state_update_queue=self._stateUpdateQueue,
                actuator_parameters=self.actuator_parameters,
                node_selector=self.actuator_parameters.node_selector,
                env_manager=self.env_manager,
                local_port=self.local_port,
            )
            self.local_port += len(request.entities)
        else:
            run_workload_experiment.options(**ray_options).remote(
                request=request,
                experiment=experiment,
                state_update_queue=self._stateUpdateQueue,
                actuator_parameters=self.actuator_parameters,
            )

        return [request.requestid]
