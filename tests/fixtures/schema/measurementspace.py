# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT


import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

import ado.schema
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.samplestore.sql import SQLSampleStore
from ado.modules.actuators.catalog import ExperimentCatalog
from ado.modules.actuators.registry import ActuatorRegistry
from ado.schema.experiment import Experiment, ParameterizedExperiment
from ado.schema.measurementspace import (
    MeasurementSpace,
    MeasurementSpaceConfiguration,
)
from ado.schema.reference import ExperimentReference


def measurement_space_from_experiments(
    *experiments: Experiment,
) -> MeasurementSpace:
    """Build a measurement space containing experiments.

    Args:
        *experiments: Experiments in the space.

    Returns:
        A measurement space for those experiments.
    """

    return MeasurementSpace(
        configuration=MeasurementSpaceConfiguration(experiments=list(experiments))
    )


@pytest.fixture
def measurement_space_direct(
    measurement_space_configuration: list[ExperimentReference],
    experiment_catalogs: list[ExperimentCatalog],
) -> MeasurementSpace:
    selectedExperiments = measurement_space_configuration

    space = MeasurementSpace.measurementSpaceFromSelection(
        selectedExperiments, experiment_catalogs
    )

    assert (
        space.experimentForReference(
            reference=ExperimentReference(
                experimentIdentifier="transformer-toxicity-inference-experiment",
                actuatorIdentifier="replay",
            )
        )
        is not None
    )

    return space


@pytest.fixture
def measurement_space_from_discovery_configuration(
    pfas_sample_store: SQLSampleStore,
    pfas_space_configuration_str: str,
) -> MeasurementSpace:

    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(pfas_space_configuration_str, Loader=SafeLoader)
    )
    space_configuration.sampleStoreIdentifier = pfas_sample_store.identifier

    assert space_configuration.experiments is not None

    measurementspace = MeasurementSpace.measurementSpaceFromSelection(
        selectedExperiments=space_configuration.experiments,
        experimentCatalogs=[pfas_sample_store.experimentCatalog()],
    )

    catalog = ActuatorRegistry.globalRegistry().catalogForActuatorIdentifier("replay")
    for exp in measurementspace.experiments:
        if (
            exp.actuatorIdentifier == "replay"
            and catalog.experimentForReference(exp.reference) is None
        ):
            catalog.addExperiment(exp)

    assert (
        measurementspace.experimentForReference(
            reference=ExperimentReference(
                experimentIdentifier="transformer-toxicity-inference-experiment",
                actuatorIdentifier="replay",
            )
        )
        is not None
    )

    return measurementspace


@pytest.fixture(params=["direct-mspace", "disconf-mspace"])
def measurement_space(
    request: pytest.FixtureRequest,
    measurement_space_from_discovery_configuration: MeasurementSpace,
    measurement_space_direct: MeasurementSpace,
) -> MeasurementSpace:
    d = {
        "direct-mspace": measurement_space_direct,
        "disconf-mspace": measurement_space_from_discovery_configuration,
    }

    return d[request.param]


@pytest.fixture(scope="module")
def parameterized_selectors(
    parameterized_experiments: list[ParameterizedExperiment],
    global_registry: ActuatorRegistry,
) -> list[ExperimentReference]:

    return [
        ado.schema.measurementspace.ExperimentReference(
            experimentIdentifier=e.identifier,
            actuatorIdentifier=e.actuatorIdentifier,
            parameterization=e.parameterization,
        )
        for e in parameterized_experiments
    ]


@pytest.fixture
def measurement_space_configuration(
    measurement_space_configuration_smiles_yaml: dict[str, str],
) -> list[ExperimentReference]:
    return [
        ExperimentReference(**e) for e in measurement_space_configuration_smiles_yaml
    ]


@pytest.fixture
def measurement_space_configuration_smiles_yaml() -> dict[str, str]:
    y = """
      - experimentIdentifier: 'transformer-toxicity-inference-experiment'
        actuatorIdentifier: 'replay'
    """

    return yaml.load(y, Loader=SafeLoader)


@pytest.fixture
def measurement_space_from_multiple_parameterized_experiments(
    parameterized_experiments: list[ParameterizedExperiment],
    global_registry: ActuatorRegistry,
) -> MeasurementSpace:
    """A MeasurementSpace created from multiple parameterized experiments.

    Args:
        parameterized_experiments: Parameterized experiments to use.
        global_registry: Actuator registry used to resolve experiments.

    Returns:
        The created measurement space.
    """

    return MeasurementSpace(
        configuration=MeasurementSpaceConfiguration(
            experiments=parameterized_experiments
        )
    )


@pytest.fixture
def measurement_space_from_single_parameterized_experiment(
    parameterized_experiment: ParameterizedExperiment, global_registry: ActuatorRegistry
) -> MeasurementSpace:
    """A MeasurementSpace created from a single parameterized experiment.

    Args:
        parameterized_experiment: Parameterized experiment to use.
        global_registry: Actuator registry used to resolve experiments.

    Returns:
        The created measurement space.
    """

    return MeasurementSpace(
        configuration=MeasurementSpaceConfiguration(
            experiments=[parameterized_experiment]
        )
    )
