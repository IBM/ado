# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import datetime as dt
import pathlib
import re
from collections.abc import Callable

import pydantic
import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

import ado.core
from ado.core import DiscoverySpaceResource
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.discoveryspace.space import (
    DiscoverySpace,
    SpaceInconsistencyError,
)
from ado.core.operation.resource import (
    OperationResource,
    OperationResourceEventEnum,
    OperationResourceStatus,
)
from ado.core.resources import CoreResourceKinds
from ado.core.samplestore.base import ActiveSampleStore
from ado.core.samplestore.config import (
    SampleStoreConfiguration,
    SampleStoreModuleConf,
    SampleStoreSpecification,
)
from ado.metastore.project import ProjectContext
from ado.modules.actuators.catalog import ExperimentCatalog
from ado.modules.actuators.registry import ActuatorRegistry
from ado.schema.entityspace import EntitySpaceRepresentation
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import (
    MeasurementSpace,
    MeasurementSpaceConfiguration,
)
from ado.schema.reference import (
    ExperimentReference,
)


def test_discovery_space(
    pfas_space: DiscoverySpace, pfas_space_configuration: DiscoverySpaceConfiguration
) -> None:
    assert not pfas_space.sample_store.isPassive

    # Since discovery_space was created using a non-builtin sample store we can't
    # compare the DiscoverySpaceConfiguration object returned from the discovery_space
    # with the one used to init it (the sample store was changed during init)

    assert pfas_space.config.entitySpace == pfas_space_configuration.entitySpace

    assert (
        pfas_space.measurementSpace.experimentReferences
        == pfas_space_configuration.experiments
    )


def test_space_describe(pfas_space: DiscoverySpace) -> None:
    from rich.console import Console

    Console().print(pfas_space)

    assert True


def test_discovery_space_with_parameterized_experiments(
    parameterized_references: list[ExperimentReference],
    valid_ado_project_context: ProjectContext,
    global_registry: ActuatorRegistry,
    create_sample_store: Callable[[SampleStoreConfiguration], ActiveSampleStore],
) -> None:

    from ado.core.samplestore.config import (
        SampleStoreConfiguration,
    )

    ms = MeasurementSpace.measurementSpaceFromExperimentReferences(
        experimentReferences=parameterized_references
    )
    sample_store = create_sample_store(
        SampleStoreConfiguration(
            specification=SampleStoreSpecification(
                module=SampleStoreModuleConf(
                    moduleClass="SQLSampleStore",
                    moduleName="ado.core.samplestore.sql",
                ),
            )
        )
    )

    # create a compatible entityspace
    es = ms.compatibleEntitySpace()  # type: EntitySpaceRepresentation

    # Try creating a space
    DiscoverySpace(
        project_context=valid_ado_project_context,
        identifier="test_space",
        sample_store=sample_store,
        entitySpace=es,
        measurementSpace=ms,
    )

    # Test you can't create a space that has both
    # - a custom parameterization for an optional property of an experiment
    # - has moved the optional property of an experiment into the entityspace

    cps = es.constitutiveProperties

    # Add an optional cp to the entity space
    propToAdd = ms.experiments[0].optionalProperties[0]

    # Check this parameter has in fact been parameterized
    assert propToAdd.identifier in [
        v.property.identifier for v in parameterized_references[0].parameterization
    ]

    # Create entityspace
    es = EntitySpaceRepresentation(constitutiveProperties=[*cps, propToAdd])

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Identified an entity space dimension, {propToAdd}, "
            "that also has a custom parameterization in the measurement space. "
            "It is inconsistent for a property to have a custom parameterization in the measurement space "
            "and also be a dimension of the entityspace"
        ),
    ):
        ms.checkEntitySpaceCompatible(es)

    with pytest.raises(SpaceInconsistencyError):
        DiscoverySpace(
            project_context=valid_ado_project_context,
            identifier="test_space",
            sample_store=sample_store,
            entitySpace=es,
            measurementSpace=ms,
        )

    # A space whose dependent experiment has no provider is rejected, naming the problem
    dependent_only = MeasurementSpace.measurementSpaceFromExperimentReferences(
        experimentReferences=[parameterized_references[2]]
    )
    with pytest.raises(
        SpaceInconsistencyError,
        match=rf"Experiment {parameterized_references[2].experimentIdentifier} depends on "
        rf"{parameterized_references[0].experimentIdentifier} but no parameterization",
    ):
        DiscoverySpace(
            project_context=valid_ado_project_context,
            identifier="test_space",
            sample_store=sample_store,
            entitySpace=dependent_only.compatibleEntitySpace(),
            measurementSpace=dependent_only,
        )


# TODO: This test require explicit entity-space and matching source
# Currently we have an explicit space and a non-matching source of molecule data
# def test_matching_source_entities(discovery_space: ado.model.space.DiscoverySpace):
#
#     table = discovery_space.matchingEntitiesTable()
#     assert len(discovery_space.matchingEntities()) == 101
#     assert table.size != 0
#     assert "identifier" in table.columns
@pytest.mark.xfail
def test_discoveryspace_with_replay_actuator_and_references_rich_print(
    discovery_space_resource: DiscoverySpaceResource,
) -> None:

    ### This is expected to fail
    # - One experiment uses "replay" actuator which means it is external and defined by a samplestore
    # - The experiment is given in the discoveryspace resource config via a reference (instead of as a full Experiment)
    # Because of the second the pretty goes to the registry to get the experiment definition
    # Because of the first tbere is no definition (the discoveryspace resource does not cause the samplestore to loaded - this requires creating the space)
    # I'm not sure if there is a way to solve this

    from rich.console import Console

    assert hasattr(discovery_space_resource, "__rich__")
    Console().print(discovery_space_resource)


def test_discoveryspace_with_normal_actuator_rich_print(
    discovery_space_resource_no_replay: DiscoverySpaceResource,
) -> None:

    from rich.console import Console

    assert hasattr(discovery_space_resource_no_replay, "__rich__")
    Console().print(discovery_space_resource_no_replay)


def test_discovery_space_resource(
    discovery_space_resource: DiscoverySpaceResource,
) -> None:

    assert discovery_space_resource.identifier is not None
    assert discovery_space_resource.identifier == "test_space"

    assert (
        discovery_space_resource.kind
        == ado.core.resources.CoreResourceKinds.DISCOVERYSPACE
    )

    assert discovery_space_resource.created < dt.datetime.now(dt.UTC)
    assert isinstance(discovery_space_resource.metadata, dict)
    assert discovery_space_resource.config is not None
    assert isinstance(discovery_space_resource.config, DiscoverySpaceConfiguration)
    assert discovery_space_resource.config.sampleStoreIdentifier is not None
    assert len(discovery_space_resource.status) == 1


def test_discovery_space_config_file_valid(
    valid_discovery_space_config_file: str,
    global_registry: ActuatorRegistry,
) -> None:
    """Example space files validate and their custom experiments resolve.

    Args:
        valid_discovery_space_config_file: Path to an example space YAML file.
        global_registry: The actuator registry used to resolve experiments.
    """
    import pathlib

    valid_discovery_space_config_file = pathlib.Path(valid_discovery_space_config_file)
    configuration = (
        ado.core.discoveryspace.config.DiscoverySpaceConfiguration.model_validate(
            yaml.load(valid_discovery_space_config_file.read_text(), Loader=SafeLoader)
        )
    )

    for reference in configuration.convert_experiments_to_reference_list().experiments:
        if reference.actuatorIdentifier == "custom_experiments":
            global_registry.experimentForReference(reference)


def test_discovery_space_config_experiment_field_conversion_parameterized(
    measurement_space_from_multiple_parameterized_experiments: MeasurementSpace,
    global_registry: ActuatorRegistry,
) -> None:

    es = measurement_space_from_multiple_parameterized_experiments.compatibleEntitySpace()
    ds_config = DiscoverySpaceConfiguration(
        entitySpace=es.constitutiveProperties,
        experiments=measurement_space_from_multiple_parameterized_experiments.experimentReferences,
        sampleStoreIdentifier="does-not-matter",
    )

    assert not isinstance(ds_config.experiments, MeasurementSpaceConfiguration), (
        "Expected the discovery space configuration fixtures experiment field to be a list of experiment references"
    )
    config_copy = ds_config.convert_experiments_to_measurement_space_config()
    assert isinstance(config_copy.experiments, MeasurementSpaceConfiguration), (
        "Expected the experiment field of the copy of the discovery space configuration to be a MeasurementSpaceConfiguration"
    )

    assert (
        config_copy == config_copy.convert_experiments_to_measurement_space_config()
    ), "Expected converting a config to config would do nothing"

    assert (
        ds_config.experiments
        == config_copy.convert_experiments_to_reference_list().experiments
    ), (
        "Expected the experiment reference list after converting the measurement space configuration"
        " version back would match the original reference list"
    )

    assert config_copy.convert_experiments_to_reference_list() == ds_config


def test_discovery_space_config_experiment_field_conversion(
    measurement_space_from_discovery_configuration: MeasurementSpace,
    global_registry: ActuatorRegistry,
) -> None:
    ms = measurement_space_from_discovery_configuration
    es = ms.compatibleEntitySpace()

    ds_config = DiscoverySpaceConfiguration(
        entitySpace=es.constitutiveProperties,
        experiments=ms.experimentReferences,
        sampleStoreIdentifier="does-not-matter",
    )

    assert not isinstance(ds_config.experiments, MeasurementSpaceConfiguration), (
        "Expected the discovery space configuration fixtures experiment field to be a list of experiment references"
    )
    config_copy = ds_config.convert_experiments_to_measurement_space_config()
    assert isinstance(config_copy.experiments, MeasurementSpaceConfiguration), (
        "Expected the experiment field of the copy of the discovery space configuration to be a MeasurementSpaceConfiguration"
    )

    assert (
        config_copy == config_copy.convert_experiments_to_measurement_space_config()
    ), "Expected converting a config to config would do nothing"

    assert (
        ds_config.experiments
        == config_copy.convert_experiments_to_reference_list().experiments
    ), (
        "Expected the experiment reference list after converting the measurement space configuration"
        " version back would match the original reference list"
    )

    assert config_copy.convert_experiments_to_reference_list() == ds_config


def test_convert_experiments_to_reference_list_preserves_version() -> None:
    """Stored experiment version is included when exporting reference list."""
    from ado.schema.experiment import Experiment
    from ado.schema.measurementspace import MeasurementSpaceConfiguration
    from ado.schema.property import AbstractPropertyDescriptor

    experiment = Experiment(
        actuatorIdentifier="test",
        identifier="versioned_exp",
        targetProperties=[AbstractPropertyDescriptor(identifier="output")],
        version="1.0.0",
    )
    config = DiscoverySpaceConfiguration(
        sampleStoreIdentifier="default",
        experiments=MeasurementSpaceConfiguration(experiments=[experiment]),
    )
    refs = config.convert_experiments_to_reference_list().experiments
    assert len(refs) == 1
    assert refs[0].experimentVersion == "1.0.0"
    assert refs[0].experimentIdentifier == "versioned_exp"


def test_convert_experiments_to_measurement_space_config_version_mismatch(
    test_actuator_catalog: ExperimentCatalog,
    global_registry: ActuatorRegistry,
) -> None:
    """convert_experiments_to_measurement_space_config fails on FQ version mismatch.

    Args:
        test_actuator_catalog: Experiment catalog fixture with the test actuator registered.
        global_registry: Global actuator registry fixture.
    """
    import warnings

    from ado.modules.actuators.errors import ExperimentVersionMismatchError
    from ado.schema.experiment import Experiment
    from ado.schema.property import AbstractPropertyDescriptor
    from ado.schema.reference import ExperimentReference

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        test_actuator_catalog.addExperiment(
            Experiment(
                actuatorIdentifier="test",
                identifier="fq_config_exp",
                targetProperties=[AbstractPropertyDescriptor(identifier="output")],
                version="1.0.0",
            )
        )
    config = DiscoverySpaceConfiguration(
        sampleStoreIdentifier="default",
        experiments=[
            ExperimentReference(
                experimentIdentifier="fq_config_exp",
                actuatorIdentifier="test",
                experimentVersion="1.1.0",
            )
        ],
    )
    with pytest.raises(ExperimentVersionMismatchError):
        config.convert_experiments_to_measurement_space_config()


def test_from_configuration_load_experiment_catalog_false_does_not_reregister(
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_space: DiscoverySpace,
) -> None:
    """Read-only reloads must resolve experiments without global re-registration.

    Re-loading a space for stats must not call ``updateCatalogs`` again.

    Args:
        valid_ado_project_context: Project context fixture.
        ml_multi_cloud_space: ML multi-cloud discovery space fixture.
    """
    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(
            pathlib.Path(
                "examples/ml-multi-cloud/ml_multicloud_space.yaml"
            ).read_text(),
            Loader=SafeLoader,
        )
    )
    space_configuration.sampleStoreIdentifier = (
        ml_multi_cloud_space.sample_store.identifier
    )

    reloaded_space = DiscoverySpace.from_configuration(
        conf=space_configuration,
        project_context=valid_ado_project_context,
        identifier=ml_multi_cloud_space.uri,
        sample_store=ml_multi_cloud_space.sample_store,
        load_experiment_catalog=False,
    )

    assert reloaded_space.measurementSpace.experiments
    assert (
        reloaded_space.measurementSpace.experiments[0].identifier
        == "benchmark_performance"
    )


def test_stored_space_keeps_only_user_constraints(
    valid_ado_project_context: ProjectContext,
    ml_multi_cloud_sample_store: ActiveSampleStore,
    create_space: Callable[[DiscoverySpaceConfiguration, str], DiscoverySpace],
    constrained_space_configuration: DiscoverySpaceConfiguration,
) -> None:
    """A stored and reloaded space holds the user constraints but not the experiment constraints.

    Args:
        valid_ado_project_context: Project context used to reload the stored space.
        ml_multi_cloud_sample_store: Sample store the space is created against.
        create_space: Creates a discovery space from a configuration and a sample
            store identifier.
        constrained_space_configuration: Space configuration with one user constraint.
    """
    space = create_space(
        constrained_space_configuration, ml_multi_cloud_sample_store.identifier
    )

    reloaded_space = DiscoverySpace.from_stored_configuration(
        project_context=valid_ado_project_context, space_identifier=space.uri
    )

    assert (
        reloaded_space.config.constraints == constrained_space_configuration.constraints
    )


def test_effective_constraints_include_experiment_constraints(
    ml_multi_cloud_sample_store: ActiveSampleStore,
    create_space: Callable[[DiscoverySpaceConfiguration, str], DiscoverySpace],
    constrained_space_configuration: DiscoverySpaceConfiguration,
    constrained_parameterizable_experiment: Experiment,
) -> None:
    """effective_constraints lists the user constraints then each experiment's constraints.

    Args:
        ml_multi_cloud_sample_store: Sample store the space is created against.
        create_space: Creates a discovery space from a configuration and a sample
            store identifier.
        constrained_space_configuration: Space configuration with one user constraint.
        constrained_parameterizable_experiment: Experiment whose constraint appears
            in the effective list.
    """
    space = create_space(
        constrained_space_configuration, ml_multi_cloud_sample_store.identifier
    )

    assert space.effective_constraints == [
        ("entitySpace", constrained_space_configuration.constraints[0]),
        (
            str(constrained_parameterizable_experiment),
            constrained_parameterizable_experiment.constraints[0],
        ),
    ]


def test_space_resource_rich_print_includes_constraints(
    constrained_space_configuration: DiscoverySpaceConfiguration,
) -> None:
    """Describe output for a space shows both user and experiment constraints.

    Args:
        constrained_space_configuration: Space configuration with a user constraint
            and a constrained experiment.
    """
    from rich.console import Console

    console = Console(width=200)
    with console.capture() as capture:
        console.print(DiscoverySpaceResource(config=constrained_space_configuration))

    output = capture.get()
    assert "req2_at_least_req3" in output
    assert "x_needs_non_negative_opt2" in output


@pytest.mark.parametrize("section", [None, "entitySpace", "experiments"])
def test_space_resource_rich_print_optional_sections(
    constrained_space_configuration: DiscoverySpaceConfiguration,
    section: str | None,
) -> None:
    """Describe only the parts supplied in a partial space configuration.

    Args:
        constrained_space_configuration: Source of a valid entity or measurement space.
        section: The one optional section to keep, or None for a sample store alone.
    """
    from rich.console import Console

    config = {"sampleStoreIdentifier": "my-store"}
    if section is not None:
        config.update(constrained_space_configuration.model_dump(include={section}))
    space = DiscoverySpaceResource(
        config=DiscoverySpaceConfiguration.model_validate(config)
    )
    console = Console(width=200)
    with console.capture() as capture:
        console.print(space)

    output = capture.get()
    assert space.identifier in output
    assert "my-store" in output
    assert ("Entity Space:" in output) == (section == "entitySpace")
    assert ("Measurement Space:" in output) == (section == "experiments")


def test_sampled_entities(ml_multi_cloud_space: DiscoverySpace) -> None:

    assert (len(ml_multi_cloud_space.sampledEntities())) == 0


def test_measured_entities_table(ml_multi_cloud_space: DiscoverySpace) -> None:

    assert ml_multi_cloud_space.measuredEntitiesTable().shape[0] == 0


def test_matching_entities(ml_multi_cloud_space: DiscoverySpace) -> None:

    assert (len(ml_multi_cloud_space.matchingEntities())) == 42


def test_matching_entities_table(ml_multi_cloud_space: DiscoverySpace) -> None:

    assert ml_multi_cloud_space.matchingEntitiesTable().shape[0] == 42


def test_missing_entities_table(ml_multi_cloud_space: DiscoverySpace) -> None:

    assert ml_multi_cloud_space.matchingEntitiesTable().shape[0] == 42


def test_matching_entities_table_virtual_property_with_multiple_values(
    ml_multi_cloud_space: DiscoverySpace,
) -> None:
    """Virtual property identifiers produce aggregated columns with scalar values for multi-valued properties.

    Args:
        ml_multi_cloud_space: ML multi-cloud discovery space fixture.
    """
    import numpy as np

    from ado.schema.virtual_property import PropertyAggregationMethodEnum

    virtual_id = f"wallClockRuntime-{PropertyAggregationMethodEnum.mean.value}"

    df_with_vp = ml_multi_cloud_space.matchingEntitiesTable(
        property_type="target",
        virtualPropertyIdentifiers=[virtual_id],
    )

    assert df_with_vp.shape[0] == 42
    assert virtual_id in df_with_vp.columns
    # Aggregated values should be scalar (not lists or None)
    assert df_with_vp[virtual_id].dropna().apply(lambda x: np.isscalar(x)).all()


def test_matching_entities_table_experiment_references_filter_known(
    ml_multi_cloud_space: DiscoverySpace,
) -> None:
    """experimentReferences matching the data returns the same rows as no filter.

    Args:
        ml_multi_cloud_space: ML multi-cloud discovery space fixture.
    """
    ref = ExperimentReference(
        actuatorIdentifier="replay",
        experimentIdentifier="benchmark_performance",
    )
    df_filtered = ml_multi_cloud_space.matchingEntitiesTable(experimentReferences=[ref])
    df_unfiltered = ml_multi_cloud_space.matchingEntitiesTable()
    assert df_filtered.shape[0] == df_unfiltered.shape[0]


def test_matching_entities_table_experiment_references_filter_no_match(
    ml_multi_cloud_space: DiscoverySpace,
) -> None:
    """experimentReferences that match no entity return an empty DataFrame.

    Args:
        ml_multi_cloud_space: ML multi-cloud discovery space fixture.
    """
    ref = ExperimentReference(
        actuatorIdentifier="no_such_actuator",
        experimentIdentifier="no_such_experiment",
    )
    df = ml_multi_cloud_space.matchingEntitiesTable(experimentReferences=[ref])
    assert df.empty


def test_matching_entities_table_experiment_references_filter_or_semantics(
    ml_multi_cloud_space: DiscoverySpace,
) -> None:
    """A list with one matching and one non-matching reference returns the same rows as the matching one alone.

    Args:
        ml_multi_cloud_space: ML multi-cloud discovery space fixture.
    """
    known = ExperimentReference(
        actuatorIdentifier="replay",
        experimentIdentifier="benchmark_performance",
    )
    unknown = ExperimentReference(
        actuatorIdentifier="no_such_actuator",
        experimentIdentifier="no_such_experiment",
    )
    df_one = ml_multi_cloud_space.matchingEntitiesTable(experimentReferences=[known])
    df_two = ml_multi_cloud_space.matchingEntitiesTable(
        experimentReferences=[known, unknown]
    )
    assert df_one.shape[0] == df_two.shape[0]


def _operation_lifecycle_statuses(
    operation: OperationResource,
) -> list[OperationResourceStatus]:
    return [
        status
        for status in operation.status
        if status.event in OperationResourceEventEnum
    ]


def test_operation_context_success_lifecycle(pfas_space: DiscoverySpace) -> None:
    """operation_context registers the operation and records STARTED then FINISHED/SUCCESS.

    Args:
        pfas_space: PFAS discovery space fixture.
    """
    from ado.core.discoveryspace.space import (
        SCRIPT_OPERATION_EXECUTION_LABEL,
        SCRIPT_OPERATION_LABEL_KEY,
    )
    from ado.core.operation.config import (
        DiscoveryOperationEnum,
        ScriptOperatorConf,
    )
    from ado.core.operation.resource import (
        OperationExitStateEnum,
        OperationResource,
        OperationResourceEventEnum,
    )

    with pfas_space.operation_context(
        name="test-script",
        description="Script operation for testing",
        metadata={"labels": {"source": "test"}},
    ) as operation_id:
        assert operation_id.startswith("operation-script-test-script-")
        assert operation_id in pfas_space._verified_operation_ids

    operation = pfas_space.metadataStore.getResource(
        identifier=operation_id,
        kind=CoreResourceKinds.OPERATION,
    )
    assert isinstance(operation, OperationResource)
    assert operation_id in pfas_space.operations
    assert isinstance(operation.config.operation.module, ScriptOperatorConf)
    assert (
        operation.config.operation.module.operationType
        == DiscoveryOperationEnum.EXPLORE
    )
    assert operation.operationType == DiscoveryOperationEnum.EXPLORE
    assert operation.config.metadata.description == "Script operation for testing"
    assert operation.config.metadata.labels == {
        SCRIPT_OPERATION_LABEL_KEY: SCRIPT_OPERATION_EXECUTION_LABEL,
        "source": "test",
    }
    assert operation.provenance.ado is not None
    assert operation.provenance.ado.distributionName == "ado-core"
    assert operation.provenance.operators == {}

    lifecycle_statuses = _operation_lifecycle_statuses(operation)
    assert lifecycle_statuses[0].event == OperationResourceEventEnum.STARTED
    assert lifecycle_statuses[-1].event == OperationResourceEventEnum.FINISHED
    assert lifecycle_statuses[-1].exit_state == OperationExitStateEnum.SUCCESS


def test_operation_context_with_optional_provenance(pfas_space: DiscoverySpace) -> None:
    """operation_context stores optional script package provenance under operators.

    Args:
        pfas_space: PFAS discovery space fixture.
    """
    from importlib.metadata import version

    from ado.core.metadata import PackageProvenance
    from ado.core.operation.resource import OperationResource

    script_provenance = PackageProvenance(
        distributionName="ado-core",
        distributionVersion=version("ado-core"),
    )

    with pfas_space.operation_context(
        name="provenance-script",
        provenance=script_provenance,
    ) as operation_id:
        assert operation_id.startswith("operation-script-provenance-script-")

    operation = pfas_space.metadataStore.getResource(
        identifier=operation_id,
        kind=CoreResourceKinds.OPERATION,
    )
    assert isinstance(operation, OperationResource)
    assert operation.provenance.ado is not None
    assert operation.provenance.operators == {
        "script-provenance-script-0.1.0": script_provenance,
    }


def test_discovery_space_resource_has_ado_before_persist(
    pfas_space: DiscoverySpace,
) -> None:
    """DiscoverySpace.resource includes ado provenance before metastore persist.

    Args:
        pfas_space: PFAS discovery space fixture.
    """
    assert pfas_space.resource.provenance.ado is not None
    assert pfas_space.resource.provenance.ado.distributionName == "ado-core"


def test_operation_context_failure_lifecycle(pfas_space: DiscoverySpace) -> None:
    """operation_context records FINISHED/FAIL when the wrapped block raises.

    Args:
        pfas_space: PFAS discovery space fixture.
    """  # noqa: DOC501, DOC503
    from ado.core.operation.resource import (
        OperationExitStateEnum,
        OperationResource,
        OperationResourceEventEnum,
    )

    failure_message = "Simulated script failure during operation_context lifecycle"

    with (
        pytest.raises(RuntimeError, match=re.escape(failure_message)),
        pfas_space.operation_context(name="failing-script") as operation_id,
    ):
        raise RuntimeError(failure_message)

    operation = pfas_space.metadataStore.getResource(
        identifier=operation_id,
        kind=CoreResourceKinds.OPERATION,
    )
    assert isinstance(operation, OperationResource)

    lifecycle_statuses = _operation_lifecycle_statuses(operation)
    assert lifecycle_statuses[0].event == OperationResourceEventEnum.STARTED
    assert lifecycle_statuses[-1].event == OperationResourceEventEnum.FINISHED
    assert lifecycle_statuses[-1].exit_state == OperationExitStateEnum.FAIL


def test_discovery_space_resource_wrong_kind_raises_validation_error(
    discovery_space_resource: DiscoverySpaceResource,
) -> None:
    """DiscoverySpaceResource rejects a kind value other than DISCOVERYSPACE.

    Args:
        discovery_space_resource: Discovery space resource whose serialised form is given an invalid kind.
    """
    data = discovery_space_resource.model_dump()
    data["kind"] = CoreResourceKinds.OPERATION
    with pytest.raises(pydantic.ValidationError):
        DiscoverySpaceResource.model_validate(data)
