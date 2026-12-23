# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import datetime as dt
from collections.abc import Callable
from typing import Any

import pytest

import ado.core
import ado.utilities
import ado.utilities.location
from ado.core import SampleStoreResource
from ado.core.samplestore.base import SampleStore
from ado.core.samplestore.config import (
    SampleStoreConfiguration,
    SampleStoreModuleConf,
    SampleStoreReference,
    SampleStoreSpecification,
)
from ado.core.samplestore.csv import (
    CSVSampleStore,
    CSVSampleStoreDescription,
)
from ado.core.samplestore.sql import SQLSampleStore
from ado.schema.entity import Entity
from ado.schema.observed_property import ObservedProperty
from ado.schema.property import (
    AbstractPropertyDescriptor,
    ConstitutivePropertyDescriptor,
    Property,
)
from ado.schema.property_value import (
    ConstitutivePropertyValue,
    ValueTypeEnum,
)
from ado.schema.reference import ExperimentReference
from ado.schema.result import MeasurementResult, MeasurementResultStateEnum
from ado.utilities.location import FilePathLocation, SQLStoreConfiguration
from tests.conftest import requires_sqlite_3_38


def test_state_identifier(
    csv_sample_store: CSVSampleStore,
    csv_sample_store_identifier: str,
) -> None:
    """Check the csv sample store id is what is expected

    Args:
        csv_sample_store: CSV sample store fixture.
        csv_sample_store_identifier: Expected identifier of the CSV sample store.
    """

    assert csv_sample_store.identifier == csv_sample_store_identifier


def test_csv_sample_store_experiments(
    csv_sample_store: CSVSampleStore,
) -> None:
    """Check the experiments created in the state are what is expected

    Args:
        csv_sample_store: CSV sample store fixture.
    """

    catalog = csv_sample_store.experimentCatalog()
    assert len(catalog.experiments) == 1
    test_experiment = catalog.experiments[0]

    assert test_experiment.identifier == "molgx-toxicity-inference-experiment"
    expected_properties = ["pka", "logws", "biodegradation halflife", "ld50"]

    properties = [t.identifier for t in test_experiment.targetProperties]
    for p in properties:
        assert p in expected_properties


def test_csv_sample_store_entities(
    csv_sample_store: CSVSampleStore,
) -> None:
    """Tests if the first and last entities are what is expected

    Args:
        csv_sample_store: CSV sample store fixture.
    """

    assert (
        csv_sample_store.get_entities(require_measurements=True)[0].identifier
        == "[O-]SC1=C([O-])OCCC1"
    )
    assert (
        csv_sample_store.get_entities(require_measurements=True)[-1].identifier
        == "O=S(=O)([O-])c1ccc([O-])c(O)c1"
    )


def test_csv_sample_store_config(
    csv_sample_store: CSVSampleStore,
    csv_sample_store_parameters: tuple[
        dict[str, str],
        dict[str, str | list[str] | list[dict[str, str | dict[str, str]]]],
    ],
) -> None:
    location, parameters = csv_sample_store_parameters

    assert csv_sample_store.config == CSVSampleStoreDescription.model_validate(
        parameters
    )

    assert (
        csv_sample_store.location
        == ado.utilities.location.FilePathLocation.model_validate(location)
    )


def test_csv_sample_store_description(
    csv_sample_store_parameters: tuple[
        dict[str, str],
        dict[str, str | list[str] | list[dict[str, str | dict[str, str]]]],
    ],
) -> None:
    _location, params = csv_sample_store_parameters
    desc = CSVSampleStoreDescription.model_validate(params)

    catalog = desc.catalog
    assert len(catalog.experiments) == 1
    assert catalog.experimentForReference(
        ExperimentReference(
            experimentIdentifier="molgx-toxicity-inference-experiment",
            actuatorIdentifier="replay",
        )
    )
    assert [op.targetProperty.identifier for op in desc.observedProperties] == [
        "pka",
        "logws",
        "biodegradation halflife",
        "ld50",
    ]
    assert sorted(desc.source_observed_property_identifiers) == sorted(
        [
            "Real_pKa (-0.83, 10.58)",
            "Real_LogWS (-6.19, 1.13)",
            "Real_BioDeg (0.47, 2.66)",
            "Real_LD50 (3.9, 7543.0)",
        ]
    )


def test_sample_store_resource(sample_store_resource: SampleStoreResource) -> None:
    assert sample_store_resource.identifier is not None
    assert sample_store_resource.identifier == "test_source"

    assert (
        sample_store_resource.kind == ado.core.resources.CoreResourceKinds.SAMPLESTORE
    )

    assert sample_store_resource.created < dt.datetime.now(dt.UTC)
    assert isinstance(sample_store_resource.metadata, dict)
    assert sample_store_resource.config is not None
    assert isinstance(sample_store_resource.config, SampleStoreConfiguration)
    assert sample_store_resource.config.specification.module is not None
    assert sample_store_resource.config.specification.parameters is not None
    assert len(sample_store_resource.status) == 1

    assert sample_store_resource.config.specification is not None
    assert sample_store_resource.config.specification is not None

    # Note: the resource location is optional in a SampleStoreSpecification to allow it to be set by external
    raw = sample_store_resource.model_dump()
    m = SampleStoreResource.model_validate(raw)

    if sample_store_resource.config.specification.storageLocation is not None:
        assert m.config.specification.storageLocation is not None
    else:
        # Test setting a storageLocation, dumping, and loading
        sample_store_resource.config.specification.storageLocation = (
            ado.utilities.location.SQLStoreConfiguration(
                scheme="mysql+pymysql",
                host="localhost",
                port=3306,
                database="test",
                user="admin",
                password="password",
            )
        )
        raw = sample_store_resource.model_dump()
        m = SampleStoreResource.model_validate(raw)
        assert m.config.specification.storageLocation is not None


@pytest.fixture
def csv_sample_store_from_reference(
    csv_sample_store_reference: SampleStoreReference,
) -> ado.core.samplestore.csv.CSVSampleStore:
    return SampleStore.from_reference(reference=csv_sample_store_reference)


def test_csv_sample_store_from_reference(
    csv_sample_store_from_reference: CSVSampleStore,
    csv_sample_store_reference: SampleStoreReference,
) -> None:
    """Test creating a single sample store based on a description

    Args:
        csv_sample_store_from_reference: CSV sample store fixture created from a sample store reference.
        csv_sample_store_reference: Sample store reference fixture pointing to a CSV sample store.
    """

    assert (
        csv_sample_store_from_reference.sourceDescription.generatorIdentifier
        == csv_sample_store_reference.parameters["generatorIdentifier"]
    )

    # sample_store is directly created in the fixture - we expect it to be passive as
    # is created from a CSV file
    assert csv_sample_store_from_reference.isPassive

    assert csv_sample_store_from_reference.numberOfEntities == 5000

    assert (
        csv_sample_store_from_reference.sourceDescription.model_dump()
        == csv_sample_store_reference.parameters
    )
    assert (
        csv_sample_store_from_reference.storageLocation
        == csv_sample_store_reference.storageLocation
    )


def test_sample_store_smiles(pfas_sample_store: SQLSampleStore) -> None:
    """Test creating a single sample store based on a description

    Args:
        pfas_sample_store: PFAS SQL sample store fixture.
    """

    # sample_store is directly created in the fixture - we expect it to be passive as
    # is created from a CSV file
    assert not pfas_sample_store.isPassive

    assert pfas_sample_store.numberOfEntities == 101


def test_sample_store_specification(
    sample_store_module_and_storage_location: tuple[
        SampleStoreModuleConf, SQLStoreConfiguration
    ],
) -> None:
    """Test we can create, dump and load a SampleStoreSpecification

    Args:
        sample_store_module_and_storage_location: Tuple of the sample store module configuration and its SQL storage location.
    """

    module, location = sample_store_module_and_storage_location

    sample_store = ado.core.samplestore.config.SampleStoreSpecification(
        module=module,
        storageLocation=location,
    )

    assert sample_store.storageLocation is not None
    assert sample_store.module is not None

    raw = sample_store.model_dump()

    assert raw.get("storageLocation") is not None
    assert raw.get("module") is not None

    # This test is to ensure the serialization of the storageLocation field of SampleStoreSpecification
    # is preserving fields of ResourceLocation subclasses
    if isinstance(
        sample_store.storageLocation,
        ado.utilities.location.SQLStoreConfiguration,
    ):
        assert sample_store.storageLocation.database is not None
        assert raw["storageLocation"].get("database") is not None

    m = ado.core.samplestore.config.SampleStoreSpecification.model_validate(raw)
    assert m.storageLocation is not None

    # Test storageLocation can be optional
    # First, without passing storageLocation
    sample_store = ado.core.samplestore.config.SampleStoreSpecification(module=module)
    # Next, passing storageLocation = None - this triggers different pydantic path
    sample_store = ado.core.samplestore.config.SampleStoreSpecification(
        module=module, storageLocation=None
    )

    raw = sample_store.model_dump()
    print(raw)
    m = ado.core.samplestore.config.SampleStoreSpecification.model_validate(raw)

    assert m.storageLocation is None


def test_sample_store_correct_class(
    sample_store_test_data: tuple[
        dict[str, Any], SQLStoreConfiguration | FilePathLocation
    ],
) -> None:
    config, expectedClass = sample_store_test_data

    sample_store = ado.core.samplestore.config.SampleStoreSpecification.model_validate(
        config
    )
    assert isinstance(sample_store.storageLocation, expectedClass)


def test_sample_store_reference_with_name_only_module(
    csv_sample_store_parameters: tuple[
        dict[str, str],
        dict[str, str | list[str] | list[dict[str, str | dict[str, str]]]],
    ],
) -> None:
    """A name-only module validates storageLocation and loads the CSV store.

    Args:
        csv_sample_store_parameters: Tuple of CSV file location and CSV sample store parameters.
    """
    location, parameters = csv_sample_store_parameters

    reference = SampleStoreReference(
        module=SampleStoreModuleConf(moduleClass="CSVSampleStore"),
        parameters=parameters,
        storageLocation=location,
    )

    assert isinstance(reference.storageLocation, FilePathLocation)
    assert isinstance(SampleStore.from_reference(reference), CSVSampleStore)


def test_sample_store_configuration_with_name_only_sql_module() -> None:
    """A name-only SQLSampleStore specification passes the active-store check."""
    configuration = SampleStoreConfiguration(
        specification=SampleStoreSpecification(
            module=SampleStoreModuleConf(moduleClass="SQLSampleStore")
        )
    )

    assert configuration.specification.module.moduleClass == "SQLSampleStore"
    assert not hasattr(configuration.specification.module, "moduleName")


def test_base_entity_with_constitutive_property_values(
    ml_multi_cloud_csv_sample_store: CSVSampleStore,
) -> None:
    ents = ml_multi_cloud_csv_sample_store.entitiesWithConstitutivePropertyValues(
        [
            ConstitutivePropertyValue(
                value=0,
                property=ConstitutivePropertyDescriptor(identifier="cpu_family"),
            ),
            ConstitutivePropertyValue(
                value=3, property=ConstitutivePropertyDescriptor(identifier="nodes")
            ),
        ]
    )

    assert ents
    assert len(ents) == 5


def test_sql_entities_with_constitutive_property_values_fetches_measurements_of_matches_only(
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
    random_ml_multi_cloud_benchmark_performance_measurement_results: Callable[
        [Entity, int, MeasurementResultStateEnum | None], MeasurementResult
    ],
) -> None:
    """Only the matching entity has its measurement results fetched and attached.

    Args:
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
        random_ml_multi_cloud_benchmark_performance_measurement_results: Factory fixture that builds random measurement results for the ml-multi-cloud benchmark.
    """
    sample_store = random_sql_sample_store()
    stored_entities = random_ml_multi_cloud_benchmark_performance_entities(4)
    for entity in stored_entities:
        entity.measurement_results = []
    add_entities_to_sample_store(sample_store, stored_entities)
    for entity in stored_entities:
        measurement_result = (
            random_ml_multi_cloud_benchmark_performance_measurement_results(
                entity, 1, MeasurementResultStateEnum.VALID
            )
        )
        sample_store.add_measurement_results(
            [measurement_result], skip_relationship_to_request=True
        )

    target_entity = stored_entities[0]
    matching_entities = sample_store.entitiesWithConstitutivePropertyValues(
        target_entity.constitutive_property_values
    )

    assert [entity.identifier for entity in matching_entities] == [
        target_entity.identifier
    ]
    assert len(matching_entities[0].measurement_results) == 1
    assert sample_store._entities_with_measurements_loaded == {target_entity.identifier}


def test_sql_entities_with_constitutive_property_values_preserves_store_order(
    ml_multi_cloud_sample_store: SQLSampleStore,
) -> None:
    """Multiple matching entities are returned in the order they are stored.

    Args:
        ml_multi_cloud_sample_store: SQL sample store with the ml-multi-cloud benchmark entities.
    """
    sample_store = ml_multi_cloud_sample_store
    nodes_value = ConstitutivePropertyValue(
        value=3, property=ConstitutivePropertyDescriptor(identifier="nodes")
    )
    expected_identifiers = [
        entity.identifier
        for entity in sample_store.get_entities(require_measurements=False)
        if entity.valueForProperty(nodes_value.property).value == 3
    ]

    matching_entities = sample_store.entitiesWithConstitutivePropertyValues(
        [nodes_value]
    )

    assert len(expected_identifiers) > 1
    assert [entity.identifier for entity in matching_entities] == expected_identifiers


def test_sql_entities_with_constitutive_property_values_without_matches(
    random_sql_sample_store: Callable[[], SQLSampleStore],
    random_ml_multi_cloud_benchmark_performance_entities: Callable[[int], list[Entity]],
    add_entities_to_sample_store: Callable[[SQLSampleStore, list[Entity]], None],
) -> None:
    """No entities are returned and no measurement results are fetched when nothing matches.

    Args:
        random_sql_sample_store: Factory fixture that creates a SQL sample store.
        random_ml_multi_cloud_benchmark_performance_entities: Factory fixture that samples random entities from the ml-multi-cloud benchmark.
        add_entities_to_sample_store: Factory fixture that adds entities to a sample store.
    """
    sample_store = random_sql_sample_store()
    add_entities_to_sample_store(
        sample_store, random_ml_multi_cloud_benchmark_performance_entities(3)
    )

    matching_entities = sample_store.entitiesWithConstitutivePropertyValues(
        [
            ConstitutivePropertyValue(
                value=-1, property=ConstitutivePropertyDescriptor(identifier="nodes")
            )
        ]
    )

    assert matching_entities == []
    assert sample_store._entities_with_measurements_loaded == set()


def test_entities_with_constitutive_property_values_rejects_non_constitutive(
    ml_multi_cloud_csv_sample_store: CSVSampleStore,
) -> None:
    """Passing a PropertyValue whose property is not a ConstitutivePropertyDescriptor raises ValueError.

    Args:
        ml_multi_cloud_csv_sample_store: ML multi-cloud CSV sample store fixture.
    """
    from ado.schema.property_value import PropertyValue

    non_constitutive_value = PropertyValue(
        value=1.0,
        property=AbstractPropertyDescriptor(identifier="wallClockRuntime"),
    )
    with pytest.raises(ValueError, match="non-constitutive"):
        ml_multi_cloud_csv_sample_store.entitiesWithConstitutivePropertyValues(
            [non_constitutive_value]  # type: ignore[list-item]
        )


def test_csv_sample_store_type_parsing(
    ml_multi_cloud_csv_sample_store: CSVSampleStore,
) -> None:
    entity: Entity = ml_multi_cloud_csv_sample_store.get_entities(
        require_measurements=True
    )[0]
    for prop_id in ["cpu_family", "vcpu_size", "nodes", "provider"]:
        assert entity.valueForConstitutivePropertyIdentifier(prop_id), (
            f"Expected the entity to have a constitutive property {prop_id}"
        )

    for prop_id in ["wallClockRuntime", "status"]:
        op = ObservedProperty(
            experimentReference=ExperimentReference(
                experimentIdentifier="benchmark_performance",
                actuatorIdentifier="replay",
            ),
            targetProperty=AbstractPropertyDescriptor(identifier=prop_id),
        )
        assert entity.valuesForObservedPropertyIdentifier(op.identifier), (
            f"Expected the entity to have an observed property called {op.identifier}"
        )

    assert (
        entity.valueForConstitutivePropertyIdentifier("cpu_family").valueType
        == ValueTypeEnum.NUMERIC_VALUE_TYPE
    )
    assert (
        entity.valueForConstitutivePropertyIdentifier("vcpu_size").valueType
        == ValueTypeEnum.NUMERIC_VALUE_TYPE
    )
    assert (
        entity.valueForConstitutivePropertyIdentifier("nodes").valueType
        == ValueTypeEnum.NUMERIC_VALUE_TYPE
    )
    assert (
        entity.valueForConstitutivePropertyIdentifier("provider").valueType
        == ValueTypeEnum.STRING_VALUE_TYPE
    )

    values = entity.valuesForTargetProperty(Property(identifier="wallClockRuntime"))
    for v in values:
        assert v.valueType == ValueTypeEnum.NUMERIC_VALUE_TYPE

    values = entity.valuesForTargetProperty(Property(identifier="status"))
    for v in values:
        assert v.valueType == ValueTypeEnum.STRING_VALUE_TYPE


def test_csv_store_backward_compatibility_no_actuator_field(
    csv_sample_store_parameters: tuple[
        dict[str, str],
        dict[str, str | list[str] | list[dict[str, str | dict[str, str]]]],
    ],
) -> None:
    """Test that existing CSV configs without actuatorIdentifier field still work

    Args:
        csv_sample_store_parameters: Tuple of CSV file location and CSV sample store parameters.
    """
    _location, params = csv_sample_store_parameters

    # Verify the fixture doesn't have actuatorIdentifier (simulating legacy config)
    for exp in params.get("experiments", []):
        assert "actuatorIdentifier" not in exp

    # Should create successfully with validation enabled
    # (replay actuator skips experiment validation)
    desc = CSVSampleStoreDescription.model_validate(params)

    # Should default to replay actuator
    catalog = desc.catalog
    for exp in catalog.experiments:
        assert exp.actuatorIdentifier == "replay"


def test_csv_from_csv_method_backward_compatibility() -> None:
    """Test that from_csv class method works with and without new parameters"""
    import os
    import tempfile

    import pandas as pd

    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df = pd.DataFrame(
            {"id": ["entity1", "entity2"], "param1": [1, 2], "metric1": [100, 200]}
        )
        df.to_csv(f.name, index=False)
        csv_path = f.name

    try:
        # Test backward compatible usage
        # Uses replay actuator by default
        store1 = CSVSampleStore.from_csv(
            csvPath=csv_path,
            idColumn="id",
            experimentIdentifier="test_exp",
            observedPropertyColumns=["metric1"],
            constitutivePropertyColumns=["param1"],
        )
        assert store1 is not None
        assert len(store1.get_entities(require_measurements=True)) == 2

        # Verify the actuator was set to replay by default
        catalog = store1.experimentCatalog()
        assert catalog.experiments[0].actuatorIdentifier == "replay"
    finally:
        # Cleanup
        if os.path.exists(csv_path):
            os.unlink(csv_path)


def test_csv_property_map_list_format() -> None:
    """Test that property maps can be specified as lists when column names match property names"""

    # Test with list format (simplified)
    params_list = {
        "generatorIdentifier": "test-gen",
        "identifierColumn": "id",
        "experiments": [
            {
                "experimentIdentifier": "test_exp",
                "observedPropertyMap": ["metric1", "metric2"],
                "constitutivePropertyMap": ["param1", "param2"],
            }
        ],
    }

    desc_list = CSVSampleStoreDescription.model_validate(params_list)
    exp_list = desc_list.experiments[0]

    # Verify list was converted to dict with matching keys and values
    assert exp_list.observedPropertyMap == {
        "metric1": "metric1",
        "metric2": "metric2",
    }
    assert exp_list.constitutivePropertyMap == {
        "param1": "param1",
        "param2": "param2",
    }

    # Test with dict format (traditional)
    params_dict = {
        "generatorIdentifier": "test-gen",
        "identifierColumn": "id",
        "experiments": [
            {
                "experimentIdentifier": "test_exp",
                "observedPropertyMap": {"metric1": "col1", "metric2": "col2"},
                "constitutivePropertyMap": {"param1": "p1", "param2": "p2"},
            }
        ],
    }

    desc_dict = CSVSampleStoreDescription.model_validate(params_dict)
    exp_dict = desc_dict.experiments[0]

    # Verify dict format is preserved
    assert exp_dict.observedPropertyMap == {"metric1": "col1", "metric2": "col2"}
    assert exp_dict.constitutivePropertyMap == {"param1": "p1", "param2": "p2"}


def test_csv_old_format_migration() -> None:
    """Test that old CSVSampleStoreDescription format is migrated to new format

    Old format (the only one stored before these changes):
    - constitutivePropertyColumns at top level
    - experiments list with propertyMap (not observedPropertyMap)
    - No constitutivePropertyMap in experiment descriptions
    """
    # Old format matching the stored format
    old_format = {
        "identifierColumn": "config",
        "generatorIdentifier": "multi-cloud-ml",
        "constitutivePropertyColumns": ["cpu_family", "vcpu_size", "nodes", "provider"],
        "experiments": [
            {
                "experimentIdentifier": "benchmark_performance",
                "propertyMap": {
                    "wallClockRuntime": "wallClockRuntime",
                    "status": "status",
                },
            }
        ],
    }

    desc = CSVSampleStoreDescription.model_validate(old_format)
    assert len(desc.experiments) == 1
    exp = desc.experiments[0]

    # Verify migration: propertyMap -> observedPropertyMap
    assert exp.observedPropertyMap == {
        "wallClockRuntime": "wallClockRuntime",
        "status": "status",
    }

    # Verify migration: constitutivePropertyColumns -> constitutivePropertyMap
    assert exp.constitutivePropertyMap == {
        "cpu_family": "cpu_family",
        "vcpu_size": "vcpu_size",
        "nodes": "nodes",
        "provider": "provider",
    }

    # Verify it's an ExternalExperimentDescription (replay actuator)
    assert exp.actuatorIdentifier == "replay"
    assert exp.experimentIdentifier == "benchmark_performance"

    # Verify constitutivePropertyColumns was removed from top level
    assert "constitutivePropertyColumns" not in desc.model_dump()


@requires_sqlite_3_38
def test_experiment_catalog_skips_entity_without_replay_and_caches(
    random_sql_sample_store: Callable[[], SQLSampleStore],
) -> None:
    """experimentCatalog() is deterministic and cached.

    A store where the *first* entity has no replay measurement result must
    still find the replay experiment via the second entity.  Calling the
    method twice must return the exact same object (cache hit).

    Args:
        random_sql_sample_store: Fixture returning a SQL sample store with a random identifier.
    """
    from ado.schema.entity import Entity
    from ado.schema.observed_property import ObservedProperty, ObservedPropertyValue
    from ado.schema.property import AbstractPropertyDescriptor, ConstitutiveProperty
    from ado.schema.property_value import ConstitutivePropertyValue
    from ado.schema.reference import ExperimentReference
    from ado.schema.result import ValidMeasurementResult

    store: SQLSampleStore = random_sql_sample_store()

    replay_ref = ExperimentReference(
        experimentIdentifier="test-replay-exp",
        actuatorIdentifier="replay",
    )
    observed_prop = ObservedProperty(
        targetProperty=AbstractPropertyDescriptor(identifier="score"),
        experimentReference=replay_ref,
    )
    constitutive_prop = ConstitutiveProperty(identifier="param")

    # Entity 1 — no replay measurement result
    entity_no_result = Entity(
        identifier="entity-without-replay",
        generatorid="testgen",
        constitutive_property_values=(
            ConstitutivePropertyValue(
                value=1.0,
                property=constitutive_prop,
            ),
        ),
    )

    # Entity 2 — has a replay measurement result
    entity_with_result = Entity(
        identifier="entity-with-replay",
        generatorid="testgen",
        constitutive_property_values=(
            ConstitutivePropertyValue(
                value=2.0,
                property=constitutive_prop,
            ),
        ),
        measurement_results=[
            ValidMeasurementResult(
                entityIdentifier="entity-with-replay",
                measurements=[
                    ObservedPropertyValue(
                        value=0.42,
                        property=observed_prop,
                    )
                ],
            )
        ],
    )

    # Add entities in order: no-result first, then the one with replay results
    store.add_external_entities([entity_no_result, entity_with_result])

    # The catalog must find the replay experiment even though the first entity
    # has no replay measurement result.
    catalog = store.experimentCatalog()
    assert catalog is not None, "expected a catalog with replay experiment"
    assert len(catalog.experiments) == 1
    assert catalog.experiments[0].identifier == "test-replay-exp"
    assert catalog.experiments[0].actuatorIdentifier == "replay"

    # A second call must return the same object (cache hit — no recomputation).
    catalog2 = store.experimentCatalog()
    assert catalog2 is catalog, "expected the cached catalog object on the second call"
