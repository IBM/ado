# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""PKH candidate identity, measured-label lookup, and forest input encoding."""

import sqlite3
from collections.abc import Callable

import pytest
from active_learning.pkh.data import (
    candidate_coordinates,
    candidate_entities,
    encode_feature_matrix,
    feature_frame,
    measured_labels,
    target_label,
    validate_candidate_space,
    validate_target_output,
    walk_measurement_labels,
)
from scipy.sparse import issparse

from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.samplestore.sql import SQLSampleStore
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.entityspace import EntitySpaceRepresentation
from ado.schema.experiment import Experiment
from ado.schema.measurementspace import MeasurementSpace, MeasurementSpaceConfiguration
from ado.schema.observed_property import ObservedPropertyValue
from ado.schema.property import ConcretePropertyDescriptor, ConstitutiveProperty
from ado.schema.request import MeasurementRequest, MeasurementRequestStateEnum
from ado.schema.result import InvalidMeasurementResult, ValidMeasurementResult


@pytest.mark.parametrize(
    ("domains", "match"),
    [
        pytest.param([], "at least one constitutive property", id="no-properties"),
        pytest.param(
            [
                PropertyDomain(
                    variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE, interval=1
                )
            ],
            "finite domain for constitutive property 'x'",
            id="unbounded",
        ),
        pytest.param([PropertyDomain(values=[])], "empty domain for 'x'", id="empty"),
        pytest.param(
            [PropertyDomain(values=[1e38, -1e39])], "'x'.*float32", id="large-value"
        ),
        pytest.param(
            [PropertyDomain(domainRange=[0, 10**40], interval=10**39)],
            "'x'.*float32",
            id="large-interval",
        ),
        pytest.param(
            [PropertyDomain(values=[1, float("nan")])], "'x'.*unchanged", id="nan"
        ),
        pytest.param(
            [PropertyDomain(values=[1, [b"code"]])], "'x'.*unchanged", id="blob"
        ),
    ],
)
def test_grid_rejects_unusable_domains(
    domains: list[PropertyDomain], match: str
) -> None:
    """Reject grids that PKH cannot enumerate, store unchanged, or fit.

    Args:
        domains: Property domains forming the grid.
        match: Fragment of the expected error message.
    """
    properties = [
        ConstitutiveProperty(identifier="x", propertyDomain=domain)
        for domain in domains
    ]
    space = EntitySpaceRepresentation(constitutiveProperties=properties)
    with pytest.raises(ValueError, match=match):
        validate_candidate_space(space)


def test_grid_requires_a_unique_identifier_for_each_coordinate(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Resolve colliding generated IDs when another writer supplies distinct IDs.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
    """
    prop = ConstitutiveProperty(
        identifier="code",
        propertyDomain=PropertyDomain(values=[1, "1", [{"a": [2], "b": 3}]]),
    )
    space = make_pkh_space([prop])
    assert validate_candidate_space(space.entitySpace) == 3
    with pytest.raises(ValueError, match="unique entity identifiers"):
        candidate_entities(space)

    point = space.entitySpace.entity_for_point
    number = point({"code": 1}).model_copy(update={"identifier": "stored-number"})
    vector = point({"code": [{"b": 3, "a": [2]}]}).model_copy(
        update={"identifier": "stored-vector"}
    )
    writer = SQLSampleStore(
        identifier=space.sample_store.identifier,
        storageLocation=space.project_context.metadataStore,
        parameters={},
    )
    writer.addEntities([number, vector])
    assert [entity.identifier for entity in candidate_entities(space)] == [
        number.identifier,
        point({"code": "1"}).identifier,
        vector.identifier,
    ]
    writer.addEntities([number.model_copy(update={"identifier": "second-number"})])
    with pytest.raises(ValueError, match="Multiple stored entities"):
        candidate_entities(space)


def test_label_id_must_match_candidate_coordinates(
    categorical_space: DiscoverySpace,
) -> None:
    """A stored string must not supply the label for an integer with the same ID.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    candidate = categorical_space.entitySpace.entity_for_point({"code": 1})
    target = validate_target_output("self", categorical_space)
    with pytest.raises(ValueError, match="different coordinates"):
        measured_labels(categorical_space, target, [candidate])


def test_grid_rejects_duplicate_coordinates_before_measurement(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Distinct generated IDs cannot hide duplicate coordinates in an empty store.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
    """
    prop = ConstitutiveProperty(
        identifier="code", propertyDomain=PropertyDomain(values=[1, 1.0])
    )
    with pytest.raises(ValueError, match="unique grid coordinates"):
        candidate_entities(make_pkh_space([prop]))


def test_qualified_target_takes_precedence(categorical_space: DiscoverySpace) -> None:
    """Resolve a qualified name that is also another property's bare name.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    target = validate_target_output("selected-self", categorical_space)
    assert target.targetProperty.identifier == "self"


@pytest.mark.parametrize(
    ("feature_name", "target_name"),
    [
        pytest.param("code", "is_predicted", id="reserved-target"),
        pytest.param("entityIdentifier", "self", id="reserved-identifier-feature"),
        pytest.param("is_predicted", "self", id="reserved-prediction-feature"),
        pytest.param("self", "self", id="target-matches-feature"),
    ],
)
def test_rejects_conflicting_output_column_names(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
    feature_name: str,
    target_name: str,
) -> None:
    """Require distinct feature, target, and PKH metadata columns.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
        feature_name: Name of the feature property.
        target_name: Name of the target property.
    """
    feature = ConstitutiveProperty(
        identifier=feature_name, propertyDomain=PropertyDomain(values=[1])
    )
    with pytest.raises(ValueError, match="output column names conflict"):
        validate_target_output(target_name, make_pkh_space([feature]))


def test_rejects_multiple_experiments(categorical_space: DiscoverySpace) -> None:
    """Reject a space with two experiments even when the target is unambiguous.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    experiment = categorical_space.measurementSpace.experiments[0]
    other_experiment = experiment.model_copy(update={"identifier": "alternate"})
    space = DiscoverySpace(
        project_context=categorical_space.project_context,
        sample_store=categorical_space.sample_store,
        entitySpace=categorical_space.entitySpace,
        measurementSpace=MeasurementSpace(
            MeasurementSpaceConfiguration(experiments=[experiment, other_experiment])
        ),
    )
    with pytest.raises(ValueError, match="PKH requires exactly 1 experiment; found 2"):
        validate_target_output("selected-self", space)


def test_rejects_duplicate_target_names(categorical_space: DiscoverySpace) -> None:
    """Reject multiple outputs with the same name in one experiment.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
    """
    experiment = Experiment(
        identifier="selected",
        actuatorIdentifier="test",
        targetProperties=[ConcretePropertyDescriptor(identifier="pressure")] * 2,
    )
    space = DiscoverySpace(
        project_context=categorical_space.project_context,
        sample_store=categorical_space.sample_store,
        measurementSpace=MeasurementSpace(
            MeasurementSpaceConfiguration(experiments=[experiment])
        ),
    )
    with pytest.raises(ValueError, match="must identify exactly one observed property"):
        validate_target_output("pressure", space)


@pytest.mark.parametrize(
    "value",
    ["12", float("nan"), float("inf"), None],
    ids=["numeric-text", "nan", "infinity", "failed-result"],
)
def test_unsuitable_measurements_leave_candidate_unlabeled(
    categorical_space: DiscoverySpace,
    value: str | float | None,
) -> None:
    """Exclude invalid targets from the measured labels and mark them in the walk.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
        value: Measured value that is not a usable label.
    """
    candidate = categorical_space.entitySpace.entity_for_point({"code": None})
    target = validate_target_output("self", categorical_space)
    if value is None:
        result = InvalidMeasurementResult(
            entityIdentifier=candidate.identifier,
            experimentReference=target.experimentReference,
            reason="Measurement failed",
        )
    else:
        observation = ObservedPropertyValue(property=target, value=value)
        # ADO's JSON serialization converts non-finite floats to null.
        assert target_label([observation], target) is None
        result = ValidMeasurementResult(
            entityIdentifier=candidate.identifier, measurements=[observation]
        )

    operation_id = "pkh-walk"
    categorical_space.addMeasurement(
        MeasurementRequest(
            operation_id=operation_id,
            requestIndex=0,
            experimentReference=target.experimentReference,
            entities=[candidate],
            status=MeasurementRequestStateEnum.SUCCESS,
            measurements=(result,),
        )
    )
    assert not measured_labels(categorical_space, target, [candidate])
    assert walk_measurement_labels(categorical_space, target, operation_id) == {
        candidate.identifier: None
    }


def test_measured_labels_span_sqlite_bind_limit(
    categorical_space: DiscoverySpace,
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Read labels at both ends of a large grid and exclude stored points outside it.

    Args:
        categorical_space: Space with five distinct categorical coordinates.
        make_pkh_space: Factory of finite spaces over one SQLite store.
    """
    prop = ConstitutiveProperty(
        identifier="code",
        propertyDomain=PropertyDomain(values=["1", *range(10, 1010), b"code"]),
    )
    space = make_pkh_space([prop])
    target = validate_target_output("self", categorical_space)
    with space.sample_store.engine.connect() as connection:
        connection.connection.driver_connection.setlimit(
            sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999
        )
    point = space.entitySpace.entity_for_point
    assert set(measured_labels(space, target)) == {
        point({"code": "1"}).identifier,
        point({"code": b"code"}).identifier,
    }


def test_forest_input_uses_sparse_storage_when_possible(
    make_pkh_space: Callable[[list[ConstitutiveProperty]], DiscoverySpace],
) -> None:
    """Keep one-hot features for a categorical grid sparse.

    Args:
        make_pkh_space: Factory of finite spaces over one SQLite store.
    """
    prop = ConstitutiveProperty(
        identifier="category", propertyDomain=PropertyDomain(values=list("abcdefghij"))
    )
    space = make_pkh_space([prop])
    frame = feature_frame(space, candidate_coordinates(candidate_entities(space)))
    assert issparse(encode_feature_matrix(frame))
