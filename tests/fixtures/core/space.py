# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT


import json
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core import ADOResource
from ado.core.discoveryspace.config import (
    DiscoverySpaceConfiguration,
)
from ado.core.discoveryspace.resource import DiscoverySpaceResource
from ado.metastore.sqlstore import SQLResourceStore
from ado.schema.domain import PropertyDomain
from ado.schema.measurementspace import MeasurementSpaceConfiguration
from ado.schema.property import ConstitutiveProperty
from ado.schema.reference import ExperimentReference


@pytest.fixture
def random_space_resource_from_file(
    random_identifier: Callable[[], str],
) -> Callable[[str | None], DiscoverySpaceResource]:

    def _random_space_resource_from_file(
        sample_store_id: str | None = None,
    ) -> DiscoverySpaceResource:
        import datetime as dt

        file = pathlib.Path("tests/resources/space/discoveryspace_resource.json")
        random_resource_id = random_identifier()
        if not sample_store_id:
            sample_store_id = random_identifier()

        # Get the model
        space = DiscoverySpaceResource.model_validate(json.loads(file.read_text()))

        # Final touch-ups
        space.identifier = random_resource_id
        space.config.sampleStoreIdentifier = sample_store_id
        space.created = dt.datetime.now(dt.UTC)
        return space

    return _random_space_resource_from_file


@pytest.fixture
def random_space_resource_from_db(
    random_space_resource_from_file: Callable[[str | None], DiscoverySpaceResource],
    create_resources: Callable[[list[ADOResource], SQLResourceStore], None],
) -> Callable[[str | None], DiscoverySpaceResource]:
    def _random_space_resource_from_db(
        sample_store_id: str | None = None,
    ) -> DiscoverySpaceResource:
        space = random_space_resource_from_file(sample_store_id=sample_store_id)
        create_resources(resources=[space])
        return space

    return _random_space_resource_from_db


@pytest.fixture(params=["discrete", "continuous"])
def constitutive_property_configuration_smiles_yaml(
    request: pytest.FixtureRequest,
) -> dict[str, str]:
    """User this fixture for tests requiring matching measurement space.

    Args:
        request: Pytest fixture request; not used, both parameters return the same configuration.

    Returns:
        The parsed YAML list with the configuration of the smiles constitutive property.
    """
    import yaml

    confs = """
          - identifier: "smiles"
          """

    return yaml.load(confs, Loader=SafeLoader)


valid_discovery_space_configs = [
    "examples/ml-multi-cloud/ml_multicloud_space.yaml",
    "examples/ml-multi-cloud/ml_multicloud_space_with_custom.yaml",
    "examples/pfas-generative-models/space_molgx_simple.yaml",
    "examples/pfas-generative-models/space_transformer_simple.yaml",
    "examples/pfas-generative-models/space_transformer_with_objective.yaml",
    "examples/optimization_test_functions/space.yaml",
]


@pytest.fixture(params=valid_discovery_space_configs)
def valid_discovery_space_config_file(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def discovery_space_configuration() -> DiscoverySpaceConfiguration:

    with open("examples/ml-multi-cloud/ml_multicloud_space.yaml") as f:
        d = yaml.load(f, Loader=SafeLoader)

    return DiscoverySpaceConfiguration.model_validate(d)


@pytest.fixture
def discovery_space_configuration_no_replay() -> DiscoverySpaceConfiguration:
    """Returns a discovery space that doesn't use replayed experiment.

    Returns:
        The discovery space configuration without replayed experiments.
    """

    with open("examples/optimization_test_functions/space.yaml") as f:
        d = yaml.load(f, Loader=SafeLoader)

    return DiscoverySpaceConfiguration.model_validate(d)


@pytest.fixture
def discovery_space_resource(
    discovery_space_configuration: DiscoverySpaceConfiguration,
) -> DiscoverySpaceResource:

    # This autogenerates the operation identifier
    return DiscoverySpaceResource(
        identifier="test_space",
        config=discovery_space_configuration,
    )


@pytest.fixture
def discovery_space_resource_no_replay(
    discovery_space_configuration_no_replay: DiscoverySpaceConfiguration,
) -> DiscoverySpaceResource:

    # This autogenerates the operation identifier
    return DiscoverySpaceResource(
        identifier="test_space",
        config=discovery_space_configuration_no_replay,
    )


@pytest.fixture
def test_space_identifier() -> str:
    """Fixture providing a space id that can be used for add/update/remove tests.

    Returns:
        A space identifier string.
    """

    return "space-82aecb-b48040"


@pytest.fixture
def discovery_space_resource_from_file() -> DiscoverySpaceResource:
    """Returns a DiscoverySpace resource read from a file.

    For use with inactive resource-stores where read is not possible.

    Returns:
        A DiscoverySpace resource loaded from file.
    """

    with open("examples/ml-multi-cloud/ml_multicloud_space.yaml") as f:
        conf = DiscoverySpaceConfiguration(**yaml.load(f, Loader=SafeLoader))

    return DiscoverySpaceResource(config=conf)


@pytest.fixture
def make_continuous_space_configuration() -> Callable[..., DiscoverySpaceConfiguration]:
    """Factory: build a DiscoverySpaceConfiguration with a single continuous property over a given domainRange.

    Usage::

        def test_foo(make_continuous_space_configuration):
            config = make_continuous_space_configuration([0, 10])

    Returns:
        A factory function that creates a continuous DiscoverySpaceConfiguration.
    """

    def _make(
        domain_range: list[float],
        identifier: str = "x",
        experiments: list[ExperimentReference]
        | MeasurementSpaceConfiguration
        | None = None,
    ) -> DiscoverySpaceConfiguration:
        return DiscoverySpaceConfiguration(
            entitySpace=[
                ConstitutiveProperty(
                    identifier=identifier,
                    propertyDomain=PropertyDomain(domainRange=domain_range),
                )
            ],
            experiments=experiments,
        )

    return _make


@pytest.fixture
def make_continuous_space_resource(
    make_continuous_space_configuration: Callable[..., DiscoverySpaceConfiguration],
) -> Callable[..., DiscoverySpaceResource]:
    """Factory: build a DiscoverySpaceResource with a continuous entity space.

    Args:
        make_continuous_space_configuration: Fixture returning a factory of discovery space configurations with a single continuous property.

    Returns:
        A factory function that creates a continuous DiscoverySpaceResource.
    """

    def _make(
        identifier: str,
        domain_range: list[float],
        experiments: list[ExperimentReference]
        | MeasurementSpaceConfiguration
        | None = None,
        name: str = "",
        property_identifier: str = "x",
    ) -> DiscoverySpaceResource:
        config = make_continuous_space_configuration(
            domain_range=domain_range,
            identifier=property_identifier,
            experiments=experiments,
        )
        if name:
            config.metadata.name = name
        return DiscoverySpaceResource(identifier=identifier, config=config)

    return _make


@pytest.fixture
def make_discrete_space_configuration() -> Callable[
    [list[Any], str], DiscoverySpaceConfiguration
]:
    """Factory: build a DiscoverySpaceConfiguration with a single discrete property over a given set of values.

    Usage::

        def test_foo(make_discrete_space_configuration):
            config = make_discrete_space_configuration([1, 2, 3])

    Returns:
        A factory function that creates a discrete DiscoverySpaceConfiguration.
    """

    def _make(
        values: list[Any],
        identifier: str = "n",
    ) -> DiscoverySpaceConfiguration:
        return DiscoverySpaceConfiguration(
            entitySpace=[
                ConstitutiveProperty(
                    identifier=identifier,
                    propertyDomain=PropertyDomain(values=values),
                )
            ]
        )

    return _make


@pytest.fixture
def make_multi_prop_space_configuration() -> Callable[
    [list[tuple[str, PropertyDomain]]],
    DiscoverySpaceConfiguration,
]:
    """Factory: build a DiscoverySpaceConfiguration from an explicit list of (identifier, PropertyDomain) pairs.

    Usage::

        def test_foo(make_multi_prop_space_configuration):
            config = make_multi_prop_space_configuration([
                ("x", PropertyDomain(domainRange=[0, 10])),
                ("y", PropertyDomain(values=["A", "B"])),
            ])

    Returns:
        A factory function that creates a multi-property DiscoverySpaceConfiguration.
    """

    def _make(
        properties: list[tuple[str, PropertyDomain]],
    ) -> DiscoverySpaceConfiguration:
        return DiscoverySpaceConfiguration(
            entitySpace=[
                ConstitutiveProperty(identifier=ident, propertyDomain=domain)
                for ident, domain in properties
            ]
        )

    return _make


@pytest.fixture
def space_configuration_none_entity_space() -> DiscoverySpaceConfiguration:
    """DiscoverySpaceConfiguration with no entity space defined.

    Returns:
        A discovery space configuration with entitySpace set to None.
    """
    return DiscoverySpaceConfiguration(entitySpace=None)


@pytest.fixture
def make_stub_discovery_space() -> Callable:
    """Factory fixture that returns a minimal DiscoverySpace stub.

    The returned space skips full construction (entity/measurement space
    validation) and only carries the given project context and identifier.
    Use this fixture when a test only needs an object that passes
    ``isinstance(x, DiscoverySpace)`` and optionally exposes
    ``project_context``, ``uri`` and ``reference``.

    Usage::

        def test_foo(make_stub_discovery_space):
            space = make_stub_discovery_space()          # default ProjectContext
            space = make_stub_discovery_space(my_ctx)    # custom ProjectContext
            space = make_stub_discovery_space(identifier="space-a")

    Returns:
        A factory function that creates stub DiscoverySpace instances.
    """
    from ado.core.discoveryspace.space import DiscoverySpace
    from ado.metastore.project import ProjectContext

    class _StubSpace(DiscoverySpace):
        """Minimal DiscoverySpace stub that skips full initialisation.

        Initialisation skips the parent and stores only the context and identifier.

        Args:
            project_context: The project context of the stub.
            identifier: The identifier of the stub.
        """

        def __init__(self, project_context: ProjectContext, identifier: str) -> None:
            self._project_context = project_context
            self._identifier = identifier

    def _make(
        project_context: "ProjectContext | None" = None,
        identifier: str = "space-stub",
    ) -> DiscoverySpace:
        return _StubSpace(project_context or ProjectContext(), identifier)

    return _make
