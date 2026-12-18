# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.samplestore.config import (
    SampleStoreConfiguration,
    SampleStoreModuleConf,
    SampleStoreSpecification,
)
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from tests.fixtures.shared_mysql_instance import MySqlConnectionDetails

_DEPENDENT_BATCH_SPACE_YAML = """\
metadata:
  name: random_walk_dependent_batch
entitySpace:
  - identifier: level
    propertyDomain:
      values: [0, 1]
experiments:
  - actuatorIdentifier: custom_experiments
    experimentIdentifier: batching_fast
  - actuatorIdentifier: custom_experiments
    experimentIdentifier: batching_provider
  - actuatorIdentifier: custom_experiments
    experimentIdentifier: batching_dependent
"""


@pytest.fixture
def dependent_batch_space(
    mysql_test_instance: MySqlConnectionDetails,
    valid_ado_project_context: ProjectContext,
    create_sample_store: Callable[[SampleStoreConfiguration], SQLSampleStore],
    create_space: Callable[[DiscoverySpaceConfiguration, str], DiscoverySpace],
) -> DiscoverySpace:
    """Discovery space with a fast experiment, a provider, and its dependent.

    Args:
        mysql_test_instance: Connection details of the MySQL test instance.
        valid_ado_project_context: Project context fixture for the test metastore.
        create_sample_store: Factory fixture that creates a sample store from a configuration.
        create_space: Factory fixture that creates a discovery space from a configuration and a sample store identifier.

    Returns:
        The created discovery space.
    """

    space_conf = DiscoverySpaceConfiguration.model_validate(
        yaml.load(_DEPENDENT_BATCH_SPACE_YAML, Loader=SafeLoader)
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
    return create_space(space_conf, sample_store.identifier)
