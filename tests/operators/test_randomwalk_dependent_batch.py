# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Random walk run that must submit a dependent before sampling the next entity."""

from collections.abc import Callable

import batching_test_experiments.experiments  # noqa: F401
import pytest
import sqlalchemy
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

import ado.modules.operators.random_walk  # noqa: F401
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.discoveryspace.space import DiscoverySpace
from ado.core.operation.resource import OperationExitStateEnum
from ado.core.samplestore.config import (
    SampleStoreConfiguration,
    SampleStoreModuleConf,
    SampleStoreSpecification,
)
from ado.core.samplestore.sql import SQLSampleStore
from ado.metastore.project import ProjectContext
from ado.modules.operators.collections import explore
from ado.modules.operators.random_walk import (
    BaseSamplerConfiguration,
    RandomWalkParameters,
)
from tests.fixtures.shared_mysql_instance import MySqlConnectionDetails

_SPACE_YAML = """\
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
        yaml.load(_SPACE_YAML, Loader=SafeLoader)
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


def test_run_waits_for_the_dependent_before_sampling_the_next_entity(
    dependent_batch_space: DiscoverySpace,
) -> None:
    """The second entity is submitted only after the first entity's dependent.

    ``batching_fast`` and ``batching_provider`` finish inside ``submit``. The
    walk handles the fast completion while the provider is still submitted and
    the dependent is not yet queued. With batch size 1 that completion must
    not sample the next entity.

    Args:
        dependent_batch_space: Space whose measurement space is fast, provider, and dependent.
    """

    random_walk_fn = explore.operators["random_walk"].function
    assert random_walk_fn is not None

    output = random_walk_fn(
        dependent_batch_space,
        parameters=RandomWalkParameters(
            samplerConfig=BaseSamplerConfiguration(
                samplerType="generator",
                mode="sequential",
            ),
            numberEntities=2,
            batchSize=1,
        ),
    )

    assert output.exitStatus.exit_state == OperationExitStateEnum.SUCCESS
    sample_store = dependent_batch_space.sample_store
    assert isinstance(sample_store, SQLSampleStore)
    # Stored timestamps lose fractional seconds, so insertion order is the
    # submission order. These experiments finish inside submit.
    request_table = sample_store._request_table
    statement = (
        sqlalchemy.select(
            request_table.c.request_index,
            request_table.c.experiment_reference,
        )
        .where(request_table.c.operation_id == output.operation.identifier)
        .order_by(request_table.c.insert_id)
    )
    with sample_store.engine.connect() as connection:
        submitted = [
            (
                row.request_index,
                row.experiment_reference.removeprefix("custom_experiments."),
            )
            for row in connection.execute(statement)
        ]
    dependent_at = submitted.index((0, "batching_dependent"))
    next_entity_at = next(
        index for index, (entity_index, _) in enumerate(submitted) if entity_index == 1
    )
    assert dependent_at < next_entity_at
