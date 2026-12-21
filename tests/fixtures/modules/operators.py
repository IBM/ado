# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import pathlib
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]
from ado_ray_tune.operator import RayTune

from ado.core.datacontainer.resource import DataContainerResource
from ado.core.operation.config import (
    DiscoveryOperationResourceConfiguration,
    FunctionOperationInfo,
    GenericOperatorParameters,
)
from ado.core.operation.operation import OperationOutput
from ado.modules.operators.collections import summarize, summarize_operation
from ado.modules.operators.random_walk import RandomWalk


@pytest.fixture
def expected_characterize_operators() -> list[str]:
    """Provide the characterize operators expected for the current Python version.

    Returns:
        The names of the expected characterize operators.
    """

    operators = ["detect_anomalous_series", "flora", "pkh", "profile", "trim"]
    if sys.version_info >= (3, 14):
        # TODO: add flora, pkh and trim back once their plugins support Python 3.14+.
        operators = [
            operator
            for operator in operators
            if operator not in {"flora", "pkh", "trim"}
        ]

    return operators


@pytest.fixture
def temporary_operator() -> Callable[..., AbstractContextManager[str]]:
    """Return a context manager that registers an operator under a unique name.

    The operator is registered with the given decorator and removed from its
    collection when the context exits.

    Returns:
        A context manager factory that registers a temporary operator.
    """

    @contextmanager
    def _temporary_operator(
        collection_operators: dict,
        decorator: Callable[..., Callable[..., OperationOutput]],
        operator_function: Callable[..., OperationOutput],
        configuration_model: type[
            GenericOperatorParameters
        ] = GenericOperatorParameters,
    ) -> Iterator[str]:
        """Register *operator_function* under a unique name until the context exits.

        Args:
            collection_operators: Operator collection from which the operator is removed when the context exits.
            decorator: Operator registration decorator used to register the operator.
            operator_function: Function to register as the operator.
            configuration_model: Configuration model class for the operator parameters.

        Yields:
            The unique name under which the operator is registered.
        """
        name = f"test-op-{uuid.uuid4().hex[:8]}"
        decorator(
            name=name,
            version="1.0.0",
            configuration_model=configuration_model,
            example_configuration=configuration_model(),
            description="temporary test operator",
        )(operator_function)
        try:
            yield name
        finally:
            collection_operators.pop(name, None)

    return _temporary_operator


@pytest.fixture
def expected_explore_operators() -> list[str]:

    return ["random_walk", "ray_tune"]


@pytest.fixture(params=["all", "value"])
def randomWalkConf(
    request: pytest.FixtureRequest,
) -> DiscoveryOperationResourceConfiguration | None:

    import yaml

    with open("examples/ml-multi-cloud/randomwalk_ml_multicloud_operation.yaml") as f:
        d = yaml.load(f, Loader=SafeLoader)
        config = DiscoveryOperationResourceConfiguration.model_validate(d)

    if request.param == "all":
        config.operation.parameters.numberEntities = "all"

    return config


@pytest.fixture
def invalidRandomWalkConf() -> DiscoveryOperationResourceConfiguration:

    config = DiscoveryOperationResourceConfiguration.model_validate(
        yaml.load(
            pathlib.Path(
                "examples/ml-multi-cloud/randomwalk_ml_multicloud_operation.yaml"
            ).read_text(),
            Loader=SafeLoader,
        )
    )

    config.operation.parameters.numberEntities = 62

    return config


@pytest.fixture
def raytuneConf() -> DiscoveryOperationResourceConfiguration:

    import yaml

    with open("examples/ml-multi-cloud/raytune_ml_multicloud_operation.yaml") as f:
        d = yaml.load(f, Loader=SafeLoader)
        return DiscoveryOperationResourceConfiguration(**d)


@pytest.fixture(params=[RandomWalk, RayTune])
def optimizer_operator(
    request: pytest.FixtureRequest,
) -> type[RandomWalk] | type[RayTune]:

    return request.param


def _summarize_containers(
    containers: list[DataContainerResource],
    baseline: DataContainerResource,
    operationInfo: FunctionOperationInfo | None = None,
    *,
    parameters: GenericOperatorParameters,
) -> OperationOutput: ...


@pytest.fixture
def summarize_operator_name(
    temporary_operator: Callable[..., AbstractContextManager[str]],
) -> Iterator[str]:
    """Register a summarize operator with a list input and a scalar baseline.

    Args:
        temporary_operator: Fixture returning a context manager factory that registers a temporary operator.

    Yields:
        The name of the registered operator.
    """
    with temporary_operator(
        summarize.operators, summarize_operation, _summarize_containers
    ) as name:
        yield name
