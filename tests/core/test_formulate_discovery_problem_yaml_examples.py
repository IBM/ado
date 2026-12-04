# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests that ado-define-experiment-campaign YAML examples parse via ado pydantic models."""

import pathlib

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

from ado.core.actuatorconfiguration.config import ActuatorConfiguration
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.core.operation.config import DiscoveryOperationResourceConfiguration

YAML_EXAMPLES_SUBDIR = pathlib.Path("skills/ado-define-experiment-campaign/assets")

# Space YAML files: DiscoverySpaceConfiguration structure
# (sampleStoreIdentifier, entitySpace, experiments, metadata)
SPACE_YAML_PATTERNS = [
    "example1-space",
    "example2-space",
    "example3-space",
    "example4-space",
    "example5-space",
    "reference-pattern1-simple-space",
    "reference-pattern2-multiple-experiments",
    "reference-pattern3-parameterized",
    "reference-pattern4-optional-property",
    "reference-experiment-format",
    "skill-manual-structure",
    "error-fix-batch-size",
]

# Operation YAML files: DiscoveryOperationResourceConfiguration structure
# Uses random_walk operator (available in test env) or structural examples
OPERATION_YAML_PATTERNS = [
    "example1-operation",
    "example6-operation",
    "skill-operation-structure",
]

# Actuator config YAML files: ActuatorConfiguration structure
# Uses robotic_lab actuator (example plugin)
ACTUATOR_CONFIG_YAML_PATTERNS = [
    "skill-actuator-config-robotic-lab",
]


@pytest.mark.parametrize(
    "yaml_name",
    SPACE_YAML_PATTERNS,
    ids=SPACE_YAML_PATTERNS,
)
def test_agent_space_yaml_examples(agents_dir: pathlib.Path, yaml_name: str) -> None:
    """Each ado-define-experiment-campaign space YAML parses as DiscoverySpaceConfiguration.

    Args:
        agents_dir: Path to the repository's ``.agents`` directory.
        yaml_name: Name of the YAML example file, without extension.
    """
    path = agents_dir / YAML_EXAMPLES_SUBDIR / f"{yaml_name}.yaml"
    if not path.exists():
        pytest.skip(f"YAML file not found: {path}")
    data = yaml.load(path.read_text(), Loader=SafeLoader)
    config = DiscoverySpaceConfiguration.model_validate(data)
    assert config is not None


@pytest.mark.parametrize(
    "yaml_name",
    OPERATION_YAML_PATTERNS,
    ids=OPERATION_YAML_PATTERNS,
)
def test_agent_operation_yaml_examples(
    agents_dir: pathlib.Path, yaml_name: str
) -> None:
    """Each ado-define-experiment-campaign operation YAML parses as DiscoveryOperationResourceConfiguration.

    Args:
        agents_dir: Path to the repository's ``.agents`` directory.
        yaml_name: Name of the YAML example file, without extension.
    """
    path = agents_dir / YAML_EXAMPLES_SUBDIR / f"{yaml_name}.yaml"
    if not path.exists():
        pytest.skip(f"YAML file not found: {path}")
    data = yaml.load(path.read_text(), Loader=SafeLoader)
    config = DiscoveryOperationResourceConfiguration.model_validate(data)
    assert config is not None


@pytest.mark.parametrize(
    "yaml_name",
    ACTUATOR_CONFIG_YAML_PATTERNS,
    ids=ACTUATOR_CONFIG_YAML_PATTERNS,
)
def test_agent_actuator_config_yaml_examples(
    agents_dir: pathlib.Path, yaml_name: str
) -> None:
    """Each ado-define-experiment-campaign actuator config YAML parses as ActuatorConfiguration.

    Args:
        agents_dir: Path to the repository's ``.agents`` directory.
        yaml_name: Name of the YAML example file, without extension.
    """
    path = agents_dir / YAML_EXAMPLES_SUBDIR / f"{yaml_name}.yaml"
    if not path.exists():
        pytest.skip(f"YAML file not found: {path}")
    data = yaml.load(path.read_text(), Loader=SafeLoader)
    config = ActuatorConfiguration.model_validate(data)
    assert config is not None
