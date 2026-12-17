# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import pathlib
import sys
from collections.abc import Callable

import pytest
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]
from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.core.discoveryspace.config import DiscoverySpaceConfiguration
from ado.modules.actuators import custom_experiments
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty


def test_template_space(
    tmp_path: pathlib.Path, random_identifier: Callable[[], str]
) -> None:
    runner = CliRunner()
    file_name = tmp_path / random_identifier()
    result = runner.invoke(
        ado,
        [
            "template",
            "space",
            "--output-file",
            file_name,
        ],
    )
    assert result.exit_code == 0
    assert f"Success! File saved as {file_name}" in result.output

    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(file_name.read_text(), Loader=SafeLoader)
    )
    assert space_configuration.sampleStoreIdentifier == "default"


def test_template_space_from_experiment(
    tmp_path: pathlib.Path, random_identifier: Callable[[], str]
) -> None:
    runner = CliRunner()
    file_name = tmp_path / random_identifier()
    result = runner.invoke(
        ado,
        [
            "template",
            "space",
            "--from-experiment",
            "peptide_mineralization",
            "--output-file",
            file_name,
        ],
    )
    assert result.exit_code == 0
    assert f"Success! File saved as {file_name}" in result.output

    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(file_name.read_text(), Loader=SafeLoader)
    )
    assert (
        space_configuration.experiments[0].experimentIdentifier
        == "peptide_mineralization"
    )
    assert space_configuration.experiments[0].actuatorIdentifier == "robotic_lab"
    assert space_configuration.experiments[0].experimentVersion == "1.0.0"
    assert space_configuration.sampleStoreIdentifier == "default"
    assert len(space_configuration.entitySpace) == 3


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="ado-vllm-performance requires Python >= 3.11",
)
def test_template_space_from_vllm_experiment(
    tmp_path: pathlib.Path, random_identifier: Callable[[], str]
) -> None:
    runner = CliRunner()
    file_name = tmp_path / random_identifier()
    result = runner.invoke(
        ado,
        [
            "template",
            "space",
            "--from-experiment",
            "vllm-bench-deployment",
            "--output-file",
            file_name,
        ],
    )
    assert result.exit_code == 0, result.output
    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(file_name.read_text(), Loader=SafeLoader)
    )
    assert (
        space_configuration.experiments[0].experimentIdentifier
        == "vllm-bench-deployment"
    )
    assert space_configuration.experiments[0].actuatorIdentifier == "vllm_performance"


def test_template_space_from_experiment_with_actuator_prefix(
    tmp_path: pathlib.Path, random_identifier: Callable[[], str]
) -> None:
    """Actuator prefix in --from-experiment disambiguates multi-actuator ids.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        random_identifier: Fixture providing a callable that generates random identifiers.
    """
    runner = CliRunner()
    file_name = tmp_path / random_identifier()
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            tmp_path,
            "template",
            "space",
            "--from-experiment",
            "robotic_lab.peptide_mineralization",
            "--output-file",
            file_name,
        ],
    )
    assert result.exit_code == 0
    assert f"Success! File saved as {file_name}" in result.output

    space_configuration = DiscoverySpaceConfiguration.model_validate(
        yaml.load(file_name.read_text(), Loader=SafeLoader)
    )
    assert (
        space_configuration.experiments[0].experimentIdentifier
        == "peptide_mineralization"
    )
    assert space_configuration.experiments[0].actuatorIdentifier == "robotic_lab"
    assert space_configuration.experiments[0].experimentVersion == "1.0.0"


def test_template_space_from_experiment_minified_domains(
    tmp_path: pathlib.Path, random_identifier: Callable[[], str]
) -> None:
    """Template output omits variableType and null fields from each property domain.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        random_identifier: Fixture providing a callable that generates random identifiers.
    """
    runner = CliRunner()
    file_name = tmp_path / random_identifier()
    result = runner.invoke(
        ado,
        [
            "template",
            "space",
            "--from-experiment",
            "peptide_mineralization",
            "--output-file",
            file_name,
        ],
    )
    assert result.exit_code == 0

    raw = yaml.load(file_name.read_text(), Loader=SafeLoader)
    for prop_entry in raw.get("entitySpace", []):
        prop_name = prop_entry.get("identifier", "<unknown>")
        domain_dict = prop_entry.get("propertyDomain", {})
        assert "variableType" not in domain_dict, (
            f"variableType should be absent from {prop_name!r} in template output"
        )
        assert (
            "domainRange" not in domain_dict or domain_dict["domainRange"] is not None
        ), f"domainRange should be absent (or non-null) in {prop_name!r}"
        assert "interval" not in domain_dict or domain_dict["interval"] is not None, (
            f"interval should be absent (or non-null) in {prop_name!r}"
        )
        prob_fn = domain_dict.get("probabilityFunction", {})
        assert "parameters" not in prob_fn or prob_fn["parameters"] is not None, (
            f"probabilityFunction.parameters should be absent (or non-null) in {prop_name!r}"
        )


def test_template_space_from_experiments_with_disjoint_domains(
    isolated_custom_experiment_registry: None,
) -> None:
    """Template creation fails cleanly when experiments require disjoint domains.

    Args:
        isolated_custom_experiment_registry: Fixture that removes the experiments
            registered by this test when it ends.
    """
    shared_property_low = ConstitutiveProperty(
        identifier="shared_input",
        propertyDomain=PropertyDomain(
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
            domainRange=[0, 5],
        ),
    )
    shared_property_high = ConstitutiveProperty(
        identifier="shared_input",
        propertyDomain=PropertyDomain(
            variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
            domainRange=[10, 20],
        ),
    )

    @custom_experiments.custom_experiment(
        output_property_identifiers=["disjoint_low_output"],
        required_properties=[shared_property_low],
    )
    def disjoint_low_exp(shared_input: float) -> dict[str, float]:
        """Return the input unchanged.

        Args:
            shared_input: Value of the shared constitutive input.

        Returns:
            Dictionary with ``disjoint_low_output`` set to ``shared_input``.
        """
        return {"disjoint_low_output": shared_input}

    @custom_experiments.custom_experiment(
        output_property_identifiers=["disjoint_high_output"],
        required_properties=[shared_property_high],
    )
    def disjoint_high_exp(shared_input: float) -> dict[str, float]:
        """Return the input unchanged.

        Args:
            shared_input: Value of the shared constitutive input.

        Returns:
            Dictionary with ``disjoint_high_output`` set to ``shared_input``.
        """
        return {"disjoint_high_output": shared_input}

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "template",
            "space",
            "--from-experiment",
            "disjoint_low_exp",
            "--from-experiment",
            "disjoint_high_exp",
        ],
    )
    assert result.exit_code == 1
    assert (
        "Cannot create template from experiments with incompatible domains"
        in result.output
    )
    assert "shared_input" in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, ValueError)
