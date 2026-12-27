# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.cli.core.config import AdoConfiguration
from ado.core.document.config import DocumentConfiguration
from ado.metastore.project import ProjectContext
from ado.utilities.output import pydantic_model_as_yaml


# ado context
def test_ado_context_print_active_context(tmp_path: Path) -> None:
    """
    We expect ado to create the local context and have it as default.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "context",
        ],
    )

    assert result.exit_code == 0
    expected_output = (
        "INFO:   Initializing contexts - local is now your default context.\nlocal\n"
    )
    assert expected_output in result.output


def test_ado_context_override_sets_active_context(
    valid_ado_project_context: ProjectContext,
    tmp_path: Path,
    random_identifier: Callable[[], str],
) -> None:
    """
    We expect ado to print the context from valid_ado_project_context
    as the active context.

    Args:
        valid_ado_project_context: Project context the test runs against.
        tmp_path: Temporary directory unique to the test.
        random_identifier: Factory returning a random identifier string.
    """
    context_location = tmp_path / f"{random_identifier()}.yaml"
    context_location.write_text(pydantic_model_as_yaml(valid_ado_project_context))

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "-c",
            str(context_location),
            "context",
        ],
    )

    context_location.unlink()

    assert result.exit_code == 0
    assert result.output.strip() == valid_ado_project_context.project


def test_ado_context_override_does_not_modify_configuration(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado to leave the configuration file untouched when a context
    is provided with -c, while still using the override as the active context.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    override_location = tmp_path / "override.yaml"
    override_location.write_text(valid_ado_sqlite_context_yaml)
    configuration_before = ado_configuration.config_file.read_bytes()

    runner = CliRunner()
    for command in (["context"], ["contexts"], ["get", "spaces"]):
        result = runner.invoke(ado, ["-c", str(override_location), *command])
        assert result.exit_code == 0, result.output
        assert ado_configuration.config_file.read_bytes() == configuration_before

    context_result = runner.invoke(ado, ["-c", str(override_location), "context"])
    assert context_result.output.strip() == valid_ado_sqlite_project_context.project

    # Without -c the default context is the active one
    plain_context_result = runner.invoke(ado, ["context"])
    assert plain_context_result.output.strip() == "local"


def test_ado_context_invalid_override_does_not_modify_configuration(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado to fail on an invalid -c context file without switching the
    default context to local.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    configured_context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(
        configured_context_name
    ).write_text(valid_ado_sqlite_context_yaml)
    runner = CliRunner()
    assert runner.invoke(ado, ["context", configured_context_name]).exit_code == 0
    configuration_before = ado_configuration.config_file.read_bytes()

    invalid_override_location = tmp_path / "invalid.yaml"
    invalid_override_location.write_text("invalid yaml content")
    result = runner.invoke(ado, ["-c", str(invalid_override_location), "get", "spaces"])

    assert result.exit_code == 1
    assert "The provided project context was not valid:" in result.output
    assert "default context will be switched" not in result.output
    assert ado_configuration.config_file.read_bytes() == configuration_before
    assert (
        AdoConfiguration.model_validate_json(
            ado_configuration.config_file.read_text()
        ).default_context
        == configured_context_name
    )


def test_ado_context_override_activates_context_when_configured_context_differs(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado -c X context X to persist X as the default context when the
    default context (local) is a different one.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )
    override_location = tmp_path / "override.yaml"
    override_location.write_text(valid_ado_sqlite_context_yaml)

    runner = CliRunner()
    result = runner.invoke(ado, ["-c", str(override_location), "context", context_name])

    assert result.exit_code == 0, result.output
    assert f"Success! Now using context {context_name}" in result.output
    assert (
        AdoConfiguration.model_validate_json(
            ado_configuration.config_file.read_text()
        ).default_context
        == context_name
    )

    reactivate_result = runner.invoke(ado, ["context", context_name])
    assert reactivate_result.exit_code == 0, reactivate_result.output
    assert f"Context {context_name} is already the default." in reactivate_result.output


def test_ado_context_override_delete_keeps_different_default_context(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado -c X delete context X to leave the default context
    (local) untouched when it is a different one.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )
    override_location = tmp_path / "override.yaml"
    override_location.write_text(valid_ado_sqlite_context_yaml)

    runner = CliRunner()
    result = runner.invoke(
        ado, ["-c", str(override_location), "delete", "context", context_name]
    )

    assert result.exit_code == 0, result.output
    assert context_name not in ado_configuration.available_contexts
    assert (
        AdoConfiguration.model_validate_json(
            ado_configuration.config_file.read_text()
        ).default_context
        == "local"
    )


def test_ado_context_name_override_does_not_modify_configuration(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado -c <context name> to use the registered context for the context
    and contexts commands, without changing the configuration file.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )
    configuration_before = ado_configuration.config_file.read_bytes()

    runner = CliRunner()
    app_dir_args = ["--override-ado-app-dir", str(tmp_path)]

    context_result = runner.invoke(ado, [*app_dir_args, "-c", context_name, "context"])
    assert context_result.exit_code == 0, context_result.output
    assert context_result.output.strip() == context_name

    contexts_result = runner.invoke(
        ado, [*app_dir_args, "-c", context_name, "contexts"]
    )
    assert contexts_result.exit_code == 0, contexts_result.output
    marked_lines = [
        line for line in contexts_result.output.splitlines() if "✅" in line
    ]
    assert len(marked_lines) == 1
    assert context_name in marked_lines[0]

    overridden_configuration = AdoConfiguration.load(
        from_project_context=context_name, _override_config_dir=tmp_path
    )
    assert overridden_configuration.project_context == valid_ado_sqlite_project_context
    assert overridden_configuration.default_context == "local"

    assert ado_configuration.config_file.read_bytes() == configuration_before
    assert runner.invoke(ado, [*app_dir_args, "context"]).output.strip() == "local"


def test_ado_context_name_override_creates_resource_in_that_context(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado -c <context name> create to store the resource in the store
    of that context and not in the store of the default context.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )

    document_file = tmp_path / "document.json"
    document_file.write_text(
        DocumentConfiguration(
            content="# Report\n", metadata={"name": "Context override report"}
        ).model_dump_json()
    )

    runner = CliRunner()
    app_dir_args = ["--override-ado-app-dir", str(tmp_path)]
    create_result = runner.invoke(
        ado,
        [
            *app_dir_args,
            "-c",
            context_name,
            "create",
            "document",
            "-f",
            str(document_file),
        ],
    )
    assert create_result.exit_code == 0, create_result.output
    document_id = create_result.output.strip().rsplit(maxsplit=1)[-1]

    overridden_result = runner.invoke(
        ado, [*app_dir_args, "-c", context_name, "get", "documents"]
    )
    assert overridden_result.exit_code == 0, overridden_result.output
    assert document_id in overridden_result.output

    default_result = runner.invoke(ado, [*app_dir_args, "get", "documents"])
    assert default_result.exit_code == 0, default_result.output
    assert document_id not in default_result.output


@pytest.mark.parametrize("blank_override", ["", "   "])
def test_ado_context_blank_override_fails(tmp_path: Path, blank_override: str) -> None:
    """
    We expect ado -c with an empty or blank value to fail with a usage error
    instead of using the default context, leaving the configuration file
    untouched.

    Args:
        tmp_path: Temporary directory unique to the test.
        blank_override: The empty or blank value passed to -c.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    configuration_before = ado_configuration.config_file.read_bytes()

    runner = CliRunner()
    result = runner.invoke(
        ado,
        ["--override-ado-app-dir", str(tmp_path), "-c", blank_override, "context"],
    )

    assert result.exit_code == 2
    assert "must not be empty or blank" in result.output
    assert ado_configuration.config_file.read_bytes() == configuration_before


def test_ado_create_context_with_override_sets_default_when_none_is_set(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado -c <file> create context to set the created context as the
    default context when no default context is set, even though the override
    is the active context of the invocation.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    override_location = tmp_path / "override.yaml"
    override_location.write_text(
        ado_configuration.project_context_path_for_context("local").read_text()
    )
    ado_configuration.config_file.unlink()
    context_file = tmp_path / "new-context.yaml"
    context_file.write_text(valid_ado_sqlite_context_yaml)

    runner = CliRunner()
    result = runner.invoke(
        ado,
        [
            "--override-ado-app-dir",
            str(tmp_path),
            "-c",
            str(override_location),
            "create",
            "context",
            "-f",
            str(context_file),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (
        AdoConfiguration.model_validate_json(
            ado_configuration.config_file.read_text()
        ).default_context
        == valid_ado_sqlite_project_context.project
    )


def test_ado_context_unknown_name_override_fails(tmp_path: Path) -> None:
    """
    We expect ado -c <unknown name> to exit with code 1 and, when no contexts
    are registered, to hint at creating one instead of listing an empty list.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    runner = CliRunner()
    result = runner.invoke(
        ado,
        ["--override-ado-app-dir", str(tmp_path), "-c", "unknown", "get", "spaces"],
    )

    assert result.exit_code == 1
    assert "unknown is not in the available contexts" in result.output
    assert "[]" not in result.output
    assert "There are no available contexts" in result.output
    assert "ado create context" in result.output


def test_ado_configuration_load_prefers_existing_file_over_context_name(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    We expect an existing file to win over a registered context with the same
    name as the override value.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
        monkeypatch: Pytest fixture used to change the working directory.
    """
    ambiguous_name = "shared"
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    ado_configuration.project_context_path_for_context(ambiguous_name).write_text(
        valid_ado_sqlite_context_yaml.replace(
            f"project: {valid_ado_sqlite_project_context.project}",
            "project: registered-context",
        )
    )
    (tmp_path / ambiguous_name).write_text(valid_ado_sqlite_context_yaml)
    monkeypatch.chdir(tmp_path)

    overridden_configuration = AdoConfiguration.load(
        from_project_context=ambiguous_name, _override_config_dir=tmp_path
    )

    assert overridden_configuration.context_in_use == (
        valid_ado_sqlite_project_context.project
    )


def test_ado_configuration_load_resolves_registered_context_name_with_dot(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect a registered context whose name contains a dot to resolve as a
    context name rather than being rejected as a missing file.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    dotted_name = "proj.v2"
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    ado_configuration.project_context_path_for_context(dotted_name).write_text(
        valid_ado_sqlite_context_yaml.replace(
            valid_ado_sqlite_project_context.project, dotted_name
        )
    )

    overridden_configuration = AdoConfiguration.load(
        from_project_context=dotted_name, _override_config_dir=tmp_path
    )

    assert overridden_configuration.context_in_use == dotted_name


def test_ado_configuration_load_unknown_context_name_lists_available_contexts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    We expect an unknown context name to exit with code 1, list the available
    contexts, and leave the configuration file untouched.

    Args:
        tmp_path: Temporary directory unique to the test.
        capsys: Pytest fixture capturing the output.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    configuration_before = ado_configuration.config_file.read_bytes()
    capsys.readouterr()

    with pytest.raises(typer.Exit) as exit_info:
        AdoConfiguration.load(
            from_project_context="unknown", _override_config_dir=tmp_path
        )

    assert exit_info.value.exit_code == 1
    error_output = capsys.readouterr().err
    assert "unknown is not in the available contexts" in error_output
    assert "['local']" in error_output
    assert ado_configuration.config_file.read_bytes() == configuration_before


@pytest.mark.parametrize(
    "path_like_value",
    ["missing.yaml", "missing/context", "./a_directory", "a_directory"],
)
def test_ado_configuration_load_path_like_override_must_be_an_existing_file(
    tmp_path: Path,
    path_like_value: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    We expect an override that looks like a path but is missing or is a
    directory to exit with code 1 and report that it is not a file.

    Args:
        tmp_path: Temporary directory unique to the test.
        path_like_value: The override value to load.
        capsys: Pytest fixture capturing the output.
        monkeypatch: Pytest fixture used to change the working directory.
    """
    (tmp_path / "a_directory").mkdir()
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    configuration_before = ado_configuration.config_file.read_bytes()
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()

    with pytest.raises(typer.Exit) as exit_info:
        AdoConfiguration.load(
            from_project_context=path_like_value, _override_config_dir=tmp_path
        )

    assert exit_info.value.exit_code == 1
    assert "does not exist or is not a file" in capsys.readouterr().err
    assert ado_configuration.config_file.read_bytes() == configuration_before


def test_ado_configuration_load_invalid_registered_context_does_not_modify_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    We expect an invalid registered context named by the override to exit with
    code 1 and the validation error, without changing the default context.

    Args:
        tmp_path: Temporary directory unique to the test.
        capsys: Pytest fixture capturing the output.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    ado_configuration.project_context_path_for_context("broken").write_text(
        "invalid yaml content"
    )
    configuration_before = ado_configuration.config_file.read_bytes()
    capsys.readouterr()

    with pytest.raises(typer.Exit) as exit_info:
        AdoConfiguration.load(
            from_project_context="broken", _override_config_dir=tmp_path
        )

    assert exit_info.value.exit_code == 1
    error_output = capsys.readouterr().err
    assert "The provided project context was not valid" in error_output
    assert "default context will be switched" not in error_output
    assert ado_configuration.config_file.read_bytes() == configuration_before


def test_ado_configuration_migrates_legacy_active_context_key(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado to read the default context from a configuration file that
    uses the legacy active_context key, and to write it back as default_context.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )
    ado_configuration.config_file.write_text(
        json.dumps({"active_context": context_name})
    )

    result = CliRunner().invoke(ado, ["context"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == context_name
    stored_configuration = json.loads(ado_configuration.config_file.read_text())
    assert stored_configuration == {"default_context": context_name}


def test_ado_context_cannot_set_nonexisting_context(
    tmp_path: Path,
) -> None:
    """
    We expect ado to disallow setting a context that does not exist.

    Args:
        tmp_path: Temporary directory unique to the test.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create empty contexts where ado expects them, so they appear
    # in the list of available contexts
    ado_configuration.project_context_path_for_context("first-context").touch()
    ado_configuration.project_context_path_for_context("second-context").touch()

    runner = CliRunner()
    available_contexts = sorted(["local", "first-context", "second-context"])

    # We try to activate a "third-context", which does not exist
    activate_nonexistent_context_result = runner.invoke(
        ado,
        ["context", "third-context"],
    )
    assert activate_nonexistent_context_result.exit_code == 1
    activate_nonexistent_context_expected_output = (
        "ERROR:  third-context is not in the available contexts.\n"
        f"HINT:   The available contexts are {available_contexts}\n"
    )
    assert (
        activate_nonexistent_context_result.output
        == activate_nonexistent_context_expected_output
    )


def test_ado_context_set_context(
    tmp_path: Path, valid_ado_mysql_context_yaml: str
) -> None:
    """
    We expect ado to allow activating contexts

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_mysql_context_yaml: YAML content of an ado context backed by MySQL.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create empty contexts where ado expects them, so they appear
    # in the list of available contexts
    ado_configuration.project_context_path_for_context("first-context").write_text(
        valid_ado_mysql_context_yaml
    )
    ado_configuration.project_context_path_for_context("second-context").write_text(
        valid_ado_mysql_context_yaml
    )

    runner = CliRunner()
    activate_context_result = runner.invoke(
        ado,
        ["context", "second-context"],
    )
    assert activate_context_result.exit_code == 0
    activate_context_expected_output = "Success! Now using context second-context\n"
    assert activate_context_result.output == activate_context_expected_output


def test_ado_context_keeps_name_that_differs_from_project(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado to keep a context's registered name as the default context
    when it differs from the project field inside the context file.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    context_name = "alias"
    assert context_name != valid_ado_sqlite_project_context.project
    ado_configuration.project_context_path_for_context(context_name).write_text(
        valid_ado_sqlite_context_yaml
    )

    runner = CliRunner()
    activate_result = runner.invoke(ado, ["context", context_name])
    assert activate_result.exit_code == 0, activate_result.output

    # Loading the default context must not replace its name with the
    # project field, so later commands still find it
    for command in (["context"], ["get", "spaces"], ["context"]):
        result = runner.invoke(ado, command)
        assert result.exit_code == 0, result.output

    context_result = runner.invoke(ado, ["context"])
    assert context_result.output.strip() == context_name
    stored_configuration = json.loads(ado_configuration.config_file.read_text())
    assert stored_configuration["default_context"] == context_name


def test_ado_context_keeps_copied_context_as_default(
    tmp_path: Path,
    valid_ado_sqlite_context_yaml: str,
    valid_ado_sqlite_project_context: ProjectContext,
) -> None:
    """
    We expect ado to keep a copied context as the default context instead of
    switching back to the context named after its project field.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_sqlite_context_yaml: YAML content of a valid SQLite context.
        valid_ado_sqlite_project_context: The ProjectContext described by that YAML.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    original_name = valid_ado_sqlite_project_context.project
    copy_name = "local-copy"
    for context_name in (original_name, copy_name):
        ado_configuration.project_context_path_for_context(context_name).write_text(
            valid_ado_sqlite_context_yaml
        )

    runner = CliRunner()
    activate_result = runner.invoke(ado, ["context", copy_name])
    assert activate_result.exit_code == 0, activate_result.output

    for _ in range(2):
        context_result = runner.invoke(ado, ["context"])
        assert context_result.exit_code == 0, context_result.output
        assert context_result.output.strip() == copy_name

    # Selecting it explicitly by name must show the same name
    override_result = runner.invoke(ado, ["-c", copy_name, "context"])
    assert override_result.exit_code == 0, override_result.output
    assert override_result.output.strip() == copy_name

    contexts_result = runner.invoke(
        ado, ["-c", copy_name, "get", "contexts", "-o", "csv"]
    )
    assert contexts_result.exit_code == 0, contexts_result.output
    assert f"{copy_name},True" in contexts_result.output
    assert f"{original_name},False" in contexts_result.output

    stored_configuration = json.loads(ado_configuration.config_file.read_text())
    assert stored_configuration["default_context"] == copy_name


def test_ado_context_cannot_set_invalid_context(tmp_path: Path) -> None:
    """
    We expect ado to disallow setting a context that is invalid (exists but has invalid content).

    Args:
        tmp_path: Temporary directory unique to the test.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create an invalid context (just touch the file, making it empty/invalid)
    ado_configuration.project_context_path_for_context("invalid-context").touch()

    runner = CliRunner()
    # Try to activate the invalid context
    activate_invalid_context_result = runner.invoke(
        ado,
        ["context", "invalid-context"],
    )
    assert activate_invalid_context_result.exit_code == 1
    # Check that the error message indicates the context is not valid
    assert "ERROR" in activate_invalid_context_result.output
    assert (
        "Context invalid-context is not valid:"
        in activate_invalid_context_result.output
    )
    assert "WARN" in activate_invalid_context_result.output
    assert (
        "You must fix the context manually:" in activate_invalid_context_result.output
    )


def test_ado_switches_to_local_when_active_context_becomes_invalid(
    tmp_path: Path, valid_ado_mysql_context_yaml: str
) -> None:
    """
    We expect ado to switch back to local context when the active context becomes invalid.

    Args:
        tmp_path: Temporary directory unique to the test.
        valid_ado_mysql_context_yaml: YAML content of an ado context backed by MySQL.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create a valid context and activate it
    ado_configuration.project_context_path_for_context("valid-context").write_text(
        valid_ado_mysql_context_yaml
    )

    runner = CliRunner()
    activate_context_result = runner.invoke(
        ado,
        ["context", "valid-context"],
    )
    assert activate_context_result.exit_code == 0

    # Now we corrupt the active context by overwriting it with invalid content
    ado_configuration.project_context_path_for_context("valid-context").write_text(
        "invalid yaml content"
    )

    # Try to run any ado command (e.g., ado get spaces)
    get_spaces_result = runner.invoke(
        ado,
        ["get", "spaces"],
    )
    assert get_spaces_result.exit_code == 1
    # Check that the error message indicates the context is not valid
    assert "ERROR" in get_spaces_result.output
    assert "The provided project context was not valid:" in get_spaces_result.output
    assert "WARN" in get_spaces_result.output
    assert "You must fix the context manually:" in get_spaces_result.output
    assert "INFO" in get_spaces_result.output
    assert "Your default context will be switched to local" in get_spaces_result.output

    # Verify that the active context has been switched back to local
    check_context_result = runner.invoke(
        ado,
        ["context"],
    )
    assert check_context_result.exit_code == 0
    assert check_context_result.output.strip() == "local"


# ado ctx (hidden alias of ado context)
def test_ado_ctx_does_not_fail_when_no_context_is_active(tmp_path: Path) -> None:
    """
    We expect ado ctx to behave like ado context when contexts exist but none
    is active: it reports that there is no active context instead of failing
    because no default context is set.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    ado_configuration.config_file.unlink()

    runner = CliRunner()
    args = ["--override-ado-app-dir", str(tmp_path)]
    context_result = runner.invoke(ado, [*args, "context"])
    ctx_result = runner.invoke(ado, [*args, "ctx"])

    assert ctx_result.exit_code == context_result.exit_code == 1
    assert ctx_result.output == context_result.output
    assert "There is no active context." in ctx_result.output


def test_ado_ctx_is_hidden_from_help() -> None:
    """
    We expect ado ctx to be absent from ado --help while ado context is listed,
    and ado ctx --help to behave like ado context --help.
    """
    runner = CliRunner()
    help_result = runner.invoke(ado, ["--help"])
    assert help_result.exit_code == 0

    command_names = [
        line.split()[1]
        for line in help_result.output.splitlines()
        if line.startswith("│ ") and len(line.split()) > 1
    ]
    assert "context" in command_names
    assert "ctx" not in command_names

    ctx_help_result = runner.invoke(ado, ["ctx", "--help"])
    assert ctx_help_result.exit_code == 0
    assert "View or set the active context." in ctx_help_result.output
    assert "context_name" in ctx_help_result.output


# ado contexts
def test_ado_contexts_list_contexts(tmp_path: Path) -> None:
    """
    We expect ado to list three contexts

    Args:
        tmp_path: Temporary directory unique to the test.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create empty contexts where ado expects them, so they appear
    # in the list of available contexts
    ado_configuration.project_context_path_for_context("first-context").touch()
    ado_configuration.project_context_path_for_context("second-context").touch()

    runner = CliRunner()

    # Test with the default (rich) output
    ado_contexts_default_output_result = runner.invoke(
        ado,
        [
            "contexts",
        ],
    )
    assert ado_contexts_default_output_result.exit_code == 0
    ado_contexts_default_output_expected_output = (
        "┌───────┬────────────────┬────────┐\n"
        "│ INDEX │ CONTEXT        │ ACTIVE │\n"
        "├───────┼────────────────┼────────┤\n"
        "│ 0     │ first-context  │        │\n"
        "│ 1     │ local          │ ✅     │\n"
        "│ 2     │ second-context │        │\n"
        "└───────┴────────────────┴────────┘\n"
    )
    assert (
        ado_contexts_default_output_result.output
        == ado_contexts_default_output_expected_output
    )

    # Test with the name output format
    ado_contexts_name_output_result = runner.invoke(
        ado,
        ["contexts", "-o", "name"],
    )
    assert ado_contexts_name_output_result.exit_code == 0
    ado_contexts_name_output_expected_output = "first-context\nlocal\nsecond-context\n"
    assert (
        ado_contexts_name_output_result.output
        == ado_contexts_name_output_expected_output
    )


def test_ado_contexts_list_contexts_with_context_and_empty_dir_override(
    valid_ado_project_context: ProjectContext,
    random_identifier: Callable[[], str],
    tmp_path: Path,
) -> None:
    """
    We expect ado to fail as there are no contexts available
    in the tmp_path directory.

    Args:
        valid_ado_project_context: Project context the test runs against.
        random_identifier: Factory returning a random identifier string.
        tmp_path: Temporary directory unique to the test.
    """
    context_location = tmp_path / f"{random_identifier()}.yaml"
    context_location.write_text(pydantic_model_as_yaml(valid_ado_project_context))

    runner = CliRunner()
    ado_contexts_result = runner.invoke(
        ado,
        [
            "-c",
            context_location,
            "contexts",
        ],
    )
    assert ado_contexts_result.exit_code == 1
    ado_contexts_expected_output = (
        "WARN:   There are no contexts available.\n"
        "HINT:   You can create a context with ado create context\n"
    )
    assert ado_contexts_result.output == ado_contexts_expected_output

    # Test with the name output format
    ado_contexts_name_output_result = runner.invoke(
        ado,
        [
            "-c",
            context_location,
            "contexts",
            "-o",
            "name",
        ],
    )
    assert ado_contexts_name_output_result.exit_code == 1
    ado_contexts_name_output_expected_output = (
        "WARN:   There are no contexts available.\n"
        "HINT:   You can create a context with ado create context\n"
    )
    assert (
        ado_contexts_name_output_result.output
        == ado_contexts_name_output_expected_output
    )


def test_ado_contexts_list_contexts_with_context_and_valid_dir_override(
    valid_ado_project_context: ProjectContext,
    random_identifier: Callable[[], str],
    tmp_path: Path,
) -> None:
    """
    We expect ado to list the available contexts.

    The overridden context will not be in the output, but will be printed
    as the active context. The simple output will not have it.

    As the overriding context will be the default, the rich print will not
    have a star to mark the active context.

    Args:
        valid_ado_project_context: Project context the test runs against.
        random_identifier: Factory returning a random identifier string.
        tmp_path: Temporary directory unique to the test.
    """

    # By initializing AdoConfiguration in the tmp_path, the "local"
    # context will be automatically created, along with the folder
    # structure.
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )

    # We create contexts where ado expects them, so they appear
    # in the list of available contexts
    valid_context_yaml = pydantic_model_as_yaml(valid_ado_project_context)
    ado_configuration.project_context_path_for_context("first-context").write_text(
        valid_context_yaml
    )
    ado_configuration.project_context_path_for_context("second-context").write_text(
        valid_context_yaml
    )

    # We prepare our override context
    context_location = tmp_path / f"{random_identifier()}.yaml"
    context_location.write_text(valid_context_yaml)

    runner = CliRunner()
    # Test with the default (rich) output
    ado_contexts_default_output_result = runner.invoke(
        ado,
        [
            "-c",
            context_location,
            "contexts",
        ],
    )
    assert ado_contexts_default_output_result.exit_code == 0
    ado_contexts_default_output_expected_output = (
        "┌───────┬────────────────┬────────┐\n"
        "│ INDEX │ CONTEXT        │ ACTIVE │\n"
        "├───────┼────────────────┼────────┤\n"
        "│ 0     │ first-context  │        │\n"
        "│ 1     │ local          │        │\n"
        "│ 2     │ second-context │        │\n"
        "└───────┴────────────────┴────────┘\n"
    )
    assert (
        ado_contexts_default_output_result.output
        == ado_contexts_default_output_expected_output
    )

    # Test with the name output format
    ado_contexts_name_output_result = runner.invoke(
        ado,
        [
            "-c",
            context_location,
            "contexts",
            "-o",
            "name",
        ],
    )
    assert ado_contexts_name_output_result.exit_code == 0
    ado_contexts_name_output_expected_output = "first-context\nlocal\nsecond-context\n"
    assert (
        ado_contexts_name_output_result.output
        == ado_contexts_name_output_expected_output
    )
