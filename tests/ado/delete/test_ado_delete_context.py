# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import os
import pathlib
from collections.abc import Callable

from typer.testing import CliRunner

from ado.cli.core.cli import app as ado
from ado.cli.core.config import AdoConfiguration
from ado.metastore.project import ProjectContext


def test_delete_nonexistent_context(
    tmp_path: pathlib.Path,
    valid_ado_project_context: ProjectContext,
    create_active_ado_context: Callable[
        [CliRunner, pathlib.Path, ProjectContext], None
    ],
) -> None:
    runner = CliRunner()
    create_active_ado_context(
        runner=runner, path=tmp_path, project_context=valid_ado_project_context
    )

    nonexistent_name = "i-do-not-exist"
    result = runner.invoke(ado, ["delete", "context", nonexistent_name])
    assert result.exit_code == 1
    # Travis CI cannot capture output reliably
    if os.environ.get("CI", "false") != "true":
        assert (
            f"{nonexistent_name} is not in the available contexts."
            in result.output.strip()
        )


def test_delete_default_context_unsets_default_context(tmp_path: pathlib.Path) -> None:
    """Deleting the default context clears the stored default context.

    Args:
        tmp_path: Temporary directory unique to the test.
    """
    ado_configuration = AdoConfiguration.load(
        do_not_fail_on_available_contexts=True, _override_config_dir=tmp_path
    )
    assert ado_configuration.default_context == "local"

    result = CliRunner().invoke(
        ado,
        [
            "--override-ado-app-dir",
            str(tmp_path),
            "delete",
            "context",
            "local",
            "--no-delete-local-db",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "local" not in ado_configuration.available_contexts
    assert (
        AdoConfiguration.model_validate_json(
            ado_configuration.config_file.read_text()
        ).default_context
        is None
    )
