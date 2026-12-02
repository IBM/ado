# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import typer

from ado.cli.utils.output.prints import console_print


def print_version() -> None:
    from importlib.metadata import version

    console_print(version("ado-core"))


def register_version_command(app: typer.Typer) -> None:
    """Register the 'version' command onto the given typer app.

    Args:
        app: The typer application to register the command on.
    """
    app.command(
        name="version",
        help="Display ado's version.",
    )(print_version)
