# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import typer

from ado.cli.commands.show_measurements import (
    register_show_measurements_command,
)
from ado.cli.commands.show_related import (
    register_show_related_command,
)
from ado.cli.commands.show_stats import (
    register_show_stats_command,
)
from ado.cli.commands.show_trace import (
    register_show_trace_command,
)

show_command = typer.Typer(
    no_args_is_help=True,
    help="""
    Display content related to one or more resources.

    See https://ibm.github.io/ado/latest/cli-reference/#ado-show for detailed
    documentation and examples.
    """,
    rich_markup_mode="rich",
)

register_show_measurements_command(show_command)
register_show_related_command(show_command)
register_show_stats_command(show_command)
register_show_trace_command(show_command)


def register_show_command(app: typer.Typer) -> None:
    """Register the 'show' command group onto the given typer app.

    Args:
        app: The typer application to register the command on.
    """
    app.add_typer(
        show_command,
        name="show",
        options_metavar="",
        no_args_is_help=True,
    )
