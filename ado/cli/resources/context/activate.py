# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import typer

from ado.cli.core.config import AdoConfiguration
from ado.cli.utils.output.prints import (
    ERROR,
    SUCCESS,
    WARN,
    console_print,
    context_not_in_available_contexts_error_str,
    green,
    magenta,
)


def activate_context(context_name: str, ado_configuration: AdoConfiguration) -> None:
    """Sets a registered context as the default context and stores the configuration.

    Reports that the context is already the default and returns if it is.

    Args:
        context_name: The name of the registered context to set as default.
        ado_configuration: The configuration in which to set the default context.

    Raises:
        typer.Exit: If the context is not registered or is not valid.
    """

    available_contexts = ado_configuration.available_contexts
    if context_name not in available_contexts:
        console_print(
            context_not_in_available_contexts_error_str(
                requested_context=context_name, available_contexts=available_contexts
            ),
            stderr=True,
        )
        raise typer.Exit(1)

    if ado_configuration.default_context == context_name:
        console_print(f"Context {context_name} is already the default.", stderr=True)
        return

    # Do not allow switching to an invalid context
    try:
        ado_configuration.project_context_model_for_context(context_name)
    except ValueError as e:
        context_path = ado_configuration.project_context_path_for_context(context_name)
        console_print(
            f"{ERROR}Context {magenta(context_name)} is not valid:\n\n{e}\n\n"
            f"{WARN}You must fix the context manually: {green(context_path)}"
        )
        raise typer.Exit(1) from e

    ado_configuration.default_context = context_name
    ado_configuration.store()
    console_print(f"{SUCCESS}Now using context {context_name}", stderr=True)
