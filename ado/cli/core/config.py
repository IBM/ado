# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
from typing import Annotated

import pydantic
import typer
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:  # pragma: nocover
    from yaml import SafeLoader  # type: ignore[assignment]

import ado.metastore.project
from ado.cli.utils.input.parsers import resolve_path_or_identifier
from ado.cli.utils.output.prints import (
    ERROR,
    HINT,
    INFO,
    WARN,
    console_print,
    context_not_in_available_contexts_error_str,
    cyan,
    green,
    magenta,
)
from ado.metastore.project import ProjectContext
from ado.utilities.location import SQLiteStoreConfiguration

ADO_APP_NAME = "ado"
ADO_CONTEXTS_DIR_NAME = "contexts"
ADO_LOCAL_DBS_DIR_NAME = "databases"

ADO_DEFAULT_LOCAL_CONTEXT_NAME = "local"
ADO_CONFIG_FILE_NAME = "ado_cli_config.json"


class AdoConfiguration(pydantic.BaseModel):
    _app_dir: Path = Path(typer.get_app_dir(ADO_APP_NAME))
    _project_context: ProjectContext | None = None
    _context_override: ProjectContext | None = None
    _context_override_name: str | None = None
    default_context: Annotated[
        str | None,
        pydantic.Field(
            description="Name of the context used when no context override is given"
        ),
    ] = None

    @pydantic.model_validator(mode="before")
    @classmethod
    def remove_latest_resource_ids(cls, data: dict) -> dict:
        """Before validator to handle backwards compatibility with old config files.

        This validator strips the deprecated 'latest_resource_ids' field if present
        before validation occurs. This ensures old config files can be loaded without
        errors.

        Args:
            data: The raw configuration data to validate.

        Returns:
            The input data dictionary, with the deprecated 'latest_resource_ids'
            key removed if it was present.
        """
        # Strip deprecated field before validation
        if isinstance(data, dict) and "latest_resource_ids" in data:
            data.pop("latest_resource_ids")

        return data

    @pydantic.model_validator(mode="before")
    @classmethod
    def rename_active_context_to_default_context(cls, data: dict) -> dict:
        """Before validator to handle backwards compatibility with old config files.

        Old config files store the context set with ``ado context`` under the
        'active_context' key. This validator moves its value to 'default_context'
        so those files can be loaded.

        Args:
            data: The raw configuration data to validate.

        Returns:
            The input data dictionary, with the legacy 'active_context' key
            renamed to 'default_context' if it was present and 'default_context'
            was not.
        """
        if isinstance(data, dict) and "active_context" in data:
            legacy_value = data.pop("active_context")
            data.setdefault("default_context", legacy_value)

        return data

    @classmethod
    def load(
        cls,
        from_project_context: str | Path | None = None,
        do_not_fail_on_available_contexts: bool = False,
        _override_config_dir: Path | None = None,
    ) -> "AdoConfiguration":
        """Loads the AdoConfiguration from the default file or returns
        an instance with default values.

        Optionally allows creating an AdoConfiguration instance from
        a ProjectContext file or from the name of a registered context. A
        context loaded this way is an override for the current invocation only:
        it is exposed through ``project_context`` and ``context_in_use``, while
        ``default_context`` keeps the configured value and nothing is written
        to the configuration file.

        Args:
            from_project_context: The path of a project context file, or the name
                of a registered context, to load the context from instead of the
                default context. An existing file takes precedence over a
                registered context with the same name.
            do_not_fail_on_available_contexts: Whether to return the configuration
                instead of exiting when contexts are available but none is set as
                default.
            _override_config_dir: The directory to use as the configuration directory,
                instead of the default one.

        Returns:
            The loaded AdoConfiguration, with its project context and default
            context set. If no context is available to load, a default local
            context is created, set as the default and stored.

        Raises:
            typer.Abort: If the provided config directory override does not exist
                or is not a directory.
            typer.Exit: If the override is neither an existing file nor a
                registered context, if the project context is invalid, or if no
                default context is set.
        """
        # We need to instantiate an AdoConfiguration, as we could already
        # have a valid one on disk which contains the default context.
        ado_config = AdoConfiguration()

        # For testing, we might want to override the config directory
        if _override_config_dir:
            if not (_override_config_dir.exists() and _override_config_dir.is_dir()):
                console_print(
                    f"{ERROR}The provided config directory override does not exist or is not a directory",
                    stderr=True,
                )
                raise typer.Abort
            ado_config._app_dir = _override_config_dir

        if ado_config._app_dir.is_dir() and ado_config.config_file.is_file():
            ado_config = cls.model_validate_json(ado_config.config_file.read_text())

            # AP 04/06/2025:
            # As we overwrite the ado_config instance on which we had set the
            # config dir, we need to do so again.
            if _override_config_dir:
                ado_config._app_dir = _override_config_dir

        # Now that we have the AdoConfiguration instance, we need to set
        # the project_context (and possibly the default_context).
        # An override is resolved in this order:
        # 1. An existing file is a context file.
        # 2. A registered context name is loaded from the contexts directory.
        #    This is checked before the path-like check as context names
        #    can contain dots.
        # 3. An existing path that is not a file, or a value with a dot or
        #    path separator, is a missing file.
        # 4. Anything else is an unknown context name.
        is_override = from_project_context is not None
        if is_override:
            override_value = str(from_project_context)
            if (
                override_value in ado_config.available_contexts
                and not Path(override_value).is_file()
            ):
                context_path = ado_config.project_context_path_for_context(
                    override_value
                )
                ado_config._context_override_name = override_value
            else:
                override_path = Path(override_value)
                if override_path.exists() and not override_path.is_file():
                    console_print(
                        f"{ERROR}{override_value} does not exist or is not a file.",
                        stderr=True,
                    )
                    raise typer.Exit(1)

                try:
                    resolved_override = resolve_path_or_identifier(override_value)
                except FileNotFoundError as error:
                    console_print(f"{ERROR}{error}", stderr=True)
                    raise typer.Exit(1) from error

                if isinstance(resolved_override, str):
                    console_print(
                        context_not_in_available_contexts_error_str(
                            override_value, ado_config.available_contexts
                        ),
                        stderr=True,
                    )
                    raise typer.Exit(1)

                context_path = resolved_override
        else:
            context_path = ado_config.project_context_path_from_default_context()

        # If we have a context path, we will attempt to load it.
        # This can happen in two cases:
        # - We are being asked to load from a context file or name: it only
        #   overrides the context of this invocation and nothing is persisted.
        # - The configuration existed and had a default context: it is set as
        #   default context and stored.
        if context_path and context_path.is_file():
            try:
                project_context = ProjectContext.model_validate(
                    yaml.load(context_path.read_text(), Loader=SafeLoader)
                )
            except pydantic.ValidationError as e:
                error_message = (
                    f"{ERROR}The provided project context was not valid:\n\n{e}\n\n"
                    f"{WARN}You must fix the context manually: {green(context_path)}"
                )
                if not is_override:
                    error_message += (
                        f"\n{INFO}Your default context will be switched to "
                        f"{magenta('local')}"
                    )
                    ado_config.default_context = "local"
                    ado_config.store()
                console_print(error_message, stderr=True)
                raise typer.Exit(1) from e

            ado_config._project_context = project_context
            if is_override:
                ado_config._context_override = project_context
                return ado_config

            # The default context is the registered name of the context
            # (its file name), which can differ from the project field
            # inside the file. Keep the stored name so it isn't replaced.
            ado_config.store()
            return ado_config

        # At this point we don't have a context_path to load from.
        # If there are available contexts, we will tell the user to
        # choose one and move on. Otherwise, we will create, activate,
        # and store a default local context.
        if available_contexts := ado_config.available_contexts:
            # If the user is running ado context do not fail
            if do_not_fail_on_available_contexts:
                return ado_config

            console_print(
                f"{ERROR}No default context is set or the context file for it is missing.\n"
                f"{HINT}You can use {cyan('ado context')} to activate one of your available contexts: "
                f"{available_contexts}",
                stderr=True,
            )
            raise typer.Exit(1)

        console_print(
            f"{INFO}Initializing contexts - {cyan(ADO_DEFAULT_LOCAL_CONTEXT_NAME)} is now your default context.",
            stderr=True,
        )

        # We need the path to the SQLiteDB
        local_db_location = ado_config.local_dbs_dir / Path(
            f"{ADO_DEFAULT_LOCAL_CONTEXT_NAME}.db"
        )
        Path.mkdir(local_db_location.parent, parents=True, exist_ok=True)
        if local_db_location.exists():
            console_print(
                f"{INFO}Found a pre-existing database at {local_db_location}",
                stderr=True,
            )

        local_context = ProjectContext(
            project=ADO_DEFAULT_LOCAL_CONTEXT_NAME,
            metadataStore=SQLiteStoreConfiguration(
                path=str(local_db_location),
                database=ADO_DEFAULT_LOCAL_CONTEXT_NAME,
            ),
        )

        # Write the context to file
        ado_config.project_context_path_for_context(
            ADO_DEFAULT_LOCAL_CONTEXT_NAME
        ).write_text(local_context.model_dump_json())

        # Set the fields in the configuration
        ado_config._project_context = local_context
        ado_config.default_context = ADO_DEFAULT_LOCAL_CONTEXT_NAME

        # Store the configuration
        ado_config.store()
        return ado_config

    def store(self) -> None:
        Path.mkdir(self._app_dir, parents=True, exist_ok=True)
        self.config_file.write_text(self.model_dump_json())

    @property
    def project_context(self) -> ProjectContext | None:
        """Return the project context in use for this invocation."""
        return self._project_context

    @property
    def context_in_use(self) -> str | None:
        """Return the name of the context in use for this invocation.

        Returns:
            The registered name of an override selected by name, the project
            name of an override loaded from a file, or the default context when
            there is no override. None if there is no override and no default
            context.
        """
        if self._context_override is not None:
            return self._context_override_name or self._context_override.project

        return self.default_context

    @property
    def available_contexts(self) -> list[str]:
        """Get a list of available contexts.

        Returns:
            A list of strings representing the names of the available contexts.
        """
        Path.mkdir(self.contexts_dir, parents=True, exist_ok=True)
        return [
            file.removesuffix(".json")
            for file in os.listdir(self.contexts_dir)
            if not file.startswith(".")  # Required for macOS's .DS_Store files
        ]

    @property
    def config_file(self) -> Path:
        return self._app_dir / Path(ADO_CONFIG_FILE_NAME)

    @property
    def contexts_dir(self) -> Path:
        return self._app_dir / Path(ADO_CONTEXTS_DIR_NAME)

    @property
    def local_dbs_dir(self) -> Path:
        return self._app_dir / Path(ADO_LOCAL_DBS_DIR_NAME)

    def project_context_path_for_context(self, context_name: str) -> Path:
        """
        This function takes in a context name and returns the path to the project context file for that context.
        Note that this function does not check whether the context exists or not.

        Parameters:
            context_name: The name of the context.

        Returns:
            Path: The path to the project context file for the given context.

        Raises:
            ValueError: If the context name is empty.
        """

        if len(context_name) == 0:
            raise ValueError

        return self.contexts_dir / Path(f"{context_name}.json")

    def local_db_path_for_context(self, context_name: str) -> Path:
        """
        This function takes in a context name and returns the path to the local db for that context.
        Note that this function does not check whether the context exists or not.

        Parameters:
            context_name: The name of the context.

        Returns:
            Path: The path to the local db for the given context.

        Raises:
            ValueError: If the context name is empty.
        """

        if len(context_name) == 0:
            raise ValueError

        return self.local_dbs_dir / Path(f"{context_name}.db")

    def project_context_model_for_context(
        self, context_name: str
    ) -> ado.metastore.project.ProjectContext:
        """
        This function takes in a context name and returns the corresponding project context model.

        Args:
            context_name: The name of the context.

        Returns:
            The project context model for the given context.

        Raises:
            ValueError: If no context file exists for the given context name.
        """
        path = self.project_context_path_for_context(context_name)
        if not path or not path.is_file():
            raise ValueError(f"No context file exists for context {context_name}")

        return ado.metastore.project.ProjectContext.model_validate(
            yaml.load(
                self.project_context_path_for_context(context_name).read_text(),
                Loader=SafeLoader,
            )
        )

    def project_context_path_from_default_context(self) -> Path | None:
        """
        Get the path to the project context file for the default context.

        Returns:
            Path: The path to the project context file. None if there is no default context.
        """
        return (
            self.project_context_path_for_context(self.default_context)
            if self.default_context
            else None
        )
