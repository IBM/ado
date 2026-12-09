# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import enum
import os
import pathlib
from collections.abc import Callable
from typing import TypeVar

import typer

from ado.cli.utils.resources.mappings import (
    cli_shorthands_to_cli_names,
)

T = TypeVar("T", bound=enum.Enum)


def reject_blank_string(value: str | None) -> str | None:
    """Validates that a Typer option value, when provided, is not empty or blank.

    Args:
        value: The option value, or None if the option was not provided.

    Returns:
        The value unchanged.

    Raises:
        typer.BadParameter: If the value is empty or contains only whitespace.
    """
    if value is not None and value.strip() == "":
        raise typer.BadParameter("must not be empty or blank")

    return value


def parse_key_value_pairs(
    pairs: list[str] | None,
    separator: str = "=",
    allow_only_key: bool = False,
    invert_key_value: bool = False,
) -> list[dict[str, str | None]]:
    """
    Converts a list of key-value pairs into a list of dictionaries.

    Args:
        pairs: A list of strings representing key-value pairs.
        separator: The separator character used to split the key-value pairs. Defaults to "="
        allow_only_key: Whether to allow only keys without values. Defaults to False.
        invert_key_value: Whether to invert the key-value pairs. Defaults to False.

    Returns:
        list[dict[str, Optional[str]]]: A list of dictionaries containing the key-value pairs.

    Raises:
        ValueError: If a pair cannot be split by the separator and allow_only_key is False.
    """
    result = []

    if not pairs:
        return result

    for pair in pairs:
        split_result = pair.split(sep=separator)
        if len(split_result) != 2:  # noqa: PLR2004
            # There are instances where we want to allow just one element
            if allow_only_key and len(split_result) == 1:
                result.append({split_result[0]: None})
                continue

            # If we don't, we raise an exception
            raise ValueError(f"Key/Value pairs must be in form key{separator}value")

        if invert_key_value:
            result.append({split_result[1]: split_result[0]})
        else:
            result.append({split_result[0]: split_result[1]})

    return result


def resource_shorthands_to_full_names(value: str) -> str:
    """
    Resolves a resource shorthand to its full CLI name.

    Args:
        value: The shorthand or full CLI name of a resource.

    Returns:
        str: The full CLI name corresponding to the shorthand if found;
        otherwise, returns the original value.
    """
    return cli_shorthands_to_cli_names.get(value, value)


def enum_choice_parser(
    enum_type: type[T],
    case_sensitive: bool = True,
    resolve_shorthands: bool = False,
    handle_plurals: bool = False,
) -> Callable[[str], T]:
    """
    Create a parser function for enum choices with optional transformations.

    Args:
        enum_type: The enum class to create choices from
        case_sensitive: Whether the choice matching should be case sensitive
        resolve_shorthands: Whether to resolve CLI shorthands to full names
        handle_plurals: Whether to strip trailing 's' for plural forms

    Returns:
        A parser function that validates input and returns the matching enum member
    """
    choices = [member.value for member in enum_type]

    def parser(value: str) -> T:
        resolved_value = value

        # Apply transformations in order
        if handle_plurals:
            resolved_value = resolved_value.removesuffix("s")

        if resolve_shorthands:
            resolved_value = resource_shorthands_to_full_names(resolved_value)

        # Case-insensitive matching
        if not case_sensitive:
            resolved_lower = resolved_value.lower()
            for choice in choices:
                if choice.lower() == resolved_lower:
                    return enum_type(choice)

        # Exact match
        if resolved_value in choices:
            return enum_type(resolved_value)

        # Build error message
        error_msg = f"Invalid choice: '{value}'"
        if resolved_value != value:
            error_msg += f" (resolved to '{resolved_value}')"
        error_msg += f". Choose from: {', '.join(choices)}"

        raise typer.BadParameter(error_msg)

    return parser


def enum_choice_with_shorthand_parser(
    enum_type: type[T], case_sensitive: bool = True
) -> Callable[[str], T]:
    """
    Create a parser function that resolves shorthands and returns the matching enum member.

    Args:
        enum_type: The enum class to create choices from
        case_sensitive: Whether the choice matching should be case sensitive

    Returns:
        A parser function that resolves shorthands and returns the enum member
    """
    return enum_choice_parser(enum_type, case_sensitive, resolve_shorthands=True)


INPUT_QUALIFIER_SEPARATOR = ":"


def resolve_path_or_identifier(value: str) -> pathlib.Path | str:
    """Interpret *value* as an existing file path or a plain identifier.

    A value that names an existing file is returned as a ``Path``. A value that
    contains a ``.`` or path separator but is not an existing file raises
    ``FileNotFoundError``. Other values are returned unchanged as identifiers.

    Args:
        value: A resource identifier or a path to a configuration file.

    Returns:
        The file path when *value* names an existing file, otherwise *value*.

    Raises:
        FileNotFoundError: If *value* looks like a path but is not an existing file.
    """
    value_as_path = pathlib.Path(value)
    if value_as_path.exists() and value_as_path.is_file():
        return value_as_path
    if "." in value or os.sep in value:
        raise FileNotFoundError(f"{value} does not exist or is not a file.")
    return value


def split_input_qualifier(value: str) -> tuple[str, str | None]:
    """Split an ``[INPUT:]KIND`` string into its kind and optional input name.

    The qualified form follows a Python annotation: the input name comes before
    the kind, as in ``reference:discoveryspace``.

    Args:
        value: The string to split.

    Returns:
        The kind part and the input name, or ``None`` when no qualifier is given.

    Raises:
        ValueError: If the value has more than one separator, the kind is empty,
            or the input name is not a valid Python identifier.
    """
    if INPUT_QUALIFIER_SEPARATOR not in value:
        return value, None
    parts = value.split(INPUT_QUALIFIER_SEPARATOR)
    if len(parts) != 2:  # noqa: PLR2004
        raise ValueError(
            f"'{value}' must have the form KIND or INPUT{INPUT_QUALIFIER_SEPARATOR}KIND"
        )
    input_name, kind = parts
    if not kind:
        raise ValueError(
            f"'{value}' must have the form KIND or INPUT{INPUT_QUALIFIER_SEPARATOR}KIND"
        )
    if not input_name.isidentifier():
        raise ValueError(
            f"'{input_name}' in '{value}' is not a valid operation input name"
        )
    return kind, input_name


def resource_kind_with_input_parser(
    enum_type: type[T], case_sensitive: bool = True
) -> Callable[[str], str]:
    """Create a parser for ``KIND`` or ``INPUT:KIND`` values.

    The kind part may be a shorthand and is resolved to its full name. The
    input name is kept unchanged.

    Args:
        enum_type: The enum class whose values are the valid kinds.
        case_sensitive: Whether kind matching is case sensitive.

    Returns:
        A parser returning ``KIND`` or ``INPUT:KIND`` with the kind resolved.
    """
    kind_parser = enum_choice_with_shorthand_parser(enum_type, case_sensitive)

    def parser(value: str) -> str:
        try:
            kind, input_name = split_input_qualifier(value)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        resolved_kind = kind_parser(kind)
        if input_name is None:
            return resolved_kind
        return f"{input_name}{INPUT_QUALIFIER_SEPARATOR}{resolved_kind}"

    return parser


def enum_choice_with_plural_parser(
    enum_type: type[T], case_sensitive: bool = True
) -> Callable[[str], T]:
    """
    Create a parser function that handles plurals, resolves shorthands, and returns the matching enum member.

    Args:
        enum_type: The enum class to create choices from
        case_sensitive: Whether the choice matching should be case sensitive

    Returns:
        A parser function that handles plurals and returns the enum member
    """
    return enum_choice_parser(
        enum_type, case_sensitive, resolve_shorthands=True, handle_plurals=True
    )
