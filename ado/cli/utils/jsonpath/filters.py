# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import typer

from ado.cli.utils.output.prints import ERROR, console_print, cyan


def remove_fields_from_dictionary(
    input_dictionary: dict, fields_to_remove: list[str]
) -> dict:
    import jsonpath_ng.ext
    from jsonpath_ng.exceptions import JsonPathLexerError, JsonPathParserError

    all_matches = []
    for field_to_remove in fields_to_remove:
        # Ensure we have a valid JSONPath
        try:
            path = jsonpath_ng.ext.parse(field_to_remove)
        except (JsonPathParserError, JsonPathLexerError) as e:
            console_print(
                f"{ERROR}The provided path {cyan(field_to_remove)} was not a valid JSONPath string:\n{e}",
                stderr=True,
            )
            raise typer.Exit(1) from e

        # AP 28/07/2025:
        # path.filter will not raise any errors or anything when the field
        # is not in the model. We need to check manually.
        matches = path.find(input_dictionary)
        if not matches:
            console_print(
                f"{ERROR}The provided path {cyan(field_to_remove)} was not found in the provided configuration. "
                "Check your input.",
                stderr=True,
            )
            raise typer.Exit(1)

        all_matches.extend(matches)

    list_deletions: dict[int, tuple[list, set[int]]] = {}
    dict_deletions: dict[int, tuple[dict, set]] = {}

    for match in all_matches:
        if match.context is None:
            return {}
        parent = match.context.value
        if isinstance(parent, list):
            entry = list_deletions.setdefault(id(parent), (parent, set()))
            indices = (
                match.path.indices
                if hasattr(match.path, "indices")
                else (match.path.index,)
            )
            for index in indices:
                normalized = index if index >= 0 else len(parent) + index
                entry[1].add(normalized)
        elif isinstance(parent, dict):
            key = match.path.fields[0]
            entry = dict_deletions.setdefault(id(parent), (parent, set()))
            entry[1].add(key)

    # Remove list indices in descending order so earlier deletions do not shift later ones.
    for parent, indices in list_deletions.values():
        for index in sorted(indices, reverse=True):
            if 0 <= index < len(parent):
                del parent[index]

    for parent, keys in dict_deletions.values():
        for key in keys:
            parent.pop(key, None)

    return input_dictionary
