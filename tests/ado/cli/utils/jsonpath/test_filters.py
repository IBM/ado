# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import importlib.metadata
import sys
import types
from copy import deepcopy

import pytest
import typer

_JSONPATH_NG_VERSION = tuple(
    int(part)
    for part in importlib.metadata.version("jsonpath-ng").split(".")[:2]
    if part.isdigit()
)


def _ensure_prints_module() -> None:
    if "ado.cli.utils.output.prints" not in sys.modules:
        prints = types.ModuleType("ado.cli.utils.output.prints")
        prints.ERROR = "ERROR: "
        prints.console_print = lambda msg, stderr=False: None
        prints.cyan = lambda s: s
        sys.modules["ado.cli.utils.output.prints"] = prints


_ensure_prints_module()
from ado.cli.utils.jsonpath.filters import remove_fields_from_dictionary  # noqa: E402


@pytest.mark.parametrize(
    "paths",
    [
        ["status[0]", "status[1]"],
        ["status[1]", "status[0]"],
        pytest.param(
            ["status[0,1]"],
            marks=pytest.mark.skipif(
                _JSONPATH_NG_VERSION < (1, 8),
                reason="jsonpath-ng < 1.8 does not support comma-separated multi-index syntax",
            ),
        ),
    ],
)
def test_remove_first_two_status_entries(paths: list[str]) -> None:
    resource = {"status": [{"event": name} for name in ("A", "B", "C")]}
    assert remove_fields_from_dictionary(deepcopy(resource), paths) == {
        "status": [{"event": "C"}]
    }


def test_non_adjacent_indices() -> None:
    resource = {"status": ["A", "B", "C", "D"]}
    assert remove_fields_from_dictionary(resource, ["status[0]", "status[2]"]) == {
        "status": ["B", "D"]
    }


def test_nested_arrays() -> None:
    resource = {"matrix": [["a", "b", "c"], ["d", "e"]]}
    assert remove_fields_from_dictionary(
        resource, ["matrix[0][0]", "matrix[0][1]"]
    ) == {"matrix": [["c"], ["d", "e"]]}


def test_multiple_independent_arrays() -> None:
    resource = {"a": [1, 2, 3], "b": [10, 20]}
    assert remove_fields_from_dictionary(resource, ["a[0]", "b[0]", "a[1]"]) == {
        "a": [3],
        "b": [20],
    }


def test_duplicate_exclusions() -> None:
    resource = {"status": ["A", "B", "C"]}
    assert remove_fields_from_dictionary(resource, ["status[0]", "status[0]"]) == {
        "status": ["B", "C"]
    }


def test_mixed_dict_and_array_indices() -> None:
    resource = {"meta": {"x": 1, "y": 2}, "status": ["A", "B", "C"]}
    assert remove_fields_from_dictionary(
        resource, ["meta.x", "status[0]", "status[1]"]
    ) == {
        "meta": {"y": 2},
        "status": ["C"],
    }


def test_empty_exclusions() -> None:
    resource = {"status": ["A", "B"]}
    assert remove_fields_from_dictionary(deepcopy(resource), []) == resource


def test_missing_path_exits() -> None:
    with pytest.raises(typer.Exit) as exc:
        remove_fields_from_dictionary({"status": ["A"]}, ["status[5]"])
    assert exc.value.exit_code == 1


def test_invalid_jsonpath_exits() -> None:
    with pytest.raises(typer.Exit) as exc:
        remove_fields_from_dictionary({"status": ["A"]}, ["status["])
    assert exc.value.exit_code == 1


def test_single_index_exclusion_and_legacy_index_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jsonpath_ng.ext

    resource = {"status": ["A", "B", "C"]}
    assert remove_fields_from_dictionary(deepcopy(resource), ["status[0]"]) == {
        "status": ["B", "C"]
    }

    # Simulate jsonpath-ng 1.7.0 Index objects that expose `.index` but not `.indices`.
    orig_parse = jsonpath_ng.ext.parse

    class _LegacyIndexPath:
        def __init__(self, index: int) -> None:
            self.index = index

    class _LegacyMatch:
        def __init__(self, match: object) -> None:
            self.context = match.context
            raw_index = (
                match.path.indices[0]
                if hasattr(match.path, "indices")
                else match.path.index
            )
            self.path = _LegacyIndexPath(raw_index)

    class _LegacyExpr:
        def __init__(self, expr: object) -> None:
            self._expr = expr

        def find(self, data: dict) -> list[_LegacyMatch]:
            return [_LegacyMatch(m) for m in self._expr.find(data)]

    monkeypatch.setattr(jsonpath_ng.ext, "parse", lambda s: _LegacyExpr(orig_parse(s)))
    assert remove_fields_from_dictionary(deepcopy(resource), ["status[0]"]) == {
        "status": ["B", "C"]
    }
