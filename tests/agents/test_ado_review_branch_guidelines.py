# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the guideline checker of the ado-review-branch skill."""

import pathlib
import types
from collections.abc import Callable

import pytest

PARAMS_EXTRA_ARG = '''\
def f(a: int) -> int:
    """Doc.

    Args:
        a: The a.
        b: The b.

    Returns:
        The a.
    """
    return a
'''

PARAMS_NO_ARGS_SECTION = '''\
def f(a: int) -> int:
    """Doc.

    Returns:
        The a.
    """
    return a
'''

PARAMS_NO_RETURNS_SECTION = '''\
def f(a: int) -> int:
    """Doc.

    Args:
        a: The a.
    """
    return a
'''

PARAMS_NO_YIELDS_SECTION = '''\
def f(a: int) -> Iterator[int]:
    """Doc.

    Args:
        a: The a.
    """
    yield a
'''

PARAMS_RETURNS_WITHOUT_VALUE = '''\
def f(a: int) -> None:
    """Doc.

    Args:
        a: The a.

    Returns:
        Nothing.
    """
    print(a)
'''

PARAMS_CONSISTENT = '''\
class Holder:
    """Holds."""

    def method(self, *values: int, **options: str) -> int:
        """Combine.

        Arguments:
            values: The values.
            options (dict): The options.

        Returns:
            The sum.

        Raises:
            ValueError: When empty.
        """
        if not values:
            raise ValueError("empty")
        return sum(values)


def outer(a: int) -> int:
    """Doc.

    Args:
        a: The a.

    Returns:
        The a.
    """

    def inner() -> None:
        raise ValueError

    inner()
    return a


def test_thing(a: int) -> None:
    """Doc.

    Args:
        b: Tests are not compared.
    """


def plain(a: int) -> int:
    """Doc without sections."""
    return a


def nothing(a: int) -> None:
    """Doc.

    Args:
        a: The a.
    """
    return None
'''

SHORT_NAMES = '''\
def f(a: int) -> int:
    """Doc."""
    for i in range(a):
        _ = i
    x = a
    try:
        int(a)
    except ValueError as e:
        raise
    return x
'''

UNTYPED_FUNCTION = "def f(a):\n    return a\n"

PRIVATE_HELPERS_BASE = '''\
def _old(value: int) -> int:
    """Convert."""
    return int(value)
'''

PRIVATE_HELPERS_BRANCH = '''\
def _old(value: str) -> int:
    """Convert."""
    return int(value)


def _used_twice(value: int) -> int:
    """Add."""
    total = value + 1
    return total * 2


def __dunder(value: int) -> int:
    """Convert."""
    return int(value)


def _once(value: int) -> int:
    """Add."""
    total = value + 1
    return total * 2


def public() -> int:
    """Use the helpers."""
    first = _used_twice(1)
    second = _used_twice(2)
    return first + _once(first) + second
'''

YAML_LOADERS = '''\
import yaml
from yaml import CSafeLoader as SafeLoader


def f(stream: str) -> object:
    """Doc."""
    yaml.safe_dump({})
    yaml.safe_load_all(stream)
    yaml.safe_dump_all([])
    return yaml.load(stream, Loader=SafeLoader)
'''

PYDANTIC_FIELDS = '''\
from typing import Annotated

import pydantic


class Model:
    """A model."""

    first: Annotated[int, pydantic.Field(default=1)]
    second: Annotated[list[int], pydantic.Field(default_factory=list)]
    third: dict[str, int] = {}
    fourth: set[int] = set()
    fifth: int = 3
'''

PROCESS_COMMENTS = """\
# Written before the implementation.
# This test is expected to fail.
# Follow the TDD process.
# A harmless comment.
"""

SOURCE_WITH_MOCK = '''\
from unittest.mock import MagicMock


def test_in_source() -> None:
    """Outside of a tests directory."""
    MagicMock()
'''

CONFTEST_WITH_FIXTURE = '''\
import pytest


@pytest.fixture
def value() -> int:
    """Provide."""
    return 1


def test_in_conftest() -> None:
    """Not a test module."""
'''

TEST_MODULE_WITH_FIXTURE = '''\
import pytest


@pytest.fixture(scope="module")
def value() -> int:
    """Provide."""
    return 1


def test_raises() -> None:
    """Raises."""
    with pytest.raises(ValueError):
        int("x")


def test_helper(value: int) -> None:
    """Helper."""
    assert_equal(value, 1)
'''

PARAMS_RULES = ("docstring-params",)

RULE_CASES = {
    "params-extra-argument": (
        PARAMS_RULES,
        {"module.py": PARAMS_EXTRA_ARG},
        None,
        ["docstring-params module.py:1 f: Args describes b, which is not a parameter"],
    ),
    "params-no-args-section": (
        PARAMS_RULES,
        {"module.py": PARAMS_NO_ARGS_SECTION},
        None,
        ["docstring-params module.py:1 f: no Args section for its parameters"],
    ),
    "params-no-returns-section": (
        PARAMS_RULES,
        {"module.py": PARAMS_NO_RETURNS_SECTION},
        None,
        ["docstring-params module.py:1 f: returns a value but has no Returns section"],
    ),
    "params-no-yields-section": (
        PARAMS_RULES,
        {"module.py": PARAMS_NO_YIELDS_SECTION},
        None,
        ["docstring-params module.py:1 f: yields but has no Yields section"],
    ),
    "params-returns-without-value": (
        PARAMS_RULES,
        {"module.py": PARAMS_RETURNS_WITHOUT_VALUE},
        None,
        ["docstring-params module.py:1 f: has a Returns section but returns no value"],
    ),
    "params-consistent-docstrings": (
        PARAMS_RULES,
        {"module.py": PARAMS_CONSISTENT},
        None,
        [],
    ),
    "short-names": (
        ("short-names",),
        {"module.py": SHORT_NAMES},
        None,
        [
            "short-names module.py:1 a is a single letter",
            "short-names module.py:5 x is a single letter",
            "short-names module.py:8 e is a single letter",
        ],
    ),
    "short-names-in-paths-with-spaces-and-non-ascii-characters": (
        ("short-names",),
        {"my module.py": UNTYPED_FUNCTION, "módulo.py": UNTYPED_FUNCTION},
        None,
        [
            "short-names my module.py:1 a is a single letter",
            "short-names módulo.py:1 a is a single letter",
        ],
    ),
    "short-names-when-the-target-version-does-not-parse": (
        ("short-names",),
        {"module.py": UNTYPED_FUNCTION},
        {"module.py": "def broken(:\n"},
        ["short-names module.py:1 a is a single letter"],
    ),
    "private-helpers": (
        ("private-helpers",),
        {"module.py": PRIVATE_HELPERS_BRANCH},
        {"module.py": PRIVATE_HELPERS_BASE},
        [
            (
                "private-helpers module.py:17 "
                "new private helper _once: it is mentioned on 1 other line(s)"
            )
        ],
    ),
    "yaml-loaders": (
        ("yaml-loaders",),
        {"module.py": YAML_LOADERS},
        None,
        [
            "yaml-loaders module.py:7 yaml.safe_dump is pure Python",
            "yaml-loaders module.py:8 yaml.safe_load_all is pure Python",
            "yaml-loaders module.py:9 yaml.safe_dump_all is pure Python",
        ],
    ),
    "pydantic-fields": (
        ("pydantic-fields",),
        {"module.py": PYDANTIC_FIELDS},
        None,
        [
            (
                "pydantic-fields module.py:9 "
                "default is set inside Field; assign it to the annotated variable"
            ),
            (
                "pydantic-fields module.py:11 "
                "mutable default; use default_factory inside Field"
            ),
            (
                "pydantic-fields module.py:12 "
                "mutable default; use default_factory inside Field"
            ),
        ],
    ),
    "process-comments": (
        ("process-comments",),
        {"module.py": PROCESS_COMMENTS},
        None,
        [
            f"process-comments module.py:{line} mentions the development process"
            for line in (1, 2, 3)
        ],
    ),
    "relative-imports-in-file-that-uses-them": (
        ("relative-imports",),
        {"module.py": "from . import a\nfrom . import b\n"},
        {"module.py": "from . import a\n"},
        [],
    ),
    "test-rules-by-path": (
        ("test-mocks", "test-assertions", "fixture-placement"),
        {
            "ado/module.py": SOURCE_WITH_MOCK,
            "tests/conftest.py": CONFTEST_WITH_FIXTURE,
            "tests/fixtures/shared.py": CONFTEST_WITH_FIXTURE,
            "tests/test_checks.py": TEST_MODULE_WITH_FIXTURE,
        },
        None,
        [
            (
                "fixture-placement tests/test_checks.py:5 "
                "fixture value is defined in a test module"
            )
        ],
    ),
}


@pytest.mark.parametrize(
    ("rules", "branch_files", "base_files", "expected"),
    RULE_CASES.values(),
    ids=RULE_CASES.keys(),
)
def test_rule_reports_only_its_deviations(
    guideline_lines: Callable[..., list[str]],
    rules: tuple[str, ...],
    branch_files: dict[str, str],
    base_files: dict[str, str] | None,
    expected: list[str],
) -> None:
    """A rule reports the lines it flags and leaves compliant code alone."""
    lines = guideline_lines(branch_files, base_files)

    assert [line for line in lines if line.split(" ")[0] in rules] == expected


def test_check_branch_reports_deviations(
    check_guidelines: types.ModuleType,
    branch_repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only lines the branch adds are reported, not code on main or already there."""
    assert check_guidelines.main(["main", "--repo", str(branch_repo)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "syntax broken.py:1 invalid syntax",
        "relative-imports module.py:5 relative import",
        "annotations module.py:13 untyped lacks annotations for: a, b, return",
        "docstrings module.py:13 untyped has no docstring",
        "short-names module.py:13 a is a single letter",
        "short-names module.py:13 b is a single letter",
        "yaml-loaders module.py:14 yaml.safe_load is pure Python",
        (
            "private-helpers module.py:17 "
            "new private helper _wrapper: it is mentioned on 0 other line(s) "
            "and its body is a single call"
        ),
        (
            "pydantic-fields module.py:30 "
            "mutable default; use default_factory inside Field"
        ),
        (
            "docstring-params module.py:44 "
            "scale: Args lacks offset; raises but has no Raises section"
        ),
        "process-comments module.py:71 mentions the development process",
        "test-mocks tests/test_module.py:3 uses a mock or monkeypatch",
        (
            "fixture-placement tests/test_module.py:9 "
            "fixture local_fixture is defined in a test module"
        ),
        "test-assertions tests/test_module.py:14 test_without_assert asserts nothing",
        "test-mocks tests/test_module.py:16 uses a mock or monkeypatch",
        "Scanned 3 Python file(s)",
    ]


def test_check_reports_git_failure_on_one_line(
    check_guidelines: types.ModuleType,
    branch_repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unknown target prints one error line to stderr and returns 1."""
    assert check_guidelines.main(["nonexistent", "--repo", str(branch_repo)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: git failed:")
    assert len(captured.err.strip().splitlines()) == 1
