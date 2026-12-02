# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures for the tests of the scripts shipped with the agent skills."""

import importlib
import importlib.util
import pathlib
import subprocess
import types
from collections.abc import Callable

import pytest

BASE_MODULE = '''\
"""Base module."""


def existing(value: int) -> int:
    """Return the value."""
    return value


def scale(value: int, factor: int) -> int:
    """Scale the value.

    Args:
        value: The value.
        factor: The factor.

    Returns:
        The scaled value.
    """
    return value * factor


def untouched(a, b):
    return a
'''

BRANCH_MODULE = '''\
"""Branch module."""

import yaml

from . import sibling


def existing(value: int) -> int:
    """Return the value."""
    return value


def untyped(a, b):
    return yaml.safe_load(a)


def _wrapper(value: int) -> int:
    """Wrap one call."""
    return existing(value)


def clean(value: int) -> int:
    """Return the value through the public function."""
    return existing(value)


class Model:
    """A model."""

    names: list[str] = []

    def double(self, value: int) -> int:
        """Double the value.

        Args:
            value: The value.

        Returns:
            The doubled value.
        """
        return value * 2


def scale(value: int, factor: int, offset: int) -> int:
    """Scale the value.

    Args:
        value: The value.
        factor: The factor.

    Returns:
        The scaled value.
    """
    if offset < 0:
        raise ValueError(offset)
    return value * factor + offset


def register(cls: type) -> type:
    """Register a class.

    Args:
        cls: The class to register.

    Returns:
        The class.
    """
    return cls


# Written before implementation.


def untouched(a, b):
    return a
'''

LANDED_MODULE = """\
def landed(a):
    return a
"""

BRANCH_TESTS = '''\
"""Tests."""

from unittest.mock import MagicMock

import pytest


@pytest.fixture
def local_fixture() -> int:
    """Provide a value."""
    return 1


def test_without_assert(local_fixture: int) -> None:
    """Run without asserting."""
    MagicMock()


def test_with_assert(local_fixture: int) -> None:
    """Assert on the fixture."""
    assert local_fixture == 1
'''

BROKEN_MODULE = "def broken(:\n"


def git(repo: pathlib.Path, *arguments: str) -> None:
    """Run a git command in the repository with a fixed committer identity.

    Args:
        repo: Path to the git repository.
        *arguments: The git arguments to run.
    """
    result = subprocess.run(  # noqa: S603
        [  # noqa: S607
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def write_files(repo: pathlib.Path, files: dict[str, str]) -> None:
    """Write the files, by path, into the repository and stage them.

    Args:
        repo: Path to the git repository.
        files: Mapping from file path, relative to the repository, to file content.
    """
    for path, content in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(content)
    git(repo, "add", ".")


@pytest.fixture(scope="module")
def check_guidelines(agents_dir: pathlib.Path) -> types.ModuleType:
    """Load the guideline checker of the ado-review-branch skill as a module.

    Args:
        agents_dir: Path to the repository's agents directory.

    Returns:
        The loaded check_guidelines module.
    """
    path = agents_dir / "skills/ado-review-branch/scripts/check_guidelines.py"
    spec = importlib.util.spec_from_file_location("check_guidelines", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def review_progress(agents_dir: pathlib.Path) -> types.ModuleType:
    """Load the progress script of the ado-review-branch skill as a module.

    Args:
        agents_dir: Path to the repository's agents directory.

    Returns:
        The loaded review_progress module.
    """
    scripts_dir = str(agents_dir / "skills/ado-review-branch/scripts")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(scripts_dir)
        return importlib.import_module("review_progress")


@pytest.fixture
def branch_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository with a ``main`` branch and a ``topic`` branch that breaks rules.

    Args:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        The path to the created repository.
    """
    git(tmp_path, "init", "--initial-branch", "main")
    (tmp_path / "module.py").write_text(BASE_MODULE)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Add module")

    git(tmp_path, "switch", "-c", "topic")
    (tmp_path / "module.py").write_text(BRANCH_MODULE)
    (tmp_path / "broken.py").write_text(BROKEN_MODULE)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_module.py").write_text(BRANCH_TESTS)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Add things")

    (tmp_path / "data.txt").write_text("data\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Add data")

    git(tmp_path, "switch", "main")
    (tmp_path / "landed.py").write_text(LANDED_MODULE)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Land on main")
    git(tmp_path, "switch", "topic")
    return tmp_path


@pytest.fixture
def guideline_lines(
    check_guidelines: types.ModuleType,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> Callable[..., list[str]]:
    """Return a function that runs the guideline checker on a small branch.

    Args:
        check_guidelines: Module of the ado-review-branch guideline checker.
        tmp_path: Temporary directory provided by pytest.
        capsys: Pytest fixture capturing stdout and stderr.

    Returns:
        A function that runs the guideline checker on a small branch.
    """

    def run(
        branch_files: dict[str, str], base_files: dict[str, str] | None = None
    ) -> list[str]:
        """Commit the base files to main, the branch files to topic, and check.

        Args:
            branch_files: The files, by path, that the topic branch writes.
            base_files: The files, by path, that main holds before branching.

        Returns:
            The output lines of the checker for ``topic`` against ``main``.
        """
        git(tmp_path, "init", "--initial-branch", "main")
        write_files(tmp_path, base_files or {"README.md": "base\n"})
        git(tmp_path, "commit", "--no-verify", "-m", "Base")
        git(tmp_path, "switch", "-c", "topic")
        write_files(tmp_path, branch_files)
        git(tmp_path, "commit", "--no-verify", "-m", "Branch")
        capsys.readouterr()
        assert check_guidelines.main(["main", "--repo", str(tmp_path)]) == 0
        return capsys.readouterr().out.splitlines()

    return run


@pytest.fixture
def topic_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository whose ``topic`` branch changes code, tests, and docs.

    Args:
        tmp_path: Temporary directory provided by pytest.

    Returns:
        The path to the created repository.
    """
    git(tmp_path, "init", "--initial-branch", "main")
    (tmp_path / "README.md").write_text("base\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Base")

    git(tmp_path, "switch", "-c", "topic")
    (tmp_path / "ado").mkdir()
    (tmp_path / "ado" / "module.py").write_text('"""Module."""\n')
    (tmp_path / "ado" / "módulo extra.py").write_text('"""Module."""\n')
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_module.py").write_text('"""Tests."""\n')
    (tmp_path / "tests" / "conftest.py").write_text('"""Fixtures."""\n')
    (tmp_path / "README.md").write_text("changed\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Change")
    return tmp_path
