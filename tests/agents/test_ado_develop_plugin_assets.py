# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the pyproject.toml templates of the ado-develop-plugin skill."""

import os
import pathlib
import re
import shutil
import subprocess

import pytest

from tests.agents.conftest import git

CASE_A_TEMPLATE = pathlib.Path(
    "skills/ado-develop-plugin/assets/pyproject-toml-case-a.toml"
)
CASE_B_TEMPLATE = pathlib.Path(
    "skills/ado-develop-plugin/assets/pyproject-toml-case-b.toml"
)
CASE_C_TEMPLATE = pathlib.Path(
    "skills/ado-develop-plugin/assets/pyproject-toml-case-c.toml"
)

# Each template with a tag its pattern matches.
TAGGED_TEMPLATES = [
    pytest.param(CASE_A_TEMPLATE, "my-plugin/1.2.3", id="case-a"),
    pytest.param(CASE_B_TEMPLATE, "1.2.3", id="case-b"),
    pytest.param(CASE_C_TEMPLATE, "1.2.3", id="case-c"),
]

# Each template with the wheel it builds outside a git repository.
FALLBACK_TEMPLATES = [
    pytest.param(
        CASE_A_TEMPLATE, r"my_ado_plugin-0\.0\.0-py3-none-any\.whl", id="case-a"
    ),
    pytest.param(
        CASE_B_TEMPLATE, r"my_ado_plugin-0\.0\.0-py3-none-any\.whl", id="case-b"
    ),
    pytest.param(
        CASE_C_TEMPLATE,
        r"my_ado_plugin-0\.1\.0\+d\d{14}-py3-none-any\.whl",
        id="case-c",
    ),
]

pytestmark = pytest.mark.skipif(
    shutil.which("uv") is None, reason="uv is required to build the templates"
)


def create_plugin_package(directory: pathlib.Path, template: pathlib.Path) -> None:
    """Create a minimal plugin package from a pyproject.toml template.

    Args:
        directory: Directory in which to create the package.
        template: Path to the pyproject.toml template to copy.
    """
    shutil.copy(template, directory / "pyproject.toml")
    module_dir = directory / "src" / "my_plugin"
    module_dir.mkdir(parents=True)
    (module_dir / "__init__.py").write_text('"""My plugin."""\n')


def build_wheel(package_dir: pathlib.Path) -> str:
    """Build a wheel in the package directory and return its file name.

    Args:
        package_dir: Directory containing the package's pyproject.toml.

    Returns:
        The file name of the built wheel.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "UV_DYNAMIC_VERSIONING_BYPASS"
    }
    # Stop git from discovering a repository above the package directory.
    env["GIT_CEILING_DIRECTORIES"] = str(package_dir.parent)
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", "dist"],  # noqa: S607
        cwd=package_dir,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((package_dir / "dist").glob("*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0].name


def commit_and_tag(repo: pathlib.Path, tag: str) -> None:
    """Commit the package files and tag the commit.

    Args:
        repo: Path to the git repository.
        tag: Tag to apply to the commit.
    """
    git(repo, "init", "--initial-branch", "main")
    git(repo, "add", ".")
    git(repo, "commit", "--no-verify", "-m", "Initial commit")
    git(repo, "tag", tag)


@pytest.mark.parametrize(("template", "expected_wheel"), FALLBACK_TEMPLATES)
def test_template_builds_without_git_repo(
    agents_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    template: pathlib.Path,
    expected_wheel: str,
) -> None:
    """Each template builds a wheel with its fallback version outside a git repo.

    Args:
        agents_dir: Path to the repository's agents directory.
        tmp_path: Temporary directory for the package and the built wheel.
        template: Path to the template, relative to the agents directory.
        expected_wheel: Pattern the built wheel's file name must match.
    """
    create_plugin_package(tmp_path, agents_dir / template)

    wheel = build_wheel(tmp_path)

    assert re.fullmatch(expected_wheel, wheel)


@pytest.mark.parametrize(("template", "tag"), TAGGED_TEMPLATES)
def test_template_clean_tag_has_no_local_version(
    agents_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    template: pathlib.Path,
    tag: str,
) -> None:
    """Each template builds a clean tagged release with no local version suffix.

    Args:
        agents_dir: Path to the repository's agents directory.
        tmp_path: Temporary directory for the package and the built wheel.
        template: Path to the template, relative to the agents directory.
        tag: Tag matching the template's pattern.
    """
    create_plugin_package(tmp_path, agents_dir / template)
    commit_and_tag(tmp_path, tag)

    wheel = build_wheel(tmp_path)

    assert wheel == "my_ado_plugin-1.2.3-py3-none-any.whl"


@pytest.mark.parametrize(("template", "tag"), TAGGED_TEMPLATES)
def test_template_dev_build_appends_timestamp(
    agents_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    template: pathlib.Path,
    tag: str,
) -> None:
    """Each template builds a commit ahead of the tag with commit and timestamp.

    Args:
        agents_dir: Path to the repository's agents directory.
        tmp_path: Temporary directory for the package and the built wheel.
        template: Path to the template, relative to the agents directory.
        tag: Tag matching the template's pattern.
    """
    create_plugin_package(tmp_path, agents_dir / template)
    commit_and_tag(tmp_path, tag)
    (tmp_path / "src" / "my_plugin" / "__init__.py").write_text('"""Changed."""\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--no-verify", "-m", "Change the plugin")

    wheel = build_wheel(tmp_path)

    assert re.fullmatch(
        r"my_ado_plugin-1\.2\.4\.dev1\+g[0-9a-f]+\.d\d{14}-py3-none-any\.whl",
        wheel,
    )
