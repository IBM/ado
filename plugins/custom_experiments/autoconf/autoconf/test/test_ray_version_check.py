# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys

import pytest

# Imports the plugin, simulates a Ray release outside AutoGluon's supported
# range, and runs AutoGluon's Ray version check.
CHECK_RAY_VERSION_SCRIPT = """
import autoconf  # noqa: F401
import ray

ray.__version__ = "99.0.0"

from autogluon.common.utils.try_import import try_import_ray

try_import_ray()
"""


# Imports the plugin, starts a local Ray cluster, and prints the value of
# AG_LOOSE_RAY_VERSION seen by a Ray worker.
READ_WORKER_ENV_SCRIPT = """
import autoconf  # noqa: F401
import os
import ray

ray.init(num_cpus=1)


@ray.remote
def read_ag_loose_ray_version():
    return os.environ.get("AG_LOOSE_RAY_VERSION")


print(ray.get(read_ag_loose_ray_version.remote()))
"""


def run_python_script(
    script: str, ag_loose_ray_version: str | None
) -> subprocess.CompletedProcess:
    """Run a Python script in a fresh process.

    Args:
        script: The Python source to run.
        ag_loose_ray_version: Value of AG_LOOSE_RAY_VERSION in the child
            environment, or None to leave it unset.

    Returns:
        The completed process, with captured stdout and stderr.
    """
    child_env = {
        name: value
        for name, value in os.environ.items()
        if name != "AG_LOOSE_RAY_VERSION"
    }
    if ag_loose_ray_version is not None:
        child_env["AG_LOOSE_RAY_VERSION"] = ag_loose_ray_version
    return subprocess.run(  # noqa: S603 - runs a fixed script with this interpreter
        [sys.executable, "-c", script],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("ag_loose_ray_version", "expect_success"),
    [(None, True), ("False", False)],
    ids=["unset-defaults-to-loose", "explicit-false-respected"],
)
def test_importing_autoconf_relaxes_autogluon_ray_version_check(
    ag_loose_ray_version: str | None, expect_success: bool
) -> None:
    """Importing autoconf lets AutoGluon accept an out-of-range Ray unless the user opts out.

    Args:
        ag_loose_ray_version: Value of AG_LOOSE_RAY_VERSION set before import.
        expect_success: Whether AutoGluon's Ray version check should pass.
    """
    result = run_python_script(CHECK_RAY_VERSION_SCRIPT, ag_loose_ray_version)

    if expect_success:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert "ray==99.0.0 detected" in result.stderr


def test_ray_worker_receives_loose_ray_version_default() -> None:
    """A worker of a Ray cluster started after importing autoconf sees the default."""
    result = run_python_script(READ_WORKER_ENV_SCRIPT, None)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "True"
