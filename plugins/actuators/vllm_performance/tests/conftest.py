# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Fixtures shared by the vLLM performance actuator tests."""

from collections.abc import Iterator

import pytest
import ray

from ado.modules.operators.console_output import RichConsoleQueue


@pytest.fixture(scope="module")
def ray_console_queue() -> Iterator[None]:
    """Provide a local Ray runtime with the named console queue actor.

    Yields:
        None, while the runtime and the console queue actor are available.
    """
    started_ray = not ray.is_initialized()
    if started_ray:
        ray.init(ignore_reinit_error=True)
    console_queue = RichConsoleQueue.options(
        name="RichConsoleQueue", get_if_exists=True
    ).remote()
    yield
    ray.kill(console_queue)
    if started_ray:
        ray.shutdown()
