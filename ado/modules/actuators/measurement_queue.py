# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import ray.util.queue


class NullQueue:
    """No-op queue when no real MeasurementQueue is provided.

    Satisfies the put/put_nowait interface of MeasurementQueue without requiring
    Ray to be initialised. Intended for use with StandardActuator.execute() when
    called outside of an ado operation context.
    """

    def put(
        self, item: object, block: bool = True, timeout: float | None = None
    ) -> None:
        """Silently discard item.

        Args:
            item: The item to discard.
            block: Ignored.
            timeout: Ignored.
        """

    def put_nowait(self, item: object) -> None:
        """Silently discard item.

        Args:
            item: The item to discard.
        """

    def ray_namespace(self) -> str | None:
        """Return None — no Ray namespace in null context.

        Returns:
            Always None, as there is no Ray namespace in a null context.
        """
        return None


class MeasurementQueue(ray.util.queue.Queue):
    """Class used to relay measurements for an explore operation

    The DiscoverySpaceManager and all Actuators in an explore operation MUST
    use the same MeasurementQueue instance.

    Args:
        maxsize: The maximum size of the queue. 0 means unbounded.
        ray_namespace: The namespace of the operation this queue is for.
            Can be None in which case this indicates it is the default ray namespace for the job
            (get_runtime_context().namespace).
    """

    def __init__(self, maxsize: int = 0, ray_namespace: str | None = None) -> None:
        super().__init__(maxsize=maxsize)
        self._ray_namespace = ray_namespace

    def ray_namespace(self) -> str:
        """Returns the ray namespace the operation actors are using

        Returns:
            The ray namespace the operation actors are using.
        """

        return self._ray_namespace
