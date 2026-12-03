# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
import typing

import ray
from ray.actor import ActorHandle

from ado.modules.actuators.registry import ActuatorRegistry

if typing.TYPE_CHECKING:
    from ado.modules.actuators.measurement_queue import MeasurementQueue


@ray.remote
class ActuatorDictionaryActor:
    """Actor that manages a registry of actuator Ray actors.

    This actor maintains a dictionary mapping actuator identifiers to
    their corresponding Ray actor handles. The actors are lazily
    instantiated on first lookup and cached for future use.

    Attributes:
        actuators_actors: Cache mapping actuator identifiers to their Ray actor handles.
    """

    actuators_actors: dict[str, ActorHandle]

    def __init__(self) -> None:
        self.actuators_actors = {}

    def get_actuator_actor(self, actuator_id: str) -> ActorHandle:
        """Return a Ray ActorHandle for the specified actuator.

        This function lazily creates a Ray actor for an actuator identified by
        ``actuator_id``.  If an actor for that identifier has already been
        created and cached in ``actuators_actors`` it will be returned
        directly.

        Args:
            actuator_id: The unique identifier for the actuator.

        Returns:
            ray.actor.ActorHandle: A handle that can be used to invoke
            methods on the underlying actuator actor.
        """
        if actuator_id not in self.actuators_actors:
            shared_queue: MeasurementQueue = ray.get_actor(
                name="QueueMonitorActor", namespace="api"
            ).get_queue.remote()
            actuator_class = ActuatorRegistry().actuatorForIdentifier(
                actuatorid=actuator_id
            )
            self.actuators_actors[actuator_id] = (
                ray.remote(actuator_class)
                .options(name=actuator_id, namespace="api", get_if_exists=True)
                .remote(queue=shared_queue, params=None)
            )

        return self.actuators_actors[actuator_id]
