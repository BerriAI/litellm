import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.common.fanout import Fanout
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.fleet.keys import FleetKeys
from litellm.proxy.control_plane.fleet.models import FleetModels
from litellm.proxy.control_plane.fleet.teams import FleetTeams
from litellm.proxy.control_plane.store.runtime import RuntimeConfig


@dataclass(frozen=True, slots=True)
class Fleet:
    teams: FleetTeams
    models: FleetModels
    keys: FleetKeys

    @classmethod
    def build(cls, runtime: RuntimeConfig, client: DataplaneClient, fanout: Fanout, audit: AuditLog) -> "Fleet":
        return cls(
            FleetTeams.build(runtime, client, fanout, audit),
            FleetModels.build(runtime, client, fanout, audit),
            FleetKeys.build(runtime, client, fanout, audit),
        )

    @property
    def sweeps(self) -> tuple[Callable[[asyncio.Semaphore], Awaitable[None]], ...]:
        return (self.teams.service.sweep, self.models.service.sweep, self.keys.service.sweep)
