import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.auth.rbac import Principal
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, service_unavailable
from litellm.proxy.control_plane.common.fanout import Fanout, describe_missed
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.keys import FleetKeys
from litellm.proxy.control_plane.fleet.models import FleetModels
from litellm.proxy.control_plane.fleet.teams import FleetTeams
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.types.proxy.control_plane.dataplanes import UnreachableDataplane
from litellm.types.proxy.control_plane.fleet import FleetDriftKind, FleetDriftReport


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

    async def drift(
        self, principal: Principal, dataplanes: tuple[Dataplane, ...], kinds: frozenset[FleetDriftKind]
    ) -> FleetDriftReport:
        services: Final = tuple(
            service
            for service in (self.teams.service, self.models.service, self.keys.service)
            if service.kind.label in kinds
        )
        gathered: Final = await asyncio.gather(*(service.drift(principal, dataplanes) for service in services))
        misses: Final = tuple(miss for result in gathered for miss in result.missed)  # comprehension-ok: flatten
        if misses and not any(result.reached for result in gathered):
            raise ControlPlaneException(service_unavailable(f"No dataplane answered: {describe_missed(misses)}"))
        missed: Final = {miss.dataplane.id: miss.reason for miss in misses}
        return FleetDriftReport(
            items=tuple(
                item
                for result in gathered
                for reached in result.reached
                for item in reached.value  # comprehension-ok: flatten
            ),
            partial=bool(missed),
            unreachable=tuple(UnreachableDataplane(id=id_, reason=reason) for id_, reason in sorted(missed.items())),
        )

    @property
    def sweeps(self) -> tuple[Callable[[asyncio.Semaphore], Awaitable[None]], ...]:
        return (self.teams.service.sweep, self.models.service.sweep, self.keys.service.sweep)
