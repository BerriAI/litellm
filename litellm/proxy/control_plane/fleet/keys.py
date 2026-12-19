from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.auth.rbac import Principal
from litellm.proxy.control_plane.common.exceptions import error_body
from litellm.proxy.control_plane.common.fanout import Failure, Fanout
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.fleet.access import pinned_destination, resolve_target
from litellm.proxy.control_plane.fleet.key_dataplanes import delete_key, differences, list_keys, read_key, write_key
from litellm.proxy.control_plane.fleet.kind import AuditEntry, Conflict, Inventoried
from litellm.proxy.control_plane.fleet.managed import FleetService, Observation, Observed, progress, target_ids
from litellm.proxy.control_plane.store import fleet_keys
from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.fleet_keys import KeyTarget, MappedKey
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.types.proxy.control_plane.fleet import FleetRelease, FleetReleased
from litellm.types.proxy.control_plane.fleet_keys import (
    FleetKeyAdoption,
    FleetKeyDetail,
    FleetKeyLimits,
    FleetKeyPut,
    FleetKeyStatus,
    FleetKeySummary,
    KeyAdoptionConflict,
    KeyAdoptionProblem,
    KeyDataplaneStatus,
    ManagedFleetKey,
    RegionalFleetKey,
)

KeyChanges: TypeAlias = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class KeyKind:
    label: Literal["key"] = "key"
    op: Literal["fleet_key"] = "fleet_key"
    table: FleetTable[MappedKey] = field(default_factory=lambda: fleet_keys.TABLE)
    already_managed: str = "Key is already managed."
    status_retry: RetryPolicy | None = field(default_factory=lambda: RetryPolicy(attempts=1))

    def new_id(self) -> str:
        return uuid4().hex

    def problem(self, conflicts: tuple[Conflict, ...]) -> KeyAdoptionProblem:
        problem: Final = error_body("fleet-key-conflict", "Conflict", 409, "Fleet key target selection failed.")
        return KeyAdoptionProblem(
            type=problem.type,
            title=problem.title,
            status=problem.status,
            detail=problem.detail,
            conflicts=tuple(
                KeyAdoptionConflict(dataplane_id=item.dataplane_id, reason=item.reason) for item in conflicts
            ),
        )

    async def select(self, client: DataplaneClient, dataplane: Dataplane, name: str) -> KeyTarget | Failure:
        found: Final = await read_key(client, dataplane, ("key_alias", name))
        if isinstance(found, Failure):
            return found
        return KeyTarget(dataplane_id=dataplane.id, dataplane_url=dataplane.url, key_id=found.key_id)

    async def inventory(self, client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure:
        return await list_keys(client, dataplane)

    async def insert(
        self,
        connection: AsyncConnection,
        fleet_id: str,
        name: str,
        revision: str,
        actor: str,
        targets: tuple[KeyTarget, ...],
    ) -> None:
        await fleet_keys.adopt(connection, fleet_id, name, revision, actor, targets)

    def pin(self, registry: DataplaneRegistry, target: MappedKey) -> Dataplane | None:
        return registry.get(target.dataplane_id)

    async def destination(
        self, client: DataplaneClient, registry: DataplaneRegistry, target: MappedKey
    ) -> Dataplane | Failure:
        pinned: Final = pinned_destination(registry, target)
        if isinstance(pinned, Dataplane):
            return pinned
        moved: Final = resolve_target(registry, target.dataplane_id)
        if isinstance(moved, Failure):
            return pinned
        found: Final = await read_key(client, moved, ("key_alias", target.key_alias))
        return moved if not isinstance(found, Failure) and found.key_id == target.key_id else pinned

    async def read(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedKey
    ) -> RegionalFleetKey | Failure:
        return await read_key(client, dataplane, ("key_id", target.key_id))

    def compare(self, target: MappedKey, observed: RegionalFleetKey) -> KeyChanges | None:
        assert target.desired is not None
        return differences(target.desired, observed) or None

    def fields(self, change: KeyChanges) -> tuple[str, ...]:
        return tuple(sorted(change))

    async def apply(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedKey, change: KeyChanges
    ) -> Failure | None:
        return await write_key(client, dataplane, target.key_id, change)

    def audit(self, target: MappedKey, change: KeyChanges | None, outcome: Failure | None) -> AuditEntry | None:
        if change is None:
            return None
        return AuditEntry("POST", "/key/update", f"Fleet key revision {target.revision}.")

    async def delete(self, client: DataplaneClient, dataplane: Dataplane, target: MappedKey) -> Failure | None:
        return await delete_key(client, dataplane, target.key_id)

    def deletion(self, target: MappedKey, outcome: Failure | None) -> AuditEntry:
        return AuditEntry("POST", "/key/fleet/delete", f"Fleet key revision {target.revision} deleted.")


def _summary(linked: tuple[MappedKey, ...]) -> FleetKeySummary:
    key: Final = linked[0]
    return FleetKeySummary(
        fleet_key_id=key.fleet_key_id,
        key_alias=key.key_alias,
        revision=key.revision,
        deleted=key.deleted,
        dataplanes=target_ids(linked),
    )


def _dataplane_status(target: MappedKey, observation: Observation[RegionalFleetKey]) -> KeyDataplaneStatus:
    return _status(
        target,
        failure=observation if isinstance(observation, Failure) else None,
        drifted=observation.drifted if isinstance(observation, Observed) else None,
    )


def _status(target: MappedKey, *, failure: Failure | None = None, drifted: bool | None = None) -> KeyDataplaneStatus:
    desired, error, state = progress(target, failure=failure, drifted=drifted)
    return KeyDataplaneStatus(
        dataplane_id=target.dataplane_id,
        desired_revision=desired,
        applied_revision=target.applied_revision,
        attempted_revision=target.attempted_revision,
        last_error=error,
        state=state,
    )


@dataclass(frozen=True, slots=True)
class FleetKeys:
    service: FleetService[KeyTarget, MappedKey, RegionalFleetKey, KeyChanges]

    @classmethod
    def build(cls, runtime: RuntimeConfig, client: DataplaneClient, fanout: Fanout, audit: AuditLog) -> "FleetKeys":
        return cls(FleetService(KeyKind(), runtime, client, fanout, audit))

    async def adopt(self, data: FleetKeyAdoption, principal: Principal) -> ManagedFleetKey:
        adopted: Final = await self.service.adopt(data.key_alias, data.dataplanes, data.fleet_key_id, principal)
        return ManagedFleetKey(fleet_key_id=adopted.fleet_id, key_alias=adopted.name, revision=adopted.revision)

    async def put(self, key_id: str, data: FleetKeyPut, principal: Principal) -> ManagedFleetKey:
        desired: Final = FleetKeyLimits.model_validate(
            data.model_dump(exclude={"dataplanes", "expected_revision"}, exclude_unset=True)
        )
        async with self.service.revise(
            key_id, data.dataplanes, principal, expected_revision=data.expected_revision
        ) as revising:
            adopted: Final = {target.dataplane_id: target for target in revising.linked}
            self.service.reject(
                Conflict(target_id, "No key was adopted for this dataplane.")
                if target_id not in adopted
                else Conflict(target_id, "The regional key was deleted. Release this dataplane and adopt it again.")
                for target_id in data.dataplanes
                if target_id not in adopted
                or (adopted[target_id].retired and adopted[target_id].applied_revision == revising.linked[0].revision)
            )
            revision: Final = await self.service.commit(key_id, principal)
            await fleet_keys.set_desired(
                revising.transaction.connection, key_id, desired, revision, principal.subject, data.dataplanes
            )
        return ManagedFleetKey(fleet_key_id=key_id, key_alias=revising.linked[0].key_alias, revision=revision)

    async def delete(self, key_id: str, principal: Principal) -> FleetKeyStatus:
        await self.service.delete(key_id, principal)
        return await self.status(key_id, principal)

    async def release(self, key_id: str, data: FleetRelease, principal: Principal) -> FleetReleased:
        return FleetReleased(remaining=await self.service.release(key_id, data.dataplanes, principal))

    async def list_managed(self, principal: Principal) -> tuple[FleetKeySummary, ...]:
        return tuple(map(_summary, await self.service.list_managed(principal)))

    async def detail(self, key_id: str, principal: Principal) -> FleetKeyDetail:
        _, linked = await self.service.read(key_id, principal)
        summary: Final = _summary(linked)
        return FleetKeyDetail(
            fleet_key_id=summary.fleet_key_id,
            key_alias=summary.key_alias,
            revision=summary.revision,
            deleted=summary.deleted,
            dataplanes=summary.dataplanes,
            adopted_dataplanes=tuple(
                target.dataplane_id for target in linked if principal.dataplanes.allows(target.dataplane_id)
            ),
            desired=linked[0].desired,
        )

    async def status(self, key_id: str, principal: Principal) -> FleetKeyStatus:
        linked, observations = await self.service.status(key_id, principal)
        key: Final = linked[0]
        return FleetKeyStatus(
            fleet_key_id=key.fleet_key_id,
            key_alias=key.key_alias,
            revision=key.revision,
            deleted=key.deleted,
            dataplanes=tuple(_dataplane_status(target, observation) for target, observation in observations),
        )
