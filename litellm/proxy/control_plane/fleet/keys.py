import asyncio
from dataclasses import dataclass, field, replace
from typing import Final
from uuid import uuid4

from litellm.constants import CONTROL_PLANE_FLEET_CONCURRENCY
from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.auth.rbac import Principal, Scope
from litellm.proxy.control_plane.common.exceptions import (
    ControlPlaneException,
    error_body,
    not_found,
    service_unavailable,
)
from litellm.proxy.control_plane.common.fanout import Failure, Fanout
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import (
    STORE_ERRORS,
    RegionalUnreachable,
    authorize_targets,
    can_access_targets,
    committed_snapshot,
    require_scope,
    resolve_target,
    runtime_storage,
)
from litellm.proxy.control_plane.fleet.key_dataplanes import differences, read_key, write_key
from litellm.proxy.control_plane.fleet.reconcile import reconcile_targets
from litellm.proxy.control_plane.fleet.team_dataplanes import BudgetUnreachable
from litellm.proxy.control_plane.store import fleet_keys
from litellm.proxy.control_plane.store.fleet_keys import FleetKeyStore, KeyTarget, MappedKey, TargetKey
from litellm.proxy.control_plane.store.models import Change
from litellm.proxy.control_plane.store.postgres import PostgresTransaction
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.proxy.control_plane.store.state import Snapshot
from litellm.proxy.control_plane.store.stream import ConfigStream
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


def _reject(conflicts: tuple[KeyAdoptionConflict, ...]) -> None:
    if conflicts:
        problem: Final = error_body("fleet-key-conflict", "Conflict", 409, "Fleet key target selection failed.")
        raise ControlPlaneException(
            KeyAdoptionProblem(
                type=problem.type,
                title=problem.title,
                status=problem.status,
                detail=problem.detail,
                conflicts=conflicts,
            )
        )


async def _linked_key(transaction: PostgresTransaction, key_id: str, principal: Principal) -> tuple[MappedKey, ...]:
    linked: Final = await fleet_keys.mappings(transaction.connection, key_id)
    if not linked or not can_access_targets(
        principal, tuple(target.dataplane_id for target in linked if target.managed)
    ):
        raise ControlPlaneException(not_found("Fleet key not found."))
    return linked


def _key_summary(linked: tuple[MappedKey, ...]) -> FleetKeySummary:
    key: Final = linked[0]
    return FleetKeySummary(
        fleet_key_id=key.fleet_key_id,
        key_alias=key.key_alias,
        revision=key.revision,
        dataplanes=tuple(target.dataplane_id for target in linked if target.managed),
    )


@dataclass(frozen=True, slots=True)
class FleetKeys:
    runtime: RuntimeConfig
    client: DataplaneClient
    fanout: Fanout
    audit: AuditLog
    _status_gate: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(CONTROL_PLANE_FLEET_CONCURRENCY),
        init=False,
        compare=False,
        repr=False,
    )

    async def adopt(self, data: FleetKeyAdoption, principal: Principal) -> ManagedFleetKey:
        store, stream = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(snapshot, principal, data.dataplanes)
                if data.fleet_key_id is not None:
                    await _linked_key(transaction, data.fleet_key_id, principal)
            destinations: Final = tuple((item, resolve_target(snapshot.registry, item)) for item in data.dataplanes)
            gathered: Final = await self.fanout.gather(
                tuple(target for _, target in destinations if isinstance(target, Dataplane)),
                lambda target: read_key(self.client, target, ("key_alias", data.key_alias)),
            )
            _reject(
                (
                    *(
                        KeyAdoptionConflict(dataplane_id=item, reason=target.reason)
                        for item, target in destinations
                        if isinstance(target, Failure)
                    ),
                    *(
                        KeyAdoptionConflict(dataplane_id=miss.dataplane.id, reason=miss.reason)
                        for miss in gathered.missed
                    ),
                )
            )
            selected: Final = tuple(
                KeyTarget(dataplane_id=item.dataplane.id, dataplane_url=item.dataplane.url, key_id=item.value.key_id)
                for item in gathered.reached
            )
            async with store.transaction(fleet_key_id=data.fleet_key_id) as transaction:
                current: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(current, principal, data.dataplanes)
                _reject(
                    tuple(
                        KeyAdoptionConflict(dataplane_id=target.dataplane_id, reason=result.reason)
                        for target in selected
                        if isinstance(
                            result := resolve_target(current.registry, target.dataplane_id, target.dataplane_url),
                            Failure,
                        )
                    )
                )
                if data.fleet_key_id is not None:
                    return await self._refresh_adoption(transaction, stream, data, selected, principal)
                owned: Final = tuple(
                    [
                        target.dataplane_id
                        for target in selected
                        if await fleet_keys.owner(transaction.connection, target) is not None
                    ]
                )
                _reject(
                    tuple(KeyAdoptionConflict(dataplane_id=item, reason="Key is already managed.") for item in owned)
                )
                fleet_key_id: Final = uuid4().hex
                revision: Final = await stream.append(
                    Change(op="fleet_key", name=fleet_key_id, actor=principal.subject)
                )
                await fleet_keys.adopt(
                    transaction.connection, fleet_key_id, data.key_alias, revision, principal.subject, selected
                )
                return ManagedFleetKey(fleet_key_id=fleet_key_id, key_alias=data.key_alias, revision=revision)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet key adoption failed.")) from error

    async def _refresh_adoption(
        self,
        transaction: PostgresTransaction,
        stream: ConfigStream,
        data: FleetKeyAdoption,
        selected: tuple[KeyTarget, ...],
        principal: Principal,
    ) -> ManagedFleetKey:
        assert data.fleet_key_id is not None
        linked: Final = await _linked_key(transaction, data.fleet_key_id, principal)
        key: Final = linked[0]
        by_dataplane: Final = {target.dataplane_id: target for target in linked}
        _reject(
            tuple(
                KeyAdoptionConflict(dataplane_id=target.dataplane_id, reason="Existing key link does not match.")
                for target in selected
                if data.key_alias != key.key_alias
                or target.dataplane_id not in by_dataplane
                or target.key_id != by_dataplane[target.dataplane_id].key_id
            )
        )
        refreshed: Final = tuple(
            target for target in selected if target.dataplane_url != by_dataplane[target.dataplane_id].dataplane_url
        )
        if refreshed:
            await stream.append(Change(op="fleet_key", name=data.fleet_key_id, actor=principal.subject))
            for target in refreshed:
                await fleet_keys.refresh_url(transaction.connection, data.fleet_key_id, target)
        return ManagedFleetKey(fleet_key_id=key.fleet_key_id, key_alias=key.key_alias, revision=key.revision)

    async def put(self, key_id: str, data: FleetKeyPut, principal: Principal) -> ManagedFleetKey:
        store, stream = runtime_storage(self.runtime)
        desired: Final = FleetKeyLimits.model_validate(data.model_dump(exclude={"dataplanes"}, exclude_unset=True))
        try:
            async with store.transaction(fleet_key_id=key_id) as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(snapshot, principal, data.dataplanes)
                linked: Final = await fleet_keys.mappings(transaction.connection, key_id)
                if not linked or not can_access_targets(
                    principal, tuple(target.dataplane_id for target in linked if target.managed)
                ):
                    raise ControlPlaneException(not_found("Fleet key not found."))
                adopted: Final = frozenset(target.dataplane_id for target in linked)
                _reject(
                    tuple(
                        KeyAdoptionConflict(dataplane_id=item, reason="No key was adopted for this dataplane.")
                        for item in data.dataplanes
                        if item not in adopted
                    )
                )
                revision: Final = await stream.append(Change(op="fleet_key", name=key_id, actor=principal.subject))
                await fleet_keys.set_desired(
                    transaction.connection, key_id, desired, revision, principal.subject, data.dataplanes
                )
                return ManagedFleetKey(fleet_key_id=key_id, key_alias=linked[0].key_alias, revision=revision)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet key persistence failed.")) from error
        finally:
            self.runtime.fleet_changed.set()

    async def list_managed(self, principal: Principal) -> tuple[FleetKeySummary, ...]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                summaries: Final = tuple(map(_key_summary, await fleet_keys.resources(transaction.connection)))
                return tuple(item for item in summaries if can_access_targets(principal, item.dataplanes))
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet keys unavailable.")) from error

    async def detail(self, key_id: str, principal: Principal) -> FleetKeyDetail:
        _, linked = await self._read(key_id, principal)
        summary: Final = _key_summary(linked)
        return FleetKeyDetail(
            fleet_key_id=summary.fleet_key_id,
            key_alias=summary.key_alias,
            revision=summary.revision,
            dataplanes=summary.dataplanes,
            adopted_dataplanes=tuple(
                target.dataplane_id for target in linked if principal.dataplanes.allows(target.dataplane_id)
            ),
            desired=linked[0].desired,
        )

    async def _read(self, key_id: str, principal: Principal) -> tuple[Snapshot, tuple[MappedKey, ...]]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                linked: Final = await fleet_keys.mappings(transaction.connection, key_id)
                active: Final = tuple(target.dataplane_id for target in linked if target.managed)
                if not active or not can_access_targets(principal, active):
                    raise ControlPlaneException(not_found("Fleet key not found."))
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet key unavailable.")) from error
        return snapshot, linked

    async def status(self, key_id: str, principal: Principal) -> FleetKeyStatus:
        snapshot, linked = await self._read(key_id, principal)
        client: Final = replace(self.client, retry=RetryPolicy(attempts=1))
        results: Final = await asyncio.gather(
            *(self._observe(snapshot, target, client) for target in linked if target.managed)
        )
        return FleetKeyStatus(
            fleet_key_id=key_id, key_alias=linked[0].key_alias, revision=linked[0].revision, dataplanes=tuple(results)
        )

    async def _observe(self, snapshot: Snapshot, target: MappedKey, client: DataplaneClient) -> KeyDataplaneStatus:
        desired: Final = target.desired
        if desired is None or target.applied_revision != target.revision:
            return _status(target)
        dataplane: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        if isinstance(dataplane, Failure):
            return _status(target, failure=dataplane)
        async with self._status_gate:
            current: Final = await read_key(client, dataplane, ("key_id", target.key_id))
        return (
            _status(target, failure=current)
            if isinstance(current, Failure)
            else _status(target, drifted=bool(differences(desired, current)))
        )

    async def sweep(self, gate: asyncio.Semaphore) -> None:
        storage, _ = runtime_storage(self.runtime)
        store: Final = FleetKeyStore(storage.engine)
        await reconcile_targets(gate, await store.keys(), lambda key: self.reconcile(store, key))

    async def _reconcile_destination(self, snapshot: Snapshot, target: MappedKey) -> Dataplane | Failure:
        pinned: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        if isinstance(pinned, Dataplane):
            return pinned
        moved: Final = resolve_target(snapshot.registry, target.dataplane_id)
        if isinstance(moved, Failure):
            return pinned
        found: Final = await read_key(self.client, moved, ("key_alias", target.key_alias))
        return moved if not isinstance(found, Failure) and found.key_id == target.key_id else pinned

    async def reconcile(self, store: FleetKeyStore, key: TargetKey) -> None:
        async with store.claim(key) as claim:
            if claim is None:
                return
            transaction, target, version = claim
            desired: Final = target.desired
            if desired is None:
                return
            snapshot: Final = await committed_snapshot(self.runtime, transaction)
        registration: Final = snapshot.registry.get(target.dataplane_id)
        dataplane: Final = await self._reconcile_destination(snapshot, target)
        observed: Final = (
            dataplane
            if isinstance(dataplane, Failure)
            else await read_key(self.client, dataplane, ("key_id", target.key_id))
        )
        async with store.claim(key) as confirmed:
            if confirmed is None:
                return
            locked, current, current_version = confirmed
            if current.revision != target.revision or current_version != version:
                return
            fresh: Final = await committed_snapshot(self.runtime, locked)
            if fresh.registry.get(current.dataplane_id) != registration:
                return
            outcome: Final = (
                dataplane
                if isinstance(dataplane, Failure)
                else await self._apply(dataplane, current, desired, observed)
            )
            if outcome is None and isinstance(dataplane, Dataplane) and dataplane.url != current.dataplane_url:
                await fleet_keys.refresh_url(
                    locked.connection,
                    current.fleet_key_id,
                    KeyTarget(dataplane_id=current.dataplane_id, dataplane_url=dataplane.url, key_id=current.key_id),
                )
            elif outcome is None and current.applied_revision == current.revision and current.last_error is None:
                return
            await fleet_keys.record_attempt(
                locked.connection,
                current,
                outcome.reason if outcome is not None else None,
                unreachable=isinstance(outcome, (BudgetUnreachable, RegionalUnreachable)),
            )

    async def _apply(
        self, dataplane: Dataplane, target: MappedKey, desired: FleetKeyLimits, current: RegionalFleetKey | Failure
    ) -> Failure | None:
        if isinstance(current, Failure):
            return current
        changes: Final = differences(desired, current)
        if not changes:
            return None
        reservation: Final = self.audit.reserve()
        if reservation is None:
            return Failure("Audit sink backpressure.")
        try:
            outcome: Final = await write_key(self.client, dataplane, target.key_id, changes)
            self.audit.record(
                target.updated_by,
                None,
                target.dataplane_id,
                "POST",
                "/key/update",
                "allowed"
                if outcome is None
                else "unreachable"
                if isinstance(outcome, RegionalUnreachable)
                else "denied",
                detail=f"Fleet key revision {target.revision}.",
                credential="service_token",
                reservation=reservation,
            )
            return outcome
        finally:
            reservation.release()


def _status(target: MappedKey, *, failure: Failure | None = None, drifted: bool | None = None) -> KeyDataplaneStatus:
    desired: Final = target.revision if target.desired is not None else None
    error: Final = (
        failure.reason
        if failure is not None
        else target.last_error
        if drifted is None and target.attempted_revision == desired
        else None
    )
    unreachable: Final = (
        isinstance(failure, (BudgetUnreachable, RegionalUnreachable))
        if failure is not None
        else drifted is None and target.unreachable
    )
    return KeyDataplaneStatus(
        dataplane_id=target.dataplane_id,
        desired_revision=desired,
        applied_revision=target.applied_revision,
        attempted_revision=target.attempted_revision,
        last_error=error,
        state=(
            "unreachable"
            if error is not None and unreachable
            else "error"
            if error is not None
            else "drifted"
            if drifted
            else "applied"
            if desired is not None and target.applied_revision == desired
            else "pending"
        ),
    )
