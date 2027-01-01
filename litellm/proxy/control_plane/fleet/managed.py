import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Final, Generic, Literal, TypeAlias

from sqlalchemy.ext.asyncio import AsyncEngine

from litellm.constants import CONTROL_PLANE_FLEET_CONCURRENCY
from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.audit.pipeline import Reservation
from litellm.proxy.control_plane.auth.rbac import Principal, Scope
from litellm.proxy.control_plane.common.exceptions import (
    ControlPlaneException,
    error_body,
    not_found,
    service_unavailable,
)
from litellm.proxy.control_plane.common.fanout import Failure, Fanout, Gathered
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import (
    STORE_ERRORS,
    authorize_targets,
    can_access_targets,
    committed_snapshot,
    has_scope,
    is_unreachable,
    require_scope,
    resolve_target,
    runtime_storage,
)
from litellm.proxy.control_plane.fleet.kind import (
    AuditEntry,
    ChangeT,
    Conflict,
    FleetKind,
    MappedT,
    ObservedT,
    TargetT,
)
from litellm.proxy.control_plane.fleet.reconcile import reconcile_targets
from litellm.proxy.control_plane.store.fleet import Mapped, TargetKey
from litellm.proxy.control_plane.store.models import Change
from litellm.proxy.control_plane.store.postgres import PostgresTransaction
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.proxy.control_plane.store.state import Snapshot
from litellm.types.proxy.control_plane.fleet import FleetDriftItem


@dataclass(frozen=True, slots=True)
class Adopted(Generic[MappedT]):
    fleet_id: str
    name: str
    revision: str
    current: MappedT | None


@dataclass(frozen=True, slots=True)
class Revising(Generic[MappedT]):
    transaction: PostgresTransaction
    snapshot: Snapshot
    linked: tuple[MappedT, ...]


@dataclass(frozen=True, slots=True)
class Observed(Generic[ObservedT]):
    value: ObservedT
    fields: tuple[str, ...] = ()

    @property
    def drifted(self) -> bool:
        return bool(self.fields)


Observation: TypeAlias = Observed[ObservedT] | Failure | None


@dataclass(frozen=True, slots=True)
class _Attempt:
    outcome: Failure | None
    audited: bool


def target_ids(linked: Iterable[MappedT]) -> tuple[str, ...]:
    return tuple(target.dataplane_id for target in linked if not target.retired)


def _access_ids(linked: tuple[MappedT, ...]) -> tuple[str, ...]:
    return target_ids(linked) or tuple(target.dataplane_id for target in linked)


@dataclass(frozen=True, slots=True)
class FleetService(Generic[TargetT, MappedT, ObservedT, ChangeT]):
    kind: FleetKind[TargetT, MappedT, ObservedT, ChangeT]
    runtime: RuntimeConfig
    client: DataplaneClient
    fanout: Fanout
    audit: AuditLog
    _status_gate: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(CONTROL_PLANE_FLEET_CONCURRENCY),
        init=False,
        repr=False,
        compare=False,
    )

    def reject(self, conflicts: Iterable[Conflict]) -> None:
        found: Final = tuple(conflicts)
        if found:
            raise ControlPlaneException(self.kind.problem(found))

    def _missing(self) -> ControlPlaneException:
        return ControlPlaneException(not_found(f"Fleet {self.kind.label} not found."))

    def _reject_deleted(self, linked: tuple[MappedT, ...]) -> None:
        if linked and linked[0].deleted:
            raise ControlPlaneException(
                error_body(
                    "fleet-deleted",
                    "Conflict",
                    409,
                    f"Fleet {self.kind.label} is deleted. Release it before reusing its ID.",
                )
            )

    async def _linked(
        self, transaction: PostgresTransaction, snapshot: Snapshot, fleet_id: str, principal: Principal, scope: Scope
    ) -> tuple[MappedT, ...]:
        require_scope(snapshot, principal, scope)
        linked: Final = await self.kind.table.mappings(transaction.connection, fleet_id)
        if not linked or not can_access_targets(principal, _access_ids(linked)):
            raise self._missing()
        return linked

    async def adopt(
        self, name: str, dataplanes: tuple[str, ...], fleet_id: str | None, principal: Principal
    ) -> Adopted[MappedT]:
        store, stream = runtime_storage(self.runtime)
        table: Final = self.kind.table
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(snapshot, principal, dataplanes)
                if fleet_id is not None:
                    await self._linked(transaction, snapshot, fleet_id, principal, Scope.FLEET_WRITE)
            destinations: Final = tuple((item, resolve_target(snapshot.registry, item)) for item in dataplanes)
            found: Final = await self.fanout.gather(
                tuple(target for _, target in destinations if isinstance(target, Dataplane)),
                lambda dataplane: self.kind.select(self.client, dataplane, name),
            )
            selected: Final = tuple(item.value for item in found.reached)
            lock: Final = (table.resources, fleet_id) if fleet_id is not None else None
            async with store.transaction(lock=lock) as transaction:
                current: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(current, principal, dataplanes)
                self.reject(
                    (
                        *(
                            Conflict(item, target.reason)
                            for item, target in destinations
                            if isinstance(target, Failure)
                        ),
                        *(Conflict(miss.dataplane.id, miss.reason) for miss in found.missed),
                        *[
                            conflict
                            for target in selected
                            if (conflict := await self._unclaimed(transaction, current, target, fleet_id))
                        ],
                    )
                )
                if fleet_id is not None:
                    return await self._refresh(transaction, current, fleet_id, name, selected, principal)
                created: Final = self.kind.new_id()
                revision: Final = await stream.append(Change(op=self.kind.op, name=created, actor=principal.subject))
                await self.kind.insert(transaction.connection, created, name, revision, principal.subject, selected)
                return Adopted(created, name, revision, None)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable(f"Fleet {self.kind.label} adoption failed.")) from error

    async def _unclaimed(
        self, transaction: PostgresTransaction, snapshot: Snapshot, target: TargetT, fleet_id: str | None
    ) -> Conflict | None:
        pinned: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        if isinstance(pinned, Failure):
            return Conflict(target.dataplane_id, pinned.reason)
        if fleet_id is None and await self.kind.table.owner(transaction.connection, target) is not None:
            return Conflict(target.dataplane_id, self.kind.already_managed)
        return None

    async def _refresh(
        self,
        transaction: PostgresTransaction,
        snapshot: Snapshot,
        fleet_id: str,
        name: str,
        selected: tuple[TargetT, ...],
        principal: Principal,
    ) -> Adopted[MappedT]:
        linked: Final = await self._linked(transaction, snapshot, fleet_id, principal, Scope.FLEET_WRITE)
        self._reject_deleted(linked)
        resource: Final = linked[0]
        by_dataplane: Final = {target.dataplane_id: target for target in linked}
        self.reject(
            Conflict(target.dataplane_id, f"Existing {self.kind.label} link does not match.")
            for target in selected
            if name != resource.name
            or target.dataplane_id not in by_dataplane
            or target.regional_id != by_dataplane[target.dataplane_id].regional_id
        )
        refreshed: Final = tuple(
            target for target in selected if target.dataplane_url != by_dataplane[target.dataplane_id].dataplane_url
        )
        if refreshed:
            _, stream = runtime_storage(self.runtime)
            await stream.append(Change(op=self.kind.op, name=fleet_id, actor=principal.subject))
            for target in refreshed:
                await self.kind.table.refresh_url(transaction.connection, fleet_id, target)
        return Adopted(fleet_id, resource.name, resource.revision, resource)

    @asynccontextmanager
    async def revise(
        self,
        fleet_id: str,
        dataplanes: tuple[str, ...],
        principal: Principal,
        *,
        creates: bool = False,
        deleting: bool = False,
        expected_revision: str | None = None,
    ) -> AsyncGenerator[Revising[MappedT]]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction(lock=(self.kind.table.resources, fleet_id)) as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                authorize_targets(snapshot, principal, dataplanes)
                linked: Final = await self.kind.table.mappings(transaction.connection, fleet_id)
                if (not linked and not creates) or not can_access_targets(principal, _access_ids(linked)):
                    raise self._missing()
                if expected_revision is not None and (not linked or linked[0].revision != expected_revision):
                    raise ControlPlaneException(
                        error_body(
                            "fleet-revision-conflict",
                            "Conflict",
                            409,
                            "The fleet resource changed. Reload and try again.",
                        )
                    )
                if not deleting:
                    self._reject_deleted(linked)
                yield Revising(transaction, snapshot, linked)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable(f"Fleet {self.kind.label} persistence failed.")) from error
        finally:
            self.runtime.fleet_changed.set()

    async def commit(self, fleet_id: str, principal: Principal) -> str:
        _, stream = runtime_storage(self.runtime)
        return await stream.append(Change(op=self.kind.op, name=fleet_id, actor=principal.subject))

    async def delete(self, fleet_id: str, principal: Principal) -> None:
        """Commit desired state absent on every target as a new revision, for reconciliation to delete."""
        async with self.revise(fleet_id, (), principal, deleting=True) as revising:
            if revising.linked[0].deleted:
                return
            revision: Final = await self.commit(fleet_id, principal)
            await self.kind.table.delete(revising.transaction.connection, fleet_id, revision, principal.subject)

    async def release(self, fleet_id: str, dataplanes: tuple[str, ...], principal: Principal) -> tuple[str, ...]:
        """Stop managing targets without touching them, forgetting the fleet resource once none remain."""
        async with self.revise(fleet_id, dataplanes, principal, deleting=True) as revising:
            linked: Final = tuple(target.dataplane_id for target in revising.linked)
            authorize_targets(revising.snapshot, principal, dataplanes or linked)
            self.reject(
                Conflict(target_id, f"No {self.kind.label} target on this dataplane.")
                for target_id in dataplanes
                if target_id not in linked
            )
            remaining: Final = tuple(target_id for target_id in linked if dataplanes and target_id not in dataplanes)
            revision: Final = await self.commit(fleet_id, principal) if remaining else None
            await self.kind.table.release(
                revising.transaction.connection,
                fleet_id,
                dataplanes,
                revising.linked[0].revision,
                revision,
                principal.subject,
            )
        return tuple(target_id for target_id in remaining if principal.dataplanes.allows(target_id))

    async def read(self, fleet_id: str, principal: Principal) -> tuple[Snapshot, tuple[MappedT, ...]]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                linked: Final = await self._linked(transaction, snapshot, fleet_id, principal, Scope.FLEET_READ)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable(f"Fleet {self.kind.label} unavailable.")) from error
        return snapshot, linked

    async def list_managed(self, principal: Principal) -> tuple[tuple[MappedT, ...], ...]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                resources: Final = await self.kind.table.listing(transaction.connection)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable(f"Fleet {self.kind.label}s unavailable.")) from error
        return tuple(linked for linked in resources if can_access_targets(principal, _access_ids(linked)))

    async def status(
        self, fleet_id: str, principal: Principal
    ) -> tuple[tuple[MappedT, ...], tuple[tuple[MappedT, Observation[ObservedT]], ...]]:
        snapshot, linked = await self.read(fleet_id, principal)
        visible: Final = tuple(target for target in linked if principal.dataplanes.allows(target.dataplane_id))
        observations: Final = await asyncio.gather(*(self.observe(snapshot, target) for target in visible))
        return linked, tuple(zip(visible, observations, strict=True))

    async def observe(self, snapshot: Snapshot, target: MappedT) -> Observation[ObservedT]:
        if target.retired or target.desired is None or target.applied_revision != target.revision:
            return None
        dataplane: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        if isinstance(dataplane, Failure):
            return dataplane
        retry: Final = self.kind.status_retry
        client: Final = self.client if retry is None else replace(self.client, retry=retry)
        async with self._status_gate:
            observed: Final = await self.kind.read(client, dataplane, target)
        if isinstance(observed, Failure):
            return observed
        change: Final = self.kind.compare(target, observed)
        if isinstance(change, Failure):
            return change
        return Observed(observed, self.kind.fields(change) if change is not None else ())

    async def drift(
        self, principal: Principal, dataplanes: tuple[Dataplane, ...]
    ) -> Gathered[tuple[FleetDriftItem, ...]]:
        store, _ = runtime_storage(self.runtime)
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await committed_snapshot(self.runtime, transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                linked: Final = await self.kind.table.linked(transaction.connection)
                adoptable: Final = has_scope(snapshot, principal, Scope.FLEET_WRITE)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable(f"Fleet {self.kind.label}s unavailable.")) from error
        return await self.fanout.gather(
            dataplanes,
            lambda dataplane: self._drift_on(
                snapshot,
                dataplane,
                tuple(target for target in linked if target.dataplane_id == dataplane.id),
                adoptable,
            ),
        )

    async def _drift_on(
        self, snapshot: Snapshot, dataplane: Dataplane, linked: tuple[MappedT, ...], adoptable: bool
    ) -> tuple[FleetDriftItem, ...] | Failure:
        service: Final = resolve_target(snapshot.registry, dataplane.id)
        if isinstance(service, Failure):
            return service
        inventory: Final = await self.kind.inventory(self.client, service)
        if isinstance(inventory, Failure):
            return inventory
        present: Final = {item.regional_id: item for item in inventory}
        by_regional_id: Final = {target.regional_id: target for target in linked}
        managed: Final = tuple(target for target in linked if not target.retired)
        observed: Final = tuple(target for target in managed if target.regional_id in present)
        observations: Final = await asyncio.gather(*(self.observe(snapshot, target) for target in observed))
        return (
            *(
                self._drift_item(target, present[target.regional_id].name, observation)
                for target, observation in zip(observed, observations, strict=True)
            ),
            *(self._missing_item(target) for target in managed if target.regional_id not in present),
            *(
                FleetDriftItem(
                    kind=self.kind.label,
                    dataplane_id=dataplane.id,
                    regional_id=item.regional_id,
                    name=item.name,
                    fleet_id=None,
                    state="unmanaged",
                )
                for item in inventory
                if adoptable and item.regional_id not in by_regional_id
            ),
        )

    def _drift_item(self, target: MappedT, name: str | None, observation: Observation[ObservedT]) -> FleetDriftItem:
        return FleetDriftItem(
            kind=self.kind.label,
            dataplane_id=target.dataplane_id,
            regional_id=target.regional_id,
            name=name,
            fleet_id=target.fleet_id,
            state=(
                "pending"
                if observation is None
                else "error"
                if isinstance(observation, Failure)
                else "drifted"
                if observation.drifted
                else "in_sync"
            ),
            fields=observation.fields if isinstance(observation, Observed) else (),
            error=observation.reason if isinstance(observation, Failure) else None,
        )

    def _missing_item(self, target: MappedT) -> FleetDriftItem:
        return FleetDriftItem(
            kind=self.kind.label,
            dataplane_id=target.dataplane_id,
            regional_id=target.regional_id,
            name=target.name,
            fleet_id=target.fleet_id,
            state="missing",
        )

    async def sweep(self, gate: asyncio.Semaphore) -> None:
        store, _ = runtime_storage(self.runtime)
        engine: Final = store.engine
        await reconcile_targets(gate, await self.kind.table.pending(engine), lambda key: self.reconcile(engine, key))

    async def reconcile(self, engine: AsyncEngine, key: TargetKey) -> None:
        async with self.kind.table.claim(engine, key) as claim:
            if claim is None:
                return
            initial, target, version = claim
            snapshot: Final = await committed_snapshot(self.runtime, initial)
        pin: Final = self.kind.pin(snapshot.registry, target)
        dataplane: Final = await self.kind.destination(self.client, snapshot.registry, target)
        observed: Final = (
            dataplane
            if isinstance(dataplane, Failure)
            else None
            if target.retired
            else await self.kind.read(self.client, dataplane, target)
        )
        async with self.kind.table.claim(engine, key) as confirmed:
            if confirmed is None:
                return
            transaction, current, current_version = confirmed
            if current.revision != target.revision or current_version != version:
                return
            fresh: Final = await committed_snapshot(self.runtime, transaction)
            if self.kind.pin(fresh.registry, current) != pin:
                return
            attempt: Final = (
                _Attempt(observed, audited=False)
                if isinstance(observed, Failure)
                else _Attempt(dataplane, audited=False)
                if isinstance(dataplane, Failure)
                else await self._remove(dataplane, current)
                if current.retired or observed is None
                else await self._converge(dataplane, current, observed)
            )
            if attempt.outcome is None and isinstance(dataplane, Dataplane) and dataplane.url != current.dataplane_url:
                await self.kind.table.refresh_url(transaction.connection, current.fleet_id, _Moved(current, dataplane))
            elif (
                attempt.outcome is None and current.applied_revision == current.revision and current.last_error is None
            ):
                return
            if not attempt.audited and (entry := self.kind.audit(current, None, attempt.outcome)) is not None:
                self._record(current, entry, attempt.outcome, None)
            await self.kind.table.record_attempt(
                transaction.connection,
                current,
                attempt.outcome.reason if attempt.outcome is not None else None,
                unreachable=is_unreachable(attempt.outcome),
            )

    async def _converge(self, dataplane: Dataplane, target: MappedT, observed: ObservedT) -> _Attempt:
        change: Final = self.kind.compare(target, observed)
        if change is None or isinstance(change, Failure):
            return _Attempt(change, audited=False)
        reservation: Final = self.audit.reserve()
        if reservation is None:
            return _Attempt(Failure("Audit sink backpressure."), audited=True)
        try:
            outcome: Final = await self.kind.apply(self.client, dataplane, target, change)
            entry: Final = self.kind.audit(target, change, outcome)
            if entry is not None:
                self._record(target, entry, outcome, reservation)
            return _Attempt(outcome, audited=True)
        finally:
            reservation.release()

    async def _remove(self, dataplane: Dataplane, target: MappedT) -> _Attempt:
        reservation: Final = self.audit.reserve()
        if reservation is None:
            return _Attempt(Failure("Audit sink backpressure."), audited=True)
        try:
            outcome: Final = await self.kind.delete(self.client, dataplane, target)
            self._record(target, self.kind.deletion(target, outcome), outcome, reservation)
            return _Attempt(outcome, audited=True)
        finally:
            reservation.release()

    def _record(
        self, target: MappedT, entry: AuditEntry, outcome: Failure | None, reservation: Reservation | None
    ) -> None:
        self.audit.record(
            target.updated_by,
            None,
            target.dataplane_id,
            entry.method,
            entry.path,
            "allowed" if outcome is None else "unreachable" if is_unreachable(outcome) else "denied",
            detail=entry.detail,
            credential="service_token",
            reservation=reservation,
        )


@dataclass(frozen=True, slots=True)
class _Moved:
    target: Mapped
    dataplane: Dataplane

    @property
    def dataplane_id(self) -> str:
        return self.target.dataplane_id

    @property
    def dataplane_url(self) -> str:
        return self.dataplane.url

    @property
    def regional_id(self) -> str:
        return self.target.regional_id


ProgressState: TypeAlias = Literal["pending", "unreachable", "applied", "drifted", "error", "deleted"]


def progress(
    target: Mapped, *, failure: Failure | None = None, drifted: bool | None = None
) -> tuple[str | None, str | None, ProgressState]:
    desired: Final = target.revision if target.desired is not None or target.retired else None
    error: Final = (
        failure.reason
        if failure is not None
        else target.last_error
        if drifted is None and target.attempted_revision == desired
        else None
    )
    unreachable: Final = is_unreachable(failure) if failure is not None else drifted is None and target.unreachable
    state: Final[ProgressState] = (
        "unreachable"
        if error is not None and unreachable
        else "error"
        if error is not None
        else "drifted"
        if drifted
        else "pending"
        if desired is None or target.applied_revision != desired
        else "deleted"
        if target.retired
        else "applied"
    )
    return desired, error, state
