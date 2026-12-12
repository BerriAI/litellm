import asyncio
from dataclasses import dataclass, field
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
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import (
    STORE_ERRORS,
    authorize_targets,
    can_access_targets,
    require_scope,
    resolve_target,
)
from litellm.proxy.control_plane.fleet.model_dataplanes import ModelUnreachable, apply_model, compare, lookup_model
from litellm.proxy.control_plane.fleet.reconcile import reconcile_targets
from litellm.proxy.control_plane.fleet.team_dataplanes import BudgetUnreachable
from litellm.proxy.control_plane.store import fleet_models
from litellm.proxy.control_plane.store.fleet_models import FleetModelStore, MappedModel, ModelTarget, TargetKey
from litellm.proxy.control_plane.store.models import Change
from litellm.proxy.control_plane.store.postgres import PostgresStore, PostgresTransaction
from litellm.proxy.control_plane.store.runtime import NOT_CONFIGURED, RuntimeConfig
from litellm.proxy.control_plane.store.state import InvalidSnapshot, Snapshot
from litellm.proxy.control_plane.store.stream import ConfigStream
from litellm.types.proxy.control_plane.fleet_models import (
    FleetModelAdoption,
    FleetModelConfig,
    FleetModelDetail,
    FleetModelPut,
    FleetModelStatus,
    FleetModelSummary,
    ManagedFleetModel,
    ModelAdoptionConflict,
    ModelAdoptionProblem,
    ModelComparison,
    ModelDataplaneStatus,
)


def _reject(conflicts: tuple[ModelAdoptionConflict, ...]) -> None:
    if conflicts:
        problem: Final = error_body("fleet-model-conflict", "Conflict", 409, "Fleet model target selection failed.")
        raise ControlPlaneException(
            ModelAdoptionProblem(
                type=problem.type,
                title=problem.title,
                status=problem.status,
                detail=problem.detail,
                conflicts=conflicts,
            )
        )


async def _unclaimed_conflict(
    transaction: PostgresTransaction, model_id: str, target: ModelTarget
) -> ModelAdoptionConflict | None:
    owner: Final = await fleet_models.owner(transaction.connection, target)
    if owner is not None and owner != model_id:
        return ModelAdoptionConflict(dataplane_id=target.dataplane_id, reason="Deployment is already managed.")
    return None


async def _linked_model(
    transaction: PostgresTransaction, model_id: str, principal: Principal
) -> tuple[MappedModel, ...]:
    linked: Final = await fleet_models.mappings(transaction.connection, model_id, include_inactive=True)
    if not linked or not can_access_targets(
        principal, tuple(target.dataplane_id for target in linked if target.managed)
    ):
        raise ControlPlaneException(not_found("Fleet model not found."))
    return linked


def _model_summary(linked: tuple[MappedModel, ...]) -> FleetModelSummary:
    model: Final = linked[0]
    return FleetModelSummary(
        fleet_model_id=model.fleet_model_id,
        model_name=model.model_name,
        revision=model.revision,
        tpm=model.desired.tpm if model.desired is not None else None,
        rpm=model.desired.rpm if model.desired is not None else None,
        dataplanes=tuple(target.dataplane_id for target in linked),
    )


@dataclass(frozen=True, slots=True)
class FleetModels:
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

    def _config(self) -> tuple[PostgresStore, ConfigStream]:
        store, stream = self.runtime.store, self.runtime.stream
        if not self.runtime.ready or not isinstance(store, PostgresStore) or stream is None:
            raise ControlPlaneException(service_unavailable(NOT_CONFIGURED))
        return store, stream

    async def _snapshot(self, transaction: PostgresTransaction) -> Snapshot:
        snapshot: Final = self.runtime.state.build_committed(await transaction.load(), {})
        if isinstance(snapshot, InvalidSnapshot):
            raise ControlPlaneException(service_unavailable("Runtime config snapshot is invalid."))
        return snapshot

    async def put(self, model_id: str, data: FleetModelPut, principal: Principal) -> ManagedFleetModel:
        store, stream = self._config()
        desired: Final = FleetModelConfig.model_validate(data.model_dump(exclude={"dataplanes"}, exclude_unset=True))
        try:
            async with store.transaction(fleet_model_id=model_id) as transaction:
                snapshot: Final = await self._snapshot(transaction)
                authorize_targets(snapshot, principal, data.dataplanes)
                existing: Final = await fleet_models.mappings(transaction.connection, model_id, include_inactive=True)
                if not can_access_targets(
                    principal, tuple(target.dataplane_id for target in existing if target.managed)
                ):
                    raise ControlPlaneException(not_found("Fleet model not found."))
                linked: Final = {target.dataplane_id: target for target in existing}
                destinations: Final = tuple(
                    (
                        target_id,
                        resolve_target(
                            snapshot.registry,
                            target_id,
                            linked[target_id].dataplane_url if target_id in linked else None,
                        ),
                    )
                    for target_id in data.dataplanes
                )
                _reject(
                    tuple(
                        ModelAdoptionConflict(dataplane_id=target_id, reason=target.reason)
                        for target_id, target in destinations
                        if isinstance(target, Failure)
                    )
                )
                selected: Final = tuple(
                    linked.get(target.id)
                    or ModelTarget(
                        dataplane_id=target.id,
                        dataplane_url=target.url,
                        model_id=f"fleet-{model_id}",
                        ownership_marker=uuid4().hex,
                    )
                    for _, target in destinations
                    if isinstance(target, Dataplane)
                )
                return await self._save(transaction, stream, model_id, desired.model_name, desired, selected, principal)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet model persistence failed.")) from error
        finally:
            self.runtime.fleet_changed.set()

    async def adopt(self, data: FleetModelAdoption, principal: Principal) -> ManagedFleetModel:
        store, stream = self._config()
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await self._snapshot(transaction)
                authorize_targets(snapshot, principal, data.dataplanes)
                if data.fleet_model_id is not None:
                    await _linked_model(transaction, data.fleet_model_id, principal)
            destinations: Final = tuple(
                (target_id, resolve_target(snapshot.registry, target_id)) for target_id in data.dataplanes
            )
            gathered: Final = await self.fanout.gather(
                tuple(target for _, target in destinations if isinstance(target, Dataplane)),
                lambda target: lookup_model(self.client, target, data.model_name),
            )
            _reject(
                (
                    *(
                        ModelAdoptionConflict(dataplane_id=target_id, reason=target.reason)
                        for target_id, target in destinations
                        if isinstance(target, Failure)
                    ),
                    *(
                        ModelAdoptionConflict(dataplane_id=miss.dataplane.id, reason=miss.reason)
                        for miss in gathered.missed
                    ),
                )
            )
            selected: Final = tuple(reached.value for reached in gathered.reached)
            async with store.transaction(fleet_model_id=data.fleet_model_id) as transaction:
                current: Final = await self._snapshot(transaction)
                authorize_targets(current, principal, data.dataplanes)
                _reject(
                    tuple(
                        ModelAdoptionConflict(dataplane_id=target.dataplane_id, reason=result.reason)
                        for target in selected
                        if isinstance(
                            result := resolve_target(current.registry, target.dataplane_id, target.dataplane_url),
                            Failure,
                        )
                    )
                )
                if data.fleet_model_id is not None:
                    return await self._refresh_adoption(transaction, stream, data, selected, principal)
                return await self._save(transaction, stream, str(uuid4()), data.model_name, None, selected, principal)
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet model adoption failed.")) from error

    async def _refresh_adoption(
        self,
        transaction: PostgresTransaction,
        stream: ConfigStream,
        data: FleetModelAdoption,
        selected: tuple[ModelTarget, ...],
        principal: Principal,
    ) -> ManagedFleetModel:
        assert data.fleet_model_id is not None
        linked: Final = await _linked_model(transaction, data.fleet_model_id, principal)
        model: Final = _model_summary(linked)
        by_dataplane: Final = {target.dataplane_id: target for target in linked}
        _reject(
            tuple(
                ModelAdoptionConflict(dataplane_id=target.dataplane_id, reason="Existing model link does not match.")
                for target in selected
                if data.model_name != model.model_name
                or target.dataplane_id not in by_dataplane
                or target.model_id != by_dataplane[target.dataplane_id].model_id
            )
        )
        refreshed: Final = tuple(
            target for target in selected if target.dataplane_url != by_dataplane[target.dataplane_id].dataplane_url
        )
        if refreshed:
            await stream.append(Change(op="fleet_model", name=data.fleet_model_id, actor=principal.subject))
            for target in refreshed:
                await fleet_models.refresh_url(transaction.connection, data.fleet_model_id, target)
        return ManagedFleetModel(
            fleet_model_id=model.fleet_model_id,
            model_name=model.model_name,
            revision=model.revision,
            tpm=model.tpm,
            rpm=model.rpm,
        )

    async def _save(
        self,
        transaction: PostgresTransaction,
        stream: ConfigStream,
        model_id: str,
        name: str,
        desired: FleetModelConfig | None,
        selected: tuple[ModelTarget, ...],
        principal: Principal,
    ) -> ManagedFleetModel:
        ownership: Final = tuple([await _unclaimed_conflict(transaction, model_id, target) for target in selected])
        _reject(tuple(conflict for conflict in ownership if conflict is not None))
        revision: Final = await stream.append(Change(op="fleet_model", name=model_id, actor=principal.subject))
        await fleet_models.save(transaction.connection, model_id, name, desired, revision, principal.subject, selected)
        return ManagedFleetModel(
            fleet_model_id=model_id,
            model_name=name,
            revision=revision,
            tpm=desired.tpm if desired is not None else None,
            rpm=desired.rpm if desired is not None else None,
        )

    async def list_managed(self, principal: Principal) -> tuple[FleetModelSummary, ...]:
        store, _ = self._config()
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await self._snapshot(transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                summaries: Final = tuple(map(_model_summary, await fleet_models.resources(transaction.connection)))
                return tuple(item for item in summaries if can_access_targets(principal, item.dataplanes))
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet models unavailable.")) from error

    async def detail(self, model_id: str, principal: Principal) -> FleetModelDetail:
        _, linked = await self._read(model_id, principal)
        summary: Final = _model_summary(linked)
        return FleetModelDetail(
            fleet_model_id=summary.fleet_model_id,
            model_name=summary.model_name,
            revision=summary.revision,
            tpm=summary.tpm,
            rpm=summary.rpm,
            dataplanes=summary.dataplanes,
            desired=linked[0].desired,
        )

    async def _read(self, model_id: str, principal: Principal) -> tuple[Snapshot, tuple[MappedModel, ...]]:
        store, _ = self._config()
        try:
            async with store.transaction() as transaction:
                snapshot: Final = await self._snapshot(transaction)
                require_scope(snapshot, principal, Scope.FLEET_READ)
                linked: Final = await fleet_models.mappings(transaction.connection, model_id)
                if not linked or not can_access_targets(principal, tuple(target.dataplane_id for target in linked)):
                    raise ControlPlaneException(not_found("Fleet model not found."))
        except STORE_ERRORS as error:
            raise ControlPlaneException(service_unavailable("Fleet model unavailable.")) from error
        return snapshot, linked

    async def status(self, model_id: str, principal: Principal) -> FleetModelStatus:
        snapshot, linked = await self._read(model_id, principal)
        model: Final = linked[0]
        return FleetModelStatus(
            fleet_model_id=model.fleet_model_id,
            model_name=model.model_name,
            revision=model.revision,
            tpm=model.desired.tpm if model.desired is not None else None,
            rpm=model.desired.rpm if model.desired is not None else None,
            dataplanes=tuple(await asyncio.gather(*(self._observe(target, snapshot) for target in linked))),
        )

    async def _observe(self, target: MappedModel, snapshot: Snapshot) -> ModelDataplaneStatus:
        desired: Final = target.desired
        if desired is None or target.applied_revision != target.revision:
            return _status(target)
        dataplane: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        async with self._status_gate:
            observation: Final = (
                dataplane if isinstance(dataplane, Failure) else await self._compare(dataplane, target, desired)
            )
        return _status(target, observation)

    async def sweep(self, gate: asyncio.Semaphore) -> None:
        store, _ = self._config()
        models: Final = FleetModelStore(store.engine)
        await reconcile_targets(gate, await models.keys(), lambda key: self.reconcile(models, key))

    async def reconcile(self, store: FleetModelStore, key: TargetKey) -> None:
        async with store.claim(key) as claim:
            if claim is None:
                return
            transaction, target, version = claim
            desired: Final = target.desired
            if desired is None:
                return
            snapshot: Final = await self._snapshot(transaction)
            dataplane: Final = resolve_target(snapshot.registry, target.dataplane_id, target.dataplane_url)
        observed: Final = (
            dataplane if isinstance(dataplane, Failure) else await self._compare(dataplane, target, desired)
        )
        async with store.claim(key) as confirmed:
            if confirmed is None:
                return
            locked, current, current_version = confirmed
            if current.revision != target.revision or current_version != version:
                return
            fresh: Final = await self._snapshot(locked)
            if resolve_target(fresh.registry, current.dataplane_id, current.dataplane_url) != dataplane:
                return
            outcome: Final = (
                dataplane
                if isinstance(dataplane, Failure)
                else await self._apply(dataplane, current, desired, observed)
            )
            if outcome is None and current.applied_revision == current.revision and current.last_error is None:
                return
            await fleet_models.record_attempt(
                locked.connection,
                current,
                outcome.reason if outcome is not None else None,
                unreachable=isinstance(outcome, (BudgetUnreachable, ModelUnreachable)),
            )

    async def _compare(
        self, dataplane: Dataplane, target: MappedModel, desired: FleetModelConfig
    ) -> ModelComparison | Failure:
        actual: Final = await compare(
            self.client, dataplane, target.model_id, desired, ownership_marker=target.ownership_marker
        )
        if isinstance(actual, Failure) or not actual.exists:
            return actual
        if target.ownership_marker is not None and not actual.ownership_matches:
            return Failure("The generated deployment ID is already in use by another deployment.")
        return actual

    async def _apply(
        self, dataplane: Dataplane, target: MappedModel, desired: FleetModelConfig, actual: ModelComparison | Failure
    ) -> Failure | None:
        if isinstance(actual, Failure):
            return actual
        if actual.exists and not actual.differing_params and not actual.name_differs:
            return None
        reservation: Final = self.audit.reserve()
        if reservation is None:
            return Failure("Audit sink backpressure.")
        try:
            outcome: Final = await apply_model(self.client, dataplane, target, desired, actual)
            path: Final = "/model/{model_id}/update" if actual.exists else "/model/new"
            self.audit.record(
                target.updated_by,
                None,
                target.dataplane_id,
                "PATCH" if actual.exists else "POST",
                path,
                "allowed" if outcome is None else "unreachable" if isinstance(outcome, ModelUnreachable) else "denied",
                detail=f"Fleet model revision {target.revision}.",
                credential="service_token",
                reservation=reservation,
            )
            return outcome
        finally:
            reservation.release()


def _status(target: MappedModel, observed: ModelComparison | Failure | None = None) -> ModelDataplaneStatus:
    desired: Final = target.revision if target.desired is not None else None
    error: Final = (
        observed.reason
        if isinstance(observed, Failure)
        else target.last_error
        if observed is None and target.attempted_revision == desired
        else None
    )
    unreachable: Final = (
        isinstance(observed, (BudgetUnreachable, ModelUnreachable)) if observed is not None else target.unreachable
    )
    drifted: Final = isinstance(observed, ModelComparison) and (
        not observed.exists or observed.name_differs or bool(observed.differing_params)
    )
    return ModelDataplaneStatus(
        dataplane_id=target.dataplane_id,
        model_id=target.model_id,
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
