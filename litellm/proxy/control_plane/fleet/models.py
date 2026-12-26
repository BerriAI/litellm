from dataclasses import dataclass, field
from typing import Final, Literal
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.audit.log import AuditLog
from litellm.proxy.control_plane.auth.rbac import Principal
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, error_body
from litellm.proxy.control_plane.common.fanout import Failure, Fanout
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.fleet.access import pinned_destination, resolve_target
from litellm.proxy.control_plane.fleet.kind import AuditEntry, Conflict, Inventoried
from litellm.proxy.control_plane.fleet.managed import FleetService, Observation, Observed, progress, target_ids
from litellm.proxy.control_plane.fleet.model_dataplanes import (
    apply_model,
    compare,
    delete_model,
    inventory_models,
    lookup_model,
)
from litellm.proxy.control_plane.store import fleet_models
from litellm.proxy.control_plane.store.fleet import FleetTable
from litellm.proxy.control_plane.store.fleet_models import MappedModel, ModelTarget
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.types.proxy.control_plane.fleet import FleetRelease, FleetReleased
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


@dataclass(frozen=True, slots=True)
class ModelKind:
    label: Literal["model"] = "model"
    op: Literal["fleet_model"] = "fleet_model"
    table: FleetTable[MappedModel] = field(default_factory=lambda: fleet_models.TABLE)
    already_managed: str = "Deployment is already managed."
    status_retry: RetryPolicy | None = None

    def new_id(self) -> str:
        return str(uuid4())

    def problem(self, conflicts: tuple[Conflict, ...]) -> ModelAdoptionProblem:
        problem: Final = error_body("fleet-model-conflict", "Conflict", 409, "Fleet model target selection failed.")
        return ModelAdoptionProblem(
            type=problem.type,
            title=problem.title,
            status=problem.status,
            detail=problem.detail,
            conflicts=tuple(
                ModelAdoptionConflict(dataplane_id=item.dataplane_id, reason=item.reason) for item in conflicts
            ),
        )

    async def select(self, client: DataplaneClient, dataplane: Dataplane, name: str) -> ModelTarget | Failure:
        return await lookup_model(client, dataplane, name)

    async def inventory(self, client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure:
        return await inventory_models(client, dataplane)

    async def insert(
        self,
        connection: AsyncConnection,
        fleet_id: str,
        name: str,
        revision: str,
        actor: str,
        targets: tuple[ModelTarget, ...],
    ) -> None:
        await fleet_models.save(connection, fleet_id, name, None, revision, actor, targets)

    def pin(self, registry: DataplaneRegistry, target: MappedModel) -> Dataplane | Failure:
        return pinned_destination(registry, target)

    async def destination(
        self, client: DataplaneClient, registry: DataplaneRegistry, target: MappedModel
    ) -> Dataplane | Failure:
        return pinned_destination(registry, target)

    async def read(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedModel
    ) -> ModelComparison | Failure:
        return await compare(
            client, dataplane, target.model_id, target.desired, ownership_marker=target.ownership_marker
        )

    def compare(self, target: MappedModel, observed: ModelComparison) -> ModelComparison | Failure | None:
        if observed.exists and target.ownership_marker is not None and not observed.ownership_matches:
            return Failure("The generated deployment ID is already in use by another deployment.")
        return observed if _drifted(observed) else None

    def fields(self, change: ModelComparison) -> tuple[str, ...]:
        if not change.exists:
            return ("deployment",)
        return (*(("model_name",) if change.name_differs else ()), *sorted(change.differing_params))

    async def apply(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedModel, change: ModelComparison
    ) -> Failure | None:
        assert target.desired is not None
        return await apply_model(client, dataplane, target, target.desired, change)

    def audit(self, target: MappedModel, change: ModelComparison | None, outcome: Failure | None) -> AuditEntry | None:
        if change is None:
            return None
        return AuditEntry(
            "PATCH" if change.exists else "POST",
            "/model/{model_id}/update" if change.exists else "/model/new",
            f"Fleet model revision {target.revision}.",
        )

    async def delete(self, client: DataplaneClient, dataplane: Dataplane, target: MappedModel) -> Failure | None:
        return await delete_model(client, dataplane, target.model_id, target.ownership_marker)

    def deletion(self, target: MappedModel, outcome: Failure | None) -> AuditEntry:
        return AuditEntry("POST", "/model/delete", f"Fleet model revision {target.revision} deleted.")


def _summary(linked: tuple[MappedModel, ...]) -> FleetModelSummary:
    model: Final = linked[0]
    return FleetModelSummary(
        fleet_model_id=model.fleet_model_id,
        model_name=model.model_name,
        revision=model.revision,
        tpm=model.desired.tpm if model.desired is not None else None,
        rpm=model.desired.rpm if model.desired is not None else None,
        deleted=model.deleted,
        dataplanes=target_ids(linked),
    )


def _managed(fleet_model_id: str, name: str, revision: str, desired: FleetModelConfig | None) -> ManagedFleetModel:
    return ManagedFleetModel(
        fleet_model_id=fleet_model_id,
        model_name=name,
        revision=revision,
        tpm=desired.tpm if desired is not None else None,
        rpm=desired.rpm if desired is not None else None,
    )


def _drifted(observed: ModelComparison) -> bool:
    return not observed.exists or observed.name_differs or bool(observed.differing_params)


def _observed(observation: Observation[ModelComparison]) -> ModelComparison | Failure | None:
    return observation.value if isinstance(observation, Observed) else observation


def _status(target: MappedModel, observed: ModelComparison | Failure | None = None) -> ModelDataplaneStatus:
    desired, error, state = progress(
        target,
        failure=observed if isinstance(observed, Failure) else None,
        drifted=_drifted(observed) if isinstance(observed, ModelComparison) else None,
    )
    return ModelDataplaneStatus(
        dataplane_id=target.dataplane_id,
        model_id=target.model_id,
        desired_revision=desired,
        applied_revision=target.applied_revision,
        attempted_revision=target.attempted_revision,
        last_error=error,
        state=state,
    )


@dataclass(frozen=True, slots=True)
class FleetModels:
    service: FleetService[ModelTarget, MappedModel, ModelComparison, ModelComparison]

    @classmethod
    def build(cls, runtime: RuntimeConfig, client: DataplaneClient, fanout: Fanout, audit: AuditLog) -> "FleetModels":
        return cls(FleetService(ModelKind(), runtime, client, fanout, audit))

    async def put(
        self, model_id: str, data: FleetModelPut, principal: Principal, *, create_only: bool = False
    ) -> ManagedFleetModel:
        desired: Final = FleetModelConfig.model_validate(
            data.model_dump(exclude={"dataplanes", "expected_revision"}, exclude_unset=True)
        )
        async with self.service.revise(
            model_id, data.dataplanes, principal, creates=True, expected_revision=data.expected_revision
        ) as revising:
            if create_only and revising.linked:
                raise ControlPlaneException(
                    error_body("fleet-model-id-exists", "Conflict", 409, "This fleet model ID already exists.")
                )
            linked: Final = {target.dataplane_id: target for target in revising.linked}
            destinations: Final = tuple(
                (
                    target_id,
                    resolve_target(
                        revising.snapshot.registry,
                        target_id,
                        linked[target_id].dataplane_url if target_id in linked else None,
                    ),
                )
                for target_id in data.dataplanes
            )
            self.service.reject(
                Conflict(target_id, target.reason) for target_id, target in destinations if isinstance(target, Failure)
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
            connection: Final = revising.transaction.connection
            owners: Final = tuple([await fleet_models.TABLE.owner(connection, target) for target in selected])
            self.service.reject(
                Conflict(target.dataplane_id, "Deployment is already managed.")
                for target, owner in zip(selected, owners, strict=True)
                if owner is not None and owner != model_id
            )
            revision: Final = await self.service.commit(model_id, principal)
            await fleet_models.save(
                connection, model_id, desired.model_name, desired, revision, principal.subject, selected
            )
        return _managed(model_id, desired.model_name, revision, desired)

    async def adopt(self, data: FleetModelAdoption, principal: Principal) -> ManagedFleetModel:
        adopted: Final = await self.service.adopt(data.model_name, data.dataplanes, data.fleet_model_id, principal)
        return _managed(
            adopted.fleet_id,
            adopted.name,
            adopted.revision,
            adopted.current.desired if adopted.current is not None else None,
        )

    async def delete(self, model_id: str, principal: Principal) -> FleetModelStatus:
        await self.service.delete(model_id, principal)
        return await self.status(model_id, principal)

    async def release(self, model_id: str, data: FleetRelease, principal: Principal) -> FleetReleased:
        return FleetReleased(remaining=await self.service.release(model_id, data.dataplanes, principal))

    async def list_managed(self, principal: Principal) -> tuple[FleetModelSummary, ...]:
        return tuple(map(_summary, await self.service.list_managed(principal)))

    async def detail(self, model_id: str, principal: Principal) -> FleetModelDetail:
        _, linked = await self.service.read(model_id, principal)
        summary: Final = _summary(linked)
        return FleetModelDetail(
            fleet_model_id=summary.fleet_model_id,
            model_name=summary.model_name,
            revision=summary.revision,
            tpm=summary.tpm,
            rpm=summary.rpm,
            deleted=summary.deleted,
            dataplanes=summary.dataplanes,
            desired=linked[0].desired,
        )

    async def status(self, model_id: str, principal: Principal) -> FleetModelStatus:
        linked, observations = await self.service.status(model_id, principal)
        model: Final = linked[0]
        return FleetModelStatus(
            fleet_model_id=model.fleet_model_id,
            model_name=model.model_name,
            revision=model.revision,
            tpm=model.desired.tpm if model.desired is not None else None,
            rpm=model.desired.rpm if model.desired is not None else None,
            deleted=model.deleted,
            dataplanes=tuple(_status(target, _observed(observation)) for target, observation in observations),
        )
