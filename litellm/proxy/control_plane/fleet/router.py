from typing import Annotated, Final, TypeAlias, TypeVar, get_args

from fastapi import APIRouter, Body, Depends, Query, Security

from litellm.proxy.control_plane.auth.dependencies import require_scopes
from litellm.proxy.control_plane.auth.rbac import Principal, Scope
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, service_unavailable
from litellm.proxy.control_plane.common.fanout import Fanout, Gathered, describe_missed
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.dataplanes.credentials import Caller
from litellm.proxy.control_plane.dataplanes.dependencies import (
    get_caller,
    get_dataplane_client,
    get_fanout,
    selected_dataplanes,
)
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.registry import Fleet
from litellm.proxy.control_plane.fleet.service import fetch_models, fetch_teams, group_models
from litellm.proxy.control_plane.store.dependencies import audited_fleet_write
from litellm.types.proxy.control_plane.dataplanes import UnreachableDataplane
from litellm.types.proxy.control_plane.fleet import (
    FleetDriftKind,
    FleetDriftReport,
    FleetModel,
    FleetModelsResponse,
    FleetRelease,
    FleetReleased,
    FleetTeam,
    FleetTeamAdoption,
    FleetTeamAdoptionProblem,
    FleetTeamBudget,
    FleetTeamsResponse,
    FleetTeamStatus,
    ManagedFleetTeam,
)
from litellm.types.proxy.control_plane.fleet_keys import (
    FleetKeyAdoption,
    FleetKeyDetail,
    FleetKeyId,
    FleetKeyPut,
    FleetKeyStatus,
    FleetKeySummary,
    KeyAdoptionProblem,
    ManagedFleetKey,
)
from litellm.types.proxy.control_plane.fleet_models import (
    FleetModelAdoption,
    FleetModelDetail,
    FleetModelId,
    FleetModelPut,
    FleetModelStatus,
    FleetModelSummary,
    ManagedFleetModel,
    ModelAdoptionProblem,
)
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail

T = TypeVar("T")

router: Final = APIRouter(prefix="/fleet", tags=["fleet"])

FleetRead: TypeAlias = Annotated[Principal, Security(require_scopes, scopes=[Scope.FLEET_READ.value])]
FleetWrite: TypeAlias = Annotated[Principal, Security(audited_fleet_write, scopes=[Scope.FLEET_WRITE.value])]
Selected: TypeAlias = Annotated[tuple[Dataplane, ...], Depends(selected_dataplanes)]
Release: TypeAlias = Annotated[FleetRelease, Body(default_factory=FleetRelease)]


def get_fleet() -> Fleet:
    raise RuntimeError("get_fleet is not bound, build the app with create_app")


Managed: TypeAlias = Annotated[Fleet, Depends(get_fleet)]


def _or_503(gathered: Gathered[T]) -> Gathered[T]:
    if gathered.nothing_answered:
        raise ControlPlaneException(service_unavailable(f"No dataplane answered: {describe_missed(gathered.missed)}"))
    return gathered


def _flatten(gathered: Gathered[tuple[T, ...]]) -> tuple[T, ...]:
    return tuple(item for reached in gathered.reached for item in reached.value)  # comprehension-ok: flatten


def _unreachable(gathered: Gathered[T]) -> tuple[UnreachableDataplane, ...]:
    return tuple(UnreachableDataplane(id=miss.dataplane.id, reason=miss.reason) for miss in gathered.missed)


@router.get("/drift", response_model=FleetDriftReport)
async def fleet_drift(
    principal: FleetRead,
    dataplanes: Selected,
    fleet: Managed,
    kind: Annotated[tuple[FleetDriftKind, ...], Query(description="Limit the report to these kinds.")] = (),
) -> FleetDriftReport:
    """Diff every dataplane's full team, model, and key inventory against desired state.

    Managed objects report the drifted managed fields. Callers who may adopt (`fleet:write`) also see objects
    no fleet resource links, listed as unmanaged adoption candidates. Dataplanes that do not answer are listed
    as unreachable.
    """
    return await fleet.drift(principal, dataplanes, frozenset(kind or get_args(FleetDriftKind)))


@router.get("/models", response_model=FleetModelsResponse)
async def fleet_models(
    _principal: FleetRead,
    dataplanes: Selected,
    caller: Annotated[Caller, Depends(get_caller)],
    client: Annotated[DataplaneClient, Depends(get_dataplane_client)],
    fanout: Annotated[Fanout, Depends(get_fanout)],
) -> FleetModelsResponse:
    """Every deployment across the fleet, plus which dataplanes serve each public model name."""
    gathered: Final[Gathered[tuple[FleetModel, ...]]] = _or_503(
        await fanout.gather(dataplanes, lambda dataplane: fetch_models(client, dataplane, caller))
    )
    items: Final = _flatten(gathered)
    return FleetModelsResponse(
        items=items, groups=group_models(items), partial=gathered.partial, unreachable=_unreachable(gathered)
    )


@router.get("/teams", response_model=FleetTeamsResponse)
async def fleet_teams(
    _principal: FleetRead,
    dataplanes: Selected,
    caller: Annotated[Caller, Depends(get_caller)],
    client: Annotated[DataplaneClient, Depends(get_dataplane_client)],
    fanout: Annotated[Fanout, Depends(get_fanout)],
) -> FleetTeamsResponse:
    """Every team the caller may see on each dataplane."""
    gathered: Final[Gathered[tuple[FleetTeam, ...]]] = _or_503(
        await fanout.gather(dataplanes, lambda dataplane: fetch_teams(client, dataplane, caller))
    )
    return FleetTeamsResponse(items=_flatten(gathered), partial=gathered.partial, unreachable=_unreachable(gathered))


@router.post(
    "/teams/adopt",
    response_model=ManagedFleetTeam,
    response_model_exclude_unset=True,
    responses={409: {"model": FleetTeamAdoptionProblem}},
)
async def adopt_team(data: FleetTeamAdoption, principal: FleetWrite, fleet: Managed) -> ManagedFleetTeam:
    """Link existing teams by exact alias. Supply fleet_team_id to refresh URLs for existing links only."""
    return await fleet.teams.adopt(data, principal)


@router.put("/teams/{fleet_team_id}", response_model=ManagedFleetTeam, response_model_exclude_unset=True)
async def put_team(
    fleet_team_id: str,
    data: FleetTeamBudget,
    principal: FleetWrite,
    fleet: Managed,
) -> ManagedFleetTeam:
    """Replace the managed budget fields. Omit a field to leave it unmanaged, or use null to clear it.

    Reconciliation reads before writing. If a worker crashes after a regional commit but before saving
    progress, a retry skips matching values. A local edit in that interval can be overwritten by the retry.
    """
    return await fleet.teams.put(fleet_team_id, data, principal)


@router.get("/teams/{fleet_team_id}/status", response_model=FleetTeamStatus, response_model_exclude_unset=True)
async def team_status(fleet_team_id: str, principal: FleetRead, fleet: Managed) -> FleetTeamStatus:
    """Compare applied budgets with current regional settings while reconciliation repairs drift."""
    return await fleet.teams.status(fleet_team_id, principal)


@router.delete("/teams/{fleet_team_id}", status_code=202, response_model=FleetTeamStatus)
async def delete_team(fleet_team_id: str, principal: FleetWrite, fleet: Managed) -> FleetTeamStatus:
    """Write desired state absent as a new revision. Reconciliation deletes the team on every target dataplane. The dataplane also deletes the team's keys."""
    return await fleet.teams.delete(fleet_team_id, principal)


@router.post("/teams/{fleet_team_id}/release", response_model=FleetReleased)
async def release_team(fleet_team_id: str, data: Release, principal: FleetWrite, fleet: Managed) -> FleetReleased:
    """Stop managing the team on the given dataplanes, or on all of them, without deleting it there."""
    return await fleet.teams.release(fleet_team_id, data, principal)


@router.post("/models/adopt", response_model=ManagedFleetModel, responses={409: {"model": ModelAdoptionProblem}})
async def adopt_model(data: FleetModelAdoption, principal: FleetWrite, fleet: Managed) -> ManagedFleetModel:
    """Link exactly one existing deployment with the given name on each selected dataplane."""
    return await fleet.models.adopt(data, principal)


@router.put(
    "/models/{fleet_model_id}",
    response_model=ManagedFleetModel,
    responses={409: {"model": ModelAdoptionProblem | ProblemDetail}},
)
async def put_model(
    fleet_model_id: FleetModelId,
    data: FleetModelPut,
    principal: FleetWrite,
    fleet: Managed,
    create_only: Annotated[bool, Query(description="Reject an existing fleet model ID without updating it.")] = False,
) -> ManagedFleetModel:
    """Set managed configuration and targets. Reconciliation deletes the deployment on a removed target."""
    return await fleet.models.put(fleet_model_id, data, principal, create_only=create_only)


@router.get("/models/{fleet_model_id}/status", response_model=FleetModelStatus)
async def model_status(fleet_model_id: FleetModelId, principal: FleetRead, fleet: Managed) -> FleetModelStatus:
    """Report reconciliation progress and drift without returning credential settings."""
    return await fleet.models.status(fleet_model_id, principal)


@router.delete("/models/{fleet_model_id}", status_code=202, response_model=FleetModelStatus)
async def delete_model(fleet_model_id: FleetModelId, principal: FleetWrite, fleet: Managed) -> FleetModelStatus:
    """Write desired state absent as a new revision. Reconciliation deletes the deployment on every target dataplane."""
    return await fleet.models.delete(fleet_model_id, principal)


@router.post("/models/{fleet_model_id}/release", response_model=FleetReleased)
async def release_model(
    fleet_model_id: FleetModelId, data: Release, principal: FleetWrite, fleet: Managed
) -> FleetReleased:
    """Stop managing the deployment on the given dataplanes, or on all of them, without deleting it there."""
    return await fleet.models.release(fleet_model_id, data, principal)


@router.get("/models/managed", response_model=tuple[FleetModelSummary, ...])
async def managed_models(principal: FleetRead, fleet: Managed) -> tuple[FleetModelSummary, ...]:
    return await fleet.models.list_managed(principal)


@router.get("/models/{fleet_model_id}/desired", response_model=FleetModelDetail, response_model_exclude_unset=True)
async def model_detail(fleet_model_id: FleetModelId, principal: FleetRead, fleet: Managed) -> FleetModelDetail:
    return await fleet.models.detail(fleet_model_id, principal)


@router.post("/keys/adopt", response_model=ManagedFleetKey, responses={409: {"model": KeyAdoptionProblem}})
async def adopt_key(data: FleetKeyAdoption, principal: FleetWrite, fleet: Managed) -> ManagedFleetKey:
    """Link exactly one existing virtual key with the given alias on each selected dataplane."""
    return await fleet.keys.adopt(data, principal)


@router.put(
    "/keys/{fleet_key_id}",
    response_model=ManagedFleetKey,
    responses={409: {"model": KeyAdoptionProblem | ProblemDetail}},
)
async def put_key(
    fleet_key_id: FleetKeyId,
    data: FleetKeyPut,
    principal: FleetWrite,
    fleet: Managed,
) -> ManagedFleetKey:
    """Replace managed limits on selected adopted targets. Omit a field to leave it unmanaged.

    Reconciliation deletes the regional key on an adopted target left out of `dataplanes`.
    """
    return await fleet.keys.put(fleet_key_id, data, principal)


@router.get("/keys/{fleet_key_id}/status", response_model=FleetKeyStatus)
async def key_status(fleet_key_id: FleetKeyId, principal: FleetRead, fleet: Managed) -> FleetKeyStatus:
    """Report reconciliation progress and drift without returning any credentials."""
    return await fleet.keys.status(fleet_key_id, principal)


@router.delete("/keys/{fleet_key_id}", status_code=202, response_model=FleetKeyStatus)
async def delete_key(fleet_key_id: FleetKeyId, principal: FleetWrite, fleet: Managed) -> FleetKeyStatus:
    """Write desired state absent as a new revision. Reconciliation deletes the virtual key on every target dataplane."""
    return await fleet.keys.delete(fleet_key_id, principal)


@router.post("/keys/{fleet_key_id}/release", response_model=FleetReleased)
async def release_key(fleet_key_id: FleetKeyId, data: Release, principal: FleetWrite, fleet: Managed) -> FleetReleased:
    """Stop managing the virtual key on the given dataplanes, or on all of them, without deleting it there."""
    return await fleet.keys.release(fleet_key_id, data, principal)


@router.get("/keys", response_model=tuple[FleetKeySummary, ...])
async def managed_keys(principal: FleetRead, fleet: Managed) -> tuple[FleetKeySummary, ...]:
    return await fleet.keys.list_managed(principal)


@router.get("/keys/{fleet_key_id}/desired", response_model=FleetKeyDetail, response_model_exclude_unset=True)
async def key_detail(fleet_key_id: FleetKeyId, principal: FleetRead, fleet: Managed) -> FleetKeyDetail:
    return await fleet.keys.detail(fleet_key_id, principal)
