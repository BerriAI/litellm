import asyncio
from collections.abc import Callable, Coroutine, Mapping
from datetime import datetime
from typing import Annotated, Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, field_validator

from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user

from .contracts import DiscoverySource, Label, Name, Project, Provider
from .database import Conflict, DiscoverySwitch, Store, Unavailable, Unconfigured
from .inventory import health, inventory
from .sources import DiscoverySourceEdit, create, edit, resolve, stop, sync


class DiscoveryRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def respond(request: Request) -> Response:
            headers: Final = {"Cache-Control": "no-store"}
            try:
                response: Final = await handler(request)
            except ProxyException as error:
                error.headers = {**(error.headers or {}), **headers}
                raise
            except HTTPException as error:
                return JSONResponse({"detail": error.detail}, error.status_code, {**(error.headers or {}), **headers})
            except (RequestValidationError, ValueError):
                return JSONResponse({"detail": "Invalid discovery input"}, 400, headers)
            except Conflict as error:
                return JSONResponse({"detail": str(error)}, 409, headers)
            except (LookupError, Unconfigured):
                return JSONResponse({"detail": "Unknown source"}, 404, headers)
            except (Unavailable, OSError, asyncio.TimeoutError, psycopg.Error):
                return JSONResponse({"detail": "Discovery unavailable"}, 503, headers)
            response.headers.update(headers)
            return response

        return respond


router: Final = APIRouter(
    prefix="/v1/agents/discovery",
    route_class=DiscoveryRoute,
    responses={
        400: {"description": "Invalid discovery input"},
        409: {"description": "Conflicting discovery state"},
        "4XX": {"description": "Authentication required, access denied or resource unavailable"},
        503: {"description": "Discovery storage unavailable"},
    },
)
if not callable(user_api_key_auth):
    raise TypeError("Invalid authentication dependency")
Auth: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]


async def access(request: Request, auth: Auth) -> Store:
    app: Final[object] = getattr(request, "app", None)
    store: Final[object] = getattr(getattr(app, "state", None), "discovery", None)
    if not isinstance(store, Store):
        raise HTTPException(404, "Discovery disabled")
    viewer: Final = auth.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY and request.method == "GET"
    if not viewer and auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Proxy administrator required")
    await check_feature_access_for_user(auth, "agents")
    return store


Database: TypeAlias = Annotated[Store, Depends(access)]


class DiscoveryCommand(BaseModel):
    """An optional empty object. The URL identifies the command and its target."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DiscoverySyncQueued(BaseModel):
    model_config = ConfigDict(frozen=True)
    eligible: datetime


class DiscoverySourceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: Provider
    region: Label | None = None
    project: Project | None = None
    account: str | None = None
    project_number: str | None = None
    identity_ref: Name
    name: str
    interval_seconds: int = 300
    source_id: UUID
    installation_id: UUID
    revision: int
    inventory_revision: int
    state: Literal["active", "paused", "retired"]
    due: datetime
    attempted: datetime | None
    retry_after: datetime | None
    successful_start: datetime | None
    successful_finish: datetime | None
    sync_requested: datetime | None
    result: Literal["succeeded", "failed", "cancelled"] | None
    error: str | None
    scan_id: UUID | None
    pending: UUID | None
    expires: datetime | None
    crashes: int
    failures: int
    resolved_by: str | None
    resolved_at: datetime | None


class DiscoverySourceHealth(DiscoverySourceRecord):
    scope: str
    quota_deadline: datetime | None
    scanning: bool
    stale: str | None
    eligible: datetime | None
    unknown_wait: bool


class DiscoveryStatus(BaseModel):
    model_config = ConfigDict(frozen=True)
    stopped: bool
    sources: tuple[DiscoverySourceHealth, ...]


class DiscoveredAgent(BaseModel):
    model_config = ConfigDict(frozen=True)
    source_id: UUID
    external_id: str
    name: str
    version: str | None
    first_seen: datetime
    last_seen: datetime
    missing_since: datetime | None
    registration: str


class DiscoveryInventory(BaseModel):
    model_config = ConfigDict(frozen=True)
    stopped: bool
    sources: tuple[DiscoverySourceHealth, ...]
    rows: tuple[DiscoveredAgent, ...]
    snapshot: str
    covered: int
    configured: int
    count: int
    next: str | None


@router.get("/sources", response_model=DiscoveryStatus)
async def sources(store: Database) -> Mapping[str, object]:
    """List the installation's sources, scan results and provider waits."""
    async with store.transaction(read=True) as tx:
        return health(tx)


@router.post("/sources", status_code=201, response_model=DiscoverySourceRecord)
async def add_source(store: Database, source: DiscoverySource) -> Mapping[str, object]:
    """Schedule the first inventory scan for a cloud scope and deployment identity."""
    return (await create(store, source)).public()


@router.patch("/sources/{source_id}", response_model=DiscoverySourceRecord)
async def update_source(store: Database, source_id: UUID, patch: DiscoverySourceEdit) -> Mapping[str, object]:
    """Edit or retire a source at the expected revision, preserving its last inventory."""
    return (await edit(store, source_id, patch)).public()


@router.post("/sources/{source_id}/sync", status_code=202)
async def queue(store: Database, source_id: UUID, command: DiscoveryCommand | None = None) -> DiscoverySyncQueued:
    """Queue one scan and return its earliest eligible time. Repeated requests coalesce."""
    return DiscoverySyncQueued(eligible=await sync(store, source_id))


@router.post("/stop")
async def halt(store: Database, auth: Auth, command: DiscoveryCommand | None = None) -> DiscoverySwitch:
    """Stop scanning on all replicas of this installation and cancel pending sync requests."""
    return await stop(store, True, auth.user_id or "proxy_admin")


@router.post("/resume")
async def resume(store: Database, auth: Auth, command: DiscoveryCommand | None = None) -> DiscoverySwitch:
    """Resume scheduling eligible sources while respecting outstanding provider waits."""
    return await stop(store, False, auth.user_id or "proxy_admin")


class DiscoveryRecovery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    pending: UUID
    child_stopped: Literal[True]
    retry_permitted: Literal[True]

    @field_validator("child_stopped", "retry_permitted", mode="before")
    @classmethod
    def confirmed(cls, value: object) -> bool:
        if value is not True:
            raise ValueError("Explicit confirmation required")
        return True


@router.post("/sources/{source_id}/resolve-wait")
async def resolve_wait(store: Database, auth: Auth, source_id: UUID, body: DiscoveryRecovery) -> Mapping[str, bool]:
    """Resolve a lost response after confirming child exit and provider permission to retry."""
    await resolve(store, source_id, body.pending, auth.user_id or "proxy_admin")
    return {"resolved": True}


@router.get("/inventory", response_model=DiscoveryInventory)
async def read_inventory(
    store: Database,
    source_id: UUID | None = None,
    state: Literal["listed", "missing"] = "listed",
    cursor: str | None = Query(default=None, min_length=1, max_length=8192),
) -> Mapping[str, object]:
    """Read up to 25 agents and their registration matches from a consistent inventory snapshot."""
    async with store.transaction(read=True) as tx:
        return await inventory(tx, source_id, state == "missing", cursor)
