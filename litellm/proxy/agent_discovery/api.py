import asyncio
from collections.abc import Callable, Coroutine, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.types import Scope
from typing_extensions import override

from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.switched_route import SwitchedRoute

from .contracts import DiscoverySource
from .database import Store
from .flag import resource_discovery_enabled
from .health import DiscoverySourceHealth, DiscoveryStatus, health
from .inventory import DiscoveryInventory, inventory
from .records import Conflict, DiscoverySwitch, Unavailable, Unconfigured
from .sources import DiscoverySourceEdit, create, edit, stop, sync
from .targets import model_deployments

_REFUSALS: Final[Mapping[str, tuple[int, str]]] = MappingProxyType(
    {
        "invalid_input": (400, "Invalid discovery input"),
        "forbidden": (403, "Proxy administrator required"),
        "unknown_source": (404, "Unknown source"),
        "duplicate_source": (409, "Another source already uses this name or scope"),
        "source_changed": (409, "The source changed. Refresh and try again."),
        "scanning_stopped": (409, "Scanning is stopped"),
        "source_inactive": (409, "The source is not active"),
        "inventory_changed": (409, "Inventory changed. Refresh to continue."),
        "unavailable": (503, "Discovery unavailable"),
    }
)


def _detail(code: str) -> Mapping[str, str]:
    return {"code": code, "message": _REFUSALS[code][1]}


def _refusal(code: str) -> JSONResponse:
    return JSONResponse({"detail": _detail(code)}, _REFUSALS[code][0], {"Cache-Control": "no-store"})


def _running_store(scope: Scope) -> Store | None:
    app: Final[object] = scope.get("app")
    store: Final[object] = getattr(getattr(app, "state", None), "discovery", None)
    return store if isinstance(store, Store) else None


class DiscoveryRoute(SwitchedRoute):
    """A route that does not exist while discovery is off, and that answers every refusal with a code."""

    listed = True

    @property
    @override
    def switched_off(self) -> bool:
        return not resource_discovery_enabled()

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
                return _refusal("invalid_input")
            except Conflict as error:
                return _refusal(error.code)
            except (LookupError, Unconfigured):
                return _refusal("unknown_source")
            except (Unavailable, OSError, asyncio.TimeoutError, psycopg.Error):
                return _refusal("unavailable")
            response.headers.update(headers)
            return response

        return respond


router: Final = APIRouter(
    prefix="/v1/agents/discovery",
    tags=["[beta] Cloud Agent Discovery"],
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
    viewer: Final = auth.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY and request.method == "GET"
    if not viewer and auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, _detail("forbidden"))
    store: Final = _running_store(request.scope)
    if store is None:
        # Discovery stopped after the route matched.
        raise Unavailable
    return store


Database: TypeAlias = Annotated[Store, Depends(access)]


class DiscoveryCommand(BaseModel):
    """An optional empty object. The URL identifies the command and its target."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DiscoverySyncQueued(BaseModel):
    model_config = ConfigDict(frozen=True)
    eligible: datetime


@router.get("/sources")
async def sources(store: Database) -> DiscoveryStatus:
    """In beta. List the sources, scan results and provider waits."""
    async with store.transaction(read=True) as tx:
        return health(tx)


@router.post("/sources", status_code=201)
async def add_source(store: Database, source: DiscoverySource) -> DiscoverySourceHealth:
    """In beta. Schedule the first inventory scan for a cloud scope and deployment identity."""
    return await create(store, source)


@router.patch("/sources/{source_id}")
async def update_source(store: Database, source_id: UUID, patch: DiscoverySourceEdit) -> DiscoverySourceHealth:
    """In beta. Edit or retire a source at the expected revision, preserving its last inventory."""
    return await edit(store, source_id, patch)


@router.post("/sources/{source_id}/sync", status_code=202)
async def queue(store: Database, source_id: UUID, command: DiscoveryCommand | None = None) -> DiscoverySyncQueued:
    """In beta. Queue one scan and return its earliest eligible time. Repeated requests coalesce."""
    return DiscoverySyncQueued(eligible=await sync(store, source_id))


@router.post("/stop")
async def halt(store: Database, auth: Auth, command: DiscoveryCommand | None = None) -> DiscoverySwitch:
    """In beta. Stop scanning on all replicas."""
    return await stop(store, True, auth.user_id or "proxy_admin")


@router.post("/resume")
async def resume(store: Database, auth: Auth, command: DiscoveryCommand | None = None) -> DiscoverySwitch:
    """In beta. Resume scheduling eligible sources while respecting outstanding provider waits."""
    return await stop(store, False, auth.user_id or "proxy_admin")


@router.get("/inventory")
async def read_inventory(
    store: Database,
    source_id: UUID | None = None,
    state: Literal["listed", "missing"] = "listed",
    cursor: str | None = Query(default=None, min_length=1, max_length=8192),
) -> DiscoveryInventory:
    """In beta. Read up to 100 agents and their registration matches from a consistent inventory snapshot."""
    from litellm.proxy.proxy_server import llm_router

    # Before the transaction, which holds one of the few database slots.
    models: Final = model_deployments(llm_router)
    async with store.transaction(read=True) as tx:
        return await inventory(tx, source_id, state == "missing", cursor, models)
