"""What each dataplane route lets the control plane passthrough do, declared on the route itself.

A route carries its access in ``openapi_extra`` under ``x-litellm-control-plane``. Routers get a default when they
are included, and a route that differs from its router declares its own. Only ``management`` routes go through the
control plane, every other value names why the route stays on the dataplane.
"""

from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, FastAPI, params
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

CONTROL_PLANE_KEY: Final = "x-litellm-control-plane"


class ControlPlaneAccess(str, Enum):
    MANAGEMENT = "management"
    INFERENCE = "inference"
    AUTH = "auth"
    USER_CREDENTIALS = "user_credentials"
    CALLER_KEY = "caller_key"
    DATAPLANE_LOCAL = "dataplane_local"
    RUNS_CALLER_INPUT = "runs_caller_input"
    CONNECTION_TEST = "connection_test"
    FILE_UPLOAD = "file_upload"
    HEALTH_PROBE = "health_probe"
    PUBLIC = "public"
    LENS = "lens"
    SCIM = "scim"


DENIAL_REASONS: Final[Mapping[ControlPlaneAccess, str]] = MappingProxyType(
    {
        ControlPlaneAccess.INFERENCE: "only management routes are proxied, inference goes straight to the dataplane",
        ControlPlaneAccess.AUTH: "auth bootstrap and OAuth routes never go through the control plane",
        ControlPlaneAccess.USER_CREDENTIALS: "per-user credentials stay on the dataplane the user calls",
        ControlPlaneAccess.CALLER_KEY: (
            "routes scoped to the caller's own virtual key need that key, which the control plane never forwards"
        ),
        ControlPlaneAccess.DATAPLANE_LOCAL: (
            "dataplane config, debug and lifecycle routes act on one process and never go through the control plane"
        ),
        ControlPlaneAccess.RUNS_CALLER_INPUT: (
            "guardrail apply, prompt test and AI helper routes run models, guardrails or code on caller input, "
            "which is dataplane traffic"
        ),
        ControlPlaneAccess.CONNECTION_TEST: "connection tests make the dataplane dial caller supplied endpoints",
        ControlPlaneAccess.FILE_UPLOAD: "file uploads are multipart and the passthrough only forwards JSON bodies",
        ControlPlaneAccess.HEALTH_PROBE: (
            "health checks beyond readiness and liveness call providers or expose dataplane internals"
        ),
        ControlPlaneAccess.PUBLIC: (
            "UI assets, API docs and public discovery are served by each dataplane to its own clients"
        ),
        ControlPlaneAccess.LENS: "Lens serves its own login, UI and collection API on each dataplane",
        ControlPlaneAccess.SCIM: "SCIM provisioning authenticates the identity provider against each dataplane",
    }
)


def control_plane(access: ControlPlaneAccess) -> dict[str, object]:  # mutable-ok: FastAPI's openapi_extra is a dict
    return {CONTROL_PLANE_KEY: access.value}


def route_access(route: BaseRoute) -> ControlPlaneAccess | None:
    if not isinstance(route, APIRoute) or route.openapi_extra is None or CONTROL_PLANE_KEY not in route.openapi_extra:
        return None
    return ControlPlaneAccess(route.openapi_extra[CONTROL_PLANE_KEY])


def mark_routes(routes: Iterable[BaseRoute], access: ControlPlaneAccess) -> None:
    for route in routes:
        if isinstance(route, APIRoute) and route_access(route) is None:
            route.openapi_extra = {**(route.openapi_extra or {}), **control_plane(access)}


def include_router(
    app: FastAPI,
    router: APIRouter,
    access: ControlPlaneAccess,
    *,
    prefix: str = "",
    dependencies: Sequence[params.Depends] | None = None,
) -> None:
    before: Final = frozenset(map(id, app.router.routes))
    app.include_router(router, prefix=prefix, dependencies=dependencies)
    mark_routes((route for route in app.router.routes if id(route) not in before), access)
