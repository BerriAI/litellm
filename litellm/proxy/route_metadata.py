"""The category each proxy route declares in ``openapi_extra`` under ``x-litellm-route-category``.

Routers get a default category when they are included, and a route that differs from its router declares its own.
"""

from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Final, TypeVar

from fastapi import APIRouter, FastAPI, params
from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.routing import BaseRoute

ROUTE_CATEGORY_KEY: Final = "x-litellm-route-category"
PROVIDER_PASS_THROUGH_MARKER: Final = "__litellm_provider_pass_through__"
_Endpoint = TypeVar("_Endpoint")


class RouteCategory(str, Enum):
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


def route_category(category: RouteCategory) -> dict[str, object]:  # mutable-ok: FastAPI's openapi_extra is a dict
    return {ROUTE_CATEGORY_KEY: category.value}


def category_of(route: BaseRoute) -> RouteCategory | None:
    if not isinstance(route, APIRoute) or route.openapi_extra is None or ROUTE_CATEGORY_KEY not in route.openapi_extra:
        return None
    return RouteCategory(route.openapi_extra[ROUTE_CATEGORY_KEY])


def mark_routes(routes: Iterable[BaseRoute], category: RouteCategory) -> None:
    for route in routes:
        if isinstance(route, APIRoute) and category_of(route) is None:
            route.openapi_extra = {**(route.openapi_extra or {}), **route_category(category)}


def include_router(
    app: FastAPI,
    router: APIRouter,
    category: RouteCategory,
    *,
    prefix: str = "",
    dependencies: Sequence[params.Depends] | None = None,
) -> None:
    before: Final = frozenset(map(id, app.router.routes))
    app.include_router(router, prefix=prefix, dependencies=dependencies)
    mark_routes((route for route in app.router.routes if id(route) not in before), category)


def provider_pass_through(endpoint: _Endpoint) -> _Endpoint:
    setattr(endpoint, PROVIDER_PASS_THROUGH_MARKER, True)
    return endpoint


def mark_provider_pass_through(router: APIRouter) -> None:
    for route in router.routes:
        if isinstance(route, (APIRoute, APIWebSocketRoute)):
            _ = provider_pass_through(route.endpoint)
