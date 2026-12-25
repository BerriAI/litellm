from collections.abc import Mapping, Sequence
from typing import Final

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Match, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from litellm.proxy.auth.auth_utils import route_without_root_path
from litellm.proxy.common_utils.google_error_payload import google_error_body
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER

_AGENTS_ROUTE: Final = "/v1/agents"
_GOOGLE_CLIENT_HEADER: Final = "x-goog-api-client"
_NOT_FOUND_MESSAGE: Final = (
    "Gemini Managed Agents create, list, get, delete, and list versions are served under /v1beta/agents, so set the "
    'client\'s API version to v1beta, api_version="v1beta" in Python or apiVersion: "v1beta" in JavaScript.'
)


def _scope_path(scope: Mapping[str, object]) -> str:
    return str(scope["path"])


def _is_agents_route(scope: Mapping[str, object]) -> bool:
    route: Final = route_without_root_path(_scope_path(scope), str(scope.get("root_path", "")))
    return route == _AGENTS_ROUTE or route.startswith(_AGENTS_ROUTE + "/")


def _has_google_client_header(scope: Scope) -> bool:
    return _GOOGLE_CLIENT_HEADER in Headers(scope=scope)


def _is_configured_pass_through(route: BaseRoute) -> bool:
    return isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True


def _dispatched_route(scope: Scope, routes: Sequence[BaseRoute]) -> BaseRoute | None:
    full: Final = next((route for route in routes if route.matches(scope)[0] is Match.FULL), None)
    return (
        full
        if full is not None
        else next((route for route in routes if route.matches(scope)[0] is Match.PARTIAL), None)
    )


def _slash_redirect_route(scope: Scope, routes: Sequence[BaseRoute]) -> BaseRoute | None:
    path: Final = _scope_path(scope)
    redirect_scope: Final = {**scope, "path": path.rstrip("/") if path.endswith("/") else path + "/"}
    return next((route for route in routes if route.matches(redirect_scope)[0] is not Match.NONE), None)


def _dispatches_to_pass_through(scope: Scope) -> bool:
    app: Final[object] = scope.get("app")
    if not isinstance(app, Starlette):
        return False
    dispatched: Final = _dispatched_route(scope, app.router.routes)
    route: Final = (
        _slash_redirect_route(scope, app.router.routes)
        if dispatched is None and app.router.redirect_slashes
        else dispatched
    )
    return route is not None and _is_configured_pass_through(route)


def _answers_not_found(scope: Scope) -> bool:
    return (
        scope["type"] == "http"
        and _is_agents_route(scope)
        and _has_google_client_header(scope)
        and not _dispatches_to_pass_through(scope)
    )


class GoogleClientAgentsNotFoundMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not _answers_not_found(scope):
            await self.app(scope, receive, send)
            return
        await JSONResponse(google_error_body(404, _NOT_FOUND_MESSAGE), status_code=404)(scope, receive, send)
