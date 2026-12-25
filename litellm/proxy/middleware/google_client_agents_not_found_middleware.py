from collections.abc import Mapping
from typing import Final

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from litellm.proxy.auth.auth_utils import route_without_root_path
from litellm.proxy.common_utils.google_error_payload import google_error_body

_AGENTS_ROUTE: Final = "/v1/agents"
_GOOGLE_CLIENT_HEADER: Final = "x-goog-api-client"
_NOT_FOUND_MESSAGE: Final = (
    "Gemini Managed Agents create, list, get, delete, and list versions are served under /v1beta/agents, so set the "
    'client\'s API version to v1beta, api_version="v1beta" in Python or apiVersion: "v1beta" in JavaScript.'
)


def _is_agents_route(scope: Mapping[str, object]) -> bool:
    route: Final = route_without_root_path(str(scope["path"]), str(scope.get("root_path", "")))
    return route == _AGENTS_ROUTE or route.startswith(_AGENTS_ROUTE + "/")


def _has_google_client_header(scope: Scope) -> bool:
    return _GOOGLE_CLIENT_HEADER in Headers(scope=scope)


class GoogleClientAgentsNotFoundMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_agents_route(scope) or not _has_google_client_header(scope):
            await self.app(scope, receive, send)
            return
        await JSONResponse(google_error_body(404, _NOT_FOUND_MESSAGE), status_code=404)(scope, receive, send)
