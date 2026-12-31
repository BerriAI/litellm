"""
Prometheus Auth Middleware - Pure ASGI implementation
"""

import json
from collections.abc import MutableMapping
from typing import Final

from fastapi import Request
from starlette.applications import Starlette
from starlette.routing import Match, get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

import litellm
from litellm.proxy._types import SpecialHeaders
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

# Cache the header name at module level to avoid repeated enum attribute access
_AUTHORIZATION_HEADER: Final = SpecialHeaders.openai_authorization.value  # "Authorization"
_METRICS_MOUNT: Final = "/metrics"


def _is_metrics_route(scope: Scope) -> bool:
    route_path: Final = get_route_path(scope)
    return route_path == _METRICS_MOUNT or route_path.startswith(_METRICS_MOUNT + "/")


def _scope_as_routed(scope: Scope) -> Scope:
    """Auth runs here before routing, so give it the endpoint the router will dispatch the request to."""
    app: Final[object] = scope.get("app")
    if not isinstance(app, Starlette):
        return scope
    matches: Final = (route.matches(scope) for route in app.router.routes)
    return next(({**scope, **child} for match, child in matches if match is Match.FULL), scope)


class PrometheusAuthMiddleware:
    """
    Middleware to authenticate requests to the metrics endpoint.

    By default, auth is run on the metrics endpoint.

    To allow unauthenticated metrics in proxy_config.yaml:

    ```yaml
    litellm_settings:
        require_auth_for_metrics_endpoint: false
    ```
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Fast path: only inspect HTTP requests; pass through websocket/lifespan immediately
        if scope["type"] != "http" or not _is_metrics_route(scope):
            await self.app(scope, receive, send)
            return

        # Run auth by default; allow legacy public metrics only when explicitly disabled.
        if litellm.require_auth_for_metrics_endpoint is not False:
            # user_api_key_auth reads the request body, which consumes ASGI `receive`.
            # Buffer those messages and replay them for the inner app; otherwise a
            # successful auth would forward an exhausted receive and /metrics hangs.
            buffered_messages: Final[list[MutableMapping[str, object]]] = []

            async def receive_for_auth() -> MutableMapping[str, object]:
                message: Final = await receive()
                buffered_messages.append(message)
                return message

            request: Final = Request(_scope_as_routed(scope), receive_for_auth)

            try:
                await user_api_key_auth(
                    request=request,
                    api_key=request.headers.get(_AUTHORIZATION_HEADER) or "",
                    azure_api_key_header=request.headers.get(SpecialHeaders.azure_authorization.value) or "",
                    anthropic_api_key_header=request.headers.get(SpecialHeaders.anthropic_authorization.value),
                    google_ai_studio_api_key_header=request.headers.get(
                        SpecialHeaders.google_ai_studio_authorization.value
                    ),
                    azure_apim_header=request.headers.get(SpecialHeaders.azure_apim_authorization.value) or "",
                    custom_litellm_key_header=request.headers.get(SpecialHeaders.custom_litellm_api_key.value),
                )
            except Exception as e:
                # Send 401 response directly via ASGI protocol
                error_message: Final = getattr(e, "message", str(e))
                body: Final = json.dumps(
                    f"Unauthorized access to metrics endpoint: {error_message} "
                    f"To allow unauthenticated access, set "
                    f"`litellm_settings.require_auth_for_metrics_endpoint: false` "
                    f"in your proxy_config.yaml."
                ).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            [b"content-type", b"application/json"],
                            [b"content-length", str(len(body)).encode("ascii")],
                        ],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": body,
                    }
                )
                return

            replay_idx = 0

            async def receive_replay() -> MutableMapping[str, object]:
                nonlocal replay_idx
                if replay_idx < len(buffered_messages):
                    msg: Final = buffered_messages[replay_idx]
                    replay_idx += 1
                    return msg
                return await receive()

            await self.app(scope, receive_replay, send)
            return

        # Pass through to the inner application
        await self.app(scope, receive, send)
