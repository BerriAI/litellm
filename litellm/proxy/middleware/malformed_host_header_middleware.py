from collections.abc import Callable
from typing import Final
from urllib.parse import SplitResult

from fastapi.responses import JSONResponse
from starlette import status
from starlette.datastructures import URL
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from litellm.proxy.common_utils.anthropic_error_payload import route_error_content
from litellm.proxy.middleware.security_headers_middleware import SecurityHeadersMiddleware

INVALID_HOST_MESSAGE: Final = "Invalid host header"


def _parsed_url(scope: Scope) -> SplitResult | None:
    try:
        return URL(scope=scope).components
    except ValueError:
        return None


def proxy_invalid_host_response(scope: Scope) -> ASGIApp:
    return SecurityHeadersMiddleware(
        JSONResponse(
            route_error_content(
                scope,
                "invalid_request_error",
                INVALID_HOST_MESSAGE,
                {
                    "error": {
                        "message": INVALID_HOST_MESSAGE,
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "400",
                    }
                },
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    )


class MalformedHostHeaderMiddleware:
    def __init__(self, app: ASGIApp, invalid_host_response: Callable[[Scope], ASGIApp]) -> None:
        self.app = app
        self.invalid_host_response = invalid_host_response

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and _parsed_url(scope) is None:
            await self.invalid_host_response(scope)(scope, receive, send)
            return
        if scope["type"] == "websocket" and _parsed_url(scope) is None:
            await WebSocketClose(code=status.WS_1008_POLICY_VIOLATION)(scope, receive, send)
            return
        await self.app(scope, receive, send)
