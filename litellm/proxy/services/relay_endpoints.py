"""The relay a session token calls to reach the APIs behind LiteLLM."""

from collections.abc import Callable, Coroutine
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.routing import APIRoute

from litellm.proxy._types import ProxyException
from litellm.proxy.agent_sessions.dependencies import Caller
from litellm.proxy.agent_sessions.errors import (
    ANSWERED_BY_HEADER,
    SESSION_ERROR_HEADER,
    SessionRefusal,
    session_exception,
    unless_refused,
)
from litellm.proxy.agent_sessions.request_auth import admitted_session
from litellm.proxy.agent_sessions.settings import key_header_name
from litellm.proxy.services.relay import ServiceRelay
from litellm.proxy.services.runtime import RELAY
from litellm.types.proxy.services import SERVICE_PATH_PREFIX


class _MarkedRoute(APIRoute):
    """Marks every error LiteLLM itself answers with, so an agent can tell it from an error of the API."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        answer: Final = super().get_route_handler()

        async def marked(request: Request) -> Response:
            try:
                return await answer(request)
            except (ProxyException, HTTPException) as error:
                code: Final = error.type if isinstance(error, ProxyException) else "request_not_allowed"
                error.headers = {
                    SESSION_ERROR_HEADER: str(code),
                    ANSWERED_BY_HEADER: "litellm",
                    **(error.headers or {}),
                }
                raise

        return marked


relay_router: Final = APIRouter(prefix=SERVICE_PATH_PREFIX, route_class=_MarkedRoute, include_in_schema=False)

_RELAYED_METHODS: Final = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE")
_SESSIONS_ONLY: Final = SessionRefusal("route_not_allowed", "Only an agent session token can call services")


def service_relay() -> ServiceRelay:
    return RELAY


Relay: TypeAlias = Annotated[ServiceRelay, Depends(service_relay)]


@relay_router.api_route("/{service}", methods=list(_RELAYED_METHODS))
@relay_router.api_route("/{service}/{path:path}", methods=list(_RELAYED_METHODS))
async def call_service(service: str, request: Request, caller: Caller, relay: Relay) -> Response:
    """Send this request to the service as it is, with LiteLLM's key added on the way."""
    session: Final = admitted_session(request, caller)
    if session is None:
        raise session_exception(_SESSIONS_ONLY)
    return unless_refused(await relay.handle(request, service, caller, session, key_header_name()))
