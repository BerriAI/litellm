"""What a session token calls to reach the APIs and databases behind LiteLLM."""

from collections.abc import Callable, Coroutine
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket
from fastapi.routing import APIRoute

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_sessions.dependencies import Caller
from litellm.proxy.agent_sessions.errors import (
    ANSWERED_BY_HEADER,
    SESSION_ERROR_HEADER,
    SessionRefusal,
    session_exception,
    unless_refused,
)
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.proxy.agent_sessions.request_auth import admitted_session
from litellm.proxy.agent_sessions.settings import key_header_name
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model
from litellm.proxy.services.relay import ServiceRelay
from litellm.proxy.services.runtime import RELAY, TUNNELS
from litellm.proxy.services.tunnel import ServiceTunnels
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


def service_tunnels() -> ServiceTunnels:
    return TUNNELS


Relay: TypeAlias = Annotated[ServiceRelay, Depends(service_relay)]
Tunnels: TypeAlias = Annotated[ServiceTunnels, Depends(service_tunnels)]


@relay_router.api_route("/{service}", methods=list(_RELAYED_METHODS))
@relay_router.api_route("/{service}/{path:path}", methods=list(_RELAYED_METHODS))
async def call_service(service: str, request: Request, caller: Caller, relay: Relay) -> Response:
    """Send this request to the service as it is, with LiteLLM's key added on the way."""
    session: Final = admitted_session(request, caller)
    if session is None:
        raise session_exception(_SESSIONS_ONLY)
    return unless_refused(await relay.handle(request, service, caller, session, key_header_name()))


@relay_router.websocket("/{service}/connect")
async def connect_to_service(service: str, websocket: WebSocket, tunnels: Tunnels) -> None:
    """One client connection to a database, as the bytes a Postgres client sends and gets."""
    caller, session = await _admit(websocket)
    if session is None:
        raise session_exception(_SESSIONS_ONLY)

    async def admit_again() -> AdmittedSession | None:
        try:
            return (await _admit(websocket))[1]
        except Exception as error:  # noqa: BLE001  # whatever auth raises, the session can't go on
            verbose_proxy_logger.info("An agent session lost its database connection: %s", type(error).__name__)
            return None

    refusal: Final = await tunnels.serve(websocket, service, caller, session, admit_again)
    if refusal is not None:
        raise session_exception(refusal)


async def _admit(websocket: WebSocket) -> tuple[UserAPIKeyAuth, AdmittedSession | None]:
    caller: Final = await user_api_key_auth_websocket_for_model(websocket, "", close_on_auth_error=False)
    return caller, admitted_session(websocket, caller)
