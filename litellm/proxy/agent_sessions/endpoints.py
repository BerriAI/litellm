"""Lets an agent platform start, renew, and end a short-lived token for one run, and read what the run did."""

from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Final, TypeAlias

from fastapi import APIRouter, Request, status

from litellm.proxy.agent_sessions.dependencies import Caller, Sessions
from litellm.proxy.agent_sessions.errors import unless_refused
from litellm.proxy.agent_sessions.lifecycle import ActingFor
from litellm.types.proxy.agent_sessions import (
    EndSessionResponse,
    RenewSessionRequest,
    RenewSessionResponse,
    SessionLogsResponse,
    StartSessionRequest,
    StartSessionResponse,
)
from litellm.types.proxy.services import ServiceAccess

DescribeServicesFor: TypeAlias = Callable[[Request, ActingFor, Sequence[str]], Awaitable[tuple[ServiceAccess, ...]]]

_START: Final = """\
Start a session for one run. The key needs `start_agent_sessions` in its `permissions`, set by a proxy admin.

Models, MCP servers, and services left out of the request are not given. The token is only ever shown in this reply."""
_SAME_TTL: Final = RenewSessionRequest()

_started_routes: Final = APIRouter()


def agent_sessions_router(describe_services: DescribeServicesFor) -> APIRouter:
    """``describe_services`` says how a new session reaches each service it asked for, which only services know."""

    async def start_agent_session(
        http_request: Request, request: StartSessionRequest, caller: Caller, sessions: Sessions
    ) -> StartSessionResponse:
        return unless_refused(await sessions.start(caller, request, partial(describe_services, http_request)))

    router: Final = APIRouter(prefix="/v1/agent_sessions", tags=["agent sessions"])
    router.add_api_route(
        "", start_agent_session, methods=["POST"], status_code=status.HTTP_201_CREATED, description=_START
    )
    router.include_router(_started_routes)
    return router


@_started_routes.post("/{session_id}/renew")
async def renew_agent_session(
    session_id: str, caller: Caller, sessions: Sessions, request: RenewSessionRequest = _SAME_TTL
) -> RenewSessionResponse:
    """Give a live session a new end time. The token stays the same, and an ended session can't come back."""
    return unless_refused(await sessions.renew(caller, session_id, request))


@_started_routes.delete("/{session_id}")
async def end_agent_session(session_id: str, caller: Caller, sessions: Sessions) -> EndSessionResponse:
    """End a session. It is safe to repeat, and a call already running finishes."""
    return unless_refused(await sessions.end_for(caller, session_id))


@_started_routes.get("/{session_id}/logs")
async def agent_session_logs(session_id: str, caller: Caller, sessions: Sessions) -> SessionLogsResponse:
    """The session's calls, newest first, refused ones included."""
    return unless_refused(await sessions.logs(caller, session_id))
