"""Lets an agent platform start, renew, and end a short-lived token for one run, and read what the run did."""

from typing import Final

from fastapi import APIRouter, status

from litellm.proxy.agent_sessions.dependencies import Caller, Sessions
from litellm.proxy.agent_sessions.errors import unless_refused
from litellm.types.proxy.agent_sessions import (
    EndSessionResponse,
    RenewSessionRequest,
    RenewSessionResponse,
    SessionLogsResponse,
    StartSessionRequest,
    StartSessionResponse,
)

router: Final = APIRouter(prefix="/v1/agent_sessions", tags=["agent sessions"])

_SAME_TTL: Final = RenewSessionRequest()


@router.post("", status_code=status.HTTP_201_CREATED)
async def start_agent_session(request: StartSessionRequest, caller: Caller, sessions: Sessions) -> StartSessionResponse:
    """Start a session for one run. The key needs `start_agent_sessions` in its `permissions`, set by a proxy admin.

    Models and MCP servers left out of the request are not given. The token is only ever shown in this reply.
    """
    return unless_refused(await sessions.start(caller, request))


@router.post("/{session_id}/renew")
async def renew_agent_session(
    session_id: str, caller: Caller, sessions: Sessions, request: RenewSessionRequest = _SAME_TTL
) -> RenewSessionResponse:
    """Give a live session a new end time. The token stays the same, and an ended session can't come back."""
    return unless_refused(await sessions.renew(caller, session_id, request))


@router.delete("/{session_id}")
async def end_agent_session(session_id: str, caller: Caller, sessions: Sessions) -> EndSessionResponse:
    """End a session. It is safe to repeat, and a call already running finishes."""
    return unless_refused(await sessions.end_for(caller, session_id))


@router.get("/{session_id}/logs")
async def agent_session_logs(session_id: str, caller: Caller, sessions: Sessions) -> SessionLogsResponse:
    """The session's calls, newest first, refused ones included."""
    return unless_refused(await sessions.logs(caller, session_id))
