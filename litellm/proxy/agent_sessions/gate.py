"""What a session token may do on one call, decided before LiteLLM's shared checks.

The shared checks read an empty list as "everything", so a session's own rules live here and only ever refuse.
"""

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

from cachetools import TTLCache

from litellm.models.agent_session import SessionStanding
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.agent_sessions.lifecycle import SESSION_OVER, AgentSessions, party_loss
from litellm.proxy.agent_sessions.permissions import session_grant
from litellm.proxy.agent_sessions.request_rules import supplied_by_caller
from litellm.proxy.agent_sessions.routes import SessionRoute, session_route
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.types.proxy.agent_sessions import AgentSessionGrant

STANDING_KEPT_SECONDS: Final = 60
STANDING_READ_SECONDS: Final = 3.0

_ROUTE_REFUSED: Final = SessionRefusal(
    "route_not_allowed", "An agent session can only call the models, MCP servers, and services it was given"
)
_POLICY_UNAVAILABLE: Final = SessionRefusal(
    "session_policy_unavailable", "LiteLLM can't check this agent session right now, try again"
)


@dataclass(frozen=True, slots=True)
class AdmittedSession:
    grant: AgentSessionGrant
    standing: SessionStanding
    route: SessionRoute


class RecentStandings:
    """The last good answer per session, used only while the database can't give a new one."""

    __slots__ = ("_kept",)

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._kept: Final = TTLCache[str, SessionStanding](maxsize=10_000, ttl=STANDING_KEPT_SECONDS, timer=clock)

    def keep(self, session_id: str, standing: SessionStanding) -> None:
        self._kept[session_id] = standing

    def forget(self, session_id: str) -> None:
        self._kept.pop(session_id, None)

    def recent(self, session_id: str) -> SessionStanding | None:
        return self._kept.get(session_id)


@dataclass(frozen=True, slots=True)
class SessionGate:
    sessions: AgentSessions
    recent: RecentStandings
    read_seconds: float = STANDING_READ_SECONDS

    async def admit(
        self,
        auth: UserAPIKeyAuth,
        *,
        method: str,
        route: str,
        headers: Mapping[str, str],
        body: Mapping[str, object],
        key_header_name: str | None,
    ) -> AdmittedSession | SessionRefusal:
        grant: Final = session_grant(auth)
        if grant is None:
            return SESSION_OVER
        kind: Final = session_route(method, route)
        if kind is None:
            return _ROUTE_REFUSED
        supplied: Final = (
            None if kind == "service" else supplied_by_caller(headers, body, route, auth.token, key_header_name)
        )
        if supplied is not None:
            return supplied
        standing: Final = await self._standing(grant)
        if isinstance(standing, SessionRefusal):
            return standing
        if not standing.session_live:
            return SESSION_OVER
        loss: Final = party_loss(standing, grant.user_id)
        if loss is not None:
            self.recent.forget(grant.session_id)
            await self.sessions.end(grant.session_id, auth.token or "", loss[0])
            return SESSION_OVER
        return AdmittedSession(grant=grant, standing=standing, route=kind)

    async def _standing(self, grant: AgentSessionGrant) -> SessionStanding | SessionRefusal:
        try:
            standing: Final = await asyncio.wait_for(
                self.sessions.repository.find_standing(
                    grant.agent_id, grant.team_id, grant.user_id, grant.session_id, grant.services
                ),
                self.read_seconds,
            )
        except Exception as error:
            if not isinstance(
                error, asyncio.TimeoutError
            ) and not PrismaDBExceptionHandler.is_database_connection_error(error):
                raise
            return self.recent.recent(grant.session_id) or _POLICY_UNAVAILABLE
        self.recent.keep(grant.session_id, standing)
        return standing
