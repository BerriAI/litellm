import secrets
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol, TypeAlias

from pydantic import JsonValue

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.models.agent_session import AgentSession, AgentSessionLog, SessionStanding
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.agent_sessions.caller import Admin, Platform, caller_kind
from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.agent_sessions.permissions import grant_permissions
from litellm.repositories.agent_session_repository import AgentSessionRepository
from litellm.types.proxy.agent_sessions import (
    AGENT_SESSION_TOKEN_PREFIX,
    SESSION_MAX_LIFETIME,
    AgentSessionGrant,
    EndSessionResponse,
    OnBehalfOf,
    RenewSessionRequest,
    RenewSessionResponse,
    SessionEndReason,
    SessionLogEntry,
    SessionLogsResponse,
    StartSessionRequest,
    StartSessionResponse,
)
from litellm.types.proxy.services import ServiceAccess

_SWEEP_LIMIT: Final = 100
_LOG_LIMIT: Final = 1000

SESSION_OVER: Final = SessionRefusal("session_expired", "This agent session has ended. Start a new session.")
_NOT_FOUND: Final = SessionRefusal("session_not_found", "No agent session with this id")
_NO_SUCH_MEMBER: Final = SessionRefusal("person_not_allowed", "No member of this team matches on_behalf_of")


class CreateSessionKey(Protocol):
    def __call__(
        self,
        *,
        token: str,
        grant: AgentSessionGrant,
        permissions: Mapping[str, JsonValue],
        expires_at: datetime,
        max_budget: float | None,
        created_by: str,
    ) -> Awaitable[None]: ...


class EvictKeys(Protocol):
    def __call__(self, key_hashes: Sequence[str], /) -> Awaitable[None]: ...


@dataclass(frozen=True, slots=True)
class SessionParty:
    user_id: str | None


@dataclass(frozen=True, slots=True)
class ActingFor:
    agent_id: str
    team_id: str
    user_id: str | None
    standing: SessionStanding


DescribeServices: TypeAlias = Callable[[ActingFor, Sequence[str]], Awaitable[tuple[ServiceAccess, ...]]]
PartyLoss: TypeAlias = tuple[SessionEndReason, str]


def party_loss(standing: SessionStanding, user_id: str | None) -> PartyLoss | None:
    """Why the agent, team, or person of a session can no longer act, or ``None`` while all of them can."""
    if not standing.agent_usable:
        return "agent_unavailable", "This agent is missing, disabled, or signs in through an identity provider"
    if not standing.team_usable:
        return "team_unavailable", "This team is missing or blocked"
    if user_id is None:
        return None
    if not standing.person_in_team:
        return "person_removed", "This person is not in the team"
    if not standing.person_usable or user_id == LITELLM_PROXY_ADMIN_NAME:
        return "person_removed", "This person is deactivated or is a proxy admin, and cannot be acted for"
    return None


@dataclass(frozen=True, slots=True)
class AgentSessions:
    repository: AgentSessionRepository
    create_key: CreateSessionKey
    evict_keys: EvictKeys

    async def start(
        self, caller: UserAPIKeyAuth, request: StartSessionRequest, describe_services: DescribeServices
    ) -> StartSessionResponse | SessionRefusal:
        acting: Final = await self.acting_for(caller, request.team_id, request.on_behalf_of, request.services)
        if isinstance(acting, SessionRefusal):
            return acting
        services: Final = await describe_services(acting, request.services)
        await self.repository.end_expired(acting.agent_id, _SWEEP_LIMIT)
        token: Final = f"{AGENT_SESSION_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
        session_id: Final = f"as_{uuid.uuid4().hex}"
        period: Final = await self.repository.insert(
            session_id,
            hash_token(token),
            agent_id=acting.agent_id,
            team_id=acting.team_id,
            user_id=acting.user_id,
            models=request.models,
            mcp_servers=request.mcp_servers,
            services=request.services,
            metadata=request.metadata,
            lifetime=request.lifetime,
            max_lifetime=SESSION_MAX_LIFETIME,
        )
        grant: Final = AgentSessionGrant(
            session_id=session_id,
            agent_id=acting.agent_id,
            team_id=acting.team_id,
            user_id=acting.user_id,
            models=request.models,
            mcp_servers=request.mcp_servers,
            services=request.services,
        )
        try:
            await self.create_key(
                token=token,
                grant=grant,
                permissions=grant_permissions(grant),
                expires_at=period.expires_at,
                max_budget=request.max_budget,
                created_by=caller.user_id or acting.agent_id,
            )
        except Exception:
            await self.end(session_id, hash_token(token), "start_failed")
            raise
        return StartSessionResponse(
            id=session_id,
            token=token,
            expires_at=period.expires_at,
            max_expires_at=period.max_expires_at,
            services=services,
        )

    async def acting_for(
        self, caller: UserAPIKeyAuth, team_id: str, on_behalf_of: OnBehalfOf | None, services: tuple[str, ...] | None
    ) -> ActingFor | SessionRefusal:
        """Who the platform would act for, once it may, with the standing of all of them. ``services`` limits which
        stored services are read, and ``None`` reads every one they are granted."""
        kind: Final = caller_kind(caller)
        if not isinstance(kind, Platform):
            return SessionRefusal(
                "session_start_not_allowed", "Only an agent key that a proxy admin allowed may start agent sessions"
            )
        starter: Final = kind.starter
        if team_id not in starter.act_for.teams:
            return SessionRefusal("session_start_not_allowed", "This agent may not act for this team")
        party: Final = await self._person(on_behalf_of)
        if isinstance(party, SessionRefusal):
            return party
        standing: Final = await self.repository.find_standing(starter.agent_id, team_id, party.user_id, None, services)
        loss: Final = party_loss(standing, party.user_id)
        if loss is None:
            return ActingFor(starter.agent_id, team_id, party.user_id, standing)
        reason, message = loss
        if reason != "person_removed":
            return SessionRefusal("session_start_not_allowed", message)
        return SessionRefusal("person_not_allowed", message) if standing.person_in_team else _NO_SUCH_MEMBER

    async def renew(
        self, caller: UserAPIKeyAuth, session_id: str, request: RenewSessionRequest
    ) -> RenewSessionResponse | SessionRefusal:
        session: Final = await self._started_by(caller, session_id)
        if isinstance(session, SessionRefusal):
            return session
        standing: Final = await self.repository.find_standing(
            session.agent_id, session.team_id, session.user_id, session_id
        )
        if not standing.session_live:
            return SESSION_OVER
        loss: Final = party_loss(standing, session.user_id)
        if loss is not None:
            await self.end(session_id, session.key_hash, loss[0])
            return SESSION_OVER
        period: Final = await self.repository.renew(session_id, request.lifetime)
        if period is None:
            await self.end(session_id, session.key_hash, "key_deleted")
            return SESSION_OVER
        await self.evict_keys((session.key_hash,))
        return RenewSessionResponse(id=session_id, expires_at=period.expires_at, max_expires_at=period.max_expires_at)

    async def end(self, session_id: str, key_hash: str, reason: SessionEndReason) -> None:
        await self.repository.end(session_id, reason)
        await self.evict_keys((key_hash,))

    async def end_for(self, caller: UserAPIKeyAuth, session_id: str) -> EndSessionResponse | SessionRefusal:
        session: Final = await self._managed_by(caller, session_id)
        if isinstance(session, SessionRefusal):
            return session
        await self.end(session_id, session.key_hash, "expired" if _ran_out(session) else "ended_by_platform")
        ended: Final = await self.repository.find(session_id)
        if ended is None or ended.ended_at is None or ended.end_reason is None:
            return _NOT_FOUND
        return EndSessionResponse(id=session_id, ended_at=ended.ended_at, end_reason=ended.end_reason)

    async def logs(self, caller: UserAPIKeyAuth, session_id: str) -> SessionLogsResponse | SessionRefusal:
        session: Final = await self._managed_by(caller, session_id)
        if isinstance(session, SessionRefusal):
            return session
        logs: Final = await self.repository.find_logs(session.key_hash, _LOG_LIMIT)
        return SessionLogsResponse(id=session_id, logs=tuple(_log_entry(log) for log in logs))

    async def _person(self, person: OnBehalfOf | None) -> SessionParty | SessionRefusal:
        if person is None:
            return SessionParty(user_id=None)
        kind, value = person.reference
        matches: Final = await self.repository.find_up_to_two_people(kind, value)
        if len(matches) > 1:
            return SessionRefusal("person_not_allowed", "More than one user matches on_behalf_of, pass user_id instead")
        return SessionParty(user_id=matches[0]) if matches else _NO_SUCH_MEMBER

    async def _started_by(self, caller: UserAPIKeyAuth, session_id: str) -> AgentSession | SessionRefusal:
        kind: Final = caller_kind(caller)
        if not isinstance(kind, Platform):
            return _NOT_FOUND
        starter: Final = kind.starter
        session: Final = await self.repository.find(session_id)
        if session is None or session.agent_id != starter.agent_id or session.team_id not in starter.act_for.teams:
            return _NOT_FOUND
        return session

    async def _managed_by(self, caller: UserAPIKeyAuth, session_id: str) -> AgentSession | SessionRefusal:
        """The session for the platform that started it, or for a proxy admin."""
        if isinstance(caller_kind(caller), Admin):
            return await self.repository.find(session_id) or _NOT_FOUND
        return await self._started_by(caller, session_id)


def _ran_out(session: AgentSession) -> bool:
    return session.ended_at is None and not session.live


def _log_entry(log: AgentSessionLog) -> SessionLogEntry:
    if log.service is not None:
        return SessionLogEntry(
            time=log.start_time,
            service=log.service,
            request=log.service_request or "",
            outcome=log.service_outcome or "failed",
            spend=log.spend,
        )
    return SessionLogEntry(
        time=log.start_time,
        request=log.call_type,
        model=log.model,
        mcp_tool=log.mcp_namespaced_tool_name,
        outcome=(log.error_code or "failed") if log.status == "failure" else "200",
        spend=log.spend,
    )
