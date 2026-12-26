import json
from collections.abc import Mapping
from datetime import timedelta
from typing import Final, Literal

from pydantic import JsonValue

from litellm.models.agent_session import AgentSession, AgentSessionLog, SessionPeriod, SessionStanding
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAgentSessionRepository
from litellm.types.proxy.agent_sessions import SessionEndReason


def _sessions() -> RustAgentSessionRepository:
    return rust_database.required_repository(RustAgentSessionRepository)


class AgentSessionRepository:
    """Agent sessions and the key each one owns, kept by the Rust repository on the database's own clock."""

    async def insert(
        self,
        session_id: str,
        key_hash: str,
        *,
        agent_id: str,
        team_id: str,
        user_id: str | None,
        models: tuple[str, ...],
        mcp_servers: tuple[str, ...],
        services: tuple[str, ...],
        metadata: Mapping[str, JsonValue],
        lifetime: timedelta,
        max_lifetime: timedelta,
    ) -> SessionPeriod:
        period: Final = await _sessions().insert(
            session_id,
            key_hash,
            agent_id=agent_id,
            team_id=team_id,
            user_id=user_id,
            models=models,
            mcp_servers=mcp_servers,
            services=services,
            metadata=json.dumps(dict(metadata)),
            lifetime=lifetime,
            max_lifetime=max_lifetime,
        )
        return SessionPeriod.model_validate_json(period)

    async def find(self, session_id: str) -> AgentSession | None:
        return rust_database.decode(AgentSession, await _sessions().find(session_id))

    async def renew(self, session_id: str, lifetime: timedelta) -> SessionPeriod | None:
        """The renewed period of a live session and its key, or ``None`` when the session is over."""
        return rust_database.decode(SessionPeriod, await _sessions().renew(session_id, lifetime))

    async def end(self, session_id: str, reason: SessionEndReason) -> None:
        """Ends the session and deletes its key. Ending it again keeps the first end time and reason."""
        await _sessions().end(session_id, reason)

    async def end_expired(self, agent_id: str, limit: int) -> None:
        await _sessions().end_expired(agent_id, limit)

    async def find_standing(
        self,
        agent_id: str,
        team_id: str,
        user_id: str | None,
        session_id: str | None,
        services: tuple[str, ...] | None = (),
    ) -> SessionStanding:
        """``services`` names the stored services to read along with it, or is ``None`` for every granted one."""
        return SessionStanding.model_validate_json(
            await _sessions().find_standing(agent_id, team_id, user_id, session_id, services)
        )

    async def find_up_to_two_people(
        self, kind: Literal["user_id", "sso_user_id", "email"], value: str
    ) -> tuple[str, ...]:
        return tuple(await _sessions().find_up_to_two_people(kind, value))

    async def find_logs(self, key_hash: str, limit: int) -> tuple[AgentSessionLog, ...]:
        rows: Final = await _sessions().find_logs(key_hash, limit)
        return tuple(AgentSessionLog.model_validate_json(row) for row in rows)
