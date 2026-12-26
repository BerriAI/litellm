"""Joins agent sessions to the running proxy: its key writer, key eviction, and database."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final

from pydantic import JsonValue

from litellm.proxy._types import SpecialModelNames
from litellm.proxy.agent_sessions.gate import RecentStandings, SessionGate
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.proxy.agent_sessions.routes import SESSION_KEY_ROUTES
from litellm.proxy.auth.auth_checks import delete_cache_key_objects
from litellm.repositories.agent_session_repository import AgentSessionRepository
from litellm.types.proxy.agent_sessions import AGENT_SESSION_KEY_TYPE, AgentSessionGrant


async def _create_key(
    *,
    token: str,
    grant: AgentSessionGrant,
    permissions: Mapping[str, JsonValue],
    expires_at: datetime,
    max_budget: float | None,
    created_by: str,
) -> None:
    from litellm.proxy.management_endpoints.key_management_endpoints import generate_key_helper_fn

    await generate_key_helper_fn(
        request_type="key",
        table_name="key",
        token=token,
        key_type=AGENT_SESSION_KEY_TYPE,
        key_alias=f"agent-session-{grant.session_id}",
        duration=expires_at,
        models=list(grant.models) or [SpecialModelNames.no_default_models.value],
        allowed_routes=list(SESSION_KEY_ROUTES),
        permissions=dict(permissions),
        key_max_budget=max_budget,
        agent_id=grant.agent_id,
        team_id=grant.team_id,
        user_id=grant.user_id,
        created_by=created_by,
        updated_by=created_by,
    )


async def _evict_keys(key_hashes: Sequence[str]) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    await delete_cache_key_objects(key_hashes, user_api_key_cache, proxy_logging_obj)


AGENT_SESSIONS: Final = AgentSessions(AgentSessionRepository(), _create_key, _evict_keys)
SESSION_GATE: Final = SessionGate(AGENT_SESSIONS, RecentStandings())
