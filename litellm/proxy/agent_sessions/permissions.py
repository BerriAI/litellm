"""The two entries agent sessions keep in a key's ``permissions`` JSON, which only a proxy admin can write."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.types.proxy.agent_sessions import AGENT_SESSION_KEY_TYPE, AgentSessionGrant, SessionStarter

START_SESSIONS_PERMISSION: Final = "start_agent_sessions"
SESSION_GRANT_PERMISSION: Final = "agent_session"


class _KeyPermissions(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    permissions: Mapping[str, object]


def is_session(auth: UserAPIKeyAuth | None) -> bool:
    return auth is not None and auth.key_type == AGENT_SESSION_KEY_TYPE


def _permission(auth: UserAPIKeyAuth, name: str) -> object:
    return _KeyPermissions.model_validate(auth).permissions.get(name)


def session_grant(auth: UserAPIKeyAuth) -> AgentSessionGrant | None:
    """The grant on a session's key, or ``None`` when it is missing, unreadable, or names other owners than the key."""
    try:
        grant: Final = AgentSessionGrant.model_validate(_permission(auth, SESSION_GRANT_PERMISSION))
    except ValidationError:
        return None
    owners_match: Final = (grant.agent_id, grant.team_id, grant.user_id) == (auth.agent_id, auth.team_id, auth.user_id)
    return grant if is_session(auth) and owners_match else None


def session_starter(auth: UserAPIKeyAuth) -> SessionStarter | None:
    """The mark that lets an agent key start sessions. It names the agent, so rebinding the key drops it."""
    try:
        starter: Final = SessionStarter.model_validate(_permission(auth, START_SESSIONS_PERMISSION))
    except ValidationError:
        return None
    return starter if not is_session(auth) and starter.agent_id == auth.agent_id else None


def grant_permissions(grant: AgentSessionGrant) -> Mapping[str, JsonValue]:
    return MappingProxyType({SESSION_GRANT_PERMISSION: grant.model_dump(mode="json")})


def applies_user_budget(auth: UserAPIKeyAuth | None, general_settings: Mapping[str, object]) -> bool:
    """Whether a team key is also held to its owner's personal budget. A session always is, it spends for a person."""
    return general_settings.get("apply_user_budget_to_team_keys") is True or is_session(auth)


def refuse_session_key_change(*key_types: str | None) -> None:
    """A session's key is only ever changed by its session routes, which keep the key and the session in step."""
    if AGENT_SESSION_KEY_TYPE in key_types:
        raise ProxyException(
            message="This key belongs to an agent session. End the session with DELETE /v1/agent_sessions/{id}",
            type=ProxyErrorTypes.bad_request_error,
            param="key",
            code=400,
        )
