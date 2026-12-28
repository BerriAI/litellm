"""What the proxy's ``general_settings`` say about agent sessions."""

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.proxy.agent_sessions.errors import SessionRefusal, session_exception

AGENT_SESSIONS_SETTING: Final = "enable_agent_sessions"
_SESSIONS_OFF: Final = SessionRefusal("route_not_allowed", "Agent sessions are turned off on this proxy")

_GENERAL_SETTINGS: Final = TypeAdapter[Mapping[str, object]](Mapping[str, object])


def proxy_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return _GENERAL_SETTINGS.validate_python(general_settings)


def require_agent_sessions() -> None:
    if proxy_general_settings().get(AGENT_SESSIONS_SETTING) is not True:
        raise session_exception(_SESSIONS_OFF)


def key_header_name() -> str | None:
    """The header this proxy reads keys from, when an admin gave it another name."""
    name: Final = proxy_general_settings().get("litellm_key_header_name")
    return name if isinstance(name, str) else None
