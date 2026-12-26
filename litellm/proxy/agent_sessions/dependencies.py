from typing import Annotated, TypeAlias

from fastapi import Depends

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.proxy.agent_sessions.runtime import AGENT_SESSIONS
from litellm.proxy.agent_sessions.settings import require_agent_sessions
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth


def agent_sessions() -> AgentSessions:
    require_agent_sessions()
    return AGENT_SESSIONS


Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
Sessions: TypeAlias = Annotated[AgentSessions, Depends(agent_sessions)]
