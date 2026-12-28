from datetime import datetime

from pydantic import BaseModel, ConfigDict

from litellm.models.service import StoredService


class SessionPeriod(BaseModel):
    model_config = ConfigDict(frozen=True)

    expires_at: datetime
    max_expires_at: datetime


class AgentSession(SessionPeriod):
    id: str
    key_hash: str
    agent_id: str
    team_id: str
    user_id: str | None
    created_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    live: bool


class SessionStanding(BaseModel):
    """Whether each party of a session may still act, as the database says right now."""

    model_config = ConfigDict(frozen=True)

    agent_usable: bool
    agent_models: tuple[str, ...]
    team_usable: bool
    person_usable: bool
    person_in_team: bool
    session_live: bool
    agent_services: tuple[str, ...]
    team_services: tuple[str, ...]
    person_services: tuple[str, ...]
    stored_services: tuple[StoredService, ...]


class AgentSessionLog(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_time: datetime
    call_type: str
    model: str | None
    mcp_namespaced_tool_name: str | None
    service: str | None
    service_request: str | None
    service_outcome: str | None
    status: str | None
    error_code: str | None
    spend: float
