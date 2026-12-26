from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.types.proxy.services import ServiceAccess

AGENT_SESSION_KEY_TYPE: Final = "agent_session"
AGENT_SESSION_TOKEN_PREFIX: Final = "sk-agent-session-"

SESSION_MIN_TTL: Final = timedelta(minutes=5)
SESSION_MAX_TTL: Final = timedelta(minutes=60)
SESSION_MAX_LIFETIME: Final = timedelta(hours=25)

SessionEndReason: TypeAlias = Literal[
    "ended_by_platform",
    "expired",
    "start_failed",
    "person_removed",
    "team_unavailable",
    "agent_unavailable",
    "key_deleted",
]

_SPECIAL_MODEL_NAMES: Final = frozenset(("all-team-models", "all-proxy-models", "no-default-models"))

Name: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


def _explicit_model(name: str) -> str:
    if name in _SPECIAL_MODEL_NAMES:
        raise ValueError(f"{name} is not a model name, list each model the session needs")
    return name


ModelName: TypeAlias = Annotated[Name, AfterValidator(_explicit_model)]


def _checked_ttl(value: str) -> str:
    if not SESSION_MIN_TTL <= timedelta(seconds=duration_in_seconds(value)) <= SESSION_MAX_TTL:
        raise ValueError("ttl must be between 5m and 60m")
    return value


SessionTtl: TypeAlias = Annotated[str, AfterValidator(_checked_ttl)]


class ActForTeams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    teams: tuple[Name, ...] = ()


class SessionStarter(BaseModel):
    """The proxy-admin-only mark on an agent key, stored under ``start_agent_sessions`` in its ``permissions``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: Name
    act_for: ActForTeams


class AgentSessionGrant(BaseModel):
    """What one session asked for, carried by its key under ``agent_session`` in ``permissions``."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    session_id: str
    agent_id: str
    team_id: str
    user_id: str | None = None
    models: tuple[str, ...] = ()
    mcp_servers: tuple[str, ...] = ()
    services: tuple[str, ...] = ()


class OnBehalfOf(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: Name | None = None
    sso_user_id: Name | None = None
    email: Name | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "OnBehalfOf":
        if sum(value is not None for value in (self.user_id, self.sso_user_id, self.email)) != 1:
            raise ValueError("on_behalf_of takes exactly one of user_id, sso_user_id, or email")
        return self

    @property
    def reference(self) -> tuple[Literal["user_id", "sso_user_id", "email"], str]:
        if self.user_id is not None:
            return "user_id", self.user_id
        if self.sso_user_id is not None:
            return "sso_user_id", self.sso_user_id
        return "email", self.email or ""


class StartSessionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: Name
    on_behalf_of: OnBehalfOf | None = None
    models: tuple[ModelName, ...] = Field(default=(), max_length=200)
    mcp_servers: tuple[Name, ...] = Field(default=(), max_length=200)
    services: tuple[Name, ...] = Field(default=(), max_length=200)
    ttl: SessionTtl = "10m"
    max_budget: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    metadata: Mapping[str, JsonValue] = Field(default={}, max_length=50)

    @property
    def lifetime(self) -> timedelta:
        return timedelta(seconds=duration_in_seconds(self.ttl))


class RenewSessionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ttl: SessionTtl = "10m"

    @property
    def lifetime(self) -> timedelta:
        return timedelta(seconds=duration_in_seconds(self.ttl))


class StartSessionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    token: str = Field(repr=False)
    expires_at: datetime
    max_expires_at: datetime
    services: tuple[ServiceAccess, ...] = ()


class RenewSessionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    expires_at: datetime
    max_expires_at: datetime


class EndSessionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    ended_at: datetime
    end_reason: str


class SessionLogEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    time: datetime
    service: str | None = None
    request: str
    model: str | None = None
    mcp_tool: str | None = None
    outcome: str = Field(
        description="The HTTP status of the call, `failed` when it has none, or why LiteLLM refused a service call"
    )
    spend: float


class SessionLogsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    logs: tuple[SessionLogEntry, ...]
