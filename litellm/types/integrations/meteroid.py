from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, Field
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.types.integrations.custom_logger import StandardCustomLoggerInitParams

DEFAULT_API_BASE: Final = "https://api.meteroid.com"
DEFAULT_EVENT_CODE: Final = "llm_tokens"
INGEST_PATH: Final = "/api/v2/events/ingest"
MAX_EVENTS_PER_REQUEST: Final = 500
INGEST_TIMEOUT_SECONDS: Final = 10.0
SETTINGS_REFRESH_SECONDS: Final = 30.0
RETRYABLE_INGEST_STATUS_CODES: Final = frozenset({401, 403, 408, 429})

TokenClass: TypeAlias = Literal["input", "output", "cache_read", "cache_write", "reasoning"]
CustomerSource: TypeAlias = Literal[
    "customer_org_alias",
    "customer_member_id",
    "end_user",
    "team_id",
    "team_alias",
    "user_id",
    "key_alias",
]
# Only what the key belongs to, by what can't be copied: a caller can name any `user`, and whoever
# creates a team can name it after any customer.
DEFAULT_CUSTOMER_SOURCES: Final[tuple[CustomerSource, ...]] = ("customer_org_alias", "team_id")


class MeteroidInitParams(StandardCustomLoggerInitParams):
    """``litellm_settings.meteroid_params``. Each unset field falls back to its ``METEROID_*`` environment variable."""

    model_config = ConfigDict(frozen=True)

    api_key: str | None = None
    api_base: str | None = None
    event_code: str | None = None
    customer_from: tuple[CustomerSource, ...] | None = None
    batch_size: int | None = Field(default=None, ge=1, le=MAX_EVENTS_PER_REQUEST)
    flush_interval: float | None = Field(default=None, gt=0)
    access_check: str | None = None
    access_timeout: float | None = Field(default=None, gt=0)
    access_fail_open: bool | None = None


@dataclass(frozen=True, slots=True)
class BalanceCheck:
    """Refuse calls once the wallet is at zero: the customer's own currency when ``currency`` is ``None``."""

    currency: str | None = None


@dataclass(frozen=True, slots=True)
class FeatureCheck:
    """Refuse calls the feature's plan limit or the credit paying for it does not cover."""

    feature: str


AccessCheck: TypeAlias = BalanceCheck | FeatureCheck | None


@dataclass(frozen=True, slots=True)
class MeteroidSettings:
    api_key: str
    api_base: str = DEFAULT_API_BASE
    event_code: str = DEFAULT_EVENT_CODE
    customer_sources: tuple[CustomerSource, ...] = DEFAULT_CUSTOMER_SOURCES
    batch_size: int = 100
    flush_interval: float = 5.0
    access_check: AccessCheck = None
    access_timeout: float = 1.0
    access_fail_open: bool = False
    access_cache_seconds: float = 1.0


class MeteroidEvent(TypedDict):
    event_id: ReadOnly[str]
    code: ReadOnly[str]
    customer: ReadOnly[str]
    properties: ReadOnly[Mapping[str, str]]
    timestamp: ReadOnly[NotRequired[str]]


@dataclass(frozen=True, slots=True)
class MeteroidIngestFailure:
    """Why a batch was not taken, and whether sending it again could succeed."""

    detail: str
    retryable: bool


AccessOutcome: TypeAlias = Literal["allowed", "out_of_credit", "limit_reached", "not_on_plan", "unknown", "unavailable"]


@dataclass(frozen=True, slots=True)
class AccessVerdict:
    """Meteroid's answer for one customer. ``cacheable`` is off for an answer close to a limit."""

    outcome: AccessOutcome
    retry_at: datetime | None = None
    cacheable: bool = True
