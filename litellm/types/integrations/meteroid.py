from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, Field

from litellm.types.integrations.custom_logger import StandardCustomLoggerInitParams

DEFAULT_API_BASE: Final = "https://api.meteroid.com"
DEFAULT_EVENT_CODE: Final = "llm_tokens"
# Meteroid's endpoint for LiteLLM's logging payloads: it splits each call into what it bills.
INGEST_PATH: Final = "/api/v2/events/litellm"
MAX_CALLS_PER_REQUEST: Final = 100
INGEST_TIMEOUT_SECONDS: Final = 10.0
SETTINGS_REFRESH_SECONDS: Final = 30.0
RETRYABLE_INGEST_STATUS_CODES: Final = frozenset({401, 403, 408, 429})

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

    # Errors leave values out: a misspelled ``api_key``'s value is the key.
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    api_key: str | None = None
    api_base: str | None = None
    event_code: str | None = None
    customer_from: tuple[CustomerSource, ...] | None = None
    batch_size: int | None = Field(default=None, ge=1, le=MAX_CALLS_PER_REQUEST)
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


# The usage part of a call's ``StandardLoggingPayload``, as Meteroid's LiteLLM endpoint reads it.
LoggedUsage: TypeAlias = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class QueuedCall:
    """A call's usage, with the sources Meteroid names its customer from as they were when it was logged: only
    their identities were kept, so a call waiting to be sent again is never read by sources changed since."""

    usage: LoggedUsage
    customer_sources: tuple[CustomerSource, ...]


@dataclass(frozen=True, slots=True)
class IngestBatch:
    """One request: calls logged with the same customer sources."""

    customer_sources: tuple[CustomerSource, ...]
    calls: tuple[LoggedUsage, ...]


@dataclass(frozen=True, slots=True)
class MeteroidIngestFailure:
    """Why a batch was not taken, and whether sending it again could succeed. ``reason`` stays the same while
    the cause does: ``detail`` carries Meteroid's whole answer, a new request id each time."""

    reason: str
    detail: str
    retryable: bool


AccessOutcome: TypeAlias = Literal["allowed", "out_of_credit", "limit_reached", "not_on_plan", "unknown", "unavailable"]


@dataclass(frozen=True, slots=True)
class AccessVerdict:
    """Meteroid's answer for one customer. ``cacheable`` is off for an answer close to a limit."""

    outcome: AccessOutcome
    retry_at: datetime | None = None
    cacheable: bool = True
