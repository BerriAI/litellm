"""Budget scopes for the proxy. The rules (what a scope may match, which scopes a request falls under, counter
windows and keys) live in the Rust ``litellm-budget-scopes`` crate. This module holds the models that cross the
API and the calls into those rules."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Final
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.budget_scope import ScopeMatch, ScopePolicy
from litellm.rust_bridge._rust import (
    budget_scope_counters,
    budget_scope_match,
    budget_scope_valid_duration,
    budget_scope_window,
)

if TYPE_CHECKING:
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter


def validated_scope_match(dimensions: Mapping[str, tuple[str, ...]]) -> ScopeMatch:
    """The scope match ``dimensions`` describes. Raises ValueError with the reason when no scope can match that."""
    return ScopeMatch.model_validate_json(
        budget_scope_match({name: list(values) for name, values in dimensions.items()})
    )


def valid_scope_duration(duration: str) -> bool:
    return budget_scope_valid_duration(duration)


def scope_window(duration: str, now: datetime) -> tuple[date, date]:
    start, end = budget_scope_window(duration, now.astimezone(timezone.utc).date().isoformat())
    return date.fromisoformat(start), date.fromisoformat(end)


class ScopeCounter(BaseModel):
    model_config = ConfigDict(frozen=True)

    counter_key: str
    entity_id: str
    max_budget: float
    window_duration: str
    window_start: datetime
    reset_at: datetime

    def for_accounting(self) -> "BudgetCounter":
        from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter

        return BudgetCounter(
            counter_key=self.counter_key,
            entity_type="scope",
            entity_id=self.entity_id,
            max_budget=self.max_budget,
            fallback_spend=0.0,
            window_duration=self.window_duration,
            window_start=self.window_start,
            reset_at=self.reset_at,
        )


_ADMITTED_SCOPE_COUNTERS: Final[ContextVar[tuple[str, tuple[ScopeCounter, ...]] | None]] = ContextVar(
    "admitted_scope_counters", default=None
)


@contextmanager
def scope_accounting_context(call_id: str, counters: tuple[ScopeCounter, ...]) -> Generator[None, None, None]:
    """Carry admitted counters through local WebSocket settlement without adding callback metadata."""
    token: Final = _ADMITTED_SCOPE_COUNTERS.set((call_id, counters))
    try:
        yield
    finally:
        _ADMITTED_SCOPE_COUNTERS.reset(token)


def local_scope_counters(call_id: object) -> tuple[ScopeCounter, ...]:
    admitted: Final = _ADMITTED_SCOPE_COUNTERS.get()
    return admitted[1] if admitted is not None and admitted[0] == call_id else ()


def scope_accounting_counters(kwargs: Mapping[str, object]) -> tuple["BudgetCounter", ...]:
    from litellm.proxy._types import UserAPIKeyAuth

    local: Final = local_scope_counters(kwargs.get("litellm_call_id"))
    if local:
        return tuple(counter.for_accounting() for counter in local)
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    for name in ("litellm_metadata", "metadata"):
        metadata = as_str_mapping(params.get(name)) or {}
        auth = metadata.get("user_api_key_auth")
        if isinstance(auth, UserAPIKeyAuth):
            return tuple(counter.for_accounting() for counter in auth.budget_scope_counters)
    return ()


class ToolSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    ai_tool: str
    user_id: str
    spend: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_tokens: int


def scope_counters(
    scopes: Sequence[ScopePolicy],
    team_id: str,
    org_id: str | None,
    user_id: str | None,
    tool: str | None,
    now: datetime,
) -> tuple[ScopeCounter, ...]:
    """The counters a request charges: one per scope it falls under, as the Rust scope rules decide."""
    return tuple(
        ScopeCounter.model_validate_json(counter)
        for counter in budget_scope_counters(
            [scope.model_dump_json(exclude_none=True) for scope in scopes],
            team_id,
            org_id,
            user_id,
            tool,
            now.astimezone(timezone.utc).date().isoformat(),
        )
    )


async def read_scope_counter(counter: ScopeCounter) -> float:
    from fastapi import HTTPException

    from litellm.proxy.proxy_server import read_spend_counter_cache_value, spend_counter_store
    from litellm.proxy.spend_tracking.spend_counter_batch import active_spend_counter_batch

    spend, authoritative = await read_spend_counter_cache_value(counter.counter_key)
    if spend is not None and (authoritative or not spend_counter_store.has_redis):
        return spend
    try:
        seed: Final = await daily_scope_counter_spend(counter.entity_id, counter.window_duration, counter.window_start)
        seeded: Final = await spend_counter_store.seed(counter.counter_key, seed, increment_if_lost=False)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Budget scope spend is unavailable.") from error
    batch: Final = active_spend_counter_batch()
    if batch is not None:
        batch.record(counter.counter_key, seeded)
    return seeded


async def daily_scope_counter_spend(entity_id: str, duration: str, window_start: datetime) -> float:
    from litellm.repositories.budget_scope_repository import BudgetScopeRepository

    repository: Final = BudgetScopeRepository()
    scope_id, _, group = entity_id.partition(":")
    policy: Final = await repository.find(scope_id)
    if policy is None:
        raise RuntimeError("Budget scope no longer exists")
    _, end = scope_window(duration, window_start)
    rows: Final = await repository.scope_spend(
        policy, start=window_start.date(), end=end, user_id=unquote(group) or None
    )
    return sum(row.spend for row in rows)
