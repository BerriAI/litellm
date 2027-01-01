from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litellm.models.alert import MAX_ALERT_ID, AlertDetection, AlertType, MetricEvidence

PerformanceScope: TypeAlias = Literal["gateway", "model", "team", "user", "key"]
SCOPES: Final[tuple[PerformanceScope, ...]] = ("gateway", "model", "team", "user", "key")
BASELINE_DAYS: Final = 7
FREE_ALERT_LIMIT: Final = 5

MIN_ACTIVE_DAYS: Final = 4
SPEND_MULTIPLIER: Final = 3
SPEND_MIN_INCREASE_USD: Final = 50
TRAFFIC_SPIKE_MULTIPLIER: Final = 10
TRAFFIC_SPIKE_MIN_INCREASE: Final = 1000
LATENCY_MULTIPLIER: Final = 3
LATENCY_MIN_INCREASE_MS: Final = 500
LATENCY_MIN_TIMED_REQUESTS: Final = 100
RELIABILITY_MULTIPLIER: Final = 3
RELIABILITY_MIN_INCREASE: Final = 0.02
RELIABILITY_MIN_REQUESTS: Final = 500


class AlertThreshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    multiplier: float = Field(gt=1, allow_inf_nan=False, strict=True, description="Minimum multiple of the baseline.")
    minimum_increase: float = Field(
        ge=0,
        allow_inf_nan=False,
        strict=True,
        description="Minimum absolute increase above the baseline, in the metric's unit.",
    )


class PerformanceAlertThresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spend: AlertThreshold = Field(
        default=AlertThreshold(multiplier=SPEND_MULTIPLIER, minimum_increase=SPEND_MIN_INCREASE_USD),
        description="Spend increase in USD over the previous seven-day daily average.",
    )
    traffic: AlertThreshold = Field(
        default=AlertThreshold(multiplier=TRAFFIC_SPIKE_MULTIPLIER, minimum_increase=TRAFFIC_SPIKE_MIN_INCREASE),
        description="Request increase over the previous seven-day daily average.",
    )
    latency: AlertThreshold = Field(
        default=AlertThreshold(multiplier=LATENCY_MULTIPLIER, minimum_increase=LATENCY_MIN_INCREASE_MS),
        description="Average response-time increase in milliseconds over the previous seven-day weighted average.",
    )
    reliability: AlertThreshold = Field(
        default=AlertThreshold(multiplier=RELIABILITY_MULTIPLIER, minimum_increase=RELIABILITY_MIN_INCREASE),
        description="Error-rate increase as a fraction, e.g. 0.02 is two percentage points.",
    )

    @field_validator("reliability")
    @classmethod
    def validate_error_rate(cls, value: AlertThreshold) -> AlertThreshold:
        if value.minimum_increase > 1:
            raise ValueError("Error-rate minimum increase cannot exceed 1")
        return value


DEFAULT_THRESHOLDS: Final = PerformanceAlertThresholds()


class RequestCounts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requests: int = Field(ge=0, le=MAX_ALERT_ID)
    base_requests: int = Field(ge=0, le=MAX_ALERT_ID)
    failed: int = Field(ge=0, le=MAX_ALERT_ID)
    base_failed: int = Field(ge=0, le=MAX_ALERT_ID)
    active_days: int = Field(ge=0, le=BASELINE_DAYS)


class ResourceWindow(RequestCounts):
    """One resource's totals for the evaluated day, and summed over the seven days before it."""

    gateway_http: RequestCounts | None = None
    resource_id: str = Field(min_length=1, max_length=1024)
    spend: float = Field(allow_inf_nan=False)
    base_spend: float = Field(allow_inf_nan=False)
    response_ms: int = Field(ge=0, le=MAX_ALERT_ID)
    timed: int = Field(ge=0, le=MAX_ALERT_ID)
    base_response_ms: int = Field(ge=0, le=MAX_ALERT_ID)
    base_timed: int = Field(ge=0, le=MAX_ALERT_ID)
    timed_days: int = Field(ge=0, le=BASELINE_DAYS)


class SweepState(BaseModel):
    """Where the daily sweep stands. Scopes are walked in ID order. When the previous day stopped partway, that scope
    starts where it stopped and wraps around, so an unfinished sweep does not leave out the same resources every day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date
    scope: PerformanceScope = "gateway"
    cursor: str = Field(default="", max_length=1024)
    wrapped: bool = False
    checked: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    completed: bool = False
    start_scope: PerformanceScope | None = None
    start_after: str = Field(default="", max_length=1024)

    @property
    def start(self) -> str:
        return self.start_after if self.scope == self.start_scope else ""


@dataclass(frozen=True, slots=True)
class Claim:
    owner: str
    state: SweepState | None


class SweepOwnershipLostError(Exception):
    pass


class ResourceUnreadableError(Exception):
    """A page that timed out or held invalid data. Retried alone, then stepped over.
    Any other database error ends the run so the next run resumes from the same place."""


class AlertMonitoring(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(description="Whether performance monitoring is enabled. Defaults to true.")
    model_deprecations_enabled: bool = Field(default=True, description="Whether model deprecation alerts are enabled.")
    prompt_cache_alerts_enabled: bool = Field(
        default=False,
        description="Whether prompt cache alerts are enabled. Defaults to general_settings.prompt_cache_alerts.",
    )
    alerts_used: int = Field(ge=0, le=FREE_ALERT_LIMIT, description="Lifetime free allowance consumed, capped at five.")
    alert_limit: int | None = Field(description="Free allowance, or null for Enterprise.")
    disabled_by_config: bool = Field(description="Whether performance_alerts_enabled is false in proxy settings.")
    thresholds: PerformanceAlertThresholds = Field(
        default=DEFAULT_THRESHOLDS, description="Effective built-in thresholds. Only Enterprise admins can edit them."
    )

    @property
    def active(self) -> bool:
        return self.enabled and (self.alert_limit is None or self.alerts_used < self.alert_limit)


class AlertMonitoringUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = Field(strict=True, description="Enable or disable performance monitoring for this gateway.")


class ModelDeprecationMonitoringUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_deprecations_enabled: bool = Field(strict=True, description="Enable or disable model deprecation alerts.")


class PromptCacheMonitoringUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_cache_alerts_enabled: bool = Field(strict=True, description="Enable or disable prompt cache alerts.")


class AlertThresholdsUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    thresholds: PerformanceAlertThresholds = Field(
        description="Replace the built-in performance thresholds. Enterprise only."
    )


class AlertMonitoringStore(Protocol):
    async def monitoring(self) -> AlertMonitoring: ...
    async def set_enabled(self, enabled: bool) -> AlertMonitoring: ...
    async def set_model_deprecations_enabled(self, enabled: bool) -> AlertMonitoring: ...
    async def set_prompt_cache_alerts_enabled(self, enabled: bool) -> AlertMonitoring: ...
    async def set_thresholds(self, thresholds: PerformanceAlertThresholds) -> AlertMonitoring: ...


class PerformanceAlertStore(Protocol):
    async def claim(self, interval: timedelta) -> Claim | None: ...
    async def key_index_ready(self) -> bool: ...
    async def evaluate_page(self, owner: str, state: SweepState, limit: int) -> SweepState | None: ...
    async def skip_next(self, owner: str, state: SweepState) -> SweepState | None: ...


def target_day(now: datetime) -> date:
    """The last complete UTC day, switching to a new day at 01:00 UTC so late accounting has time to land."""
    return (now.astimezone(timezone.utc) - timedelta(hours=1)).date() - timedelta(days=1)


def new_sweep(day: date, previous: SweepState | None = None) -> SweepState:
    if previous is None or previous.completed or previous.scope == "gateway":
        return SweepState(day=day)
    return SweepState(day=day, start_scope=previous.scope, start_after=previous.cursor)


def next_scope(state: SweepState) -> SweepState:
    position: Final = SCOPES.index(state.scope)
    if position + 1 == len(SCOPES):
        return state.model_copy(update={"cursor": "", "wrapped": False, "completed": True})
    moved: Final = state.model_copy(update={"scope": SCOPES[position + 1], "wrapped": False})
    return moved.model_copy(update={"cursor": moved.start})


def advance(state: SweepState, resource_ids: Sequence[str], limit: int, skipped: int = 0) -> SweepState:
    counted: Final = state.model_copy(
        update={"checked": state.checked + len(resource_ids) - skipped, "skipped": state.skipped + skipped}
    )
    if state.scope == "gateway":
        return next_scope(counted)
    if len(resource_ids) == limit:
        return counted.model_copy(update={"cursor": resource_ids[-1]})
    if state.wrapped or not state.start:
        return next_scope(counted)
    return counted.model_copy(update={"cursor": "", "wrapped": True})


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _alert(
    scope: PerformanceScope,
    window: ResourceWindow,
    day: date,
    kind: AlertType,
    value: float,
    baseline: float,
    sample_size: int,
) -> AlertDetection:
    start: Final = datetime.combine(day, time.min, timezone.utc)
    unit: Final = {"spend": "usd", "traffic": "requests", "latency": "milliseconds", "reliability": "ratio"}[kind]
    return AlertDetection.model_validate(
        {
            "type": kind,
            "resource_type": scope,
            "resource_id": "gateway" if scope == "gateway" else window.resource_id,
            "window_start": start,
            "window_end": start + timedelta(days=1),
            "evidence": MetricEvidence.model_validate(
                {"value": value, "baseline": baseline, "unit": unit, "sample_size": sample_size}
            ),
        }
    )


def _spend_spike(window: ResourceWindow, threshold: AlertThreshold) -> tuple[float, float] | None:
    baseline: Final = window.base_spend / BASELINE_DAYS
    triggered: Final = (
        window.active_days >= MIN_ACTIVE_DAYS
        and baseline > 0
        and window.spend >= threshold.multiplier * baseline
        and window.spend - baseline >= threshold.minimum_increase
    )
    return (window.spend, baseline) if triggered else None


def _traffic_spike(window: ResourceWindow, threshold: AlertThreshold) -> tuple[float, float] | None:
    baseline: Final = window.base_requests / BASELINE_DAYS
    spike: Final = (
        window.active_days >= MIN_ACTIVE_DAYS
        and window.requests > baseline
        and window.requests >= threshold.multiplier * baseline
        and window.requests - baseline >= threshold.minimum_increase
    )
    return (window.requests, baseline) if spike else None


def _slower_responses(window: ResourceWindow, threshold: AlertThreshold) -> tuple[float, float] | None:
    current: Final = _ratio(window.response_ms, window.timed)
    baseline: Final = _ratio(window.base_response_ms, window.base_timed)
    triggered: Final = (
        window.timed >= LATENCY_MIN_TIMED_REQUESTS
        and window.timed_days >= MIN_ACTIVE_DAYS
        and baseline > 0
        and current >= threshold.multiplier * baseline
        and current - baseline >= threshold.minimum_increase
    )
    return (current, baseline) if triggered else None


def _more_failures(window: RequestCounts, threshold: AlertThreshold) -> tuple[float, float] | None:
    current: Final = min(1.0, _ratio(window.failed, window.requests))
    baseline: Final = min(1.0, _ratio(window.base_failed, window.base_requests))
    triggered: Final = (
        window.active_days >= MIN_ACTIVE_DAYS
        and window.requests >= RELIABILITY_MIN_REQUESTS
        and current > baseline
        and current >= threshold.multiplier * baseline
        and current - baseline >= threshold.minimum_increase
    )
    return (current, baseline) if triggered else None


def detect(
    scope: PerformanceScope,
    window: ResourceWindow,
    day: date,
    thresholds: PerformanceAlertThresholds = DEFAULT_THRESHOLDS,
) -> tuple[AlertDetection, ...]:
    reliability: Final = window.gateway_http if scope == "gateway" else window
    checks: Final[tuple[tuple[AlertType, tuple[float, float] | None, int], ...]] = (
        ("spend", _spend_spike(window, thresholds.spend), window.requests),
        ("traffic", _traffic_spike(window, thresholds.traffic), window.requests),
        ("latency", _slower_responses(window, thresholds.latency), window.timed),
        (
            "reliability",
            _more_failures(reliability, thresholds.reliability) if reliability is not None else None,
            reliability.requests if reliability is not None else 0,
        ),
    )
    return tuple(
        _alert(scope, window, day, kind, found[0], found[1], sample_size)
        for kind, found, sample_size in checks
        if found is not None
    )
