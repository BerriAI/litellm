from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityFailed,
    Counters,
    CountersHandle,
    Reservation,
    ReserveResult,
)
from litellm.integrations.custom_logger_v3.contract import FailPolicy, Record
from litellm.integrations.custom_logger_v3.keys import OutputKey, RecordKey
from litellm.integrations.custom_logger_v3.manifest import OutputDecl
from litellm.integrations.custom_logger_v3.outcomes import Abort, Ask, Patch
from litellm.integrations.custom_logger_v3.view import View

NAME: Final = "parallel_request_limiter"
STATUSES: Final = OutputKey(NAME, "statuses")
RPM_WINDOW_S: Final = 60
PARALLEL_SLOT_TTL_S: Final = 600
TOO_MANY_REQUESTS: Final = 429


class KeyLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    key: str | None = None
    rpm_limit: int | None = None
    max_parallel_requests: int | None = None


@dataclass(frozen=True, slots=True)
class LimitStatus:
    limit_type: str
    allowed: bool
    current: int
    limit: int


@dataclass(frozen=True, slots=True)
class _Checked:
    kinds: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RateLimitStatuses:
    statuses: tuple[LimitStatus, ...]
    parallel_slot: Reservation | None


def _limits(view: View) -> KeyLimits | None:
    try:
        return KeyLimits.model_validate(view[RecordKey(Record.key_limits)])
    except ValidationError:
        return None


def _counters(caps: BoundCapabilities) -> CountersHandle:
    handle: Final = caps.counters
    assert isinstance(handle, CountersHandle)
    return handle


def _status(limit_type: str, result: object) -> LimitStatus | None:
    if isinstance(result, CapabilityFailed) or not isinstance(result, ReserveResult):
        return None
    return LimitStatus(limit_type, result.allowed, result.current, result.limit)


def _slot(asked: Ask) -> Reservation | None:
    granted: Final = tuple(
        outcome.reservation
        for outcome in asked.outcomes
        if isinstance(outcome, ReserveResult) and outcome.reservation is not None and outcome.reservation.window is None
    )
    return granted[0] if granted else None


class ParallelRequestLimiter(CallbackV3):
    """Key-level requests-per-minute and max-parallel-requests limits on the counters capability. A failing
    store lets the request through (fail_open), as the v2 limiter does."""

    name = NAME
    counters = Counters(fail_policy=FailPolicy.fail_open, deadline_ms=100)
    outputs = (OutputDecl("statuses", "RateLimitStatuses"),)

    @hook("pre_call", reads=(), writes=(STATUSES,), may_abort=True)
    def check(self, view: View, caps: BoundCapabilities) -> Ask | None:
        limits: Final = _limits(view)
        if limits is None or limits.key is None:
            return None
        counters: Final = _counters(caps)
        asks: Final = (
            *(
                ()
                if limits.rpm_limit is None
                else (counters.check_and_reserve(f"{limits.key}:rpm", 1, limits.rpm_limit, RPM_WINDOW_S),)
            ),
            *(
                ()
                if limits.max_parallel_requests is None
                else (
                    counters.reserve(
                        f"{limits.key}:parallel", 1, limits.max_parallel_requests, ttl_s=PARALLEL_SLOT_TTL_S
                    ),
                )
            ),
        )
        if not asks:
            return None
        kinds: Final = (
            *(() if limits.rpm_limit is None else ("rpm",)),
            *(() if limits.max_parallel_requests is None else ("max_parallel_requests",)),
        )
        return Ask(*asks, state=_Checked(kinds))

    @check.decide
    def decided(self, view: View, caps: BoundCapabilities, asked: Ask) -> Abort | Patch:
        kinds: Final = asked.state.kinds if isinstance(asked.state, _Checked) else ()
        statuses: Final = tuple(
            status
            for status in (_status(kind, outcome) for kind, outcome in zip(kinds, asked.outcomes, strict=False))
            if status is not None
        )
        denied: Final = next((status for status in statuses if not status.allowed), None)
        if denied is not None:
            return Abort(
                TOO_MANY_REQUESTS,
                f"{denied.limit_type} limit reached: {denied.current}/{denied.limit}",
                code="rate_limit_exceeded",
            )
        return Patch().set(STATUSES, RateLimitStatuses(statuses, _slot(asked)))

    @hook("post_call", reads=(STATUSES,))
    def release(self, view: View, caps: BoundCapabilities) -> Ask | None:
        statuses: Final = view[STATUSES]
        if not isinstance(statuses, RateLimitStatuses) or statuses.parallel_slot is None:
            return None
        return Ask(_counters(caps).settle(statuses.parallel_slot, 0))

    @release.decide
    def released(self, view: View, caps: BoundCapabilities, asked: Ask) -> None:
        return None
