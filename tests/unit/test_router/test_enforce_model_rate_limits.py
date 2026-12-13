"""
Tests for enforce_model_rate_limits feature.

This feature allows users to enforce TPM/RPM limits set on model deployments
regardless of the routing strategy being used.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import CounterIncrement, CounterKind, RouterUsage, RouterUsageStore, UsageCounter
from litellm.router_utils.pre_call_checks.model_rate_limit_check import (
    ModelRateLimitingCheck,
)
from litellm.types.utils import FailureLoggedCost, Usage
from litellm.utils import get_utc_datetime
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, usage_store

TPM_DEPLOYMENT = {
    "tpm": 1000,
    "litellm_params": {"model": "gpt-4"},
    "model_info": {"id": "replica-test-id"},
    "model_name": "test-model",
}


def _memory_usage() -> RouterUsageStore:
    return RouterUsageStore(connect(None).router_usage())


def _check(
    usage: RouterUsage | None = None, clock: Callable[[], datetime] = get_utc_datetime
) -> ModelRateLimitingCheck:
    return ModelRateLimitingCheck(usage=usage or _memory_usage(), clock=clock)


def _counter(deployment: dict, kind: CounterKind, window: str) -> UsageCounter:
    model_id: Final[object] = deployment["model_info"]["id"]
    model: Final[object] = deployment["litellm_params"]["model"]
    return UsageCounter.for_deployment(f"{model_id}", f"{model}", kind, window)


def _this_minute(deployment: dict, kind: CounterKind, value: float) -> dict[UsageCounter, float]:
    """``value`` under this minute's counter and the next, so a test crossing a minute still finds it."""
    now: Final = get_utc_datetime()
    return {_counter(deployment, kind, minute.strftime("%H-%M")): value for minute in (now, now + timedelta(minutes=1))}


RPM_DEPLOYMENT: Final = {
    "rpm": 10,
    "litellm_params": {"model": "gpt-4"},
    "model_info": {"id": "test-id"},
    "model_name": "test-model",
}


_SUCCESS_KWARGS: Final = {
    "standard_logging_object": {
        "model_id": "test-id",
        "total_tokens": 50,
        "hidden_params": {"litellm_model_name": "gpt-4"},
    }
}


def _tpm_increments(handle: FakeUsageHandle) -> tuple[tuple[object, object], ...]:
    """The (tokens, ttl) each success charged to test-id's gpt-4 tpm counter this minute or the next."""
    tpm_counters: Final = frozenset(_this_minute(RPM_DEPLOYMENT, "tpm", 0))
    return tuple((args[1], args[2]) for name, args in handle.calls if name == "increment" and args[0] in tpm_counters)


_BILLED_FAILURE_KWARGS: Final = {
    "litellm_params": {"metadata": {"model_group": "test-model", "deployment": "gpt-4"}},
    "standard_logging_object": {
        "status": "failure",
        "model_group": "test-model",
        "model_id": "test-id",
        "total_tokens": 252,
        "hidden_params": {"litellm_model_name": "gpt-4"},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_a_billed_failure_counts_its_tokens_toward_the_deployment_limits(use_async: bool) -> None:
    handle: Final = FakeUsageHandle(redis={})
    check: Final = _check(usage_store(handle))

    if use_async:
        await check.async_log_failure_event(_BILLED_FAILURE_KWARGS, None, None, None)
    else:
        check.log_failure_event(_BILLED_FAILURE_KWARGS, None, None, None)

    assert _tpm_increments(handle) == ((252, 60),)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "unrouted",
    [
        pytest.param({**_BILLED_FAILURE_KWARGS, "litellm_params": {"metadata": {}}}, id="no_deployment"),
        pytest.param(
            {
                **_BILLED_FAILURE_KWARGS,
                "standard_logging_object": {**_BILLED_FAILURE_KWARGS["standard_logging_object"], "model_id": None},
            },
            id="no_model_id",
        ),
    ],
)
async def test_a_billed_failure_that_never_reached_a_deployment_counts_nothing(
    use_async: bool, unrouted: dict[str, object]
) -> None:
    handle: Final = FakeUsageHandle(redis={})
    check: Final = _check(usage_store(handle))

    if use_async:
        await check.async_log_failure_event(unrouted, None, None, None)
    else:
        check.log_failure_event(unrouted, None, None, None)

    assert [name for name, _ in handle.calls if name == "increment"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_a_retried_success_counts_only_the_tokens_its_failed_attempt_did_not_already_count(
    use_async: bool,
) -> None:
    handle: Final = FakeUsageHandle(redis={})
    check: Final = _check(usage_store(handle))
    retried: Final = {
        **_SUCCESS_KWARGS,
        "failure_logged_cost_billed_on_success": FailureLoggedCost(
            0.5, (Usage(prompt_tokens=15, completion_tokens=5, total_tokens=20),)
        ),
    }

    if use_async:
        await check.async_log_success_event(retried, None, None, None)
    else:
        check.log_success_event(retried, None, None, None)

    assert _tpm_increments(handle) == ((30, 60),)


class TestModelRateLimitingCheck:
    """Test the ModelRateLimitingCheck class directly."""

    def test_get_deployment_limits_from_top_level(self):
        """Test extracting limits from top-level deployment config."""
        check = _check()

        deployment = {
            "tpm": 1000,
            "rpm": 10,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 1000
        assert rpm == 10

    def test_get_deployment_limits_from_litellm_params(self):
        """Test extracting limits from litellm_params."""
        check = _check()

        deployment = {
            "litellm_params": {"model": "gpt-4", "tpm": 2000, "rpm": 20},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 2000
        assert rpm == 20

    def test_get_deployment_limits_from_model_info(self):
        """Test extracting limits from model_info."""
        check = _check()

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id", "tpm": 3000, "rpm": 30},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm == 3000
        assert rpm == 30

    def test_get_deployment_limits_none_when_not_set(self):
        """Test that None is returned when limits are not set."""
        check = _check()

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        tpm, rpm = check._get_deployment_limits(deployment)
        assert tpm is None
        assert rpm is None

    def test_pre_call_check_allows_request_when_no_limits(self):
        """Test that requests are allowed when no limits are set."""
        check = _check()

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        result = check.pre_call_check(deployment)
        assert result == deployment

    def test_pre_call_check_raises_rate_limit_error_when_over_rpm(self):
        """Test that RateLimitError is raised when RPM limit is exceeded."""
        check = _check(usage_store(FakeUsageHandle(redis=_this_minute(RPM_DEPLOYMENT, "rpm", 10))))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(RPM_DEPLOYMENT)

        assert "RPM limit=10" in str(exc_info.value)
        assert "current usage=11" in str(exc_info.value)

    def test_pre_call_check_allows_request_under_limit(self):
        """Test that requests are allowed when under the limit."""
        check = _check(usage_store(FakeUsageHandle(redis=_this_minute(RPM_DEPLOYMENT, "rpm", 5))))

        assert check.pre_call_check(RPM_DEPLOYMENT) == RPM_DEPLOYMENT

    def test_pre_call_check_raises_rate_limit_error_when_over_tpm(self):
        """Test that RateLimitError is raised when TPM limit is exceeded."""
        check = _check(usage_store(FakeUsageHandle(local=_this_minute(TPM_DEPLOYMENT, "tpm", 1000))))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(TPM_DEPLOYMENT)

        assert "TPM limit=1000" in str(exc_info.value)
        assert "current usage=1000" in str(exc_info.value)

    def test_pre_call_check_rejects_when_shared_tpm_is_over_limit_but_local_is_under(self):
        handle = FakeUsageHandle(
            local=_this_minute(TPM_DEPLOYMENT, "tpm", 5), redis=_this_minute(TPM_DEPLOYMENT, "tpm", 1000)
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.parametrize("failure", ["redis_down", "breaker_open"])
    def test_pre_call_check_keeps_rejecting_on_local_usage_when_redis_read_fails(self, failure: str):
        handle = FakeUsageHandle(
            local=_this_minute(TPM_DEPLOYMENT, "tpm", 1000),
            redis={},
            breaker_open=failure == "breaker_open",
            redis_down=failure == "redis_down",
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    def test_pre_call_check_falls_back_to_local_tpm_and_still_checks_rpm_when_redis_circuit_is_open(self):
        handle = FakeUsageHandle(
            local={**_this_minute(TPM_DEPLOYMENT, "tpm", 5), **_this_minute(TPM_DEPLOYMENT, "rpm", 1)},
            redis={},
            breaker_open=True,
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check({**TPM_DEPLOYMENT, "rpm": 1})

        assert "RPM limit=1" in str(exc_info.value)

    def test_pre_call_check_without_redis_enforces_local_tpm_and_rpm(self):
        check = _check(usage_store(FakeUsageHandle(local=_this_minute(TPM_DEPLOYMENT, "tpm", 5))))
        deployment = {**TPM_DEPLOYMENT, "rpm": 1}

        assert check.pre_call_check(deployment) == deployment
        with pytest.raises(litellm.RateLimitError) as exc_info:
            check.pre_call_check(deployment)

        assert "RPM limit=1" in str(exc_info.value)

    def test_log_success_event_increments_cache(self):
        """Test that log_success_event correctly increments the cache."""
        handle = FakeUsageHandle()
        check = _check(usage_store(handle))

        check.log_success_event(_SUCCESS_KWARGS, None, None, None)

        assert _tpm_increments(handle) == ((50, 60),)


class TestModelRateLimitingCheckAsync:
    """Test async methods of ModelRateLimitingCheck."""

    @pytest.mark.asyncio
    async def test_async_pre_call_check_allows_request_when_no_limits(self):
        """Test that requests are allowed when no limits are set (async)."""
        check = _check()

        deployment = {
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "test-id"},
        }

        result = await check.async_pre_call_check(deployment)
        assert result == deployment

    @pytest.mark.asyncio
    async def test_async_pre_call_check_raises_rate_limit_error_when_over_rpm(self):
        """Test that RateLimitError is raised when RPM limit is exceeded (async)."""
        check = _check(usage_store(FakeUsageHandle(redis=_this_minute(RPM_DEPLOYMENT, "rpm", 10))))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(RPM_DEPLOYMENT)

        assert "RPM limit=10" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_allows_request_under_limit(self):
        """Test that requests are allowed when under the limit (async)."""
        check = _check(usage_store(FakeUsageHandle(redis=_this_minute(RPM_DEPLOYMENT, "rpm", 5))))

        assert await check.async_pre_call_check(RPM_DEPLOYMENT) == RPM_DEPLOYMENT

    @pytest.mark.asyncio
    async def test_async_pre_call_check_raises_rate_limit_error_when_over_tpm(self):
        """Test that RateLimitError is raised when TPM limit is exceeded (async)."""
        check = _check(usage_store(FakeUsageHandle(local=_this_minute(TPM_DEPLOYMENT, "tpm", 1000))))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(TPM_DEPLOYMENT)

        assert "TPM limit=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_rejects_when_shared_tpm_is_over_limit_but_local_is_under(self):
        handle = FakeUsageHandle(
            local=_this_minute(TPM_DEPLOYMENT, "tpm", 5), redis=_this_minute(TPM_DEPLOYMENT, "tpm", 1000)
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["redis_down", "breaker_open"])
    async def test_async_pre_call_check_keeps_rejecting_on_local_usage_when_redis_read_fails(self, failure: str):
        handle = FakeUsageHandle(
            local=_this_minute(TPM_DEPLOYMENT, "tpm", 1000),
            redis={},
            breaker_open=failure == "breaker_open",
            redis_down=failure == "redis_down",
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(TPM_DEPLOYMENT)

        assert "current usage=1000" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_falls_back_to_local_tpm_and_still_checks_rpm_when_redis_circuit_is_open(
        self,
    ):
        handle = FakeUsageHandle(
            local={**_this_minute(TPM_DEPLOYMENT, "tpm", 5), **_this_minute(TPM_DEPLOYMENT, "rpm", 1)},
            redis={},
            breaker_open=True,
        )
        check = _check(usage_store(handle))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check({**TPM_DEPLOYMENT, "rpm": 1})

        assert "RPM limit=1" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_without_redis_enforces_local_tpm_and_rpm(self):
        check = _check(usage_store(FakeUsageHandle(local=_this_minute(TPM_DEPLOYMENT, "tpm", 5))))
        deployment = {**TPM_DEPLOYMENT, "rpm": 1}

        assert await check.async_pre_call_check(deployment) == deployment
        with pytest.raises(litellm.RateLimitError) as exc_info:
            await check.async_pre_call_check(deployment)

        assert "RPM limit=1" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_async_log_success_event_increments_cache(self):
        """Test that async_log_success_event correctly increments the cache."""
        handle = FakeUsageHandle(redis={})
        check = _check(usage_store(handle))

        await check.async_log_success_event(_SUCCESS_KWARGS, None, None, None)

        assert _tpm_increments(handle) == ((50, 60),)


class TestRouterWithEnforceModelRateLimits:
    """Test Router integration with enforce_model_rate_limits."""

    def test_router_initializes_with_enforce_model_rate_limits(self):
        """Test that Router properly initializes the ModelRateLimitingCheck."""
        model_list = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": "test"},
                "rpm": 10,
            }
        ]

        router = Router(
            model_list=model_list,
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )

        # Check that the callback was added
        assert router.optional_callbacks is not None
        assert len(router.optional_callbacks) == 1
        assert isinstance(router.optional_callbacks[0], ModelRateLimitingCheck)

    def test_router_optional_callbacks_contains_model_rate_limiting(self):
        """Test that ModelRateLimitingCheck is in the callbacks list."""
        model_list = [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": "test"},
                "rpm": 10,
            }
        ]

        Router(
            model_list=model_list,
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )

        # Find the ModelRateLimitingCheck in litellm.callbacks
        found = False
        for callback in litellm.callbacks:
            if isinstance(callback, ModelRateLimitingCheck):
                found = True
                break

        assert found, "ModelRateLimitingCheck should be in litellm.callbacks"


class TestModelRateLimitConcurrency:
    """Test that RPM rate limiting is atomic under concurrent requests."""

    @pytest.mark.asyncio
    async def test_concurrent_requests_respect_rpm_limit(self):
        """
        Fire 4 concurrent async requests with RPM limit of 2.
        Exactly 2 should succeed and 2 should raise RateLimitError.

        This test validates the atomic increment-first pattern:
        the old check-then-increment pattern would let 3+ through
        due to a race condition on the local cache read.
        """
        check = _check()

        deployment = {
            "rpm": 2,
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "concurrent-test-id"},
            "model_name": "test-model",
        }

        async def attempt_request():
            return await check.async_pre_call_check(deployment)

        results = await asyncio.gather(
            *[attempt_request() for _ in range(4)],
            return_exceptions=True,
        )

        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, litellm.RateLimitError)]

        assert len(successes) == 2, f"Expected 2 successes, got {len(successes)}"
        assert len(failures) == 2, f"Expected 2 rate limit errors, got {len(failures)}"


DAY_ONE = datetime(2026, 10, 28, 23, 59, 30, tzinfo=timezone.utc)
RPD_DEPLOYMENT = {
    "litellm_params": {"model": "gpt-4.1-mini", "rpd": 2},
    "model_info": {"id": "daily-test-id"},
    "model_name": "daily-model",
}
RPM_AND_RPD_DEPLOYMENT = {**RPD_DEPLOYMENT, "litellm_params": {"model": "gpt-4.1-mini", "rpm": 1, "rpd": 2}}
_DAY_ONE_RPM: Final = UsageCounter.for_deployment("daily-test-id", "gpt-4.1-mini", "rpm", "23-59")
_DAY_ONE_RPD: Final = UsageCounter.for_deployment("daily-test-id", "gpt-4.1-mini", "rpd", "2026-10-28")


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _pre_call(check: ModelRateLimitingCheck, deployment: dict[str, object]) -> object:
    return check.pre_call_check(deployment)


async def _async_pre_call(check: ModelRateLimitingCheck, deployment: dict[str, object]) -> object:
    return await check.async_pre_call_check(deployment)


async def _async_log_success(check: ModelRateLimitingCheck, kwargs: dict[str, object]) -> None:
    await check.async_log_success_event(kwargs, None, None, None)


class TestDailyLimits:
    def test_pre_call_check_rejects_the_request_over_rpd(self):
        check = _check(clock=Clock(DAY_ONE))

        assert _pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        assert _pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError) as exc_info:
            _pre_call(check, RPD_DEPLOYMENT)

        assert "RPD limit=2, current usage=3" in str(exc_info.value)
        assert "rpd limit=2. current usage=3. id=daily-test-id, model_group=daily-model" in exc_info.value.response.text

    @pytest.mark.asyncio
    async def test_async_pre_call_check_rejects_the_request_over_rpd_and_lets_the_router_retry(self):
        check = _check(clock=Clock(DAY_ONE))

        assert await _async_pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        assert await _async_pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError) as exc_info:
            await _async_pre_call(check, RPD_DEPLOYMENT)

        assert "RPD limit=2" in str(exc_info.value)
        assert exc_info.value.num_retries is None

    @pytest.mark.asyncio
    async def test_async_pre_call_check_rejects_once_the_day_tokens_reach_tpd(self):
        deployment = {**RPD_DEPLOYMENT, "litellm_params": {"model": "gpt-4.1-mini", "tpd": 100}}
        check = _check(clock=Clock(DAY_ONE))
        kwargs = {
            "standard_logging_object": {
                "model_id": "daily-test-id",
                "total_tokens": 60,
                "hidden_params": {"litellm_model_name": "gpt-4.1-mini"},
            }
        }

        await _async_log_success(check, kwargs)
        assert await _async_pre_call(check, deployment) == deployment
        await _async_log_success(check, kwargs)
        with pytest.raises(litellm.RateLimitError) as exc_info:
            await _async_pre_call(check, deployment)

        assert "TPD limit=100, current usage=120" in str(exc_info.value)

    def test_pre_call_check_minute_rejected_request_does_not_spend_rpd(self):
        clock = Clock(DAY_ONE)
        check = _check(clock=clock)

        assert _pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        clock.now = DAY_ONE - timedelta(minutes=1)

        assert _pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        clock.now = DAY_ONE - timedelta(minutes=2)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_minute_rejected_request_does_not_spend_rpd(self):
        clock = Clock(DAY_ONE)
        check = _check(clock=clock)

        assert await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        clock.now = DAY_ONE - timedelta(minutes=1)

        assert await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        clock.now = DAY_ONE - timedelta(minutes=2)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)

    def test_pre_call_check_rejected_requests_hand_back_rpm_and_rpd(self):
        clock = Clock(DAY_ONE)
        check = _check(clock=clock)

        assert _pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1, current usage=2"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1, current usage=2"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        clock.now = DAY_ONE - timedelta(minutes=1)
        assert _pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT

        clock.now = DAY_ONE - timedelta(minutes=2)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            _pre_call(check, RPM_AND_RPD_DEPLOYMENT)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_rejected_requests_hand_back_rpm_and_rpd(self):
        clock = Clock(DAY_ONE)
        check = _check(clock=clock)

        assert await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1, current usage=2"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        with pytest.raises(litellm.RateLimitError, match="RPM limit=1, current usage=2"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        clock.now = DAY_ONE - timedelta(minutes=1)
        assert await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT

        clock.now = DAY_ONE - timedelta(minutes=2)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)

    @pytest.mark.asyncio
    async def test_async_pre_call_check_refunds_rpm_and_rpd_in_one_cache_trip(self):
        handle = FakeUsageHandle(redis={_DAY_ONE_RPD: 2})
        check = _check(usage_store(handle), clock=Clock(DAY_ONE))

        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3"):
            await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT)

        assert handle.calls == [
            ("pipeline", (CounterIncrement(_DAY_ONE_RPM, 1, 60), CounterIncrement(_DAY_ONE_RPD, 1, 86400))),
            ("pipeline", (CounterIncrement(_DAY_ONE_RPM, -1, 60), CounterIncrement(_DAY_ONE_RPD, -1, 86400))),
        ]

    @pytest.mark.asyncio
    async def test_async_pre_call_check_increments_rpm_and_rpd_in_one_cache_trip(self):
        handle = FakeUsageHandle(redis={})
        check = _check(usage_store(handle), clock=Clock(DAY_ONE))

        assert await _async_pre_call(check, RPM_AND_RPD_DEPLOYMENT) == RPM_AND_RPD_DEPLOYMENT

        assert handle.calls == [
            ("pipeline", (CounterIncrement(_DAY_ONE_RPM, 1, 60), CounterIncrement(_DAY_ONE_RPD, 1, 86400))),
        ]

    def test_pre_call_check_reads_the_shared_tpd_count_from_redis(self):
        tpd: Final = UsageCounter.for_deployment("daily-test-id", "gpt-4.1-mini", "tpd", "2026-10-28")
        handle = FakeUsageHandle(redis={tpd: 100})
        deployment = {**RPD_DEPLOYMENT, "litellm_params": {"model": "gpt-4.1-mini", "tpd": 100}}
        check = _check(usage_store(handle), clock=Clock(DAY_ONE))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            _pre_call(check, deployment)

        assert "TPD limit=100, current usage=100" in str(exc_info.value)
        assert handle.calls[0] == ("current", (tpd, 100))

    def test_rpd_count_starts_fresh_after_utc_midnight(self):
        clock = Clock(DAY_ONE)
        check = _check(clock=clock)
        _pre_call(check, RPD_DEPLOYMENT)
        _pre_call(check, RPD_DEPLOYMENT)
        with pytest.raises(litellm.RateLimitError):
            _pre_call(check, RPD_DEPLOYMENT)

        clock.now = DAY_ONE + timedelta(seconds=30)

        assert _pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        assert _pre_call(check, RPD_DEPLOYMENT) == RPD_DEPLOYMENT
        with pytest.raises(litellm.RateLimitError) as exc_info:
            _pre_call(check, RPD_DEPLOYMENT)
        assert "current usage=3" in str(exc_info.value)

    @pytest.mark.parametrize(
        ("now", "seconds_to_midnight"),
        [
            (DAY_ONE, 30),
            (datetime(2026, 10, 28, 0, 0, 0, tzinfo=timezone.utc), 86400),
            (datetime(2026, 10, 28, 12, 30, 15, 500000, tzinfo=timezone.utc), 41384),
        ],
    )
    def test_daily_429_retry_after_is_seconds_until_utc_midnight(self, now: datetime, seconds_to_midnight: int):
        deployment = {**RPD_DEPLOYMENT, "litellm_params": {"model": "gpt-4.1-mini", "rpd": 0}}
        check = _check(clock=Clock(now))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            _pre_call(check, deployment)

        assert exc_info.value.response.headers["retry-after"] == str(seconds_to_midnight)

    @pytest.mark.asyncio
    async def test_router_serves_the_request_from_the_other_deployment_once_rpd_is_spent(self):
        router = Router(
            model_list=[
                {
                    "model_name": "daily-group",
                    "litellm_params": {
                        "model": "openai/gpt-4.1-mini",
                        "api_key": "k",
                        "mock_response": "a",
                        "rpd": 1,
                        "order": 1,
                    },
                    "model_info": {"id": "spent-first"},
                },
                {
                    "model_name": "daily-group",
                    "litellm_params": {
                        "model": "openai/gpt-4.1-mini",
                        "api_key": "k",
                        "mock_response": "b",
                        "order": 2,
                    },
                    "model_info": {"id": "always-free"},
                },
            ],
            num_retries=1,
        )
        check = _check(clock=Clock(DAY_ONE))
        router.optional_callbacks = [check]
        litellm.logging_callback_manager.add_litellm_callback(check)
        try:
            served = [
                (await router.acompletion(model="daily-group", messages=[{"role": "user", "content": "hi"}]))
                .choices[0]
                .message.content
                for _ in range(4)
            ]
        finally:
            router.discard()

        assert served == ["a", "b", "b", "b"]

    @pytest.mark.asyncio
    async def test_router_counts_a_streamed_response_against_the_deployment_tpm(self):
        router: Final = Router(
            model_list=[
                {
                    "model_name": "streamed-group",
                    "litellm_params": {
                        "model": "openai/gpt-4.1-mini",
                        "api_key": "k",
                        "mock_response": "streamed answer",
                        "tpm": 1,
                    },
                    "model_info": {"id": "streamed-deployment"},
                },
            ],
            num_retries=0,
        )
        usage: Final = _memory_usage()
        check: Final = _check(usage=usage, clock=Clock(DAY_ONE))
        router.optional_callbacks = [check]
        litellm.logging_callback_manager.add_litellm_callback(check)
        tpm_counter: Final = UsageCounter.for_deployment(
            "streamed-deployment", "openai/gpt-4.1-mini", "tpm", DAY_ONE.strftime("%H-%M")
        )
        try:
            stream: Final = await router.acompletion(
                model="streamed-group", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            async for _ in stream:
                pass
            logged_tokens: Final = await _tokens_once_logged(usage, tpm_counter)
            with pytest.raises(litellm.RateLimitError):
                await router.acompletion(
                    model="streamed-group", messages=[{"role": "user", "content": "hi"}], stream=True
                )
        finally:
            router.discard()

        assert logged_tokens >= 1


async def _tokens_once_logged(usage: RouterUsage, counter: UsageCounter) -> int:
    for _ in range(200):
        logged: Final = usage.get_local(counter)
        if logged is not None:
            return int(logged)
        await asyncio.sleep(0.01)
    pytest.fail(f"the success callback never logged tokens under {counter}")


RESET_AT_EIGHT = datetime(2026, 10, 28, 8, 0, 0, tzinfo=timezone.utc)
DAILY_RESET_DEPLOYMENT = {
    **RPD_DEPLOYMENT,
    "litellm_params": {"model": "gpt-4.1-mini", "rpd": 2, "daily_reset_time": "08:00"},
}


class TestDailyResetTime:
    def test_rpd_window_starts_over_at_daily_reset_time_not_midnight(self):
        clock = Clock(RESET_AT_EIGHT - timedelta(hours=9))
        check = _check(clock=clock)

        assert _pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT
        clock.now = RESET_AT_EIGHT - timedelta(hours=7)
        assert _pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT
        clock.now = RESET_AT_EIGHT - timedelta(minutes=1)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3") as exc_info:
            _pre_call(check, DAILY_RESET_DEPLOYMENT)
        assert exc_info.value.response.headers["retry-after"] == "60"

        clock.now = RESET_AT_EIGHT
        assert _pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT

    @pytest.mark.asyncio
    async def test_async_rpd_window_starts_over_at_daily_reset_time_not_midnight(self):
        clock = Clock(RESET_AT_EIGHT - timedelta(hours=9))
        check = _check(clock=clock)

        assert await _async_pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT
        clock.now = RESET_AT_EIGHT - timedelta(hours=7)
        assert await _async_pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT
        clock.now = RESET_AT_EIGHT - timedelta(minutes=1)
        with pytest.raises(litellm.RateLimitError, match="RPD limit=2, current usage=3") as exc_info:
            await _async_pre_call(check, DAILY_RESET_DEPLOYMENT)
        assert exc_info.value.response.headers["retry-after"] == "60"

        clock.now = RESET_AT_EIGHT
        assert await _async_pre_call(check, DAILY_RESET_DEPLOYMENT) == DAILY_RESET_DEPLOYMENT

    @pytest.mark.parametrize(
        ("now", "seconds_to_reset"),
        [
            (RESET_AT_EIGHT + timedelta(seconds=1), 86399),
            (datetime(2026, 10, 28, 23, 59, 30, tzinfo=timezone.utc), 28830),
            (datetime(2026, 10, 29, 7, 30, 0, tzinfo=timezone.utc), 1800),
        ],
    )
    def test_daily_429_retry_after_is_seconds_until_daily_reset_time(self, now: datetime, seconds_to_reset: int):
        deployment = {
            **RPD_DEPLOYMENT,
            "litellm_params": {"model": "gpt-4.1-mini", "rpd": 0, "daily_reset_time": "08:00"},
        }
        check = _check(clock=Clock(now))

        with pytest.raises(litellm.RateLimitError) as exc_info:
            _pre_call(check, deployment)

        assert exc_info.value.response.headers["retry-after"] == str(seconds_to_reset)

    @pytest.mark.asyncio
    async def test_tokens_logged_before_daily_reset_time_do_not_count_after_it(self):
        deployment = {
            **RPD_DEPLOYMENT,
            "litellm_params": {"model": "gpt-4.1-mini", "tpd": 100, "daily_reset_time": "08:00"},
        }
        clock = Clock(RESET_AT_EIGHT - timedelta(minutes=1))
        check = _check(clock=clock)
        await _async_log_success(
            check,
            {
                "litellm_params": {"daily_reset_time": "08:00", "metadata": {}},
                "standard_logging_object": {
                    "model_id": "daily-test-id",
                    "total_tokens": 120,
                    "hidden_params": {"litellm_model_name": "gpt-4.1-mini"},
                },
            },
        )
        with pytest.raises(litellm.RateLimitError, match="TPD limit=100, current usage=120"):
            await _async_pre_call(check, deployment)

        clock.now = RESET_AT_EIGHT
        assert await _async_pre_call(check, deployment) == deployment

    @pytest.mark.parametrize(
        "deployment",
        [
            {"litellm_params": {"model": "gpt-4.1-mini"}, "model_info": {"id": "x", "rpd": 0}, "model_name": "m"},
            {"litellm_params": {"model": "gpt-4.1-mini"}, "model_info": {"id": "x"}, "model_name": "m", "rpd": 0},
        ],
    )
    def test_rpd_outside_litellm_params_is_not_a_limit(self, deployment: dict[str, object]):
        check = _check(clock=Clock(DAY_ONE))

        assert _pre_call(check, deployment) == deployment

    @pytest.mark.parametrize("daily_reset_time", ["8am", "08:00:30", "08:00+05:00", "25:00"])
    def test_router_rejects_a_daily_reset_time_that_is_not_hh_mm(self, daily_reset_time: str):
        with pytest.raises(Exception, match="daily_reset_time"):
            Router(
                model_list=[
                    {
                        "model_name": "daily-group",
                        "litellm_params": {"model": "gpt-4.1-mini", "rpd": 2, "daily_reset_time": daily_reset_time},
                    }
                ]
            )

    @pytest.mark.asyncio
    async def test_a_daily_reset_time_sent_in_the_request_does_not_move_the_tokens_out_of_the_deployment_window(self):
        router = Router(
            model_list=[
                {
                    "model_name": "daily-group",
                    "litellm_params": {
                        "model": "openai/gpt-4.1-mini",
                        "api_key": "k",
                        "mock_response": "a",
                        "tpd": 100,
                    },
                    "model_info": {"id": "daily-test-id"},
                }
            ]
        )
        usage: Final = _memory_usage()
        check = _check(usage, clock=Clock(RESET_AT_EIGHT - timedelta(minutes=1)))
        router.optional_callbacks = [check]
        litellm.logging_callback_manager.add_litellm_callback(check)
        try:
            await router.acompletion(  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped
                model="daily-group", messages=[{"role": "user", "content": "hi"}], daily_reset_time="08:00"
            )
            logged = await _tokens_once_logged(
                usage, UsageCounter.for_deployment("daily-test-id", "openai/gpt-4.1-mini", "tpd", "2026-10-28")
            )
        finally:
            router.discard()

        assert logged > 0
        day_before: Final = usage.get_local(
            UsageCounter.for_deployment("daily-test-id", "openai/gpt-4.1-mini", "tpd", "2026-10-27")
        )
        assert day_before is None


def _pin_rate_limit_minute(router: Router) -> None:
    # usage is counted per wall-clock minute, so every call of one test has to land in the same minute
    for callback in router.optional_callbacks or []:
        if isinstance(callback, ModelRateLimitingCheck):
            callback.clock = Clock(DAY_ONE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit,answer",
    [
        pytest.param(
            {"tpm": 1000}, {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}, id="tpm-refusal"
        ),
        pytest.param(
            {"tpm": 1000}, {"finishReason": "STOP", "content": {"parts": [{"text": "a dot"}]}}, id="tpm-no_image"
        ),
        pytest.param(
            {"itpm": 700}, {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}, id="itpm-refusal"
        ),
        pytest.param(
            {"tpm": 1000, "input_cost_per_token": 0, "output_cost_per_token": 0},
            {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}},
            id="tpm-zero_priced_refusal",
        ),
    ],
)
async def test_an_image_answer_without_an_image_counts_its_answered_tokens_toward_the_deployment_limits(
    limit: dict[str, int], answer: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "image",
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": "https://image.invalid/v1",
                    **limit,
                },
                "model_info": {"id": "image"},
            }
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )
    _pin_rate_limit_minute(router)
    billed: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}

    try:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(url__startswith="https://").mock(
                return_value=httpx.Response(200, json={"candidates": [answer], "usageMetadata": billed})
            )
            with pytest.raises((litellm.ContentPolicyViolationError, litellm.UnprocessableEntityError)):
                await router.aimage_generation(model="image", prompt="a single small red dot")
            with pytest.raises(litellm.RateLimitError, match="Model rate limit exceeded"):
                await router.aimage_generation(model="image", prompt="a single small red dot")
    finally:
        router.discard()

    assert route.call_count == 1


_IMAGE_REFUSAL: Final = {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}
_BILLED_REFUSAL_USAGE: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}


def _gemini_image_deployment(name: str, limit: dict[str, int]) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "gemini/gemini-3.1-flash-image",
            "api_key": "test-key",
            "api_base": f"https://{name}.invalid/v1",
            **limit,
        },
        "model_info": {"id": name},
    }


@pytest.mark.parametrize("limit", [pytest.param({"tpm": 1000}, id="tpm"), pytest.param({"itpm": 700}, id="itpm")])
def test_a_sync_image_refusal_counts_its_answered_tokens_toward_the_deployment_limits(
    limit: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("image", limit)],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )

    try:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(url__startswith="https://image.invalid").mock(
                return_value=httpx.Response(
                    200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE}
                )
            )
            with pytest.raises(litellm.ContentPolicyViolationError):
                router.image_generation(model="image", prompt="a single small red dot")
            with pytest.raises(litellm.RateLimitError, match="Model rate limit exceeded"):
                router.image_generation(model="image", prompt="a single small red dot")
    finally:
        router.discard()

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_unbilled_image_recitations_give_back_their_output_token_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("image", {"otpm": 100})],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )
    recitation: Final = {"finishReason": "IMAGE_RECITATION", "content": {"role": "model"}}

    try:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(url__startswith="https://image.invalid").mock(
                return_value=httpx.Response(
                    200, json={"candidates": [recitation], "usageMetadata": _BILLED_REFUSAL_USAGE}
                )
            )
            for _ in range(5):
                with pytest.raises(litellm.ContentPolicyViolationError):
                    await router.aimage_generation(model="image", prompt="a single small red dot")
    finally:
        router.discard()

    assert route.call_count == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [pytest.param({"tpm": 1000}, id="tpm"), pytest.param({"itpm": 700}, id="itpm")])
async def test_an_image_refusal_from_a_fallback_counts_its_answered_tokens_toward_the_fallback_limits(
    limit: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("outage", {}), _gemini_image_deployment("image", limit)],
        fallbacks=[{"outage": ["image"]}],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )

    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="outage",
        prompt="a single small red dot",
        litellm_call_id="image-refusal-from-a-fallback",
    )

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__startswith="https://outage.invalid").mock(
                return_value=httpx.Response(500, json={"error": {"code": 500, "message": "scripted outage"}})
            )
            refusing = upstream.post(url__startswith="https://image.invalid").mock(
                return_value=httpx.Response(
                    200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE}
                )
            )
            with pytest.raises(litellm.ContentPolicyViolationError):
                await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
            with pytest.raises(litellm.RateLimitError, match="Model rate limit exceeded"):
                await router.aimage_generation(model="image", prompt="a single small red dot")
    finally:
        router.discard()

    assert refusing.call_count == 1


_SERVED_IMAGE: Final = {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]}}
_SERVED_USAGE: Final = {"promptTokenCount": 200, "candidatesTokenCount": 100, "totalTokenCount": 300}


def _refuser_with_a_backup() -> Router:
    router: Final = Router(
        model_list=[_gemini_image_deployment("refuser", {}), _gemini_image_deployment("backup", {"tpm": 599})],
        fallbacks=[{"refuser": ["backup"]}],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )
    _pin_rate_limit_minute(router)
    return router


def _mock_refuser_and_backup(upstream: respx.MockRouter) -> respx.Route:
    upstream.post(url__startswith="https://refuser.invalid").mock(
        return_value=httpx.Response(200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE})
    )
    return upstream.post(url__startswith="https://backup.invalid").mock(
        return_value=httpx.Response(200, json={"candidates": [_SERVED_IMAGE], "usageMetadata": _SERVED_USAGE})
    )


def _refused_request_on_a_shared_logging_object(function: str) -> dict[str, object]:
    logging_obj, request = litellm.utils.function_setup(
        original_function=function,
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="refuser",
        prompt="a single small red dot",
        litellm_call_id=f"{function}-refused-then-served-by-a-fallback",
    )
    return {**request, "litellm_logging_obj": logging_obj}


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


async def _served_image_from(router: Router, request: dict[str, object]) -> None:
    await router.aimage_generation(**request)
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


@pytest.mark.asyncio
async def test_a_fallback_serving_a_refused_image_counts_only_its_own_tokens_toward_its_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = _refuser_with_a_backup()

    try:
        with respx.mock(assert_all_called=False) as upstream:
            serving = _mock_refuser_and_backup(upstream)
            await _served_image_from(router, _refused_request_on_a_shared_logging_object("aimage_generation"))
            await _served_image_from(router, {"model": "backup", "prompt": "a single small red dot"})
            with pytest.raises(litellm.RateLimitError, match="current usage=600"):
                await router.aimage_generation(model="backup", prompt="a single small red dot")
    finally:
        router.discard()

    assert serving.call_count == 2


def test_a_sync_fallback_serving_a_refused_image_counts_only_its_own_tokens_toward_its_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("litellm.utils.executor", _InlineExecutor())
    router: Final = _refuser_with_a_backup()

    try:
        with respx.mock(assert_all_called=False) as upstream:
            serving = _mock_refuser_and_backup(upstream)
            router.image_generation(**_refused_request_on_a_shared_logging_object("image_generation"))
            router.image_generation(model="backup", prompt="a single small red dot")
            with pytest.raises(litellm.RateLimitError, match="current usage=600"):
                router.image_generation(model="backup", prompt="a single small red dot")
    finally:
        router.discard()

    assert serving.call_count == 2


_CACHE_READ_TOKENS: Final = 30
_CACHED_RESPONSE_TOKENS: Final = 50
_CACHED_USAGE: Final = {
    "prompt_tokens": 45,
    "completion_tokens": 5,
    "total_tokens": _CACHED_RESPONSE_TOKENS,
    "prompt_tokens_details": {"cached_tokens": _CACHE_READ_TOKENS},
    "cache_read_input_tokens": _CACHE_READ_TOKENS,
    "cache_creation_input_tokens": 10,
}


def _cached_success_kwargs(setting: bool | None, usage_object: dict[str, object] | None) -> dict[str, object]:
    return {
        "litellm_params": {
            "litellm_metadata": {
                "model_info": {"id": "daily-test-id"}
                | ({} if setting is None else {"tpm_counts_cached_tokens": setting})
            },
            "metadata": {"model_info": {"id": "another-deployment", "tpm_counts_cached_tokens": False}},
        },
        "standard_logging_object": {
            "model_id": "daily-test-id",
            "total_tokens": _CACHED_RESPONSE_TOKENS,
            "hidden_params": {"litellm_model_name": "gpt-4.1-mini"},
            "metadata": {"usage_object": usage_object},
        },
    }


def _minute_and_day_tokens(usage: RouterUsage) -> tuple[object, object]:
    return (
        usage.get_local(UsageCounter.for_deployment("daily-test-id", "gpt-4.1-mini", "tpm", "23-59")),
        usage.get_local(UsageCounter.for_deployment("daily-test-id", "gpt-4.1-mini", "tpd", "2026-10-28")),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("setting", "minute_tokens"),
    [
        pytest.param(None, _CACHED_RESPONSE_TOKENS, id="unset-counts-cache-reads"),
        pytest.param(True, _CACHED_RESPONSE_TOKENS, id="true-counts-cache-reads"),
        pytest.param(False, _CACHED_RESPONSE_TOKENS - _CACHE_READ_TOKENS, id="false-leaves-cache-reads-out"),
    ],
)
async def test_tpm_counts_cached_tokens_decides_whether_cache_reads_spend_the_deployment_tpm_and_never_its_tpd(
    setting: bool | None, minute_tokens: int, sync_mode: bool
) -> None:
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    kwargs: Final = _cached_success_kwargs(setting, _CACHED_USAGE)

    if sync_mode:
        check.log_success_event(kwargs, None, None, None)
    else:
        await check.async_log_success_event(kwargs, None, None, None)

    assert _minute_and_day_tokens(usage) == (minute_tokens, _CACHED_RESPONSE_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported_cache_reads",
    [pytest.param(-_CACHE_READ_TOKENS, id="negative"), pytest.param(float("inf"), id="infinite")],
)
async def test_a_cache_read_count_no_response_can_have_takes_nothing_off_the_tpm_of_a_deployment_that_excludes_them(
    reported_cache_reads: float,
) -> None:
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    impossible_usage: Final = {"prompt_tokens_details": {"cached_tokens": reported_cache_reads}}

    await check.async_log_success_event(_cached_success_kwargs(False, impossible_usage), None, None, None)

    assert _minute_and_day_tokens(usage) == (_CACHED_RESPONSE_TOKENS, _CACHED_RESPONSE_TOKENS)


@pytest.mark.asyncio
async def test_cache_reads_above_the_prompt_tokens_take_nothing_off_the_tpm_of_a_deployment_that_excludes_them():
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    more_cache_reads_than_prompt: Final = {
        "prompt_tokens": 40,
        "completion_tokens": 10,
        "total_tokens": _CACHED_RESPONSE_TOKENS,
        "prompt_tokens_details": {"cached_tokens": _CACHED_RESPONSE_TOKENS},
    }

    await check.async_log_success_event(_cached_success_kwargs(False, more_cache_reads_than_prompt), None, None, None)

    assert _minute_and_day_tokens(usage) == (_CACHED_RESPONSE_TOKENS, _CACHED_RESPONSE_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage_object",
    [
        pytest.param(
            {
                "prompt_tokens": 60,
                "completion_tokens": 10,
                "total_tokens": _CACHED_RESPONSE_TOKENS,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
            id="total-below-prompt-plus-output",
        ),
        pytest.param(
            {
                "total_tokens": _CACHED_RESPONSE_TOKENS,
                "input_tokens_details": {"cached_tokens": _CACHED_RESPONSE_TOKENS},
            },
            id="no-prompt-or-output-count",
        ),
        pytest.param(
            {
                "prompt_tokens": 100,
                "completion_tokens": -50,
                "total_tokens": _CACHED_RESPONSE_TOKENS,
                "prompt_tokens_details": {"cached_tokens": _CACHED_RESPONSE_TOKENS},
            },
            id="negative-output-count",
        ),
    ],
)
async def test_a_total_that_already_leaves_cache_reads_out_is_counted_whole_by_a_deployment_that_excludes_them(
    usage_object: dict[str, object],
):
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))

    await check.async_log_success_event(_cached_success_kwargs(False, usage_object), None, None, None)

    assert _minute_and_day_tokens(usage) == (_CACHED_RESPONSE_TOKENS, _CACHED_RESPONSE_TOKENS)


@pytest.mark.asyncio
async def test_cache_reads_of_an_anthropic_messages_response_stay_out_of_the_tpm_of_a_deployment_that_excludes_them():
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    anthropic_response: Final = {
        "usage": {
            "input_tokens": 5,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": _CACHE_READ_TOKENS,
            "output_tokens": 5,
        }
    }

    await check.async_log_success_event(_cached_success_kwargs(False, None), anthropic_response, None, None)

    assert _minute_and_day_tokens(usage) == (_CACHED_RESPONSE_TOKENS - _CACHE_READ_TOKENS, _CACHED_RESPONSE_TOKENS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_setting", "request_setting", "minute_tokens"),
    [
        pytest.param({"tpm_counts_cached_tokens": False}, True, 20, id="deployment-excludes-request-cannot-include"),
        pytest.param({}, False, 50, id="deployment-unset-request-cannot-exclude"),
    ],
)
async def test_only_the_deployment_decides_whether_cache_reads_spend_its_tpm(
    deployment_setting: dict[str, bool], request_setting: bool, minute_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "cached-group",
                "litellm_params": {
                    "model": "anthropic/claude-opus-5-5",
                    "api_key": "k",
                    "api_base": "https://cached.invalid",
                    "tpm": 1000,
                    **deployment_setting,
                },
                "model_info": {"id": "cached-deployment"},
            }
        ],
        num_retries=0,
    )
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    router.optional_callbacks = [check]
    litellm.logging_callback_manager.add_litellm_callback(check)
    answer: Final = {
        "id": "msg_cached",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 15,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 30,
            "output_tokens": 5,
        },
    }
    try:
        with respx.mock(assert_all_called=False) as upstream:
            sent: Final = upstream.post(url__startswith="https://cached.invalid").mock(
                return_value=httpx.Response(200, json=answer)
            )
            await router.acompletion(  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped
                model="cached-group",
                messages=[{"role": "user", "content": "hi"}],
                tpm_counts_cached_tokens=request_setting,
                metadata={"tpm_counts_cached_tokens": request_setting},
                litellm_metadata={
                    "model_info": {"id": "cached-deployment", "tpm_counts_cached_tokens": request_setting}
                },
            )
            logged: Final = await _tokens_once_logged(
                usage, UsageCounter.for_deployment("cached-deployment", "anthropic/claude-opus-5-5", "tpm", "23-59")
            )
    finally:
        router.discard()

    assert logged == minute_tokens
    assert b"tpm_counts_cached_tokens" not in sent.calls.last.request.content


def _cached_failure_kwargs(setting: bool | None) -> dict[str, object]:
    success: Final = _cached_success_kwargs(setting, _CACHED_USAGE)
    params: Final = success["litellm_params"]
    logged: Final = success["standard_logging_object"]
    assert isinstance(params, dict) and isinstance(logged, dict)
    return {
        "litellm_params": {**params, "litellm_metadata": {**params["litellm_metadata"], "deployment": "gpt-4.1-mini"}},
        "standard_logging_object": {**logged, "status": "failure"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("setting", "minute_tokens"),
    [
        pytest.param(None, _CACHED_RESPONSE_TOKENS, id="unset-counts-cache-reads"),
        pytest.param(True, _CACHED_RESPONSE_TOKENS, id="true-counts-cache-reads"),
        pytest.param(False, _CACHED_RESPONSE_TOKENS - _CACHE_READ_TOKENS, id="false-leaves-cache-reads-out"),
    ],
)
async def test_a_billed_failure_spends_the_tpm_an_identical_success_would_and_its_whole_total_of_the_tpd(
    setting: bool | None, minute_tokens: int, sync_mode: bool
) -> None:
    failed: Final = _memory_usage()
    succeeded: Final = _memory_usage()
    failure: Final = _cached_failure_kwargs(setting)
    success: Final = _cached_success_kwargs(setting, _CACHED_USAGE)

    if sync_mode:
        _check(failed, clock=Clock(DAY_ONE)).log_failure_event(failure, None, None, None)
        _check(succeeded, clock=Clock(DAY_ONE)).log_success_event(success, None, None, None)
    else:
        await _check(failed, clock=Clock(DAY_ONE)).async_log_failure_event(failure, None, None, None)
        await _check(succeeded, clock=Clock(DAY_ONE)).async_log_success_event(success, None, None, None)

    assert _minute_and_day_tokens(failed) == _minute_and_day_tokens(succeeded)
    assert _minute_and_day_tokens(failed) == (minute_tokens, _CACHED_RESPONSE_TOKENS)


_FAILED_ATTEMPT_USAGE: Final = Usage(
    prompt_tokens=90, completion_tokens=10, total_tokens=100, prompt_tokens_details={"cached_tokens": 60}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("setting", "minute_tokens"),
    [
        pytest.param(None, _CACHED_RESPONSE_TOKENS, id="unset-counts-its-own-cache-reads"),
        pytest.param(False, _CACHED_RESPONSE_TOKENS - _CACHE_READ_TOKENS, id="false-leaves-out-only-its-own"),
    ],
)
async def test_a_retried_success_leaves_out_only_its_own_cache_reads_after_an_attempt_counted_on_failure(
    setting: bool | None, minute_tokens: int, sync_mode: bool
) -> None:
    usage: Final = _memory_usage()
    check: Final = _check(usage, clock=Clock(DAY_ONE))
    combined_total: Final = _CACHED_RESPONSE_TOKENS + _FAILED_ATTEMPT_USAGE.total_tokens
    success: Final = _cached_success_kwargs(
        setting,
        {
            "prompt_tokens": 45 + _FAILED_ATTEMPT_USAGE.prompt_tokens,
            "completion_tokens": 5 + _FAILED_ATTEMPT_USAGE.completion_tokens,
            "total_tokens": combined_total,
            "prompt_tokens_details": {"cached_tokens": _CACHE_READ_TOKENS + 60},
        },
    )
    logged: Final = success["standard_logging_object"]
    assert isinstance(logged, dict)
    retried: Final = {
        **success,
        "standard_logging_object": {**logged, "total_tokens": combined_total},
        "failure_logged_cost_billed_on_success": FailureLoggedCost(0.5, (_FAILED_ATTEMPT_USAGE,)),
    }

    if sync_mode:
        check.log_success_event(retried, None, None, None)
    else:
        await check.async_log_success_event(retried, None, None, None)

    assert _minute_and_day_tokens(usage) == (minute_tokens, _CACHED_RESPONSE_TOKENS)


_LEAVES_CACHE_READS_OUT: Final = {"tpm_counts_cached_tokens": False}
_REFUSAL_READING_FROM_CACHE: Final = {
    "promptTokenCount": 900,
    "candidatesTokenCount": 100,
    "totalTokenCount": 1000,
    "cachedContentTokenCount": 600,
}
_SERVED_READING_FROM_CACHE: Final = {
    "promptTokenCount": 200,
    "candidatesTokenCount": 100,
    "totalTokenCount": 300,
    "cachedContentTokenCount": 150,
}


def _image_minute_and_day_tokens(router: Router, deployment_id: str) -> tuple[object, object]:
    check: Final = next(
        callback for callback in router.optional_callbacks or [] if isinstance(callback, ModelRateLimitingCheck)
    )
    return (
        check.usage.get_local(
            UsageCounter.for_deployment(deployment_id, "gemini/gemini-3.1-flash-image", "tpm", "23-59")
        ),
        check.usage.get_local(
            UsageCounter.for_deployment(deployment_id, "gemini/gemini-3.1-flash-image", "tpd", "2026-10-28")
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refuser_setting", "backup_setting", "refuser_minute_tokens", "backup_minute_tokens"),
    [
        pytest.param({}, {}, 1000, 300, id="both-count-cache-reads"),
        pytest.param(_LEAVES_CACHE_READS_OUT, _LEAVES_CACHE_READS_OUT, 400, 150, id="both-leave-cache-reads-out"),
        pytest.param(_LEAVES_CACHE_READS_OUT, {}, 400, 300, id="only-the-refuser-leaves-cache-reads-out"),
        pytest.param({}, _LEAVES_CACHE_READS_OUT, 1000, 150, id="only-the-backup-leaves-cache-reads-out"),
    ],
)
async def test_a_fallback_after_a_refused_image_spends_each_attempts_cache_reads_by_its_own_deployments_setting(
    monkeypatch: pytest.MonkeyPatch,
    refuser_setting: dict[str, bool],
    backup_setting: dict[str, bool],
    refuser_minute_tokens: int,
    backup_minute_tokens: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            _gemini_image_deployment("refuser", refuser_setting),
            _gemini_image_deployment("backup", backup_setting),
        ],
        fallbacks=[{"refuser": ["backup"]}],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )
    _pin_rate_limit_minute(router)

    try:
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__startswith="https://refuser.invalid").mock(
                return_value=httpx.Response(
                    200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _REFUSAL_READING_FROM_CACHE}
                )
            )
            upstream.post(url__startswith="https://backup.invalid").mock(
                return_value=httpx.Response(
                    200, json={"candidates": [_SERVED_IMAGE], "usageMetadata": _SERVED_READING_FROM_CACHE}
                )
            )
            await _served_image_from(router, _refused_request_on_a_shared_logging_object("aimage_generation"))
        counted: Final = (
            _image_minute_and_day_tokens(router, "refuser"),
            _image_minute_and_day_tokens(router, "backup"),
        )
    finally:
        router.discard()

    assert counted == ((refuser_minute_tokens, 1000), (backup_minute_tokens, 300))
