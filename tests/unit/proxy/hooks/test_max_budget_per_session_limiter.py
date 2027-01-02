"""
Unit Tests for the per-session budget limiter for the proxy.

Tests that session-scoped budget tracking works correctly:
- Enforces max_budget_per_session per session_id (read from agent litellm_params)
- Different sessions have independent budgets
- Requests under budget pass through
- Requests without agent_id pass through
"""

import time
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock, patch

import httpx2 as httpx
import logging
import pytest
import respx
from fastapi import HTTPException, Request

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.caching.redis_cache import _redis_circuit_breaker_guard
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.hooks.max_budget_per_session_limiter import (
    PROXY_MaxBudgetPerSessionHandler,
)
from litellm.proxy.litellm_pre_call_utils import get_metadata_variable_name
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import HttpPassThroughEndpointHelpers
from litellm.proxy.utils import InternalUsageCache
from litellm.types.agents import AgentResponse
from litellm.types.utils import ModelResponse, Usage
from litellm.types.videos.utils import POLLED_VIDEO_STATUS_KWARG


def _make_mock_agent(max_budget_per_session: float) -> AgentResponse:
    return AgentResponse(
        agent_id="agent-budget-123",
        agent_name="budget-agent",
        litellm_params={"max_budget_per_session": max_budget_per_session},
        agent_card_params={"name": "budget-agent", "version": "1.0.0"},
    )


@pytest.mark.asyncio
async def test_budget_per_session_under_budget_passes():
    """
    Requests under budget should pass through without error.
    """
    local_cache = DualCache()
    handler = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key-budget",
        agent_id="agent-budget-123",
    )

    mock_agent = _make_mock_agent(max_budget_per_session=5.0)

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = mock_agent

        result = await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"metadata": {"session_id": "session-budget-1"}},
            call_type="",
        )
        assert result is None


@pytest.mark.asyncio
async def test_budget_per_session_exceeds_budget():
    """
    After accumulating spend beyond max_budget_per_session, the next
    pre-call check should raise 429.
    """
    local_cache = DualCache()
    handler = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key-budget",
        agent_id="agent-budget-123",
    )

    session_id = "session-over-budget"
    cache_key = handler._make_cache_key(session_id)
    await handler._increment_spend(cache_key, 1.50)

    mock_agent = _make_mock_agent(max_budget_per_session=1.0)

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = mock_agent

        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=local_cache,
                data={"metadata": {"session_id": session_id}},
                call_type="",
            )
        assert exc_info.value.status_code == 429
        assert "budget exceeded" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_budget_per_session_independent_sessions():
    """
    Different session_ids have independent budget counters.
    Exhausting session A does not affect session B.
    """
    local_cache = DualCache()
    handler = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key-budget",
        agent_id="agent-budget-123",
    )

    cache_key_a = handler._make_cache_key("session-A")
    await handler._increment_spend(cache_key_a, 3.0)

    mock_agent = _make_mock_agent(max_budget_per_session=2.0)

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = mock_agent

        # Session A should be blocked
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=local_cache,
                data={"metadata": {"session_id": "session-A"}},
                call_type="",
            )
        assert exc_info.value.status_code == 429

        # Session B should still pass
        result = await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"metadata": {"session_id": "session-B"}},
            call_type="",
        )
        assert result is None


@pytest.mark.asyncio
async def test_repeated_polls_of_a_finished_job_charge_the_session_once():
    from openai.types import Batch

    from litellm.types.videos.main import VideoObject

    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    video = VideoObject(id="job-1", object="video", status="completed")
    batch = Batch(
        id="job-1",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-1",
        object="batch",
        status="completed",
        output_file_id="file-out",
    )
    polls = (("avideo_status", video, 0.4), ("aretrieve_batch", batch, 0.1), ("acompletion", None, 0.01))

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        for call_type, response_obj, cost in polls * 3:
            await handler.async_log_success_event(
                {
                    "call_type": call_type,
                    "response_cost": cost,
                    POLLED_VIDEO_STATUS_KWARG: "completed",
                    "litellm_params": {"metadata": {"session_id": "session-jobs", "agent_id": "agent-budget-123"}},
                },
                response_obj,
                None,
                None,
            )

    spend = await handler._get_current_spend(handler._make_cache_key("session-jobs"))
    assert spend == pytest.approx(0.4 + 0.1 + 3 * 0.01)


@pytest.mark.asyncio
async def test_a_batch_retrieve_before_its_cost_is_final_charges_the_session_nothing():
    from openai.types import Batch

    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))

    def polled(status: str, output_file_id: str | None = None) -> Batch:
        return Batch(
            id="batch-1",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="file-1",
            object="batch",
            status=status,
            output_file_id=output_file_id,
        )

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        for response_obj, cost in (
            (polled("in_progress"), 0.01),
            (polled("completed"), 0.01),
            (polled("completed", "file-out"), 0.25),
            (polled("completed", "file-out"), 0.25),
        ):
            await handler.async_log_success_event(
                {
                    "call_type": "aretrieve_batch",
                    "response_cost": cost,
                    "litellm_params": {"metadata": {"session_id": "session-batch", "agent_id": "agent-budget-123"}},
                },
                response_obj,
                None,
                None,
            )

    spend: Final = await handler._get_current_spend(handler._make_cache_key("session-batch"))
    assert spend == pytest.approx(0.25)


def _video_poll(
    video_cost: float, guardrail_cost: float = 0.0, session_id: str = "session-jobs", status: str = "completed"
) -> dict[str, object]:
    return {
        "call_type": "avideo_status",
        "response_cost": video_cost,
        POLLED_VIDEO_STATUS_KWARG: status,
        "standard_logging_object": {
            "response_cost": video_cost + guardrail_cost,
            "guardrail_information": [{"guardrail_name": "priced", "guardrail_cost": guardrail_cost}],
        },
        "litellm_params": {"metadata": {"session_id": session_id, "agent_id": "agent-budget-123"}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("video_cost", "guardrail_cost"),
    [(0.40, 0.01), (0.05, 0.10)],
    ids=["video_costs_more_than_its_guardrail", "video_costs_no_more_than_its_guardrail"],
)
async def test_every_video_poll_pays_its_guardrail_and_only_the_finished_poll_pays_the_session_for_the_video(
    video_cost: float, guardrail_cost: float
):
    from litellm.types.videos.main import VideoObject

    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    completed_polls: Final = 3

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        await handler.async_log_success_event(
            _video_poll(0.0, guardrail_cost=guardrail_cost, status="in_progress"),
            VideoObject(id="job-1", object="video", status="in_progress"),
            None,
            None,
        )
        for _ in range(completed_polls):
            await handler.async_log_success_event(
                _video_poll(video_cost, guardrail_cost=guardrail_cost),
                VideoObject(id="job-1", object="video", status="completed"),
                None,
                None,
            )

    spend = await handler._get_current_spend(handler._make_cache_key("session-jobs"))
    assert spend == pytest.approx(video_cost + (1 + completed_polls) * guardrail_cost)


class _ClockedRedis:
    """The Redis calls the session limiter makes, on a clock the test moves."""

    def __init__(self) -> None:
        self.now = 0.0
        self.entries: Mapping[str, tuple[float, float | None]] = MappingProxyType({})
        self.scripts_fail = False

    def _live(self, key: str) -> tuple[float, float | None] | None:
        entry = self.entries.get(key)
        if entry is None or (entry[1] is not None and entry[1] <= self.now):
            return None
        return entry

    def _store(self, key: str, value: float, expires_at: float | None) -> float:
        self.entries = MappingProxyType({**self.entries, key: (value, expires_at)})
        return value

    async def async_get_cache(self, key: str, **kwargs: object) -> float | None:
        entry = self._live(key)
        return None if entry is None else entry[0]

    async def async_increment(
        self, key: str, value: float, ttl: int | None = None, parent_otel_span: object = None, refresh_ttl: bool = False
    ) -> float:
        live = self._live(key)
        kept_expiry = None if live is None else live[1]
        expires_at = kept_expiry if ttl is None or (live is not None and not refresh_ttl) else self.now + ttl
        return self._store(key, value + (0.0 if live is None else live[0]), expires_at)

    def _increment_expiring_on_first_write(self, key: str, amount: float, ttl: float) -> float:
        live = self._live(key)
        expires_at = self.now + ttl if live is None else live[1]
        return self._store(key, amount + (0.0 if live is None else live[0]), expires_at)

    def async_register_script(self, script: str):
        async def run(keys: list[str], args: list[object]) -> float:
            if self.scripts_fail:
                raise ConnectionError("Redis dropped the script call")
            if len(keys) == 1:
                return self._increment_expiring_on_first_write(keys[0], float(str(args[0])), float(str(args[1])))
            marker = self._live(keys[1])
            polls = self._store(keys[1], 1.0 + (0.0 if marker is None else marker[0]), self.now + float(str(args[2])))
            amount = float(str(args[0] if polls == 1 else args[1]))
            if amount > 0:
                self._increment_expiring_on_first_write(keys[0], amount, float(str(args[2])))
            return amount

        return run


@pytest.mark.asyncio
async def test_a_finished_video_polled_without_pause_is_not_charged_again_once_the_session_window_rolls_over():
    from litellm.types.videos.main import VideoObject

    redis = _ClockedRedis()
    handler = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=redis))  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    )
    video = VideoObject(id="job-1", object="video", status="completed")
    chat = {
        "call_type": "acompletion",
        "response_cost": 0.01,
        "litellm_params": {"metadata": {"session_id": "session-jobs", "agent_id": "agent-budget-123"}},
    }

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        for _ in range(3):
            await handler.async_log_success_event(_video_poll(0.4), video, None, None)
            redis.now += 0.6 * handler.ttl
        await handler.async_log_success_event(chat, None, None, None)

    assert await handler._get_current_spend(handler._make_cache_key("session-jobs")) == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_a_finished_video_whose_charge_missed_redis_is_charged_on_the_next_poll_once_redis_answers():
    from litellm.types.videos.main import VideoObject

    redis: Final = _ClockedRedis()
    handler: Final = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=redis))  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    )
    video: Final = VideoObject(id="job-1", object="video", status="completed")

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        redis.scripts_fail = True
        await handler.async_log_success_event(_video_poll(0.4), video, None, None)
        redis.scripts_fail = False
        for _ in range(2):
            await handler.async_log_success_event(_video_poll(0.4), video, None, None)

    assert await handler._get_current_spend(handler._make_cache_key("session-jobs")) == pytest.approx(0.4)


@pytest.mark.asyncio
@pytest.mark.parametrize("response_cost", [float("nan"), float("inf"), True])
async def test_a_cost_that_is_not_a_finite_number_leaves_the_session_spend_alone(response_cost):
    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    cache_key = handler._make_cache_key("session-unpriced")
    await handler._increment_spend(cache_key, 0.25)

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        await handler.async_log_success_event(
            {
                "call_type": "acompletion",
                "response_cost": response_cost,
                "litellm_params": {"metadata": {"session_id": "session-unpriced", "agent_id": "agent-budget-123"}},
            },
            None,
            None,
            None,
        )

    assert await handler._get_current_spend(cache_key) == 0.25


_IMAGE_REFUSAL: Final = {
    "candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}],
    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16},
}


def _refusal_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=_IMAGE_REFUSAL)


async def _session_spend_after_refusals(monkeypatch, deployments: int) -> float:
    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [handler])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    groups: Final = tuple(f"image-{index}" for index in range(deployments))
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": f"https://{group}.invalid/v1",
                },
            }
            for group in groups
        ],
        fallbacks=[{groups[0]: list(groups[1:])}],
        num_retries=0,
    )
    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model=groups[0],
        prompt="a single small red dot",
        litellm_call_id=f"session-refusals-{deployments}",
        metadata={"session_id": "session-images", "agent_id": "agent-budget-123"},
    )
    with (
        patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry,
        respx.mock(assert_all_called=False) as upstream,
    ):
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        upstream.post(url__regex=r"https://image-\d+\.invalid/").mock(side_effect=_refusal_reply)
        with pytest.raises(litellm.ContentPolicyViolationError):
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
    return await handler._get_current_spend(handler._make_cache_key("session-images"))


@pytest.mark.asyncio
async def test_every_billed_image_refusal_of_a_fallback_chain_counts_toward_the_session_budget(monkeypatch):
    one_refusal: Final = await _session_spend_after_refusals(monkeypatch, deployments=1)
    refused_by_every_fallback: Final = await _session_spend_after_refusals(monkeypatch, deployments=3)

    assert one_refusal > 0
    assert refused_by_every_fallback == pytest.approx(3 * one_refusal)


@pytest.mark.asyncio
async def test_a_failure_the_provider_billed_uses_up_the_session_budget():
    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    session_metadata: Final = {"session_id": "session-refused-stream", "agent_id": "agent-budget-123"}

    global_agent_registry.register_agent(_make_mock_agent(max_budget_per_session=1.0))
    try:
        await handler.async_log_failure_event(
            {"call_type": "anthropic_messages", "response_cost": 1.5, "litellm_params": {"metadata": session_metadata}},
            None,
            None,
            None,
        )
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test-key-budget", agent_id="agent-budget-123"),
                cache=DualCache(),
                data={"metadata": {"session_id": "session-refused-stream"}},
                call_type="",
            )
    finally:
        global_agent_registry.deregister_agent(agent_name="budget-agent")

    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_the_session_a_call_is_charged_to_is_the_one_checked_when_the_body_names_another():
    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    request: Final = {
        "metadata": {"session_id": "session-from-body"},
        "litellm_metadata": {"session_id": "session-from-header", "agent_id": "agent-budget-123"},
    }

    global_agent_registry.register_agent(_make_mock_agent(max_budget_per_session=1.0))
    try:
        await handler.async_log_success_event(
            {
                "call_type": "aresponses",
                "response_cost": 1.5,
                "litellm_params": {"metadata": request["litellm_metadata"]},
            },
            None,
            None,
            None,
        )
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", agent_id="agent-budget-123"),
                cache=DualCache(),
                data=request,
                call_type="aresponses",
            )
    finally:
        global_agent_registry.deregister_agent(agent_name="budget-agent")

    assert exc_info.value.status_code == 429
    assert "session-from-header" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_a_retry_counts_the_follow_up_its_failure_already_billed_once_toward_the_session():
    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="session-retry",
        function_id="session-retry",
        dynamic_async_success_callbacks=[handler],
        dynamic_async_failure_callbacks=[handler],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"metadata": {"session_id": "session-retry", "agent_id": "agent-budget-123"}},
        custom_llm_provider="openai",
    )
    earlier_attempt: Final = (Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500), 0.5)
    served: Final = ModelResponse(
        model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )
    now: Final = datetime.now()

    with patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry") as mock_registry:
        mock_registry.get_agent_by_id.return_value = _make_mock_agent(max_budget_per_session=5.0)
        logging_obj.record_served_rounds_for_failure((earlier_attempt,))
        await logging_obj.async_failure_handler(Exception("the agentic follow-up failed"), "", now, now)
        logging_obj.carry_failed_attempt_usage()
        await logging_obj.async_success_handler(served, now, now)

    spend = await handler._get_current_spend(handler._make_cache_key("session-retry"))
    assert spend == pytest.approx(earlier_attempt[1] + litellm.completion_cost(served, model="gpt-4o-mini"))


@pytest.mark.asyncio
async def test_no_agent_id_passes():
    """
    When no agent_id is set on the key, all requests pass through.
    """
    local_cache = DualCache()
    handler = PROXY_MaxBudgetPerSessionHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key-no-agent",
    )

    result = await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"metadata": {"session_id": "any-session"}},
        call_type="",
    )
    assert result is None


class _OpenBreakerRedis:
    def __init__(self) -> None:
        from litellm._service_logger import ServiceLogging
        from litellm.caching.redis_cache import RedisHealth
        from litellm.redis.store_settings import RedisBreakerSettings
        from litellm.rust_bridge._rust import RedisBreaker

        breaker: Final = RedisBreaker(
            RedisBreakerSettings(failure_threshold=1, recovery_timeout=60.0, timeout_min_duration=5.0)
        )
        breaker.record_failure(False)
        self._health = RedisHealth(breaker, ServiceLogging())

    @_redis_circuit_breaker_guard
    async def async_get_cache(self, key, **kwargs):
        raise AssertionError("never reached")

    def async_register_script(self, script):
        @_redis_circuit_breaker_guard
        async def refused(_self, keys, args):
            raise AssertionError("never reached")

        return lambda keys, args: refused(self, keys, args)


@pytest.mark.asyncio
async def test_an_open_circuit_breaker_reads_session_spend_locally_without_a_warning(caplog):
    cache = DualCache(redis_cache=_OpenBreakerRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    handler = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(cache))
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        spend = await handler._get_current_spend("{session_budget:quiet}:spend")

    assert spend == 0.0
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert any("circuit breaker is open" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_metadata",
    [{"session_id": "session-from-litellm-metadata"}, "not an object"],
    ids=["names another session", "is not an object"],
)
async def test_a_pass_through_call_is_refused_once_the_session_it_is_charged_to_is_over_budget(
    litellm_metadata: object,
):
    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    auth: Final = UserAPIKeyAuth(api_key="<API_KEY>", agent_id="agent-budget-123")
    body: Final[Mapping[str, object]] = {
        "metadata": {"session_id": "session-from-metadata", "agent_id": "agent-budget-123"},
        "litellm_metadata": litellm_metadata,
    }
    logged: Final = HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(
        request=Request(
            {"type": "http", "method": "POST", "path": "/anthropic/v1/messages", "headers": [], "query_string": b""}
        ),
        user_api_key_dict=auth,
        passthrough_logging_payload={},
        logging_obj=MagicMock(),
        _parsed_body=dict(body),
    )

    global_agent_registry.register_agent(_make_mock_agent(max_budget_per_session=1.0))
    try:
        await handler.async_log_success_event(
            {
                "call_type": "pass_through_endpoint",
                "response_cost": 1.5,
                "litellm_params": {
                    "metadata": {**logged["litellm_params"]["metadata"], "agent_id": "agent-budget-123"}
                },
            },
            None,
            None,
            None,
        )
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=auth, cache=DualCache(), data=dict(body), call_type="pass_through_endpoint"
            )
    finally:
        global_agent_registry.deregister_agent(agent_name="budget-agent")

    assert exc_info.value.status_code == 429
    assert "session-from-metadata" in str(exc_info.value.detail)


async def _spend_then_ask_again(
    charged: dict[str, object], asked: dict[str, object], call_type: str = "aresponses"
) -> None:
    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    global_agent_registry.register_agent(_make_mock_agent(max_budget_per_session=1.0))
    try:
        await handler.async_log_success_event(
            {
                "call_type": call_type,
                "response_cost": 1.5,
                "litellm_params": {"metadata": {**charged, "agent_id": "agent-budget-123"}},
            },
            None,
            None,
            None,
        )
        await handler.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", agent_id="agent-budget-123"),
            cache=DualCache(),
            data=asked,
            call_type=call_type,
        )
    finally:
        global_agent_registry.deregister_agent(agent_name="budget-agent")


def _body_session(session_id: str, litellm_session_id: str | None) -> dict[str, object]:
    return {
        "metadata": {"session_id": session_id},
        "litellm_metadata": {
            "session_id": litellm_session_id,
            "requester_metadata": {"session_id": session_id},
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("litellm_session_id", ["", None])
async def test_the_body_session_is_capped_on_its_own_when_litellm_metadata_names_none(litellm_session_id: str | None):
    first: Final = _body_session("session-one", litellm_session_id)
    second: Final = _body_session("session-two", litellm_session_id)

    with pytest.raises(HTTPException) as exc_info:
        await _spend_then_ask_again(charged=first["litellm_metadata"], asked=first)
    await _spend_then_ask_again(charged=first["litellm_metadata"], asked=second)

    assert exc_info.value.status_code == 429
    assert "session-one" in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_an_empty_session_id_does_not_escape_the_cap(bucket: str):
    with pytest.raises(HTTPException) as exc_info:
        await _spend_then_ask_again(charged={"session_id": ""}, asked={bucket: {"session_id": ""}})

    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_a_nested_requester_session_does_not_hide_the_session_pass_through_charges():
    metadata: Final = {"requester_metadata": {"session_id": "never-charged"}}
    litellm_metadata: Final = {"session_id": "charged-session"}

    with pytest.raises(HTTPException) as exc_info:
        await _spend_then_ask_again(
            charged={**litellm_metadata, **metadata},
            asked={"metadata": metadata, "litellm_metadata": litellm_metadata},
            call_type="pass_through_endpoint",
        )

    assert exc_info.value.status_code == 429
    assert "charged-session" in str(exc_info.value.detail)


def _logged_call(data: Mapping[str, object], call_type: str) -> dict[str, object]:
    logging_obj: Final = LitellmLogging(
        model="bedrock-claude",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-1",
        function_id="function-1",
    )
    logging_obj.update_from_kwargs(kwargs=dict(data), model="bedrock-claude")
    return {**logging_obj.model_call_details, "call_type": call_type, "response_cost": 1.5}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "call_type"),
    [
        ("/openai/deployments/bedrock-claude/chat/completions", "acompletion"),
        ("/engines/bedrock-claude/chat/completions", "acompletion"),
        ("/engines/bedrock-claude/completions", "atext_completion"),
        ("/openai/deployments/bedrock-embed/embeddings", "aembedding"),
    ],
)
async def test_a_chat_style_call_that_names_two_sessions_is_refused_once_the_charged_one_is_over_budget(
    path: str, call_type: str
):
    request: Final = Request({"type": "http", "method": "POST", "path": path, "headers": [], "query_string": b""})
    header_bucket: Final = get_metadata_variable_name(request)
    body_bucket: Final = "metadata" if header_bucket == "litellm_metadata" else "litellm_metadata"
    sessions: Final = {
        header_bucket: {"session_id": "session-from-header"},
        body_bucket: {"session_id": "session-from-body"},
    }
    asked: Final = {**sessions, "metadata": {**sessions["metadata"], "agent_id": "agent-budget-123"}}
    handler: Final = PROXY_MaxBudgetPerSessionHandler(internal_usage_cache=InternalUsageCache(DualCache()))

    global_agent_registry.register_agent(_make_mock_agent(max_budget_per_session=1.0))
    try:
        await handler.async_log_success_event(_logged_call(asked, call_type), None, None, None)
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", agent_id="agent-budget-123"),
                cache=DualCache(),
                data=asked,
                call_type=call_type,
            )
    finally:
        global_agent_registry.deregister_agent(agent_name="budget-agent")

    assert exc_info.value.status_code == 429
