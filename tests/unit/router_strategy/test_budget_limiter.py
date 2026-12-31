"""
Spend tracking in RouterBudgetLimiting.async_log_success_event.

Only chat completions puts custom_llm_provider into litellm_params. The responses,
anthropic_messages, embedding and rerank surfaces leave it unset, which used to make
the callback raise before any spend was recorded, so those budgets never moved.
"""

import json
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime, timezone
from functools import partial
from types import MappingProxyType
from typing import Final

import httpx
import litellm
import pytest
import respx

from litellm import Router
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.router_strategy.budget_limiter import RouterBudgetLimiting
from litellm.types.utils import BudgetConfig, CallTypes, ModelResponse, Usage
from litellm.types.videos.utils import POLLED_VIDEO_STATUS_KWARG
import sys, os, asyncio, time, random


@pytest.fixture
def disable_budget_sync(monkeypatch):
    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(
        "litellm.router_strategy.budget_limiter.RouterBudgetLimiting.periodic_sync_in_memory_spend_with_redis",
        noop,
    )


def _success_kwargs(
    *,
    provider_in_litellm_params: str | None,
    provider_in_payload: str | None,
    call_type: str = "aresponses",
    response_cost: float = 0.25,
    model_id: str = "deployment-1",
    guardrail_information: tuple[dict[str, object], ...] = (),
) -> dict[str, object]:
    provider_params: Final[dict[str, str]] = (
        {} if provider_in_litellm_params is None else {"custom_llm_provider": provider_in_litellm_params}
    )
    litellm_params: Final[dict[str, str]] = {"model": "openai/gpt-4o", **provider_params}

    return {
        "call_type": call_type,
        "litellm_params": litellm_params,
        "standard_logging_object": {
            "response_cost": response_cost,
            "model_id": model_id,
            "custom_llm_provider": provider_in_payload,
            "guardrail_information": guardrail_information,
        },
    }


async def _log_success(limiter: RouterBudgetLimiting, kwargs: dict[str, object]) -> None:
    await limiter.async_log_success_event(kwargs=kwargs, response_obj=None, start_time=None, end_time=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type", ["aresponses", "_aresponses_websocket", "anthropic_messages", "aembedding", "arerank"]
)
async def test_provider_spend_tracked_when_litellm_params_omits_provider(disable_budget_sync, call_type):
    """Non-chat surfaces carry the provider only on the standard logging payload."""
    limiter = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await _log_success(
        limiter,
        _success_kwargs(
            provider_in_litellm_params=None,
            provider_in_payload="openai",
            call_type=call_type,
        ),
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") == 0.25


@pytest.mark.asyncio
async def test_chat_completions_spend_still_tracked(disable_budget_sync):
    """Chat completions fills in both sources and must keep accumulating."""
    limiter = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await _log_success(
        limiter,
        _success_kwargs(
            provider_in_litellm_params="openai",
            provider_in_payload="openai",
            call_type="acompletion",
        ),
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") == 0.25


@pytest.mark.asyncio
async def test_budget_of_other_provider_is_untouched(disable_budget_sync):
    """A provider without its own budget must not bleed into a configured one."""
    limiter = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await _log_success(
        limiter,
        _success_kwargs(provider_in_litellm_params=None, provider_in_payload="anthropic"),
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") in (None, 0.0)


@pytest.mark.asyncio
async def test_a_failure_the_provider_billed_counts_toward_the_provider_budget(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await limiter.async_log_failure_event(
        kwargs=_success_kwargs(
            provider_in_litellm_params=None, provider_in_payload="openai", call_type="anthropic_messages"
        ),
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") == 0.25


_EARLIER_ATTEMPT: Final = (Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500), 0.5)
_SERVED: Final = ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))


def _openai_attempt(
    limiter: RouterBudgetLimiting, *, stream: bool, call_id: str, request_params: Mapping[str, object] = MappingProxyType({})
) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[limiter],
        dynamic_async_failure_callbacks=[limiter],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params=dict(request_params),
        litellm_params={"metadata": {}},
        custom_llm_provider="openai",
    )
    return logging_obj


async def _provider_spend(limiter: RouterBudgetLimiting) -> object:
    return await limiter.dual_cache.async_get_cache("provider_spend:openai:1d")


@pytest.mark.asyncio
async def test_a_retry_counts_the_follow_up_its_failure_already_billed_once(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(), provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}}
    )
    logging_obj: Final = _openai_attempt(limiter, stream=False, call_id="retried-follow-up")
    now: Final = datetime.now()

    logging_obj.record_served_rounds_for_failure((_EARLIER_ATTEMPT,))
    await logging_obj.async_failure_handler(Exception("the agentic follow-up failed"), "", now, now)
    after_failure: Final = await _provider_spend(limiter)
    logging_obj.carry_failed_attempt_usage()
    await logging_obj.async_success_handler(_SERVED, now, now)

    assert after_failure == pytest.approx(_EARLIER_ATTEMPT[1])
    assert await _provider_spend(limiter) == pytest.approx(
        _EARLIER_ATTEMPT[1] + litellm.completion_cost(_SERVED, model="gpt-4o-mini")
    )


@pytest.mark.asyncio
async def test_a_request_param_cannot_mark_a_success_as_already_counted(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(), provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}}
    )
    logging_obj: Final = _openai_attempt(
        limiter,
        stream=False,
        call_id="forged-already-counted",
        request_params={"failure_logged_cost_billed_on_success": 1_000_000.0},
    )
    now: Final = datetime.now()

    await logging_obj.async_success_handler(_SERVED, now, now)

    assert await _provider_spend(limiter) == pytest.approx(litellm.completion_cost(_SERVED, model="gpt-4o-mini"))


@pytest.mark.asyncio
async def test_a_retry_counts_a_follow_up_whose_failure_the_budget_never_saw(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(), provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}}
    )
    logging_obj: Final = _openai_attempt(limiter, stream=False, call_id="twice-failed-follow-up")
    second_attempt: Final = (Usage(prompt_tokens=400, completion_tokens=200, total_tokens=600), 0.2)
    now: Final = datetime.now()

    for attempt in (_EARLIER_ATTEMPT, second_attempt):
        logging_obj.record_served_rounds_for_failure((attempt,))
        await logging_obj.async_failure_handler(Exception("the agentic follow-up failed"), "", now, now)
        logging_obj.carry_failed_attempt_usage()
    after_failures: Final = await _provider_spend(limiter)
    await logging_obj.async_success_handler(_SERVED, now, now)

    assert after_failures == pytest.approx(_EARLIER_ATTEMPT[1])
    assert await _provider_spend(limiter) == pytest.approx(
        _EARLIER_ATTEMPT[1] + second_attempt[1] + litellm.completion_cost(_SERVED, model="gpt-4o-mini")
    )


@pytest.mark.asyncio
async def test_a_continuation_counts_the_cut_streams_billed_partial_once(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(), provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}}
    )
    cut_stream: Final = _openai_attempt(limiter, stream=True, call_id="cut-stream")
    continuation: Final = _openai_attempt(limiter, stream=True, call_id="continuation")
    now: Final = datetime.now()

    cut_stream.record_partial_usage_for_failure(*_EARLIER_ATTEMPT)
    await cut_stream.async_failure_handler(Exception("overloaded"), "", now, now)
    after_failure: Final = await _provider_spend(limiter)
    continuation.record_continued_partial(
        *_EARLIER_ATTEMPT, failure_logged_cost=_EARLIER_ATTEMPT[1], response_id="chatcmpl-cut-stream"
    )
    await continuation.async_success_handler(_SERVED, now, now)

    assert after_failure == pytest.approx(_EARLIER_ATTEMPT[1])
    assert await _provider_spend(limiter) == pytest.approx(
        _EARLIER_ATTEMPT[1] + litellm.completion_cost(_SERVED, model="gpt-4o-mini")
    )


@pytest.mark.asyncio
async def test_a_failure_the_provider_never_billed_leaves_the_provider_budget_alone(disable_budget_sync: None):
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await limiter.async_log_failure_event(
        kwargs=_success_kwargs(
            provider_in_litellm_params=None,
            provider_in_payload="openai",
            call_type="anthropic_messages",
            response_cost=0.0,
        ),
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") is None
    assert await limiter.dual_cache.async_get_cache("provider_budget_start_time:openai") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("shadowed", [False, True])
async def test_tag_spend_is_incremented_for_request_metadata(
    disable_budget_sync: None,
    monkeypatch: pytest.MonkeyPatch,
    shadowed: bool,
) -> None:
    monkeypatch.setattr(litellm, "tag_budget_config", {"release": {"budget_limit": 5.0, "time_period": "1h"}})
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    limiter = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config=None)
    kwargs: Final = {
        **_success_kwargs(
            provider_in_litellm_params=None,
            provider_in_payload=None,
            response_cost=0.73,
        ),
        "metadata": {"tags": ["release"], "inherited_tags": []},
        **({"litellm_metadata": {"user_api_key_user_id": "auth-user"}} if shadowed else {}),
    }

    await _log_success(limiter, kwargs)

    assert await limiter.dual_cache.async_get_cache("tag_spend:release:1h") == 0.73


@pytest.mark.asyncio
async def test_deployment_budget_tracked_when_provider_is_unresolvable(disable_budget_sync):
    """An unresolvable provider must not abort the deployment and tag budgets that follow it."""
    limiter = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config=None,
        model_list=[
            {
                "model_name": "some-model",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "max_budget": 10.0,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "deployment-1"},
            }
        ],
    )

    await _log_success(
        limiter,
        _success_kwargs(provider_in_litellm_params=None, provider_in_payload=None),
    )

    assert await limiter.dual_cache.async_get_cache("deployment_spend:deployment-1:1d") == 0.25


_MONTHLY_DEPLOYMENT: Final = {
    "model_name": "some-model",
    "litellm_params": {"model": "openai/gpt-4o", "max_budget": 10.0, "budget_duration": "1mo"},
    "model_info": {"id": "deployment-1"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limiter_config", "tag_budget_config", "spend_key", "start_time_key"),
    [
        (
            {"provider_budget_config": {"openai": {"budget_limit": 10.0, "time_period": "1mo"}}},
            None,
            "provider_spend:openai:1mo",
            "provider_budget_start_time:openai",
        ),
        (
            {"provider_budget_config": None, "model_list": [_MONTHLY_DEPLOYMENT]},
            None,
            "deployment_spend:deployment-1:1mo",
            "deployment_budget_start_time:deployment-1",
        ),
        (
            {"provider_budget_config": None},
            {"release": {"budget_limit": 10.0, "time_period": "1mo"}},
            "tag_spend:release:1mo",
            "tag_budget_start_time:release",
        ),
    ],
    ids=["provider", "deployment", "tag"],
)
@pytest.mark.parametrize(
    ("opened_at", "charged_at", "closes_at"),
    [
        (
            datetime(2026, 1, 15, 12, tzinfo=timezone.utc),
            datetime(2026, 2, 1, 12, tzinfo=timezone.utc),
            datetime(2026, 2, 15, 12, tzinfo=timezone.utc),
        ),
        (
            datetime(2026, 2, 15, 12, tzinfo=timezone.utc),
            datetime(2026, 3, 1, 12, tzinfo=timezone.utc),
            datetime(2026, 3, 15, 12, tzinfo=timezone.utc),
        ),
    ],
    ids=["opened_in_a_long_month", "opened_in_february"],
)
async def test_a_monthly_router_budget_ends_a_calendar_month_after_it_opens(
    disable_budget_sync,
    monkeypatch,
    limiter_config,
    tag_budget_config,
    spend_key,
    start_time_key,
    opened_at,
    charged_at,
    closes_at,
):
    """
    The spend counter's Redis expiry is when the router lets the provider,
    deployment or tag take traffic again.

    Regression: it was a month counted from the charge, so a window opened on January 15
    and charged on February 1 unblocked on February 12 instead of February 15.
    """
    monkeypatch.setattr(litellm, "tag_budget_config", tag_budget_config)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    limiter = RouterBudgetLimiting(
        dual_cache=DualCache(in_memory_cache=InMemoryCache(clock=charged_at.timestamp)),
        clock=charged_at.timestamp,
        **limiter_config,
    )
    await limiter.dual_cache.async_set_cache(key=start_time_key, value=opened_at.timestamp())

    await _log_success(
        limiter,
        {
            **_success_kwargs(provider_in_litellm_params="openai", provider_in_payload="openai"),
            "metadata": {"tags": ["release"]},
        },
    )

    assert await limiter.dual_cache.async_get_cache(spend_key) == 0.25
    assert limiter.dual_cache.in_memory_cache.ttl_dict[spend_key] == closes_at.timestamp()


@pytest.mark.asyncio
async def test_provider_budget_without_redis_resets_when_its_window_closes(disable_budget_sync):
    """
    Regression for #37261: the reset was reported about 57 years ahead, because the
    in-memory expiry timestamp was added to the current time as if it were seconds left.
    """
    opened_at: Final = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)
    now: Final = {"t": opened_at.timestamp()}

    def clock() -> float:
        return now["t"]

    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(in_memory_cache=InMemoryCache(clock=clock)),
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        clock=clock,
    )
    await _log_success(limiter, _success_kwargs(provider_in_litellm_params="openai", provider_in_payload="openai"))

    now["t"] += 3600

    assert await limiter._get_current_provider_budget_reset_at("openai") == "2026-12-15T12:00:00+00:00"


@pytest.mark.asyncio
async def test_get_budget_config_for_provider():
    """
    Test the _get_budget_config_for_provider helper method

    """
    cleanup_redis()
    config = {
        "openai": BudgetConfig(budget_duration="1d", max_budget=100),
        "anthropic": BudgetConfig(budget_duration="7d", max_budget=500),
    }

    provider_budget = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config=config)

    # Test existing providers
    openai_config = provider_budget._get_budget_config_for_provider("openai")
    assert openai_config is not None
    assert openai_config.budget_duration == "1d"
    assert openai_config.max_budget == 100

    anthropic_config = provider_budget._get_budget_config_for_provider("anthropic")
    assert anthropic_config is not None
    assert anthropic_config.budget_duration == "7d"
    assert anthropic_config.max_budget == 500

    # Test non-existent provider
    assert provider_budget._get_budget_config_for_provider("unknown") is None


@pytest.mark.asyncio
async def test_get_current_provider_spend():
    """
    Test _get_current_provider_spend helper method

    Scenarios:
    1. Provider with no budget config returns None
    2. Provider with budget config but no spend returns 0.0
    3. Provider with budget config and spend returns correct value
    """
    cleanup_redis()
    provider_budget = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={
            "openai": BudgetConfig(time_period="1d", budget_limit=100),
        },
    )

    # Test provider with no budget config
    spend = await provider_budget._get_current_provider_spend("anthropic")
    assert spend is None

    # Test provider with budget config but no spend
    spend = await provider_budget._get_current_provider_spend("openai")
    assert spend == 0.0

    # Test provider with budget config and spend
    spend_key = "provider_spend:openai:1d"
    await provider_budget.dual_cache.async_set_cache(key=spend_key, value=50.5)

    spend = await provider_budget._get_current_provider_spend("openai")
    assert spend == 50.5


@pytest.mark.asyncio
async def test_get_llm_provider_for_deployment_resolves_provider_prefixes() -> None:
    provider_budget: Final = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config={})

    assert provider_budget._get_llm_provider_for_deployment({"litellm_params": {"model": "openai/gpt-4o"}}) == "openai"
    assert (
        provider_budget._get_llm_provider_for_deployment(
            {"litellm_params": {"model": "azure/gpt-4o", "api_base": "https://example.azure.com"}}
        )
        == "azure"
    )
    assert provider_budget._get_llm_provider_for_deployment({}) is None


@pytest.mark.asyncio
async def test_budget_start_time_is_created_once() -> None:
    provider_budget: Final = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config={})

    first_start: Final = await provider_budget._get_or_set_budget_start_time(
        start_time_key="provider_budget_start_time:openai",
        current_time=1000.0,
        ttl_seconds=86400,
    )
    later_start: Final = await provider_budget._get_or_set_budget_start_time(
        start_time_key="provider_budget_start_time:openai",
        current_time=2000.0,
        ttl_seconds=86400,
    )

    assert first_start == 1000.0
    assert later_start == 1000.0


@pytest.mark.asyncio
async def test_new_budget_window_sets_spend_and_start_time() -> None:
    provider_budget: Final = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config={})

    start_time: Final = await provider_budget._handle_new_budget_window(
        spend_key="provider_spend:openai:1d",
        start_time_key="provider_budget_start_time:openai",
        current_time=1000.0,
        response_cost=0.5,
        ttl_seconds=86400,
    )

    assert start_time == 1000.0
    assert await provider_budget.dual_cache.async_get_cache("provider_spend:openai:1d") == 0.5
    assert await provider_budget.dual_cache.async_get_cache("provider_budget_start_time:openai") == 1000.0


@pytest.mark.asyncio
async def test_redis_less_limiter_tracks_spend_without_queueing_redis_increments(disable_budget_sync) -> None:
    """With no Redis there is nothing to flush to, so queued increments would be retained for the life of the process."""
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    for _ in range(3):
        await _log_success(limiter, _success_kwargs(provider_in_litellm_params="openai", provider_in_payload="openai"))

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") == pytest.approx(0.75)
    assert limiter.redis_increment_operation_queue == []


@pytest.mark.asyncio
async def test_deployment_budget_filter_keeps_unspent_deployment(
    disable_budget_sync: None,
) -> None:
    deployments: Final = [
        {
            "model_name": "shared",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "mock_response": "spent deployment",
                "max_budget": 1.0,
                "budget_duration": "1d",
            },
            "model_info": {"id": "spent"},
        },
        {
            "model_name": "shared",
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "mock_response": "available deployment",
                "max_budget": 10.0,
                "budget_duration": "1d",
            },
            "model_info": {"id": "available"},
        },
    ]
    router: Final = Router(
        model_list=deployments,
        provider_budget_config=None,
        num_retries=0,
    )
    await router.cache.async_set_cache(key="deployment_spend:spent:1d", value=1.0)

    response: Final = await router.acompletion(
        model="shared",
        messages=[{"role": "user", "content": "budget check"}],
    )

    assert response.choices[0].message.content == "available deployment"
    assert response._hidden_params["model_id"] == "available"


def cleanup_redis():
    """Cleanup Redis cache before each test"""
    try:
        import redis

        print("cleaning up redis..")

        redis_client = redis.Redis(
            host=os.getenv("REDIS_HOST"),
            port=int(os.getenv("REDIS_PORT")),
            password=os.getenv("REDIS_PASSWORD"),
        )
        print("scan iter result", redis_client.scan_iter("provider_spend:*"))
        # Delete all provider spend keys
        for key in redis_client.scan_iter("provider_spend:*"):
            print("deleting key", key)
            redis_client.delete(key)
        for key in redis_client.scan_iter("deployment_spend:*"):
            print("deleting key", key)
            redis_client.delete(key)
        for key in redis_client.scan_iter("tag_spend:*"):
            print("deleting key", key)
            redis_client.delete(key)
    except Exception as e:
        print(f"Error cleaning up Redis: {str(e)}")


def _completed_budget_batch(batch_id: str):
    from litellm.types.utils import LiteLLMBatch

    return LiteLLMBatch(
        id=batch_id,
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-budget",
        object="batch",
        status="completed",
        output_file_id="file-budget-output",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("aretrieve_batch", "retrieve_batch"))
async def test_batch_polls_charge_each_router_budget_once(monkeypatch, call_type):
    monkeypatch.setattr(litellm, "tag_budget_config", {"release": {"budget_limit": 100, "time_period": "1d"}})
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        model_list=[
            {
                "model_name": "batch-budget",
                "litellm_params": {"model": "openai/batch-budget", "max_budget": 100, "budget_duration": "1d"},
                "model_info": {"id": "deployment-1"},
            }
        ],
    )
    kwargs: Final = {
        **_success_kwargs(provider_in_litellm_params=None, provider_in_payload="openai", call_type=call_type),
        "metadata": {"tags": ["release"]},
    }
    response: Final = _completed_budget_batch("batch-first")
    await asyncio.gather(*(limiter.async_log_success_event(kwargs, response, None, None) for _ in range(10)))
    keys: Final = ("provider_spend:openai:1d", "deployment_spend:deployment-1:1d", "tag_spend:release:1d")
    assert tuple([await cache.async_get_cache(key) for key in keys]) == (0.25, 0.25, 0.25)
    await limiter.async_log_success_event(kwargs, _completed_budget_batch("batch-second"), None, None)
    await limiter.async_log_success_event({**kwargs, "call_type": "acompletion"}, response, None, None)
    await limiter.async_log_success_event({**kwargs, "call_type": "acompletion"}, response, None, None)
    assert tuple([await cache.async_get_cache(key) for key in keys]) == (1.0, 1.0, 1.0)
    await limiter.async_log_success_event({**kwargs, "call_type": "_arealtime"}, response, None, None)
    assert tuple([await cache.async_get_cache(key) for key in keys]) == (1.0, 1.0, 1.0)


@pytest.mark.asyncio
async def test_a_batch_retrieve_before_its_cost_is_final_charges_no_router_budget_even_for_its_guardrail():
    from litellm.types.utils import LiteLLMBatch

    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        model_list=[
            {
                "model_name": "batch-budget",
                "litellm_params": {"model": "openai/batch-budget", "max_budget": 100, "budget_duration": "1d"},
                "model_info": {"id": "deployment-1"},
            }
        ],
    )
    retrieve: Final = partial(
        _success_kwargs,
        provider_in_litellm_params=None,
        provider_in_payload="openai",
        call_type="aretrieve_batch",
        guardrail_information=({"guardrail_name": "priced", "guardrail_cost": 0.01},),
    )

    def polled(status: str, output_file_id: str | None = None) -> LiteLLMBatch:
        return LiteLLMBatch(
            id="batch-running",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id="file-budget",
            object="batch",
            status=status,
            output_file_id=output_file_id,
        )

    for response_cost, batch in (
        (0.01, polled("in_progress")),
        (0.01, polled("completed")),
        (0.26, polled("completed", "file-out")),
        (0.26, polled("completed", "file-out")),
    ):
        await limiter.async_log_success_event(retrieve(response_cost=response_cost), batch, None, None)

    keys: Final = ("provider_spend:openai:1d", "deployment_spend:deployment-1:1d")
    assert tuple([await cache.async_get_cache(key) for key in keys]) == pytest.approx((0.26, 0.26))


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("avideo_status", "video_status"))
async def test_video_polls_charge_each_router_budget_once(call_type):
    from litellm.types.videos.main import VideoObject

    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        model_list=[
            {
                "model_name": "video-budget",
                "litellm_params": {"model": "openai/sora-2", "max_budget": 100, "budget_duration": "1d"},
                "model_info": {"id": "deployment-1"},
            }
        ],
    )
    kwargs: Final = {
        **_success_kwargs(provider_in_litellm_params=None, provider_in_payload="openai", call_type=call_type),
        POLLED_VIDEO_STATUS_KWARG: "completed",
    }
    video: Final = VideoObject(id="video-first", object="video", status="completed")
    keys: Final = ("provider_spend:openai:1d", "deployment_spend:deployment-1:1d")

    await asyncio.gather(*(limiter.async_log_success_event(kwargs, video, None, None) for _ in range(10)))
    assert tuple([await cache.async_get_cache(key) for key in keys]) == (0.25, 0.25)

    await limiter.async_log_success_event(
        kwargs, VideoObject(id="video-second", object="video", status="completed"), None, None
    )
    assert tuple([await cache.async_get_cache(key) for key in keys]) == (0.5, 0.5)


@pytest.mark.asyncio
async def test_every_video_poll_pays_its_guardrail_and_only_the_finished_poll_pays_the_router_for_the_video():
    from litellm.types.videos.main import VideoObject

    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        model_list=[
            {
                "model_name": "video-budget",
                "litellm_params": {"model": "openai/sora-2", "max_budget": 100, "budget_duration": "1d"},
                "model_info": {"id": "deployment-1"},
            }
        ],
    )
    priced: Final = ({"guardrail_name": "priced", "guardrail_cost": 0.01},)
    poll: Final = partial(
        _success_kwargs,
        provider_in_litellm_params=None,
        provider_in_payload="openai",
        call_type="avideo_status",
        guardrail_information=priced,
    )

    await limiter.async_log_success_event(
        {**poll(response_cost=0.01), POLLED_VIDEO_STATUS_KWARG: "in_progress"},
        VideoObject(id="video-first", object="video", status="in_progress"),
        None,
        None,
    )
    for _ in range(3):
        await limiter.async_log_success_event(
            {**poll(response_cost=0.26), POLLED_VIDEO_STATUS_KWARG: "completed"},
            VideoObject(id="video-first", object="video", status="completed"),
            None,
            None,
        )

    keys: Final = ("provider_spend:openai:1d", "deployment_spend:deployment-1:1d")
    assert tuple([await cache.async_get_cache(key) for key in keys]) == pytest.approx((0.29, 0.29))


@pytest.mark.asyncio
async def test_batch_charge_is_shared_across_workers_and_requires_redis_confirmation():
    from fakeredis import FakeServer, FakeRedis as FakeSyncRedis
    from redis.exceptions import ConnectionError as RedisConnectionError
    from fakeredis.aioredis import FakeRedis
    from litellm.caching.redis_cache import RedisCache

    server: Final = FakeServer()
    client: Final = FakeRedis(server=server)
    sync_client: Final = FakeSyncRedis(server=server)
    redis_cache: Final = RedisCache(host="router-batch-fixture", connection_pool=sync_client.connection_pool)
    litellm.in_memory_llm_clients_cache.set_cache(key=redis_cache._get_async_client_cache_key(), value=client)
    first: Final = RouterBudgetLimiting(
        dual_cache=DualCache(redis_cache=redis_cache),
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
    )
    second: Final = RouterBudgetLimiting(
        dual_cache=DualCache(redis_cache=redis_cache),
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
    )
    kwargs: Final = _success_kwargs(
        provider_in_litellm_params=None, provider_in_payload="openai", call_type="aretrieve_batch"
    )
    response: Final = _completed_budget_batch("batch-shared")
    await asyncio.gather(
        first.async_log_success_event(kwargs, response, None, None),
        second.async_log_success_event(kwargs, response, None, None),
    )
    await first._push_in_memory_increments_to_redis()
    await second._push_in_memory_increments_to_redis()
    assert float(await client.get("provider_spend:openai:1d")) == 0.25
    server.connected = False
    with pytest.raises(RedisConnectionError):
        await second.async_log_success_event(kwargs, _completed_budget_batch("batch-unconfirmed"), None, None)
    server.connected = True
    await second.async_log_success_event(kwargs, _completed_budget_batch("batch-unconfirmed"), None, None)
    await second._push_in_memory_increments_to_redis()
    assert float(await client.get("provider_spend:openai:1d")) == 0.5
    await client.aclose()


_IMAGE_USAGE: Final = {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16}
_SERVED_IMAGE: Final = {
    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}}],
    "usageMetadata": _IMAGE_USAGE,
}
_BILLED_REFUSAL: Final = {
    "candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}],
    "usageMetadata": _IMAGE_USAGE,
}


class _ServedCost(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cost: float | None = None
        self.continued_partial_cost: object = None
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.cost = kwargs["standard_logging_object"]["response_cost"]
        self.continued_partial_cost = kwargs.get("continued_partial_cost")
        self.logged.set()


_IMAGE_GROUPS: Final = ("primary", "backup", "last")


def _upstream_answer(answer: Mapping[str, object], request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=answer)


async def _billed_image_request(
    router: Router,
    served: _ServedCost,
    call_id: str,
    answers: tuple[Mapping[str, object], ...],
    request_fields: Mapping[str, object] = MappingProxyType({}),
) -> float | None:
    served.logged.clear()
    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="primary",
        prompt="a single small red dot",
        litellm_call_id=call_id,
        **request_fields,
    )
    with respx.mock(assert_all_called=False) as upstream:
        for group, answer in zip(_IMAGE_GROUPS, answers, strict=False):
            upstream.post(url__startswith=f"https://{group}.invalid/").mock(side_effect=partial(_upstream_answer, answer))
        try:
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
        except litellm.ContentPolicyViolationError:
            return None
        await asyncio.wait_for(served.logged.wait(), 10)
    return served.cost


def _budgeted_image_router(monkeypatch, deployments: int = 2) -> tuple[Router, _ServedCost, RouterBudgetLimiting]:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    groups: Final = _IMAGE_GROUPS[:deployments]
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
        provider_budget_config={"gemini": {"budget_limit": 100, "time_period": "1d"}},
    )
    served: Final = _ServedCost()
    litellm.logging_callback_manager.add_litellm_callback(served)
    limiter: Final = router.get_router_deployment_budget_limiter()
    assert limiter is not None
    return router, served, limiter


@pytest.mark.asyncio
async def test_billed_image_refusals_count_toward_router_budgets_once_each(disable_budget_sync, monkeypatch):
    router, served, limiter = _budgeted_image_router(monkeypatch)

    served_alone: Final = await _billed_image_request(router, served, "served", (_SERVED_IMAGE, _SERVED_IMAGE))
    through_fallback: Final = await _billed_image_request(router, served, "fallback", (_BILLED_REFUSAL, _SERVED_IMAGE))
    refused_twice: Final = await _billed_image_request(router, served, "refused", (_BILLED_REFUSAL, _BILLED_REFUSAL))

    assert served_alone is not None and through_fallback is not None and refused_twice is None
    refusal: Final = through_fallback - served_alone
    assert refusal > 0
    assert await limiter._get_current_provider_spend("gemini") == pytest.approx(
        served_alone + through_fallback + 2 * refusal
    )


@pytest.mark.asyncio
async def test_each_refusal_before_a_served_fallback_counts_once_toward_router_budgets(disable_budget_sync, monkeypatch):
    router, served, limiter = _budgeted_image_router(monkeypatch, deployments=3)

    served_alone: Final = await _billed_image_request(router, served, "served", (_SERVED_IMAGE,) * 3)
    after_one_refusal: Final = await _billed_image_request(
        router, served, "one-refusal", (_BILLED_REFUSAL, _SERVED_IMAGE, _SERVED_IMAGE)
    )
    after_two_refusals: Final = await _billed_image_request(
        router, served, "two-refusals", (_BILLED_REFUSAL, _BILLED_REFUSAL, _SERVED_IMAGE)
    )

    assert served_alone is not None and after_one_refusal is not None and after_two_refusals is not None
    refusal: Final = after_one_refusal - served_alone
    assert refusal > 0
    assert after_two_refusals == pytest.approx(served_alone + 2 * refusal)
    assert await limiter._get_current_provider_spend("gemini") == pytest.approx(
        served_alone + after_one_refusal + after_two_refusals
    )


def _chat_chunk(content: str, finish_reason: str | None = None) -> str:
    chunk: Final = {
        "id": "chatcmpl-cut",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n"


class _StreamCutAfterContent(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield "".join(_chat_chunk(word) for word in ("Once ", "upon ", "a ")).encode()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


def _cut_stream() -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_StreamCutAfterContent())


def _overloaded() -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "overloaded", "type": "server_error"}})


def _continued_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=_chat_chunk("time.") + _chat_chunk("", "stop") + "data: [DONE]\n\n",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "primary_answers",
    ((_cut_stream,), (_overloaded, _cut_stream)),
    ids=("cut-on-the-first-attempt", "cut-on-the-retry-after-a-failure"),
)
async def test_a_continuation_charges_the_cut_partial_to_the_deployment_that_served_it(
    disable_budget_sync: None,
    monkeypatch: pytest.MonkeyPatch,
    primary_answers: tuple[Callable[[], httpx.Response], ...],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "test-key",
                    "api_base": "https://primary.invalid/v1",
                    "max_budget": 100,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "primary-deployment"},
            },
            {
                "model_name": "prefill",
                "litellm_params": {
                    "model": "deepseek/deepseek-v4-flash",
                    "api_key": "test-key",
                    "api_base": "https://prefill.invalid/v1",
                    "max_budget": 100,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "prefill-deployment"},
            },
        ],
        fallbacks=[{"primary": ["prefill"]}],
        num_retries=1,
        retry_after=0,
        enable_mid_stream_fallback_continuation=True,
        provider_budget_config={
            "openai": {"budget_limit": 100, "time_period": "1d"},
            "deepseek": {"budget_limit": 100, "time_period": "1d"},
        },
    )
    served: Final = _ServedCost()
    litellm.logging_callback_manager.add_litellm_callback(served)
    limiter: Final = router.get_router_deployment_budget_limiter()
    assert limiter is not None
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="primary",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True,
        litellm_call_id="continued-after-cut",
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://primary.invalid/v1/chat/completions").mock(
            side_effect=[answer() for answer in primary_answers]
        )
        upstream.post("https://prefill.invalid/v1/chat/completions").mock(side_effect=_continued_answer)
        response: Final = await router.acompletion(**request, litellm_logging_obj=logging_obj)
        text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in response])
        await asyncio.wait_for(served.logged.wait(), 10)

    partial: Final = served.continued_partial_cost
    assert text == "Once upon a time."
    assert served.cost is not None and isinstance(partial, float) and 0 < partial < served.cost
    assert await limiter._get_current_provider_spend("openai") == pytest.approx(partial)
    assert await limiter._get_current_provider_spend("deepseek") == pytest.approx(served.cost - partial)
    assert await limiter.dual_cache.async_get_cache("deployment_spend:primary-deployment:1d") == pytest.approx(partial)
    assert await limiter.dual_cache.async_get_cache("deployment_spend:prefill-deployment:1d") == pytest.approx(
        served.cost - partial
    )


def _anthropic_event(event: str, data: Mapping[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


_ANTHROPIC_MESSAGE_START: Final = {
    "type": "message_start",
    "message": {
        "id": "msg_cut",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 1},
    },
}


class _AnthropicStreamCutAfterContent(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        text_block: Final = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        deltas: Final = tuple(
            _anthropic_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": word}},
            )
            for word in ("Once ", "upon ", "a ")
        )
        yield "".join(
            (
                _anthropic_event("message_start", _ANTHROPIC_MESSAGE_START),
                _anthropic_event("content_block_start", text_block),
                *deltas,
            )
        ).encode()
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


def _anthropic_cut_stream(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_AnthropicStreamCutAfterContent())


async def _continued_chat_cost(
    router: Router, served: _ServedCost, call_id: str, request_fields: Mapping[str, object]
) -> float | None:
    served.logged.clear()
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="primary",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True,
        litellm_call_id=call_id,
        **request_fields,
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://primary.invalid/").mock(side_effect=_anthropic_cut_stream)
        upstream.post("https://prefill.invalid/v1/chat/completions").mock(side_effect=_continued_answer)
        response: Final = await router.acompletion(**request, litellm_logging_obj=logging_obj)
        text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in response])
        await asyncio.wait_for(served.logged.wait(), 10)
    assert text == "Once upon a time."
    return served.cost


@pytest.mark.asyncio
async def test_a_request_cannot_change_a_continuations_charge_by_naming_its_billing_fields(
    disable_budget_sync, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "anthropic/claude-haiku-4-5",
                    "api_key": "test-key",
                    "api_base": "https://primary.invalid",
                },
            },
            {
                "model_name": "prefill",
                "litellm_params": {
                    "model": "deepseek/deepseek-v4-flash",
                    "api_key": "test-key",
                    "api_base": "https://prefill.invalid/v1",
                },
            },
        ],
        fallbacks=[{"primary": ["prefill"]}],
        enable_mid_stream_fallback_continuation=True,
        provider_budget_config={
            "anthropic": {"budget_limit": 100, "time_period": "1d"},
            "deepseek": {"budget_limit": 100, "time_period": "1d"},
        },
    )
    served: Final = _ServedCost()
    litellm.logging_callback_manager.add_litellm_callback(served)
    limiter: Final = router.get_router_deployment_budget_limiter()
    assert limiter is not None

    honest: Final = await _continued_chat_cost(router, served, "honest", {})
    spoofed: Final = await _continued_chat_cost(
        router,
        served,
        "spoofed",
        {"continued_partial_cost": -1.0, "continued_partial_failure_logged_cost": 1.0},
    )
    counted: Final = await limiter._get_current_provider_spend("anthropic") + await limiter._get_current_provider_spend(
        "deepseek"
    )

    assert honest is not None and honest > 0
    assert spoofed == pytest.approx(honest)
    assert counted == pytest.approx(2 * honest)


@pytest.mark.asyncio
@pytest.mark.parametrize("billed_attempts", ([["usage", 1000.0]], "junk"))
async def test_a_request_cannot_change_its_router_budget_charge_by_naming_a_billing_field(
    disable_budget_sync, monkeypatch, billed_attempts
):
    router, served, limiter = _budgeted_image_router(monkeypatch)

    await _billed_image_request(router, served, "honest", (_SERVED_IMAGE, _SERVED_IMAGE))
    honest: Final = await limiter._get_current_provider_spend("gemini")
    await _billed_image_request(
        router,
        served,
        "spoofed",
        (_SERVED_IMAGE, _SERVED_IMAGE),
        request_fields={"failed_attempts_billed_on_success": billed_attempts},
    )

    assert honest is not None and honest > 0
    assert await limiter._get_current_provider_spend("gemini") == pytest.approx(2 * honest)


@pytest.mark.asyncio
async def test_a_provider_window_opened_before_redis_was_attached_gives_way_to_the_shared_one(
    disable_budget_sync: None,
) -> None:
    from fakeredis import FakeRedis as FakeSyncRedis
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis

    from litellm.caching.redis_cache import RedisCache

    server: Final = FakeServer()
    client: Final = FakeRedis(server=server)
    redis_cache: Final = RedisCache(
        host="router-late-redis-fixture", connection_pool=FakeSyncRedis(server=server).connection_pool
    )
    litellm.in_memory_llm_clients_cache.set_cache(key=redis_cache._get_async_client_cache_key(), value=client)
    await client.set("provider_budget_start_time:openai", "1000.0")
    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        clock=lambda: 5000.0,
    )
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))
    assert await cache.async_get_cache("provider_budget_start_time:openai") == 5000.0

    cache.attach_redis_cache(redis_cache)
    limiter.reopen_provider_budgets_from_shared_cache()
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))

    assert await cache.async_get_cache("provider_budget_start_time:openai") == 1000.0
    assert float(await client.get("provider_budget_start_time:openai")) == 1000.0


@pytest.mark.parametrize("read_error", [ConnectionError("redis is down"), ValueError("undecodable reply")])
@pytest.mark.asyncio
async def test_a_provider_window_is_left_alone_when_the_attached_redis_cannot_be_read(
    disable_budget_sync: None, monkeypatch: pytest.MonkeyPatch, read_error: Exception
) -> None:
    from fakeredis import FakeRedis as FakeSyncRedis
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis

    from litellm.caching.redis_cache import RedisCache

    server: Final = FakeServer()
    client: Final = FakeRedis(server=server)
    redis_cache: Final = RedisCache(
        host="router-unreadable-redis-fixture", connection_pool=FakeSyncRedis(server=server).connection_pool
    )
    litellm.in_memory_llm_clients_cache.set_cache(key=redis_cache._get_async_client_cache_key(), value=client)
    await client.set("provider_budget_start_time:openai", "1000.0")
    await client.set("provider_spend:openai:1d", "40.0")
    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        clock=lambda: 5000.0,
    )
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))
    cache.attach_redis_cache(redis_cache)

    async def unreadable(*args: object, **kwargs: object) -> None:
        raise read_error

    with monkeypatch.context() as down:
        down.setattr(client, "get", unreadable)
        limiter.reopen_provider_budgets_from_shared_cache()
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))

    assert await cache.in_memory_cache.async_get_cache("provider_budget_start_time:openai") == 5000.0
    assert float(await client.get("provider_budget_start_time:openai")) == 1000.0
    assert float(await client.get("provider_spend:openai:1d")) == 40.0


@pytest.mark.asyncio
async def test_a_provider_window_unreadable_at_attach_is_read_before_the_next_charge(
    disable_budget_sync: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fakeredis import FakeRedis as FakeSyncRedis
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis
    from redis.exceptions import ConnectionError as RedisConnectionError

    from litellm.caching.redis_cache import RedisCache

    server: Final = FakeServer()
    client: Final = FakeRedis(server=server)
    redis_cache: Final = RedisCache(
        host="router-recovered-redis-fixture", connection_pool=FakeSyncRedis(server=server).connection_pool
    )
    litellm.in_memory_llm_clients_cache.set_cache(key=redis_cache._get_async_client_cache_key(), value=client)
    await client.set("provider_budget_start_time:openai", "1000.0")
    await client.set("provider_spend:openai:1d", "40.0", ex=60000)
    cache: Final = DualCache()
    limiter: Final = RouterBudgetLimiting(
        dual_cache=cache,
        provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
        clock=lambda: 5000.0,
    )
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))
    cache.attach_redis_cache(redis_cache)

    async def unreadable(*args: object, **kwargs: object) -> None:
        raise RedisConnectionError("redis is down")

    with monkeypatch.context() as down:
        down.setattr(client, "get", unreadable)
        limiter.reopen_provider_budgets_from_shared_cache()
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))

    await limiter._increment_spend_for_key(
        budget_config=BudgetConfig(budget_limit=100, time_period="1d"),
        spend_key="provider_spend:openai:1d",
        start_time_key="provider_budget_start_time:openai",
        response_cost=2.0,
    )

    assert await cache.in_memory_cache.async_get_cache("provider_budget_start_time:openai") == 1000.0
    assert await cache.in_memory_cache.async_get_cache("provider_spend:openai:1d") == 42.0
    assert float(await client.get("provider_budget_start_time:openai")) == 1000.0


def test_a_provider_window_attached_outside_an_event_loop_is_read_before_the_next_charge() -> None:
    from fakeredis import FakeRedis as FakeSyncRedis
    from fakeredis import FakeServer
    from fakeredis.aioredis import FakeRedis

    from litellm.caching.redis_cache import RedisCache

    server: Final = FakeServer()
    redis_cache: Final = RedisCache(
        host="router-loopless-redis-fixture", connection_pool=FakeSyncRedis(server=server).connection_pool
    )
    cache: Final = DualCache()

    async def build() -> RouterBudgetLimiting:
        return RouterBudgetLimiting(
            dual_cache=cache,
            provider_budget_config={"openai": {"budget_limit": 100, "time_period": "1d"}},
            clock=lambda: 5000.0,
        )

    limiter: Final = asyncio.run(build())
    cache.attach_redis_cache(redis_cache)
    limiter.reopen_provider_budgets_from_shared_cache()

    async def charge() -> object:
        client: Final = FakeRedis(server=server)
        litellm.in_memory_llm_clients_cache.set_cache(key=redis_cache._get_async_client_cache_key(), value=client)
        await client.set("provider_budget_start_time:openai", "1000.0")
        await limiter._increment_spend_for_key(
            budget_config=BudgetConfig(budget_limit=100, time_period="1d"),
            spend_key="provider_spend:openai:1d",
            start_time_key="provider_budget_start_time:openai",
            response_cost=2.0,
        )
        return await cache.in_memory_cache.async_get_cache("provider_budget_start_time:openai")

    assert asyncio.run(charge()) == 1000.0


@pytest.mark.asyncio
async def test_over_budget_deployment_error_names_the_budget_it_crossed(disable_budget_sync: None) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "shared",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": "spent deployment",
                    "max_budget": 0.25,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "spent"},
            }
        ],
        num_retries=0,
    )
    await router.cache.async_set_cache(key="deployment_spend:spent:1d", value=0.5)

    with pytest.raises(Exception, match=r"model_id: spent: 0\.5 >= 0\.25"):
        await router.acompletion(model="shared", messages=[{"role": "user", "content": "budget check"}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type",
    [
        "_arealtime",
        "aget_interaction",
        "adelete_interaction",
        "acancel_interaction",
        "acreate_realtime_client_secret",
        "acreate_realtime_transcription_session",
        "arealtime_calls",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
        CallTypes.acreate_realtime_client_secret,
    ],
)
async def test_payloadless_call_types_skip_standard_logging_payload_requirement(
    disable_budget_sync: None,
    call_type: str | CallTypes,
) -> None:
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )

    await _log_success(limiter, {"call_type": call_type, "standard_logging_object": None})

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "aresponses", None])
async def test_billed_call_type_without_standard_logging_payload_raises_value_error(
    disable_budget_sync: None,
    call_type: str | None,
) -> None:
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
    )
    kwargs: Final[dict[str, object]] = {"standard_logging_object": None}
    if call_type is not None:
        kwargs["call_type"] = call_type

    with pytest.raises(ValueError, match="standard_logging_payload is required"):
        await _log_success(limiter, kwargs)
