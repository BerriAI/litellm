"""
Spend tracking in RouterBudgetLimiting.async_log_success_event.

Only chat completions puts custom_llm_provider into litellm_params. The responses,
anthropic_messages, embedding and rerank surfaces leave it unset, which used to make
the callback raise before any spend was recorded, so those budgets never moved.
"""

from datetime import datetime, timezone
from io import BytesIO
from typing import Final

import httpx
import litellm
import pytest
import respx

from litellm import Router
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.router_strategy.budget_limiter import RouterBudgetLimiting
from litellm.types.router import RetryPolicy
from litellm.types.utils import BudgetConfig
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
        },
    }


async def _log_success(limiter: RouterBudgetLimiting, kwargs: dict[str, object]) -> None:
    await limiter.async_log_success_event(kwargs=kwargs, response_obj=None, start_time=None, end_time=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["aresponses", "anthropic_messages", "aembedding", "arerank"])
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
@pytest.mark.parametrize(("total_cost", "inference_cost"), [(0.25, None), (0.75, 0.5)])
async def test_failed_request_guardrail_fees_do_not_count_toward_inference_budgets(
    disable_budget_sync: None, total_cost: float, inference_cost: float | None
) -> None:
    limiter: Final = RouterBudgetLimiting(
        dual_cache=DualCache(),
        provider_budget_config={"openai": {"budget_limit": 10.0, "time_period": "1d"}},
        model_list=[
            {
                "model_name": "some-model",
                "litellm_params": {"model": "openai/gpt-4o", "max_budget": 10.0, "budget_duration": "1d"},
                "model_info": {"id": "deployment-1"},
            }
        ],
    )

    await limiter.async_log_failure_event(
        kwargs={
            "call_type": "acompletion",
            "standard_logging_object": {
                "response_cost": total_cost,
                "cost_breakdown": {"guardrail_cost": 0.25},
                "model_id": "deployment-1",
                "custom_llm_provider": "openai",
            },
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert await limiter.dual_cache.async_get_cache("provider_spend:openai:1d") == inference_cost
    assert await limiter.dual_cache.async_get_cache("deployment_spend:deployment-1:1d") == inference_cost


@pytest.mark.asyncio
async def test_tag_spend_is_incremented_for_request_metadata(
    disable_budget_sync: None,
    monkeypatch: pytest.MonkeyPatch,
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
        "metadata": {"tags": ["release"]},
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
    limiter = RouterBudgetLimiting(dual_cache=DualCache(), clock=charged_at.timestamp, **limiter_config)
    await limiter.dual_cache.async_set_cache(key=start_time_key, value=opened_at.timestamp())

    await _log_success(
        limiter,
        {
            **_success_kwargs(provider_in_litellm_params="openai", provider_in_payload="openai"),
            "metadata": {"tags": ["release"]},
        },
    )

    assert limiter.redis_increment_operation_queue == [
        {"key": spend_key, "increment_value": 0.25, "ttl": int((closes_at - charged_at).total_seconds())}
    ]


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
async def test_spend_increment_updates_memory_and_queues_redis_operation() -> None:
    provider_budget: Final = RouterBudgetLimiting(dual_cache=DualCache(), provider_budget_config={})
    await provider_budget.dual_cache.async_set_cache(key="provider_spend:openai:1d", value=1.0, ttl=86400)

    await provider_budget._increment_spend_in_current_window(
        spend_key="provider_spend:openai:1d",
        response_cost=0.5,
        ttl=86400,
    )

    assert await provider_budget.dual_cache.async_get_cache("provider_spend:openai:1d") == 1.5
    assert provider_budget.redis_increment_operation_queue == [
        {
            "key": "provider_spend:openai:1d",
            "increment_value": 0.5,
            "ttl": 86400,
        }
    ]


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


_IMAGE_USAGE: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}
_SERVED_IMAGE: Final = {
    "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]}}],
    "usageMetadata": _IMAGE_USAGE,
}



async def _spend_once_logging_drains(cache: DualCache, keys: tuple[str, ...]) -> tuple[float, ...]:
    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.flush()
    return tuple([float(await cache.async_get_cache(key) or 0.0) for key in keys])


async def _budget_spend_after_falling_back_from(
    primary: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[float, float, float]:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": f"https://{host}.example",
                    "max_budget": 100.0,
                    "budget_duration": "1d",
                },
                "model_info": {"id": f"{group}-id"},
            }
            for group, host in (("primary", primary), ("backup", "backup"))
        ],
        provider_budget_config={"gemini": {"budget_limit": 100.0, "time_period": "1d"}},
        content_policy_fallbacks=[{"primary": ["backup"]}],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )
    logging_obj, _ = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="primary",
        prompt="draw a circle",
        litellm_call_id=f"budget-{primary}",
    )
    await router.aimage_generation(
        model="primary", prompt="draw a circle", litellm_logging_obj=logging_obj, litellm_call_id=f"budget-{primary}"
    )
    primary_spend, backup_spend, provider_spend = await _spend_once_logging_drains(
        router.cache, ("deployment_spend:primary-id:1d", "deployment_spend:backup-id:1d", "provider_spend:gemini:1d")
    )
    return primary_spend, backup_spend, provider_spend


@pytest.mark.asyncio
async def test_a_billed_image_refusal_counts_once_toward_the_budgets_of_the_deployment_that_refused(
    disable_budget_sync: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__startswith="https://refuses.example/").mock(
        return_value=httpx.Response(
            200, json={"candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT"}], "usageMetadata": _IMAGE_USAGE}
        )
    )
    respx_mock.post(url__startswith="https://rejects-the-key.example/").mock(
        return_value=httpx.Response(401, json={"error": {"code": 401, "message": "bad key"}})
    )
    respx_mock.post(url__startswith="https://times-out.example/").mock(side_effect=httpx.ReadTimeout("timed out"))
    respx_mock.post(url__startswith="https://backup.example/").mock(return_value=httpx.Response(200, json=_SERVED_IMAGE))

    refused: Final = await _budget_spend_after_falling_back_from("refuses", monkeypatch)
    unbilled_failures: Final = (
        await _budget_spend_after_falling_back_from("rejects-the-key", monkeypatch),
        await _budget_spend_after_falling_back_from("times-out", monkeypatch),
    )

    refused_spend, served_spend, provider_spend = refused
    assert refused_spend > 0
    assert provider_spend == pytest.approx(refused_spend + served_spend)
    assert [(primary, backup, provider) for primary, backup, provider in unbilled_failures] == [
        (0.0, pytest.approx(served_spend), pytest.approx(served_spend))
    ] * 2


async def _budget_spend_after_refused_attempts(
    call: str, attempts: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[float, ...]:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    router: Final = Router(
        model_list=[
            {
                "model_name": "refuses",
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": "https://refuses.example",
                    "max_budget": 100.0,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "refuses-id"},
            }
        ],
        provider_budget_config={"gemini": {"budget_limit": 100.0, "time_period": "1d"}},
        num_retries=0,
        retry_after=0,
        retry_policy=RetryPolicy(ContentPolicyViolationErrorRetries=attempts - 1),
    )
    call_id: Final = f"refused-{call}-{attempts}"
    logging_obj, _ = litellm.utils.function_setup(
        original_function=call,
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="refuses",
        prompt="draw a circle",
        litellm_call_id=call_id,
    )
    image: Final = {"image": BytesIO(b"\x89PNG\r\n\x1a\nimage")} if call == "aimage_edit" else {}
    with pytest.raises(litellm.ContentPolicyViolationError):
        await getattr(router, call)(
            model="refuses", prompt="draw a circle", litellm_logging_obj=logging_obj, litellm_call_id=call_id, **image
        )
    return await _spend_once_logging_drains(
        router.cache, ("deployment_spend:refuses-id:1d", "provider_spend:gemini:1d")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ("aimage_generation", "aimage_edit"))
async def test_every_billed_image_refusal_a_retry_repeats_counts_toward_the_budgets(
    disable_budget_sync: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__startswith="https://refuses.example/").mock(
        return_value=httpx.Response(
            200, json={"candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT"}], "usageMetadata": _IMAGE_USAGE}
        )
    )

    one_attempt: Final = await _budget_spend_after_refused_attempts(call, 1, monkeypatch)
    three_attempts: Final = await _budget_spend_after_refused_attempts(call, 3, monkeypatch)

    assert three_attempts == pytest.approx(tuple(3 * spend for spend in one_attempt))


async def _budget_spend_for_a_served_image(
    request_fields: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> tuple[float, ...]:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    router: Final = Router(
        model_list=[
            {
                "model_name": "serves",
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": "https://serves.example",
                    "max_budget": 100.0,
                    "budget_duration": "1d",
                },
                "model_info": {"id": "serves-id"},
            }
        ],
        provider_budget_config={"gemini": {"budget_limit": 100.0, "time_period": "1d"}},
        num_retries=0,
    )
    call_id: Final = f"served-{sorted(request_fields)}"
    logging_obj, _ = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="serves",
        prompt="draw a circle",
        litellm_call_id=call_id,
    )
    await router.aimage_generation(
        model="serves",
        prompt="draw a circle",
        litellm_logging_obj=logging_obj,
        litellm_call_id=call_id,
        **request_fields,
    )
    return await _spend_once_logging_drains(router.cache, ("deployment_spend:serves-id:1d", "provider_spend:gemini:1d"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_fields",
    (
        {"image_answers_billed_on_failure": 1000},
        {"failed_attempts_billed_on_success": [["usage", 1000.0]]},
    ),
)
async def test_a_request_cannot_lower_its_own_budget_charge_by_naming_a_billing_field(
    disable_budget_sync: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    request_fields: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__startswith="https://serves.example/").mock(
        return_value=httpx.Response(200, json=_SERVED_IMAGE)
    )

    honest: Final = await _budget_spend_for_a_served_image({}, monkeypatch)
    spoofed: Final = await _budget_spend_for_a_served_image(request_fields, monkeypatch)

    assert honest[0] > 0
    assert spoofed == pytest.approx(honest)
