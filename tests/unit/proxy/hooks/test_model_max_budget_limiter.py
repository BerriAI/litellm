import asyncio
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import Litellm_EntityType, UserAPIKeyAuth
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    model_budget_spend_cache_key,
    team_member_budget_entity_id,
)
from litellm.types.caching import RedisPipelineIncrementOperation
from litellm.types.utils import LiteLLMBatch, ModelResponse, Usage

KEY_HASH: Final = "key-hash-batch"
USER_ID: Final = "user-batch"
TEAM_ID: Final = "team-batch"
MODEL_GROUP: Final = "batch-qa-primary"
BATCH_COST: Final = 2.925e-05
CHAT_COST: Final = 0.001
KEY_SPEND_KEY: Final = f"virtual_key_spend:{KEY_HASH}:{MODEL_GROUP}:1d"
USER_SPEND_KEY: Final = f"user_model_spend:{USER_ID}:{MODEL_GROUP}:1d"


def _batch(batch_id: str, status: str) -> LiteLLMBatch:
    return LiteLLMBatch(
        id=batch_id,
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-batch",
        object="batch",
        status=status,
        usage=Usage(prompt_tokens=20, completion_tokens=18, total_tokens=38),
    )


def _event(
    call_type: str,
    response_cost: float,
    team_member_model_max_budget: Mapping[str, object] | None = None,
    user_id: str = USER_ID,
    team_id: str = TEAM_ID,
) -> dict[str, object]:
    return {
        "call_type": call_type,
        "standard_logging_object": {
            "call_type": call_type,
            "response_cost": response_cost,
            "model": "openai/gpt-5.4-mini",
            "model_group": MODEL_GROUP,
            "metadata": {
                "user_api_key_hash": KEY_HASH,
                "user_api_key_user_id": user_id,
                "user_api_key_team_id": team_id,
            },
        },
        "litellm_params": {
            "metadata": {
                "user_api_key_model_max_budget": {MODEL_GROUP: {"budget_limit": 0.0001, "time_period": "1d"}},
                "user_api_key_user_model_max_budget": {MODEL_GROUP: {"budget_limit": 0.0001, "time_period": "1d"}},
                **(
                    {"user_api_key_team_member_model_max_budget": team_member_model_max_budget}
                    if team_member_model_max_budget is not None
                    else {}
                ),
            }
        },
    }


async def _log_success(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, event: dict[str, object], response_obj: object = None
) -> None:
    await limiter.async_log_success_event(event, response_obj=response_obj, start_time=None, end_time=None)


async def _poll(limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, batch: LiteLLMBatch, response_cost: float) -> None:
    await limiter.async_log_success_event(
        _event("aretrieve_batch", response_cost), response_obj=batch, start_time=None, end_time=None
    )


async def _chat(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter,
    team_member_model_max_budget: Mapping[str, object] | None = None,
    user_id: str = USER_ID,
    team_id: str = TEAM_ID,
) -> None:
    await limiter.async_log_success_event(
        _event(
            "acompletion",
            CHAT_COST,
            team_member_model_max_budget=team_member_model_max_budget,
            user_id=user_id,
            team_id=team_id,
        ),
        response_obj=None,
        start_time=None,
        end_time=None,
    )


async def _spend(limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, spend_key: str) -> float:
    return await limiter.dual_cache.async_get_cache(key=spend_key) or 0.0


def _local_spend(limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, spend_key: str) -> float:
    return limiter.dual_cache.in_memory_cache.get_cache(key=spend_key) or 0.0


@pytest.mark.asyncio
async def test_team_member_budget_is_charged_and_enforced_after_success():
    budget: Final = {MODEL_GROUP: {"max_budget": 0.0005, "budget_duration": "1d"}}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _chat(limiter, team_member_model_max_budget=budget)

    entity_id: Final = team_member_budget_entity_id(user_id=USER_ID, team_id=TEAM_ID)
    spend_key: Final = model_budget_spend_cache_key(
        entity_type=Litellm_EntityType.TEAM_MEMBER,
        entity_id=entity_id,
        budget_model=MODEL_GROUP,
        budget_duration="1d",
    )
    assert await _spend(limiter, spend_key) == CHAT_COST

    with pytest.raises(litellm.BudgetExceededError, match="LiteLLM Team Member"):
        await limiter.is_team_member_within_model_budget(
            user_id=USER_ID,
            team_id=TEAM_ID,
            team_member_model_max_budget=budget,
            model=MODEL_GROUP,
        )


@pytest.mark.asyncio
async def test_a_failure_the_provider_billed_uses_up_the_key_model_budget():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await limiter.async_log_failure_event(
        _event("anthropic_messages", CHAT_COST), response_obj=None, start_time=None, end_time=None
    )

    with pytest.raises(litellm.BudgetExceededError, match=f"exceeded budget for model={MODEL_GROUP}"):
        await limiter.is_key_within_model_budget(
            UserAPIKeyAuth(
                token=KEY_HASH, model_max_budget={MODEL_GROUP: {"max_budget": 0.0001, "budget_duration": "1d"}}
            ),
            MODEL_GROUP,
        )


def test_team_member_budget_entity_id_is_unambiguous():
    first_entity_id: Final = team_member_budget_entity_id(user_id="a:b", team_id="c")
    second_entity_id: Final = team_member_budget_entity_id(user_id="a", team_id="b:c")

    assert first_entity_id == "3:a:b:c"
    assert second_entity_id == "1:a:b:c"

    first_spend_key: Final = model_budget_spend_cache_key(
        entity_type=Litellm_EntityType.TEAM_MEMBER,
        entity_id=first_entity_id,
        budget_model=MODEL_GROUP,
        budget_duration="1d",
    )
    second_spend_key: Final = model_budget_spend_cache_key(
        entity_type=Litellm_EntityType.TEAM_MEMBER,
        entity_id=second_entity_id,
        budget_model=MODEL_GROUP,
        budget_duration="1d",
    )
    assert first_spend_key != second_spend_key


@pytest.mark.asyncio
async def test_team_member_budget_spend_isolated_by_user_and_team():
    budget: Final = {MODEL_GROUP: {"max_budget": CHAT_COST * 2, "budget_duration": "1d"}}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _chat(limiter, team_member_model_max_budget=budget)

    assert await limiter.is_team_member_within_model_budget(
        user_id="different-user",
        team_id=TEAM_ID,
        team_member_model_max_budget=budget,
        model=MODEL_GROUP,
    )
    assert await limiter.is_team_member_within_model_budget(
        user_id=USER_ID,
        team_id="different-team",
        team_member_model_max_budget=budget,
        model=MODEL_GROUP,
    )


@pytest.mark.asyncio
async def test_zero_team_member_model_budget_rejects_first_request():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    with pytest.raises(litellm.BudgetExceededError, match="LiteLLM Team Member"):
        await limiter.is_team_member_within_model_budget(
            user_id=USER_ID,
            team_id=TEAM_ID,
            team_member_model_max_budget={MODEL_GROUP: {"max_budget": 0, "budget_duration": "1d"}},
            model=MODEL_GROUP,
        )


class _Clock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def now(self) -> float:
        return self.seconds

    def advance(self, seconds: float) -> None:
        self.seconds = self.seconds + seconds


class _SharedRedisDouble:
    def __init__(self, now: Callable[[], float] = time.time) -> None:
        self.now = now
        self.entries: Mapping[str, tuple[float, float | None]] = MappingProxyType({})

    def _live(self, key: str) -> tuple[float, float | None] | None:
        entry: Final = self.entries.get(key)
        if entry is None:
            return None
        expires_at: Final = entry[1]
        if expires_at is not None and expires_at <= self.now():
            return None
        return entry

    def _store(self, key: str, value: float, expires_at: float | None) -> None:
        self.entries = MappingProxyType({**self.entries, key: (value, expires_at)})

    async def async_get_cache(self, key: str, **kwargs: object) -> float | None:
        await asyncio.sleep(0)
        entry: Final = self._live(key)
        return None if entry is None else entry[0]

    async def async_set_cache(self, key: str, value: float, ttl: int | None = None, **kwargs: object) -> None:
        await asyncio.sleep(0)
        self._store(key, value, None if ttl is None else self.now() + ttl)

    async def async_increment(
        self,
        key: str,
        value: float,
        ttl: int | None = None,
        parent_otel_span: object = None,
        refresh_ttl: bool = False,
    ) -> float:
        await asyncio.sleep(0)
        live: Final = self._live(key)
        total: Final = value if live is None else live[0] + value
        kept_expiry: Final = None if live is None else live[1]
        expires_at: Final = (
            kept_expiry if ttl is None or (kept_expiry is not None and not refresh_ttl) else self.now() + ttl
        )
        self._store(key, total, expires_at)
        return total

    async def async_increment_pipeline(self, increment_list: list[RedisPipelineIncrementOperation]) -> list[float]:
        return [await self.async_increment(op["key"], op["increment_value"], ttl=op["ttl"]) for op in increment_list]


def _worker(redis: _SharedRedisDouble) -> PROXY_VirtualKeyModelMaxBudgetLimiter:
    return PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(redis_cache=redis)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    )


async def _drain_redis_pushes() -> None:
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))


@pytest.mark.asyncio
async def test_polls_of_a_finished_batch_charge_each_per_model_budget_once():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    first: Final = _batch("batch_first", "completed")

    await _poll(limiter, _batch("batch_first", "in_progress"), response_cost=0)
    for _ in range(3):
        await _poll(limiter, first, response_cost=BATCH_COST)

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(BATCH_COST)
    assert await _spend(limiter, USER_SPEND_KEY) == pytest.approx(BATCH_COST)


@pytest.mark.asyncio
async def test_a_second_batch_and_chat_requests_still_charge_the_budget():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _poll(limiter, _batch("batch_first", "completed"), response_cost=BATCH_COST)
    await _poll(limiter, _batch("batch_first", "completed"), response_cost=BATCH_COST)
    await _poll(limiter, _batch("batch_second", "completed"), response_cost=BATCH_COST)
    await _chat(limiter)
    await _chat(limiter)

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(2 * BATCH_COST + 2 * CHAT_COST)


@pytest.mark.asyncio
async def test_two_workers_polling_the_same_finished_batch_at_once_charge_it_once():
    redis: Final = _SharedRedisDouble()
    worker_a: Final = _worker(redis)
    worker_b: Final = _worker(redis)
    finished: Final = _batch("batch_first", "completed")

    await asyncio.gather(_poll(worker_a, finished, BATCH_COST), _poll(worker_b, finished, BATCH_COST))
    await _drain_redis_pushes()

    assert _local_spend(worker_a, KEY_SPEND_KEY) + _local_spend(worker_b, KEY_SPEND_KEY) == pytest.approx(BATCH_COST)
    assert await redis.async_get_cache(KEY_SPEND_KEY) == pytest.approx(BATCH_COST)


@pytest.mark.asyncio
async def test_a_batch_polled_within_every_budget_window_is_never_charged_again():
    clock: Final = _Clock()
    limiter: Final = _worker(_SharedRedisDouble(now=clock.now))
    finished: Final = _batch("batch_first", "completed")

    await _poll(limiter, finished, BATCH_COST)
    clock.advance(12 * 3600)
    await _poll(limiter, finished, BATCH_COST)
    clock.advance(18 * 3600)
    await _poll(limiter, finished, BATCH_COST)

    assert _local_spend(limiter, KEY_SPEND_KEY) == pytest.approx(BATCH_COST)


_IMAGE_USAGE: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}


async def _key_spend_after_falling_back_from(primary: str, monkeypatch: pytest.MonkeyPatch) -> tuple[float, float]:
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    monkeypatch.setattr(litellm, "callbacks", [limiter])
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
                },
            }
            for group, host in (("primary", primary), ("backup", "backup"))
        ],
        content_policy_fallbacks=[{"primary": ["backup"]}],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )
    budget: Final = {"budget_limit": 100.0, "time_period": "1d"}
    metadata: Final = {
        "user_api_key_hash": KEY_HASH,
        "user_api_key_model_max_budget": {"primary": budget, "backup": budget},
    }
    logging_obj, _ = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="primary",
        prompt="draw a circle",
        metadata=metadata,
        litellm_call_id=f"key-budget-{primary}",
    )
    await router.aimage_generation(
        model="primary",
        prompt="draw a circle",
        metadata=metadata,
        litellm_logging_obj=logging_obj,
        litellm_call_id=f"key-budget-{primary}",
    )
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    return await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:primary:1d"), await _spend(
        limiter, f"virtual_key_spend:{KEY_HASH}:backup:1d"
    )


@pytest.mark.asyncio
async def test_a_billed_image_refusal_counts_once_toward_the_key_budget_of_the_model_that_refused(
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
    respx_mock.post(url__startswith="https://backup.example/").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]}}
                ],
                "usageMetadata": _IMAGE_USAGE,
            },
        )
    )

    refused_spend, served_spend = await _key_spend_after_falling_back_from("refuses", monkeypatch)
    unbilled_spend, served_after_unbilled_spend = await _key_spend_after_falling_back_from(
        "rejects-the-key", monkeypatch
    )

    assert refused_spend > 0
    assert served_spend > 0
    assert (unbilled_spend, served_after_unbilled_spend) == (0.0, pytest.approx(served_spend))


@pytest.mark.asyncio
async def test_direct_call_charges_the_called_models_budget_when_a_provider_router_served_another_model() -> None:
    called_model: Final = "accounts/fireworks/routers/auto"
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "model": called_model,
            "custom_llm_provider": "fireworks_ai",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": "glm-5p3-flash",
                "model_group": "",
                "hidden_params": {"additional_headers": {"llm_provider-x-firerouter-served-model": "glm-5p3-flash"}},
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": {called_model: {"budget_limit": 0.0001, "time_period": "1d"}}
                }
            },
        },
    )

    assert await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{called_model}:1d") == pytest.approx(CHAT_COST)


@pytest.mark.asyncio
async def test_direct_call_without_a_served_model_header_charges_the_logged_models_budget() -> None:
    logged_model: Final = "openai/gpt-5.4-mini"
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "model": "gpt-5.4-mini",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": logged_model,
                "model_group": "",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": {logged_model: {"budget_limit": 0.0001, "time_period": "1d"}}
                }
            },
        },
    )

    assert await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{logged_model}:1d") == pytest.approx(CHAT_COST)


@pytest.mark.asyncio
async def test_direct_firerouter_call_charges_the_called_models_budget_when_hidden_params_are_excluded() -> None:
    called_model: Final = "accounts/fireworks/routers/auto"
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    response: Final = ModelResponse()
    response._hidden_params = {"additional_headers": {"llm_provider-x-firerouter-served-model": "glm-5p3-flash"}}

    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "model": called_model,
            "custom_llm_provider": "fireworks_ai",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": "glm-5p3-flash",
                "model_group": "",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": {called_model: {"budget_limit": 0.0001, "time_period": "1d"}}
                }
            },
        },
        response_obj=response,
    )

    assert await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{called_model}:1d") == pytest.approx(CHAT_COST)
