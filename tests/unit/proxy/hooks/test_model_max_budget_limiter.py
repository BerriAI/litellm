import asyncio
import functools
import itertools
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Final, cast

import pytest

import litellm
from litellm.caching.caching import DualCache
from litellm.batches.batch_utils import RecordedBatchCost
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases
from litellm.proxy._types import Litellm_EntityType, UserAPIKeyAuth
from litellm.proxy.db.db_transaction_queue.window_spend_update_queue import WindowSpendTransaction
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_counted_models
from litellm.proxy.hooks.model_budget_shared_windows import DatabaseSharedWindows, SharedWindows
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    build_model_max_budget_usage,
    model_access_groups_of,
    model_budget_spend_cache_key,
    resolve_model_budget,
    routed_models_of,
    team_member_budget_entity_id,
)
from litellm.router import Router
from litellm.types.caching import RedisPipelineIncrementOperation
from litellm.types.utils import LiteLLMBatch, LiteLLMRealtimeStreamLoggingObject, ModelResponse, Usage
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import POLLED_VIDEO_STATUS_KWARG

KEY_HASH: Final = "key-hash-batch"
SECOND_KEY_HASH: Final = "key-hash-second"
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
        output_file_id="file-output",
        usage=Usage(prompt_tokens=20, completion_tokens=18, total_tokens=38),
    )


def _event(
    call_type: str,
    response_cost: float,
    team_member_model_max_budget: Mapping[str, object] | None = None,
    user_id: str = USER_ID,
    team_id: str = TEAM_ID,
    guardrail_information: tuple[Mapping[str, object], ...] = (),
) -> dict[str, object]:
    return {
        "call_type": call_type,
        "standard_logging_object": {
            "call_type": call_type,
            "response_cost": response_cost,
            "guardrail_information": guardrail_information,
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
    await _log_success(limiter, _event("aretrieve_batch", response_cost), response_obj=batch)


async def _chat(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter,
    team_member_model_max_budget: Mapping[str, object] | None = None,
    user_id: str = USER_ID,
    team_id: str = TEAM_ID,
) -> None:
    await _log_success(
        limiter,
        _event(
            "acompletion",
            CHAT_COST,
            team_member_model_max_budget=team_member_model_max_budget,
            user_id=user_id,
            team_id=team_id,
        ),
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


@pytest.mark.parametrize(
    ("entity_type", "metadata_key", "refusal"),
    [
        (
            Litellm_EntityType.ORGANIZATION,
            "user_api_key_organization_model_max_budgets",
            "LiteLLM Organization: scope-1",
        ),
        (Litellm_EntityType.PROJECT, "user_api_key_project_model_max_budgets", "LiteLLM Project: scope-1"),
        (Litellm_EntityType.TAG, "user_api_key_tag_model_max_budgets", "LiteLLM Tag: scope-1"),
    ],
)
@pytest.mark.asyncio
async def test_organization_project_and_tag_model_budgets_are_charged_and_enforced_after_success(
    entity_type: Litellm_EntityType, metadata_key: str, refusal: str
):
    budget: Final = {MODEL_GROUP: {"max_budget": 0.0005, "budget_duration": "1d"}}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    event: Final = _event("acompletion", CHAT_COST)
    checks: Final = {
        Litellm_EntityType.ORGANIZATION: lambda entity_id: limiter.is_organization_within_model_budget(
            organization_id=entity_id, organization_model_max_budget=budget, model=MODEL_GROUP
        ),
        Litellm_EntityType.PROJECT: lambda entity_id: limiter.is_project_within_model_budget(
            project_id=entity_id, project_model_max_budget=budget, model=MODEL_GROUP
        ),
        Litellm_EntityType.TAG: lambda entity_id: limiter.is_tag_within_model_budget(
            tag=entity_id, tag_model_max_budget=budget, model=MODEL_GROUP
        ),
    }
    assert await checks[entity_type]("scope-1") is True

    await _log_success(
        limiter,
        {
            **event,
            "litellm_params": {
                "metadata": {
                    **cast(Mapping[str, Mapping[str, object]], event["litellm_params"])["metadata"],
                    metadata_key: {"scope-1": budget},
                }
            },
        },
    )

    spend_key: Final = model_budget_spend_cache_key(
        entity_type=entity_type, entity_id="scope-1", budget_model=MODEL_GROUP, budget_duration="1d"
    )
    assert await _spend(limiter, spend_key) == CHAT_COST
    with pytest.raises(litellm.BudgetExceededError, match=refusal):
        await checks[entity_type]("scope-1")
    assert await checks[entity_type]("scope-2") is True


@pytest.mark.parametrize("scope", ("organization", "project", "tag"))
@pytest.mark.asyncio
async def test_a_cap_on_a_team_model_access_group_blocks_the_organization_project_or_tag(scope: str):
    budget: Final = {"team-group": {"max_budget": 0, "budget_duration": "1d"}}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(),
        model_access_groups=lambda _model, team_id: frozenset({"team-group"}) if team_id == TEAM_ID else frozenset(),
    )

    def check(team_id: str | None) -> Awaitable[bool]:
        return {
            "organization": lambda: limiter.is_organization_within_model_budget(
                organization_id="scope-1", organization_model_max_budget=budget, model=MODEL_GROUP, team_id=team_id
            ),
            "project": lambda: limiter.is_project_within_model_budget(
                project_id="scope-1", project_model_max_budget=budget, model=MODEL_GROUP, team_id=team_id
            ),
            "tag": lambda: limiter.is_tag_within_model_budget(
                tag="scope-1", tag_model_max_budget=budget, model=MODEL_GROUP, team_id=team_id
            ),
        }[scope]()

    with pytest.raises(litellm.BudgetExceededError, match="scope-1, exceeded budget"):
        await check(TEAM_ID)
    assert await check("different-team") is True


@pytest.mark.asyncio
async def test_a_failure_the_provider_billed_uses_up_the_key_model_budget():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await limiter.async_log_failure_event(
        _event("anthropic_messages", CHAT_COST), response_obj=None, start_time=None, end_time=None
    )

    with pytest.raises(litellm.BudgetExceededError, match=f"exceeded budget for model={MODEL_GROUP}"):
        await limiter.is_key_within_model_budget(
            _key({MODEL_GROUP: {"max_budget": 0.0001, "budget_duration": "1d"}}), MODEL_GROUP
        )


@pytest.mark.asyncio
async def test_key_model_budget_is_charged_when_metadata_is_excluded_from_the_logging_payload():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    event: Final = _event("acompletion", CHAT_COST)
    payload: Final = cast(Mapping[str, object], event["standard_logging_object"])
    request_metadata: Final = cast(Mapping[str, Mapping[str, object]], event["litellm_params"])["metadata"]

    await _log_success(
        limiter,
        {
            **event,
            "standard_logging_object": {key: value for key, value in payload.items() if key != "metadata"},
            "litellm_params": {"metadata": {**request_metadata, **cast(Mapping[str, object], payload["metadata"])}},
        },
    )

    assert await _spend(limiter, KEY_SPEND_KEY) == CHAT_COST
    assert await _spend(limiter, USER_SPEND_KEY) == CHAT_COST


@pytest.mark.asyncio
async def test_a_retry_counts_the_follow_up_its_failure_already_billed_once_toward_the_key_model_budget():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="key-model-retry",
        function_id="key-model-retry",
        dynamic_async_success_callbacks=[limiter],
        dynamic_async_failure_callbacks=[limiter],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={
            "metadata": {
                "model_group": MODEL_GROUP,
                "user_api_key_hash": KEY_HASH,
                "user_api_key_model_max_budget": {MODEL_GROUP: {"budget_limit": 10.0, "time_period": "1d"}},
            }
        },
        custom_llm_provider="openai",
    )
    earlier_attempt: Final = (Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500), 0.5)
    served: Final = ModelResponse(
        model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    )
    now: Final = datetime.now()

    logging_obj.record_served_rounds_for_failure((earlier_attempt,))
    await logging_obj.async_failure_handler(Exception("the agentic follow-up failed"), "", now, now)
    logging_obj.carry_failed_attempt_usage()
    await logging_obj.async_success_handler(served, now, now)

    spend_key: Final = model_budget_spend_cache_key(
        entity_type=Litellm_EntityType.KEY, entity_id=KEY_HASH, budget_model=MODEL_GROUP, budget_duration="1d"
    )
    assert await _spend(limiter, spend_key) == pytest.approx(
        earlier_attempt[1] + litellm.completion_cost(served, model="gpt-4o-mini")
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


def _event_of_a_request_holding_a_recorded_batch_cost(
    call_type: str, response_cost: float, key_hash: str = KEY_HASH
) -> dict[str, object]:
    event: Final = _event(call_type, response_cost)
    logged: Final = event["standard_logging_object"]
    logging_obj: Final = LitellmLogging(
        model="openai/gpt-5.4-mini",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="call-holding-a-recorded-batch-cost",
        function_id="function-holding-a-recorded-batch-cost",
    )
    logging_obj.recorded_batch_cost = RecordedBatchCost(
        cost=response_cost, model="openai/gpt-5.4-mini", prompt_tokens=10, completion_tokens=5, total_tokens=15
    )
    return {
        **event,
        "standard_logging_object": {**logged, "metadata": {**logged["metadata"], "user_api_key_hash": key_hash}},
        "litellm_logging_obj": logging_obj,
    }


@pytest.mark.asyncio
async def test_a_key_retrieving_a_batch_whose_cost_is_already_recorded_is_not_charged_for_it():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    finished: Final = _batch("batch_first", "completed")
    second_key_event: Final = _event_of_a_request_holding_a_recorded_batch_cost(
        "aretrieve_batch", BATCH_COST, key_hash=SECOND_KEY_HASH
    )

    await _poll(limiter, finished, response_cost=BATCH_COST)
    await _log_success(limiter, second_key_event, response_obj=finished)

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(BATCH_COST)
    assert await _spend(limiter, f"virtual_key_spend:{SECOND_KEY_HASH}:{MODEL_GROUP}:1d") == 0


@pytest.mark.asyncio
async def test_a_chat_request_holding_an_already_recorded_batch_cost_is_still_charged():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    chat_event: Final = _event_of_a_request_holding_a_recorded_batch_cost("acompletion", CHAT_COST)

    await _log_success(limiter, chat_event, response_obj=None)

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(CHAT_COST)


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


async def _poll_video(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, video_id: str, status: str, response_cost: float
) -> None:
    await _log_success(
        limiter,
        {**_event("avideo_status", response_cost), POLLED_VIDEO_STATUS_KWARG: status},
        response_obj=VideoObject(id=video_id, object="video", status=status),
    )


@pytest.mark.asyncio
async def test_polls_of_a_finished_video_charge_each_per_model_budget_once():
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _poll_video(limiter, "video_first", "in_progress", response_cost=0)
    for _ in range(3):
        await _poll_video(limiter, "video_first", "completed", response_cost=BATCH_COST)
    await _poll_video(limiter, "video_second", "completed", response_cost=BATCH_COST)
    await _poll(limiter, _batch("video_first", "completed"), response_cost=BATCH_COST)

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(3 * BATCH_COST)
    assert await _spend(limiter, USER_SPEND_KEY) == pytest.approx(3 * BATCH_COST)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "polled", "guardrail_charges"),
    (
        ("avideo_status", lambda status: VideoObject(id="job_first", object="video", status=status), 4),
        ("aretrieve_batch", lambda status: _batch("job_first", status), 1),
    ),
)
async def test_only_the_finished_poll_pays_the_job_and_only_a_video_repoll_pays_its_guardrail(
    call_type, polled, guardrail_charges
):
    """A running video poll pays its guardrail like any request, while a batch retrieve before its cost is final
    charges nothing, as key spend defers it, so the retrieve that settles the batch pays the only guardrail."""
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    guardrail_cost: Final = 0.01
    priced: Final = ({"guardrail_name": "priced", "guardrail_cost": guardrail_cost},)

    def poll(status: str, response_cost: float) -> dict[str, object]:
        return {**_event(call_type, response_cost, guardrail_information=priced), POLLED_VIDEO_STATUS_KWARG: status}

    await _log_success(limiter, poll("in_progress", guardrail_cost), polled("in_progress"))
    for _ in range(3):
        await _log_success(limiter, poll("completed", BATCH_COST + guardrail_cost), polled("completed"))

    assert await _spend(limiter, KEY_SPEND_KEY) == pytest.approx(BATCH_COST + guardrail_charges * guardrail_cost)


OPUS_GROUP: Final = "claude-opus"
OPUS_GROUP_MEMBERS: Final = MappingProxyType(
    {"claude-opus-4-8": frozenset({OPUS_GROUP}), "claude-opus-5-5": frozenset({OPUS_GROUP})}
)
FAMILY_CAP: Final = {"budget_limit": CHAT_COST, "time_period": "1d"}  # mutable-ok: BudgetConfig validates dicts only
ROOMY_CAP: Final = {
    "budget_limit": CHAT_COST * 100,
    "time_period": "1d",
}  # mutable-ok: BudgetConfig validates dicts only
WINDOW_EPOCH: Final = datetime(2026, 10, 20, 9, 30, tzinfo=timezone.utc).timestamp()


def _model_access_groups(
    groups_by_model: Mapping[str, frozenset[str]],
) -> Callable[[str, str | None], frozenset[str]]:
    return lambda model, _team_id: groups_by_model.get(model, frozenset())


@dataclass(frozen=True, slots=True)
class _WindowRow:
    window_start: datetime
    spend: float


class _WindowSpendDatabase:
    def __init__(self) -> None:
        self.rows: Mapping[str, _WindowRow] = MappingProxyType({})
        self.queued: tuple[WindowSpendTransaction, ...] = ()
        self.reachable = True

    @property
    def litellm_budgetwindowspend(self) -> "_WindowSpendDatabase":
        return self

    async def find_unique(self, where: Mapping[str, Mapping[str, str]]) -> _WindowRow | None:
        await asyncio.sleep(0)
        self._answer()
        return self.rows.get(where["entity_type_entity_id_window_duration"]["entity_id"])

    async def execute_raw(
        self,
        query: str,
        entity_type: str,
        entity_id: str,
        window_duration: str,
        window_start: datetime,
        replaces_window_start: datetime | None,
    ) -> int:
        await asyncio.sleep(0)
        self._answer()
        stored: Final = self.rows.get(entity_id)
        if stored is not None and (replaces_window_start is None or stored.window_start > replaces_window_start):
            return 0
        self.rows = MappingProxyType({**self.rows, entity_id: _WindowRow(window_start=window_start, spend=0.0)})
        return 1

    async def queue(self, transaction: WindowSpendTransaction) -> None:
        self.queued = (*self.queued, transaction)

    def flush(self) -> None:
        self.rows = functools.reduce(_upsert_window_spend, self.queued, self.rows)
        self.queued = ()

    def replica(self) -> DatabaseSharedWindows:
        return DatabaseSharedWindows(
            prisma_client_source=lambda: SimpleNamespace(db=self, writer_db=self),  # pyright: ignore[reportArgumentType]  # duck-typed prisma double
            sink=self.queue,
        )

    def _answer(self) -> None:
        if not self.reachable:
            raise ConnectionError("database is unreachable")


def _upsert_window_spend(
    rows: Mapping[str, _WindowRow], transaction: WindowSpendTransaction
) -> Mapping[str, _WindowRow]:
    window_start: Final = datetime.fromisoformat(transaction["window_start"])
    stored: Final = rows.get(transaction["entity_id"])
    row: Final = (
        _WindowRow(window_start=stored.window_start, spend=stored.spend + transaction["spend"])
        if stored is not None and stored.window_start >= window_start
        else _WindowRow(window_start=window_start, spend=transaction["spend"])
    )
    return MappingProxyType({**rows, transaction["entity_id"]: row})


def _family_limiter(
    groups_by_model: Mapping[str, frozenset[str]] = OPUS_GROUP_MEMBERS,
    dual_cache: DualCache | None = None,
    shared_windows: SharedWindows | None = None,
    clock: Callable[[], float] = time.time,
) -> PROXY_VirtualKeyModelMaxBudgetLimiter:
    return PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=dual_cache or DualCache(),
        clock=clock,
        model_access_groups=_model_access_groups(groups_by_model),
        shared_windows=shared_windows or _WindowSpendDatabase().replica(),
    )


def _key(model_max_budget: Mapping[str, object]) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token=KEY_HASH, key_alias="opus-family", model_max_budget=dict(model_max_budget))


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team"))
@pytest.mark.parametrize("prefix", ("", "anthropic/"))
@pytest.mark.parametrize("budget_alias", (False, True))
async def test_latest_alias_is_blocked_by_either_model_budget(scope: str, prefix: str, budget_alias: bool) -> None:
    target: Final = get_model_latest_aliases()["anthropic"]["claude-opus-latest"]
    name: Final = "claude-opus-latest" if budget_alias else target
    budget: Final = {f"{prefix}{name}": {"max_budget": 0, "budget_duration": "1d"}}
    limiter: Final = _family_limiter()
    admission: Final = (
        limiter.is_key_within_model_budget(_key(budget), "anthropic/claude-opus-latest")
        if scope == "key"
        else limiter.is_team_within_model_budget(TEAM_ID, budget, None, "anthropic/claude-opus-latest")
    )
    with pytest.raises(litellm.BudgetExceededError, match="exceeded budget"):
        await admission


@pytest.mark.asyncio
@pytest.mark.parametrize("model_template", ("anthropic/{target}", "anthropic/unknown-model"))
async def test_latest_alias_budget_does_not_govern_other_requests(model_template: str) -> None:
    model: Final = model_template.format(target=get_model_latest_aliases()["anthropic"]["claude-opus-latest"])
    limiter: Final = _family_limiter()
    budget: Final = {"anthropic/claude-opus-latest": {"max_budget": 0, "budget_duration": "1d"}}
    assert await limiter.is_key_within_model_budget(_key(budget), model)
    assert await limiter.is_team_within_model_budget(TEAM_ID, budget, None, model)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", (Litellm_EntityType.KEY, Litellm_EntityType.TEAM))
@pytest.mark.parametrize(
    "entry_templates",
    (
        ("anthropic/claude-opus-latest", "{target}"),
        ("claude-opus*",),
        ("anthropic/{target}",),
        ("{target}",),
    ),
)
@pytest.mark.parametrize("requested_template", ("anthropic/claude-opus-latest", "anthropic/{target}"))
async def test_latest_alias_spend_charges_each_governing_counter_once(
    scope: Litellm_EntityType, entry_templates: tuple[str, ...], requested_template: str
) -> None:
    target: Final = get_model_latest_aliases()["anthropic"]["claude-opus-latest"]
    entries: Final = tuple(template.format(target=target) for template in entry_templates)
    requested: Final = requested_template.format(target=target)
    budget: Final = {entry: FAMILY_CAP for entry in entries}
    cache: Final = DualCache()
    limiter: Final = _family_limiter(dual_cache=cache)
    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "model": target,
                "model_group": requested,
                "response_cost": CHAT_COST,
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": budget if scope == Litellm_EntityType.KEY else {},
                    "user_api_key_team_model_max_budget": budget if scope == Litellm_EntityType.TEAM else {},
                }
            },
        },
    )
    for entry in entries:
        spend_key: Final = model_budget_spend_cache_key(
            entity_type=scope,
            entity_id=KEY_HASH if scope == Litellm_EntityType.KEY else TEAM_ID,
            budget_model=entry,
            budget_duration="1d",
        )
        expected: Final = (
            CHAT_COST
            if requested == "anthropic/claude-opus-latest" or entry != "anthropic/claude-opus-latest"
            else None
        )
        assert await cache.async_get_cache(spend_key, local_only=True) == expected
    admission: Final = (
        limiter.is_key_within_model_budget(_key(budget), requested)
        if scope == Litellm_EntityType.KEY
        else limiter.is_team_within_model_budget(TEAM_ID, budget, None, requested)
    )
    with pytest.raises(litellm.BudgetExceededError, match="exceeded budget"):
        await admission


async def _spend_on(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter, model: str, model_max_budget: Mapping[str, object]
) -> None:
    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": f"anthropic/{model}",
                "model_group": model,
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {"metadata": {"user_api_key_model_max_budget": dict(model_max_budget)}},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("family_entry", ["claude-opus*", OPUS_GROUP])
async def test_every_opus_version_draws_from_one_family_entry(family_entry: str):
    budget: Final = {family_entry: FAMILY_CAP}
    limiter: Final = _family_limiter()
    assert await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-5-5")

    await _spend_on(limiter, model="claude-opus-4-8", model_max_budget=budget)

    with pytest.raises(
        litellm.BudgetExceededError, match=rf"model=claude-opus-5-5, budget_model={re.escape(family_entry)}$"
    ):
        await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-5-5")
    assert await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-sonnet-5")


ALIASED_GROUP: Final = "claude-bedrock-opus-4-8"
GROUP_ALIASES: Final = ("opus", "claude-opus-4-8")


def _router_with_global_aliases() -> Router:
    return Router(
        model_list=[
            {
                "model_name": ALIASED_GROUP,
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
            }
        ],
        model_group_alias={alias: ALIASED_GROUP for alias in GROUP_ALIASES},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("spent_under", [ALIASED_GROUP, *GROUP_ALIASES])
async def test_a_model_group_entry_gates_and_charges_its_global_aliases(
    monkeypatch: pytest.MonkeyPatch, spent_under: str
):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router_with_global_aliases())
    budget: Final = {ALIASED_GROUP: FAMILY_CAP}
    limiter: Final = _family_limiter()

    await _spend_on(limiter, model=spent_under, model_max_budget=budget)

    for requested in (ALIASED_GROUP, *GROUP_ALIASES):
        with pytest.raises(litellm.BudgetExceededError, match=rf"model={re.escape(requested)}$"):
            await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model=requested)


@pytest.mark.asyncio
async def test_an_entry_named_after_a_global_alias_still_governs_that_alias(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router_with_global_aliases())
    budget: Final = {ALIASED_GROUP: FAMILY_CAP, "opus": ROOMY_CAP}
    limiter: Final = _family_limiter()

    await _spend_on(limiter, model=ALIASED_GROUP, model_max_budget=budget)

    assert await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="opus")
    with pytest.raises(litellm.BudgetExceededError):
        await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-4-8")


@pytest.mark.asyncio
async def test_a_model_added_to_the_access_group_later_is_covered_with_no_key_change():
    budget: Final = {OPUS_GROUP: FAMILY_CAP}
    shared_cache: Final = DualCache()
    before_group_change: Final = _family_limiter(dual_cache=shared_cache)
    after_group_change: Final = _family_limiter(
        groups_by_model={**OPUS_GROUP_MEMBERS, "claude-opus-6": frozenset({OPUS_GROUP})}, dual_cache=shared_cache
    )

    await _spend_on(before_group_change, model="claude-opus-4-8", model_max_budget=budget)

    assert await before_group_change.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-6")
    with pytest.raises(litellm.BudgetExceededError):
        await after_group_change.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-6")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "checked_model", "blocked"),
    [
        ({"claude-opus-4-8": ROOMY_CAP, "claude-opus*": FAMILY_CAP}, "claude-opus-4-8", False),
        ({"claude-opus-4-8": ROOMY_CAP, "claude-opus*": FAMILY_CAP}, "claude-opus-5-5", False),
        ({OPUS_GROUP: FAMILY_CAP, "claude-opus*": ROOMY_CAP}, "claude-opus-5-5", True),
        ({"claude-opus-4*": FAMILY_CAP, "claude-opus*": ROOMY_CAP}, "claude-opus-4-7", True),
        ({"claude-opus-4*": FAMILY_CAP, "claude-opus*": ROOMY_CAP}, "claude-opus-5-5", False),
        ({"claude-opus-4*": {"budget_limit": CHAT_COST}, "claude-opus*": FAMILY_CAP}, "claude-opus-5-5", True),
        ({"claude-opus-4*": FAMILY_CAP, "c" + "*" * 15: ROOMY_CAP}, "claude-opus-4-7", True),
    ],
)
async def test_the_most_specific_entry_takes_the_spend_and_gates_the_request(
    budget: Mapping[str, object], checked_model: str, blocked: bool
):
    limiter: Final = _family_limiter()

    await _spend_on(limiter, model="claude-opus-4-8", model_max_budget=budget)

    if blocked:
        with pytest.raises(litellm.BudgetExceededError):
            await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model=checked_model)
    else:
        assert await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model=checked_model)


@pytest.mark.asyncio
async def test_an_exact_entry_refusal_reads_as_before_for_a_provider_prefixed_model():
    budget: Final = {"claude-opus-4-8": FAMILY_CAP}
    limiter: Final = _family_limiter()

    await _spend_on(limiter, model="claude-opus-4-8", model_max_budget=budget)

    with pytest.raises(litellm.BudgetExceededError, match=r"model=anthropic/claude-opus-4-8$"):
        await limiter.is_key_within_model_budget(user_api_key_dict=_key(budget), model="anthropic/claude-opus-4-8")


async def _spend_on_team_key(
    limiter: PROXY_VirtualKeyModelMaxBudgetLimiter,
    model: str,
    key_model_max_budget: Mapping[str, object],
    team_model_max_budget: Mapping[str, object],
) -> None:
    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": f"anthropic/{model}",
                "model_group": model,
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": dict(key_model_max_budget),
                    "user_api_key_team_model_max_budget": dict(team_model_max_budget),
                }
            },
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_model_max_budget", "team_blocks"),
    [({"claude-opus*": FAMILY_CAP}, True), ({OPUS_GROUP: FAMILY_CAP}, True), ({"claude-opus-4-8": FAMILY_CAP}, False)],
)
async def test_a_key_entry_named_after_the_model_replaces_only_the_team_entry_of_that_name(
    team_model_max_budget: Mapping[str, object], team_blocks: bool
):
    key_model_max_budget: Final = {"claude-opus-4-8": ROOMY_CAP}
    limiter: Final = _family_limiter()

    await _spend_on_team_key(
        limiter,
        model="claude-opus-4-8",
        key_model_max_budget=key_model_max_budget,
        team_model_max_budget=team_model_max_budget,
    )
    team_check: Final = limiter.is_team_within_model_budget(
        team_id=TEAM_ID,
        team_model_max_budget=team_model_max_budget,
        key_model_max_budget=key_model_max_budget,
        model="claude-opus-4-8",
    )

    if team_blocks:
        with pytest.raises(litellm.BudgetExceededError, match=r"budget_model="):
            await team_check
    else:
        assert await team_check


TEAM_OPUS_GROUP: Final = "team-opus"


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_entry", [TEAM_OPUS_GROUP, "claude-opus*"])
async def test_a_team_model_is_gated_and_charged_under_its_public_name(budget_entry: str):
    router: Final = Router(
        model_list=[
            {
                "model_name": f"model_name_{TEAM_ID}_opus",
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
                "model_info": {
                    "id": "team-opus-deployment",
                    "team_id": TEAM_ID,
                    "team_public_model_name": "claude-opus-4-8",
                    "access_groups": [TEAM_OPUS_GROUP],
                },
            }
        ]
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(),
        model_access_groups=lambda model, team_id: model_access_groups_of(router=router, model=model, team_id=team_id),
        shared_windows=_WindowSpendDatabase().replica(),
    )
    budget: Final = {budget_entry: FAMILY_CAP}
    team_key: Final = UserAPIKeyAuth(token=KEY_HASH, team_id=TEAM_ID, model_max_budget=budget)
    assert await limiter.is_key_within_model_budget(user_api_key_dict=team_key, model="claude-opus-4-8")

    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": "anthropic/claude-opus-4-8",
                "model_group": f"model_name_{TEAM_ID}_opus",
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": budget,
                    "model_info": router.get_deployment(model_id="team-opus-deployment").model_info.model_dump(),
                }
            },
        },
    )

    with pytest.raises(litellm.BudgetExceededError, match=rf"budget_model={re.escape(budget_entry)}$"):
        await limiter.is_key_within_model_budget(user_api_key_dict=team_key, model="claude-opus-4-8")


@pytest.mark.asyncio
async def test_spend_charged_while_the_database_is_unreachable_reaches_the_shared_window_without_wiping_it():
    budget: Final = {"claude-opus*": ROOMY_CAP}
    database: Final = _WindowSpendDatabase()
    clock: Final = _Clock()
    clock.advance(WINDOW_EPOCH)
    replica_a: Final = _family_limiter(shared_windows=database.replica(), clock=clock.now)
    replica_b: Final = _family_limiter(shared_windows=database.replica(), clock=clock.now)

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    database.flush()
    clock.advance(60)
    database.reachable = False
    await _spend_on(replica_b, model="claude-opus-4-8", model_max_budget=budget)
    database.reachable = True
    database.flush()
    clock.advance(60)
    await _spend_on(replica_b, model="claude-opus-5-5", model_max_budget=budget)
    database.flush()

    usage: Final = await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=KEY_HASH,
        model_max_budget=budget,
        cache=DualCache(),
        now=datetime.fromtimestamp(clock.now(), tz=timezone.utc),
        shared_windows=database.replica(),
    )
    assert usage["claude-opus*"]["current_spend"] == round(CHAT_COST * 3, 4)
    assert (
        usage["claude-opus*"]["budget_reset_at"]
        == datetime.fromtimestamp(WINDOW_EPOCH + 24 * 3600, tz=timezone.utc).isoformat()
    )


@pytest.mark.asyncio
async def test_end_user_windows_stay_on_the_replica_without_redis():
    budget: Final = {"claude-opus*": FAMILY_CAP}
    table: Final = _WindowSpendDatabase()
    limiter: Final = _family_limiter(shared_windows=table.replica())

    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "call_type": "acompletion",
                "response_cost": CHAT_COST,
                "model": "anthropic/claude-opus-4-8",
                "model_group": "claude-opus-4-8",
                "end_user": "end-user-1",
                "metadata": {},
            },
            "litellm_params": {"metadata": {"user_api_key_end_user_model_max_budget": budget}},
        },
    )
    table.flush()

    assert dict(table.rows) == {}
    with pytest.raises(litellm.BudgetExceededError, match="model=claude-opus-5-5"):
        await limiter.is_end_user_within_model_budget(
            end_user_id="end-user-1", end_user_model_max_budget=budget, model="claude-opus-5-5"
        )


def test_an_access_group_named_after_a_served_model_never_widens_that_models_entry():
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test"},
                "model_info": {"access_groups": ["gpt-4o", "openai-models"]},
            },
            {
                "model_name": "gpt-4o-mini",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                "model_info": {"access_groups": ["gpt-4o", "openai-models"]},
            },
        ]
    )

    def governing_entry(model_max_budget: Mapping[str, object]) -> str | None:
        resolved: Final = resolve_model_budget(
            model="gpt-4o-mini",
            model_max_budget=model_max_budget,
            model_access_groups=lambda model, team_id: model_access_groups_of(
                router=router, model=model, team_id=team_id
            ),
        )
        return None if resolved is None else resolved.budget_model

    assert governing_entry({"gpt-4o": FAMILY_CAP}) is None
    assert governing_entry({"openai-models": FAMILY_CAP}) == "openai-models"
    assert routed_models_of(router).members("gpt-4o") == frozenset()
    assert routed_models_of(router).members("openai-models") == frozenset({"gpt-4o", "gpt-4o-mini"})


@pytest.mark.asyncio
async def test_key_info_usage_reports_the_family_total():
    budget: Final = {"claude-opus*": ROOMY_CAP}
    limiter: Final = _family_limiter()

    await _spend_on(limiter, model="claude-opus-4-8", model_max_budget=budget)
    await _spend_on(limiter, model="claude-opus-5-5", model_max_budget=budget)

    usage: Final = await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=KEY_HASH,
        model_max_budget=budget,
        cache=limiter.dual_cache,
    )
    assert usage["claude-opus*"]["current_spend"] == round(CHAT_COST * 2, 4)


@pytest.mark.parametrize(
    ("pattern", "model", "governs"),
    [
        ("claude-opus*", "claude-opus-4-8", True),
        ("claude-opus*", "anthropic/claude-opus-4-8", True),
        ("anthropic/claude-opus*", "anthropic/claude-opus-4-8", True),
        ("anthropic/claude-opus*", "claude-opus-4-8", False),
        ("claude-opus*", "my-claude-opus-4-8", False),
        ("claude-opus*", "claude-sonnet-5", False),
        ("gpt-4.1*", "gpt-401-mini", False),
        ("*", "claude-sonnet-5", True),
    ],
)
def test_glob_entries_match_the_whole_model_name_with_only_star_as_a_wildcard(pattern: str, model: str, governs: bool):
    resolved: Final = resolve_model_budget(
        model=model, model_max_budget={pattern: FAMILY_CAP}, model_access_groups=_model_access_groups({})
    )

    assert (resolved is not None and resolved.budget_model == pattern) is governs


@pytest.mark.asyncio
async def test_replicas_without_redis_enforce_one_family_cap_together():
    budget: Final = {"claude-opus*": FAMILY_CAP}
    table: Final = _WindowSpendDatabase()
    replica_a: Final = _family_limiter(shared_windows=table.replica())
    replica_b: Final = _family_limiter(shared_windows=table.replica())

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    table.flush()

    with pytest.raises(litellm.BudgetExceededError, match="model=claude-opus-5-5"):
        await replica_b.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-5-5")


@pytest.mark.asyncio
async def test_replicas_sharing_redis_enforce_the_family_cap_without_the_database():
    budget: Final = {"claude-opus*": FAMILY_CAP}
    redis: Final = _SharedRedisDouble()
    table: Final = _WindowSpendDatabase()
    replica_a: Final = _family_limiter(
        dual_cache=DualCache(redis_cache=redis),  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
        shared_windows=table.replica(),
    )
    replica_b: Final = _family_limiter(
        dual_cache=DualCache(redis_cache=redis),  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
        shared_windows=table.replica(),
    )

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    await _drain_redis_pushes()
    table.flush()

    with pytest.raises(litellm.BudgetExceededError, match="model=claude-opus-5-5"):
        await replica_b.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-5-5")
    assert dict(table.rows) == {}


@pytest.mark.asyncio
async def test_a_replica_charges_the_open_shared_window_instead_of_restarting_it():
    budget: Final = {"claude-opus*": {"budget_limit": CHAT_COST * 1.5, "time_period": "1d"}}
    table: Final = _WindowSpendDatabase()
    clock: Final = _Clock()
    clock.advance(WINDOW_EPOCH)
    replica_a: Final = _family_limiter(shared_windows=table.replica(), clock=clock.now)
    replica_b: Final = _family_limiter(shared_windows=table.replica(), clock=clock.now)

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    table.flush()
    clock.advance(3600)
    await _spend_on(replica_b, model="claude-opus-5-5", model_max_budget=budget)
    table.flush()

    for replica in (replica_a, replica_b):
        with pytest.raises(litellm.BudgetExceededError):
            await replica.is_key_within_model_budget(user_api_key_dict=_key(budget), model="claude-opus-5-5")


@pytest.mark.asyncio
async def test_key_info_on_one_replica_reports_spend_from_every_replica():
    budget: Final = {"claude-opus*": ROOMY_CAP}
    table: Final = _WindowSpendDatabase()
    replica_a: Final = _family_limiter(shared_windows=table.replica())
    replica_b: Final = _family_limiter(shared_windows=table.replica())

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    await _spend_on(replica_b, model="claude-opus-5-5", model_max_budget=budget)
    table.flush()

    usage: Final = await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=KEY_HASH,
        model_max_budget=budget,
        cache=replica_a.dual_cache,
        shared_windows=table.replica(),
    )
    assert usage["claude-opus*"]["current_spend"] == round(CHAT_COST * 2, 4)
    assert usage["claude-opus*"]["budget_reset_at"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_model", ["claude-opus*", "claude-opus-4-8"])
async def test_replicas_starting_a_window_moments_apart_keep_each_others_spend(budget_model: str):
    budget: Final = {budget_model: ROOMY_CAP}
    table: Final = _WindowSpendDatabase()
    clock: Final = _Clock()
    clock.advance(WINDOW_EPOCH)
    replica_a: Final = _family_limiter(shared_windows=table.replica(), clock=clock.now)
    replica_b: Final = _family_limiter(shared_windows=table.replica(), clock=clock.now)

    await _spend_on(replica_a, model="claude-opus-4-8", model_max_budget=budget)
    clock.advance(1)
    await _spend_on(replica_b, model="claude-opus-4-8", model_max_budget=budget)
    table.flush()

    usage: Final = await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=KEY_HASH,
        model_max_budget=budget,
        cache=DualCache(),
        now=datetime.fromtimestamp(clock.now(), tz=timezone.utc),
        shared_windows=table.replica(),
    )
    assert usage[budget_model]["current_spend"] == round(CHAT_COST * 2, 4)


@pytest.mark.asyncio
async def test_concurrent_first_charges_on_one_replica_both_count():
    budget: Final = {"claude-opus*": ROOMY_CAP}
    clock: Final = _Clock()
    clock.advance(WINDOW_EPOCH)
    limiter: Final = _family_limiter(shared_windows=_WindowSpendDatabase().replica(), clock=clock.now)

    await asyncio.gather(
        _spend_on(limiter, model="claude-opus-4-8", model_max_budget=budget),
        _spend_on(limiter, model="claude-opus-5-5", model_max_budget=budget),
    )

    usage: Final = await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=KEY_HASH,
        model_max_budget=budget,
        cache=limiter.dual_cache,
        now=datetime.fromtimestamp(clock.now(), tz=timezone.utc),
        shared_windows=_WindowSpendDatabase().replica(),
    )
    assert usage["claude-opus*"]["current_spend"] == round(CHAT_COST * 2, 4)


@pytest.mark.asyncio
async def test_a_live_session_charges_a_delegated_response_to_the_delegated_models_budget():
    delegated: Final = {
        "type": "response.event",
        "event": {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "model": "gpt-4o-mini",
                "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
            },
        },
    }
    delegated_cost: Final = (
        1000 * litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"]
        + 500 * litellm.model_cost["gpt-4o-mini"]["output_cost_per_token"]
    )
    voice_cost: Final = 0.02
    budget: Final = {"budget_limit": 1.0, "time_period": "1d"}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "_arealtime",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "_arealtime",
                "response_cost": voice_cost + delegated_cost,
                "model": "gpt-live-1",
                "model_group": "gpt-live-1",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "metadata": {"user_api_key_model_max_budget": {"gpt-live-1": budget, "gpt-4o-mini": budget}}
            },
        },
        response_obj=LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(), results=[{"type": "session.closed", "usage": {"seconds": 12}}, delegated]
        ),
    )

    assert {
        model: await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{model}:1d")
        for model in ("gpt-live-1", "gpt-4o-mini")
    } == {"gpt-live-1": pytest.approx(voice_cost), "gpt-4o-mini": pytest.approx(delegated_cost)}


@pytest.mark.asyncio
async def test_a_delegated_response_whose_model_the_key_budgets_is_billed_to_the_key_and_not_the_team():
    delegated: Final = {
        "type": "response.event",
        "event": {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "model": "gpt-4o-mini",
                "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
            },
        },
    }
    delegated_cost: Final = (
        1000 * litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"]
        + 500 * litellm.model_cost["gpt-4o-mini"]["output_cost_per_token"]
    )
    voice_cost: Final = 0.02
    budget: Final = {"budget_limit": 1.0, "time_period": "1d"}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "_arealtime",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "_arealtime",
                "response_cost": voice_cost + delegated_cost,
                "model": "gpt-live-1",
                "model_group": "gpt-live-1",
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": {"gpt-4o-mini": budget},
                    "user_api_key_team_model_max_budget": {"gpt-live-1": budget, "gpt-4o-mini": budget},
                }
            },
        },
        response_obj=LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(), results=[{"type": "session.closed", "usage": {"seconds": 12}}, delegated]
        ),
    )

    spent: Final = {
        (entity_type, model): await _spend(
            limiter,
            model_budget_spend_cache_key(
                entity_type=entity_type, entity_id=entity_id, budget_model=model, budget_duration="1d"
            ),
        )
        for (entity_type, entity_id), model in itertools.product(
            ((Litellm_EntityType.KEY, KEY_HASH), (Litellm_EntityType.TEAM, TEAM_ID)), ("gpt-live-1", "gpt-4o-mini")
        )
    }
    assert spent == {
        (Litellm_EntityType.KEY, "gpt-live-1"): 0.0,
        (Litellm_EntityType.KEY, "gpt-4o-mini"): pytest.approx(delegated_cost),
        (Litellm_EntityType.TEAM, "gpt-live-1"): pytest.approx(voice_cost),
        (Litellm_EntityType.TEAM, "gpt-4o-mini"): 0.0,
    }


@pytest.mark.asyncio
async def test_a_delegated_response_is_charged_to_every_budgeted_group_that_calls_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups: Final = ("a-shared", "z-capped", "team-capped")
    calls_the_model: Final = {"model": "openai/gpt-4o-mini", "api_key": "sk-test"}
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {"model_name": "a-shared", "litellm_params": calls_the_model},
                {"model_name": "z-capped", "litellm_params": calls_the_model},
                {"model_name": "flagship", "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test"}},
                {
                    "model_name": f"model_name_{TEAM_ID}_capped",
                    "litellm_params": calls_the_model,
                    "model_info": {"team_id": TEAM_ID, "team_public_model_name": "team-capped"},
                },
            ]
        ),
    )
    delegated_cost: Final = (
        1000 * litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"]
        + 500 * litellm.model_cost["gpt-4o-mini"]["output_cost_per_token"]
    )
    budget: Final = {"budget_limit": 1.0, "time_period": "1d"}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "_arealtime",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "_arealtime",
                "response_cost": delegated_cost,
                "model": "gpt-live-1",
                "model_group": "gpt-live-1",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "metadata": {"user_api_key_model_max_budget": dict.fromkeys((*groups, "flagship"), budget)}
            },
        },
        response_obj=LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(),
            results=[
                {
                    "type": "response.event",
                    "event": {
                        "type": "response.completed",
                        "response": {
                            "id": "resp-1",
                            "model": "gpt-4o-mini",
                            "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
                        },
                    },
                }
            ],
        ),
    )

    assert {
        group: await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{group}:1d") for group in (*groups, "flagship")
    } == {**{group: pytest.approx(delegated_cost) for group in groups}, "flagship": 0.0}


@pytest.mark.asyncio
async def test_a_delegated_response_is_charged_once_to_a_budget_that_covers_several_of_its_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups: Final = ("a-shared", "z-capped", "team-capped")
    calls_the_model: Final = {"model": "openai/gpt-4o-mini", "api_key": "sk-test"}
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {"model_name": "a-shared", "litellm_params": calls_the_model},
                {"model_name": "z-capped", "litellm_params": calls_the_model},
                {
                    "model_name": f"model_name_{TEAM_ID}_capped",
                    "litellm_params": calls_the_model,
                    "model_info": {"team_id": TEAM_ID, "team_public_model_name": "team-capped"},
                },
            ]
        ),
    )
    delegated_cost: Final = (
        1000 * litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"]
        + 500 * litellm.model_cost["gpt-4o-mini"]["output_cost_per_token"]
    )
    budget: Final = {"budget_limit": 1.0, "time_period": "1d"}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "_arealtime",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "_arealtime",
                "response_cost": delegated_cost,
                "model": "gpt-live-1",
                "model_group": "gpt-live-1",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {"metadata": {"user_api_key_model_max_budget": {"*": budget}}},
        },
        response_obj=LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(),
            results=[
                {
                    "type": "response.event",
                    "event": {
                        "type": "response.completed",
                        "response": {
                            "id": "resp-1",
                            "model": "gpt-4o-mini",
                            "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
                        },
                    },
                }
            ],
        ),
    )

    assert await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:*:1d") == pytest.approx(delegated_cost)


@pytest.mark.asyncio
async def test_a_delegated_response_is_charged_at_the_regional_price_of_its_session():
    model: Final = next(
        name
        for name, info in litellm.model_cost.items()
        if info.get("litellm_provider") == "openai"
        and info.get("mode") == "chat"
        and info.get("regional_processing_uplift_multiplier_eu", 1.0) > 1.0
    )
    regional_cost: Final = litellm.model_cost[model]["regional_processing_uplift_multiplier_eu"] * (
        1000 * litellm.model_cost[model]["input_cost_per_token"]
        + 500 * litellm.model_cost[model]["output_cost_per_token"]
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())

    await _log_success(
        limiter,
        {
            "call_type": "_arealtime",
            "custom_llm_provider": "openai",
            "standard_logging_object": {
                "call_type": "_arealtime",
                "response_cost": regional_cost,
                "model": "gpt-live-1",
                "model_group": "gpt-live-1",
                "metadata": {"user_api_key_hash": KEY_HASH},
            },
            "litellm_params": {
                "data_residency": "eu",
                "metadata": {"user_api_key_model_max_budget": {model: {"budget_limit": 1.0, "time_period": "1d"}}},
            },
        },
        response_obj=LiteLLMRealtimeStreamLoggingObject(
            usage=Usage(),
            results=[
                {
                    "type": "response.event",
                    "event": {
                        "type": "response.completed",
                        "response": {
                            "id": "resp-1",
                            "model": model,
                            "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
                        },
                    },
                }
            ],
        ),
    )

    assert await _spend(limiter, f"virtual_key_spend:{KEY_HASH}:{model}:1d") == pytest.approx(regional_cost), model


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


LATEST_ALIAS: Final = "anthropic/claude-opus-latest"
LATEST_TARGET: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
_ELSEWHERE: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-sonnet-latest']}"
_OTHER_MODEL: Final = {"model_name": "ours", "litellm_params": {"model": _ELSEWHERE, "api_key": "k"}}


def _router_for_latest_alias(mapping: str) -> Router | None:
    match mapping:
        case "router model_group_alias":
            return Router(model_list=[_OTHER_MODEL], model_group_alias={LATEST_ALIAS: "ours"})
        case "routing group":
            return Router(
                model_list=[_OTHER_MODEL],
                routing_groups=[{"group_name": LATEST_ALIAS, "models": ["ours"], "routing_strategy": "simple-shuffle"}],
            )
        case "the caller's team model" | "another team's team model":
            return Router(
                model_list=[
                    _OTHER_MODEL,
                    {
                        **_OTHER_MODEL,
                        "model_name": "ours_team",
                        "model_info": {
                            "team_id": TEAM_ID if mapping == "the caller's team model" else "team-other",
                            "team_public_model_name": LATEST_ALIAS,
                        },
                    },
                ]
            )
        case "config model named after it":
            return Router(model_list=[{**_OTHER_MODEL, "model_name": LATEST_ALIAS}])
        case "nothing":
            return Router(model_list=[_OTHER_MODEL])
        case "config model on the versioned model":
            return Router(model_list=[{"model_name": LATEST_ALIAS, "litellm_params": {"model": LATEST_TARGET}}])
        case _:
            return None


def _latest_alias_budget_limiter(mapping: str, dual_cache: DualCache) -> PROXY_VirtualKeyModelMaxBudgetLimiter:
    router: Final = _router_for_latest_alias(mapping)
    return PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=dual_cache,
        model_access_groups=_model_access_groups({}),
        shared_windows=_WindowSpendDatabase().replica(),
        counted_models=lambda model, team_id: latest_alias_counted_models(model, router, team_id),
    )


_MAPPED_ELSEWHERE: Final = (
    "router model_group_alias",
    "routing group",
    "the caller's team model",
    "config model named after it",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team"))
@pytest.mark.parametrize(
    "mapping",
    _MAPPED_ELSEWHERE + ("nothing", "config model on the versioned model", "another team's team model", "no router"),
)
async def test_a_latest_name_is_held_to_its_cost_map_models_budget_only_when_nothing_maps_it_elsewhere(
    scope: str, mapping: str
) -> None:
    limiter: Final = _latest_alias_budget_limiter(mapping, DualCache())
    budget: Final = {LATEST_TARGET: {"max_budget": 0, "budget_duration": "1d"}}
    admission: Final = (
        limiter.is_key_within_model_budget(
            UserAPIKeyAuth(token=KEY_HASH, team_id=TEAM_ID, model_max_budget=budget), LATEST_ALIAS
        )
        if scope == "key"
        else limiter.is_team_within_model_budget(TEAM_ID, budget, None, LATEST_ALIAS)
    )
    if mapping in _MAPPED_ELSEWHERE:
        assert await admission
        return
    with pytest.raises(litellm.BudgetExceededError, match="exceeded budget"):
        await admission


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", (Litellm_EntityType.KEY, Litellm_EntityType.TEAM))
@pytest.mark.parametrize("mapping", _MAPPED_ELSEWHERE + ("nothing",))
async def test_a_latest_name_spends_its_cost_map_models_budget_only_when_nothing_maps_it_elsewhere(
    scope: Litellm_EntityType, mapping: str
) -> None:
    cache: Final = DualCache()
    budget: Final = {LATEST_TARGET: FAMILY_CAP}
    await _log_success(
        _latest_alias_budget_limiter(mapping, cache),
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "model": _ELSEWHERE,
                "model_group": LATEST_ALIAS,
                "response_cost": CHAT_COST,
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": budget if scope == Litellm_EntityType.KEY else {},
                    "user_api_key_team_model_max_budget": budget if scope == Litellm_EntityType.TEAM else {},
                }
            },
        },
    )
    spend_key: Final = model_budget_spend_cache_key(
        entity_type=scope,
        entity_id=KEY_HASH if scope == Litellm_EntityType.KEY else TEAM_ID,
        budget_model=LATEST_TARGET,
        budget_duration="1d",
    )
    spent: Final = await cache.async_get_cache(spend_key, local_only=True)
    assert spent == (None if mapping in _MAPPED_ELSEWHERE else CHAT_COST)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", (Litellm_EntityType.KEY, Litellm_EntityType.TEAM))
@pytest.mark.parametrize(("team_id", "held"), [(TEAM_ID, True), ("team-other", False)])
async def test_a_latest_name_a_group_alias_sends_to_a_team_model_on_its_cost_map_model_spends_that_models_budget(
    scope: Litellm_EntityType, team_id: str, held: bool
) -> None:
    team_model_info: Final = {"team_id": TEAM_ID, "team_public_model_name": "ours"}
    router: Final = Router(
        model_list=[
            _OTHER_MODEL,
            {
                "model_name": f"ours_{TEAM_ID}",
                "litellm_params": {"model": LATEST_TARGET, "api_key": "k"},
                "model_info": team_model_info,
            },
        ],
        model_group_alias={LATEST_ALIAS: "ours"},
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(),
        model_access_groups=_model_access_groups({}),
        shared_windows=_WindowSpendDatabase().replica(),
        counted_models=lambda model, caller_team_id: latest_alias_counted_models(model, router, caller_team_id),
    )
    budget: Final = {LATEST_TARGET: FAMILY_CAP}
    key: Final = UserAPIKeyAuth(token=KEY_HASH, team_id=team_id, model_max_budget=budget)

    def admission() -> Awaitable[bool]:
        if scope == Litellm_EntityType.KEY:
            return limiter.is_key_within_model_budget(key, LATEST_ALIAS)
        return limiter.is_team_within_model_budget(team_id, budget, None, LATEST_ALIAS)

    assert await admission()
    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "model": LATEST_TARGET if held else _ELSEWHERE,
                "model_group": LATEST_ALIAS,
                "response_cost": CHAT_COST,
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": team_id},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": budget if scope == Litellm_EntityType.KEY else {},
                    "user_api_key_team_model_max_budget": budget if scope == Litellm_EntityType.TEAM else {},
                    "model_group_alias": LATEST_ALIAS,
                    "model_info": team_model_info if held else {},
                }
            },
        },
    )
    if not held:
        assert await admission()
        return
    with pytest.raises(litellm.BudgetExceededError, match="exceeded budget"):
        await admission()


@pytest.mark.asyncio
@pytest.mark.parametrize("budgeted", ["foo", "team-m"], ids=["router alias name", "team model name"])
async def test_a_team_model_a_router_alias_reaches_spends_the_budgets_of_both_names(budgeted: str) -> None:
    team_model_info: Final = {"team_id": TEAM_ID, "team_public_model_name": "team-m"}
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(
        dual_cache=DualCache(),
        model_access_groups=_model_access_groups({}),
        shared_windows=_WindowSpendDatabase().replica(),
        counted_models=lambda model, caller_team_id: (model,),
    )
    budget: Final = {budgeted: FAMILY_CAP}
    key: Final = UserAPIKeyAuth(token=KEY_HASH, team_id=TEAM_ID, model_max_budget=budget)
    assert await limiter.is_key_within_model_budget(key, budgeted)
    await _log_success(
        limiter,
        {
            "call_type": "acompletion",
            "standard_logging_object": {
                "model": _ELSEWHERE,
                "model_group": "foo",
                "response_cost": CHAT_COST,
                "metadata": {"user_api_key_hash": KEY_HASH, "user_api_key_team_id": TEAM_ID},
            },
            "litellm_params": {
                "metadata": {
                    "user_api_key_model_max_budget": budget,
                    "model_group_alias": "foo",
                    "model_info": team_model_info,
                }
            },
        },
    )
    with pytest.raises(litellm.BudgetExceededError, match="exceeded budget"):
        await limiter.is_key_within_model_budget(key, budgeted)
