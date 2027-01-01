import asyncio
import logging
from datetime import datetime, timezone
from typing import Final

import pytest

import litellm
from litellm import Router, token_counter
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.redis.stores.router_usage import UsageCounter
from litellm.router_strategy.lowest_tpm_rpm import LowestTPMLoggingHandler
from litellm.router_strategy.lowest_tpm_rpm_v2 import LowestTPMLoggingHandler_v2, PrefetchedUsage
from litellm.types.router import DeploymentTypedDict, LiteLLMParamsTypedDict, RouterErrors
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, usage_store

MODEL_GROUP: Final = "lowest-tpm-router"
HIGH_USAGE_DEPLOYMENT_ID: Final = "highest-usage"
LOW_USAGE_DEPLOYMENT_ID: Final = "lowest-usage"
FIXED_NOW: Final = datetime(2026, 1, 1, 12, 0, 30, tzinfo=timezone.utc)


class FixedDateTime(datetime):
    @classmethod
    def now(cls, tz: timezone | None = None) -> datetime:
        return FIXED_NOW if tz is not None else FIXED_NOW.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def fixed_router_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.router_strategy.lowest_tpm_rpm_v2.get_utc_datetime", lambda: FIXED_NOW)
    monkeypatch.setattr("litellm.router_strategy.lowest_tpm_rpm.datetime", FixedDateTime)


def _deployment(deployment_id: str) -> DeploymentTypedDict:
    params: LiteLLMParamsTypedDict = {
        "model": "gpt-4o",
        "api_key": "key",
        "mock_response": f"from {deployment_id}",
    }
    return {
        "model_name": MODEL_GROUP,
        "litellm_params": params,
        "model_info": {"id": deployment_id},
    }


def test_usage_based_routing_v1_selects_the_lowest_recorded_tpm() -> None:
    router: Final = Router(
        model_list=[
            _deployment(HIGH_USAGE_DEPLOYMENT_ID),
            _deployment(LOW_USAGE_DEPLOYMENT_ID),
        ],
        routing_strategy="usage-based-routing",
        num_retries=0,
    )
    usage_by_deployment: Final = {
        HIGH_USAGE_DEPLOYMENT_ID: 100,
        LOW_USAGE_DEPLOYMENT_ID: 1,
    }
    minute: Final = FIXED_NOW.strftime("%H-%M")
    router.cache.set_cache(key=f"{MODEL_GROUP}:tpm:{minute}", value=usage_by_deployment, ttl=float("inf"))

    deployment: Final = router.get_available_deployment(
        model=MODEL_GROUP,
        messages=[{"role": "user", "content": "test"}],
    )

    assert deployment["model_info"]["id"] == LOW_USAGE_DEPLOYMENT_ID


def test_usage_based_routing_v1_skips_a_deployment_whose_tpm_limit_is_used_up() -> None:
    router: Final = Router(
        model_list=[
            {**_deployment(LOW_USAGE_DEPLOYMENT_ID), "tpm": 100},
            {**_deployment(HIGH_USAGE_DEPLOYMENT_ID), "tpm": 1000},
        ],
        routing_strategy="usage-based-routing",
        num_retries=0,
    )
    minute: Final = FIXED_NOW.strftime("%H-%M")
    router.cache.set_cache(
        key=f"{MODEL_GROUP}:tpm:{minute}",
        value={LOW_USAGE_DEPLOYMENT_ID: 100, HIGH_USAGE_DEPLOYMENT_ID: 500},
        ttl=float("inf"),
    )

    deployment: Final = router.get_available_deployment(
        model=MODEL_GROUP,
        messages=[{"role": "user", "content": "Tell me a joke."}],
    )

    assert deployment["model_info"]["id"] == HIGH_USAGE_DEPLOYMENT_ID


@pytest.mark.asyncio
async def test_v2_async_selection_uses_prefetched_counters_only_when_they_cover_its_keys():
    deployments = [
        {"model_name": "g", "litellm_params": {"model": "m"}, "model_info": {"id": "a"}},
        {"model_name": "g", "litellm_params": {"model": "m"}, "model_info": {"id": "b"}},
    ]
    minute = FIXED_NOW.strftime("%H-%M")
    tpm_counters = tuple(UsageCounter.for_deployment(d, "m", "tpm", minute) for d in ("a", "b"))
    counters = tpm_counters + tuple(UsageCounter.for_deployment(d, "m", "rpm", minute) for d in ("a", "b"))
    handle = FakeUsageHandle(redis=dict(zip(tpm_counters, [100, 10])))
    strategy = LowestTPMLoggingHandler_v2(usage=usage_store(handle))

    covering = PrefetchedUsage(counters=frozenset(counters), values=dict(zip(counters, [10, 100, None, None])))
    with PrefetchedUsage.scoped(covering):
        chosen: Final = await strategy.async_get_available_deployments(model_group="g", healthy_deployments=deployments)
    assert chosen["model_info"]["id"] == "a", "the prefetched counters say a is the lowest"
    assert handle.calls == []

    stale = PrefetchedUsage(counters=frozenset(counters[:1]), values={counters[0]: 10})
    with PrefetchedUsage.scoped(stale):
        chosen_stale: Final = await strategy.async_get_available_deployments(
            model_group="g", healthy_deployments=deployments
        )
    assert chosen_stale["model_info"]["id"] == "b", "counters that do not cover this minute's keys are read again"
    assert handle.calls == [("get_many", counters)]


@pytest.mark.asyncio
async def test_v2_subclass_overriding_async_get_available_deployments_with_the_old_signature_still_routes() -> None:
    class OldSignatureV2(LowestTPMLoggingHandler_v2):
        async def async_get_available_deployments(
            self,
            model_group: str,
            healthy_deployments: list,
            messages: list[dict[str, str]] | None = None,
            input: str | list | None = None,
        ):
            return await super().async_get_available_deployments(
                model_group=model_group,
                healthy_deployments=healthy_deployments,
                messages=messages,
                input=input,
            )

    router: Final = Router(
        model_list=[_deployment(HIGH_USAGE_DEPLOYMENT_ID), _deployment(LOW_USAGE_DEPLOYMENT_ID)],
        routing_strategy="usage-based-routing-v2",
    )
    router.lowesttpm_logger_v2 = OldSignatureV2(usage=router.lowesttpm_logger_v2.usage, routing_args={})

    response: Final = await router.acompletion(model=MODEL_GROUP, messages=[{"role": "user", "content": "x"}])

    assert response.choices[0].message.content in {
        f"from {HIGH_USAGE_DEPLOYMENT_ID}",
        f"from {LOW_USAGE_DEPLOYMENT_ID}",
    }


def _rate_limited_router(num_allowed_send: int) -> tuple[Router, tuple[list[dict[str, str]], ...]]:
    conversations: Final = tuple(
        [{"role": "user", "content": f"{index}. Hey, how's it going?"}] for index in range(num_allowed_send)
    )
    tpm: Final = sum(token_counter(model="gpt-4o", messages=messages) + 5 for messages in conversations)
    deployment: Final = _deployment(LOW_USAGE_DEPLOYMENT_ID)
    router: Final = Router(
        model_list=[{**deployment, "rpm": num_allowed_send, "tpm": tpm}],
        routing_strategy="usage-based-routing",
        enable_pre_call_checks=True,
        num_retries=0,
    )
    return router, conversations


def test_usage_based_routing_v1_ignores_a_sync_call_that_was_not_routed_to_a_deployment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestTPMLoggingHandler(router_cache=cache)
    unrouted_call: Final = {"litellm_params": get_litellm_params(metadata={"model_group": MODEL_GROUP})}
    response: Final = litellm.ModelResponse(usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    with caplog.at_level(logging.ERROR, logger="LiteLLM Router"):
        handler.log_success_event(unrouted_call, response, datetime(2026, 1, 1, 12, 0, 0), datetime(2026, 1, 1, 12, 0, 2))

    assert [record.getMessage() for record in caplog.records] == []
    assert cache.in_memory_cache.cache_dict == {}


def test_usage_based_routing_v1_serves_sync_calls_within_rpm_and_tpm() -> None:
    router, conversations = _rate_limited_router(num_allowed_send=3)
    responses: Final = [router.completion(model=MODEL_GROUP, messages=messages) for messages in conversations[:2]]
    assert [response.choices[0].message.content for response in responses] == [f"from {LOW_USAGE_DEPLOYMENT_ID}"] * 2


@pytest.mark.asyncio
async def test_usage_based_routing_v1_serves_async_calls_within_rpm_and_tpm() -> None:
    router, conversations = _rate_limited_router(num_allowed_send=3)
    responses: Final = await asyncio.gather(
        *(router.acompletion(model=MODEL_GROUP, messages=messages) for messages in conversations[:2])
    )
    assert [response.choices[0].message.content for response in responses] == [f"from {LOW_USAGE_DEPLOYMENT_ID}"] * 2


RPM_LIMIT: Final = 3


def _router_with_recorded_rpm(recorded: int, enable_pre_call_checks: bool) -> Router:
    router: Final = Router(
        model_list=[{**_deployment(LOW_USAGE_DEPLOYMENT_ID), "rpm": RPM_LIMIT}],
        routing_strategy="usage-based-routing",
        enable_pre_call_checks=enable_pre_call_checks,
        num_retries=0,
    )
    minute: Final = FIXED_NOW.strftime("%H-%M")
    router.cache.set_cache(
        key=f"{MODEL_GROUP}:rpm:{minute}",
        value={LOW_USAGE_DEPLOYMENT_ID: recorded},
        ttl=float("inf"),
    )
    return router


@pytest.mark.parametrize("enable_pre_call_checks", [True, False])
def test_usage_based_routing_v1_serves_a_deployment_below_its_recorded_rpm_limit(enable_pre_call_checks: bool) -> None:
    router: Final = _router_with_recorded_rpm(recorded=1, enable_pre_call_checks=enable_pre_call_checks)
    response: Final = router.completion(model=MODEL_GROUP, messages=[{"role": "user", "content": "hello"}])
    assert response.choices[0].message.content == f"from {LOW_USAGE_DEPLOYMENT_ID}"


@pytest.mark.parametrize("enable_pre_call_checks", [True, False])
def test_usage_based_routing_v1_rejects_a_deployment_that_reached_its_recorded_rpm_limit(
    enable_pre_call_checks: bool,
) -> None:
    router: Final = _router_with_recorded_rpm(recorded=RPM_LIMIT, enable_pre_call_checks=enable_pre_call_checks)
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_available.value):
        router.completion(model=MODEL_GROUP, messages=[{"role": "user", "content": "hello"}])


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_usage_based_routing_v1_counts_no_tpm_or_rpm_for_a_response_cache_hit(sync_mode: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestTPMLoggingHandler(router_cache=cache)
    kwargs: Final = {
        "litellm_params": {"metadata": {"model_group": MODEL_GROUP}, "model_info": {"id": LOW_USAGE_DEPLOYMENT_ID}}
    }
    response: Final = litellm.ModelResponse(usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    for logged_kwargs in (kwargs, {**kwargs, "cache_hit": True}, {**kwargs, "cache_hit": True}):
        if sync_mode:
            handler.log_success_event(logged_kwargs, response, 0.0, 1.0)
        else:
            await handler.async_log_success_event(logged_kwargs, response, 0.0, 1.0)

    recorded: Final = {
        key.split(":")[1]: value for key, value in cache.in_memory_cache.cache_dict.items() if key.startswith(MODEL_GROUP)
    }
    assert recorded == {"tpm": {LOW_USAGE_DEPLOYMENT_ID: 15}, "rpm": {LOW_USAGE_DEPLOYMENT_ID: 1}}
