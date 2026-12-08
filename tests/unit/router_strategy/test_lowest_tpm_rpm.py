import asyncio
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Final

import httpx
import pytest
import respx
import time_machine

import litellm
from litellm import Router, token_counter
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.core_helpers import subscript
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.redis.stores.router_usage import UsageCounter
from litellm.router_strategy.lowest_tpm_rpm import LowestTPMLoggingHandler
from litellm.router_strategy.lowest_tpm_rpm_v2 import LowestTPMLoggingHandler_v2, PrefetchedUsage
from litellm.types.router import DeploymentTypedDict, LiteLLMParamsTypedDict, RouterErrors
from litellm.utils import get_utc_datetime
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, usage_store

MODEL_GROUP: Final = "lowest-tpm-router"
HIGH_USAGE_DEPLOYMENT_ID: Final = "highest-usage"
LOW_USAGE_DEPLOYMENT_ID: Final = "lowest-usage"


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
    now: Final = datetime.now()
    cache_keys: Final = tuple(
        f"{MODEL_GROUP}:tpm:{(now + timedelta(minutes=offset)).strftime('%H-%M')}"
        for offset in range(60)
    )

    for cache_key in cache_keys:
        router.cache.set_cache(
            key=cache_key, value=usage_by_deployment, ttl=float("inf")
        )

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
    now: Final = datetime.now()
    for offset in range(-1, 2):
        router.cache.set_cache(
            key=f"{MODEL_GROUP}:tpm:{(now + timedelta(minutes=offset)).strftime('%H-%M')}",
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
    minute = get_utc_datetime().strftime("%H-%M")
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
    now: Final = datetime.now()
    for offset in range(-1, 2):
        router.cache.set_cache(
            key=f"{MODEL_GROUP}:rpm:{(now + timedelta(minutes=offset)).strftime('%H-%M')}",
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


@pytest.fixture
def frozen_minute() -> Iterator[None]:
    with time_machine.travel(datetime(2026, 7, 15, 10, 17, 30), tick=False):
        yield


def _billed_failure(deployment_id: str, total_tokens: int) -> dict[str, object]:
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload
    return {
        "litellm_params": {"metadata": {"model_group": MODEL_GROUP, "deployment": "gpt-4o"}},
        "standard_logging_object": {
            **create_standard_logging_payload(),
            "status": "failure",
            "model_group": MODEL_GROUP,
            "model_id": deployment_id,
            "total_tokens": total_tokens,
        },
    }


@pytest.mark.usefixtures("frozen_minute")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("limit", "billed_tokens", "picked"),
    [
        pytest.param({"tpm": 300}, 299, HIGH_USAGE_DEPLOYMENT_ID, id="billed_tokens_use_up_the_tpm"),
        pytest.param({"rpm": 1}, 1, HIGH_USAGE_DEPLOYMENT_ID, id="billed_request_uses_up_the_rpm"),
        pytest.param({"rpm": 1}, 0, LOW_USAGE_DEPLOYMENT_ID, id="unbilled_failure_counts_nothing"),
    ],
)
async def test_usage_based_routing_v1_counts_a_billed_failure_toward_the_deployment_limits(
    use_async: bool, limit: dict[str, int], billed_tokens: int, picked: str
) -> None:
    handler: Final = LowestTPMLoggingHandler(router_cache=DualCache())
    handler.log_success_event(
        kwargs={
            "litellm_params": {"metadata": {"model_group": MODEL_GROUP}, "model_info": {"id": HIGH_USAGE_DEPLOYMENT_ID}}
        },
        response_obj={"usage": {"total_tokens": 1000}},
        start_time=None,
        end_time=None,
    )
    failure: Final = _billed_failure(LOW_USAGE_DEPLOYMENT_ID, billed_tokens)

    if use_async:
        await handler.async_log_failure_event(failure, None, None, None)
    else:
        handler.log_failure_event(failure, None, None, None)

    chosen: Final = handler.get_available_deployments(
        model_group=MODEL_GROUP,
        healthy_deployments=[{**_deployment(LOW_USAGE_DEPLOYMENT_ID), **limit}, _deployment(HIGH_USAGE_DEPLOYMENT_ID)],
        messages=[{"role": "user", "content": "hi"}],
    )
    assert subscript(subscript(chosen, "model_info"), "id") == picked


def _gemini_image_deployment(name: str, tpm: int | None) -> DeploymentTypedDict:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "gemini/gemini-3.1-flash-image",
            "api_key": "test-key",
            "api_base": f"https://{name}.invalid/v1",
            **({} if tpm is None else {"tpm": tpm}),
        },
        "model_info": {"id": name},
    }


@pytest.mark.asyncio
async def test_usage_based_routing_v1_counts_an_image_refusal_from_a_fallback_after_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("outage", None), _gemini_image_deployment("image", 1000)],
        fallbacks=[{"outage": ["image"]}],
        routing_strategy="usage-based-routing",
        num_retries=0,
    )
    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="outage",
        prompt="a single small red dot",
        litellm_call_id="v1-image-refusal-from-a-fallback",
    )
    refusal: Final = {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}
    billed: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://outage.invalid").mock(
            return_value=httpx.Response(500, json={"error": {"code": 500, "message": "scripted outage"}})
        )
        refusing: Final = upstream.post(url__startswith="https://image.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [refusal], "usageMetadata": billed})
        )
        with pytest.raises(litellm.ContentPolicyViolationError):
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
        with pytest.raises(ValueError, match=RouterErrors.no_deployments_available.value):
            await router.aimage_generation(model="image", prompt="a single small red dot")

    assert refusing.call_count == 1
