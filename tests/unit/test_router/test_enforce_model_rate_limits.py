"""
Tests for the enforce_model_rate_limits feature, which refuses a deployment past the tpm, rpm,
tpd or rpd it declares, whatever the routing strategy. Router-core runs the check and counts in
the router's usage store; these tests drive it through the Python router.
"""

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from datetime import datetime, timedelta
from typing import Final, Literal

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.redis.stores.router_usage import CounterKind, UsageCounter
from litellm.router_config import build_router_config
from litellm.utils import get_utc_datetime
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, UsageHost

_MESSAGES: Final = [{"role": "user", "content": "hi"}]


def _deployment(deployment_id: str, answer: str, **limits: object) -> dict[str, object]:
    return {
        "model_name": "limited",
        "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "k", "mock_response": answer, **limits},
        "model_info": {"id": deployment_id},
    }


def _router(*deployments: dict[str, object], handle: FakeUsageHandle | None = None, num_retries: int = 0) -> Router:
    arguments: Final = {
        "model_list": list(deployments),
        "optional_pre_call_checks": ["enforce_model_rate_limits"],
        "num_retries": num_retries,
    }
    return Router.from_config(build_router_config(arguments), UsageHost(handle or FakeUsageHandle()))


def _windows(kind: CounterKind, deployment_id: str) -> tuple[UsageCounter, ...]:
    now: Final = get_utc_datetime()
    names: Final = (
        (now.strftime("%H-%M"), (now + timedelta(minutes=1)).strftime("%H-%M"))
        if kind in ("tpm", "rpm")
        else (now.strftime("%Y-%m-%d"), (now + timedelta(minutes=1)).strftime("%Y-%m-%d"))
    )
    return tuple(UsageCounter.for_deployment(deployment_id, "openai/gpt-4.1-mini", kind, name) for name in names)


def _count(handle: FakeUsageHandle, kind: CounterKind, deployment_id: str) -> float:
    return sum(
        value
        for counter, value in handle.local.items()
        if counter.deployment_id == deployment_id
        and counter.model == "openai/gpt-4.1-mini"
        and counter.kind == kind
        and counter.scope == "deployment"
    )


async def _answer(router: Router, path: Literal["async", "sync"], messages: list[dict[str, str]] = _MESSAGES) -> object:
    if path == "async":
        return await router.acompletion(model="limited", messages=messages)
    return router.completion(model="limited", messages=messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["async", "sync"])
@pytest.mark.parametrize(
    "limits",
    [
        pytest.param({"rpm": 1}, id="rpm"),
        pytest.param({"rpd": 1}, id="rpd"),
        pytest.param({"tpm": 1}, id="tpm"),
        pytest.param({"tpd": 1}, id="tpd"),
    ],
)
async def test_a_lone_deployment_past_its_limit_is_refused_after_the_request_that_reached_it(
    path: Literal["async", "sync"], limits: dict[str, int]
) -> None:
    router: Final = _router(_deployment("lone", "served", **limits))
    try:
        served: Final = await _answer(router, path)
        with pytest.raises(litellm.RateLimitError):
            await _answer(router, path)
    finally:
        router.discard()

    assert served.choices[0].message.content == "served"  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_a_refused_request_names_the_refused_deployment_on_its_metadata() -> None:
    """The proxy reads `x-litellm-model-id` for a failed request off the request's metadata."""
    router: Final = _router(_deployment("lone", "served", rpm=0))
    metadata: Final[dict[str, object]] = {}
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=_MESSAGES, metadata=metadata)
    finally:
        router.discard()

    assert metadata["model_info"]["id"] == "lone"  # pyright: ignore[reportIndexIssue]  # the router writes a dict


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["async", "sync"])
@pytest.mark.parametrize("limits", [{"rpm": 0}, {"rpd": 0}], ids=["rpm", "rpd"])
async def test_a_refused_deployment_is_retried_on_a_healthy_sibling(
    path: Literal["async", "sync"], limits: dict[str, int]
) -> None:
    router: Final = _router(
        _deployment("refusing", "from-refusing", **limits), _deployment("free", "from-free"), num_retries=2
    )
    try:
        served: Final = [await _answer(router, path) for _ in range(6)]
    finally:
        router.discard()

    assert {answer.choices[0].message.content for answer in served} == {"from-free"}  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.asyncio
async def test_a_served_request_counts_in_the_routers_usage_store_under_the_deployments_counters() -> None:
    handle: Final = FakeUsageHandle(redis={})
    router: Final = _router(_deployment("counted", "served", rpm=10, rpd=10, tpm=10_000, tpd=10_000), handle=handle)
    try:
        served: Final = await router.acompletion(model="limited", messages=_MESSAGES)
    finally:
        router.discard()

    tokens: Final = served.usage.total_tokens  # pyright: ignore[reportAttributeAccessIssue]
    assert tokens > 0
    assert [_count(handle, kind, "counted") for kind in ("rpm", "rpd", "tpm", "tpd")] == [1, 1, tokens, tokens]


@pytest.mark.asyncio
async def test_a_hand_registered_model_rate_limiting_check_warns_and_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck

    with pytest.warns(DeprecationWarning, match="ModelRateLimitingCheck is deprecated"):
        legacy: Final = ModelRateLimitingCheck(usage=None)
    monkeypatch.setattr(litellm, "callbacks", [legacy])
    handle: Final = FakeUsageHandle(redis={})
    router: Final = _router(_deployment("counted", "served", rpm=10, rpd=10, tpm=10_000, tpd=10_000), handle=handle)
    try:
        served: Final = await router.acompletion(model="limited", messages=_MESSAGES)
    finally:
        router.discard()

    tokens: Final = served.usage.total_tokens  # pyright: ignore[reportAttributeAccessIssue]
    assert [_count(handle, kind, "counted") for kind in ("rpm", "rpd", "tpm", "tpd")] == [1, 1, tokens, tokens]

@pytest.mark.asyncio
async def test_requests_another_worker_counted_in_redis_refuse_the_deployment() -> None:
    handle: Final = FakeUsageHandle(redis=dict.fromkeys(_windows("rpd", "shared"), 3))
    router: Final = _router(_deployment("shared", "served", rpd=3), handle=handle)
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=_MESSAGES)
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["async", "sync"])
async def test_an_itpm_refusal_hands_back_the_request_it_was_counted_in(path: Literal["async", "sync"]) -> None:
    """Router-core counts the request before the Python host's itpm check refuses it, then hands
    it back, so a refused request uses none of the deployment's rpm or rpd."""
    handle: Final = FakeUsageHandle()
    router: Final = _router(_deployment("tight", "served", itpm=1, rpm=5, rpd=5), handle=handle)
    try:
        with pytest.raises(litellm.RateLimitError):
            await _answer(router, path, [{"role": "user", "content": "a prompt past one token"}])
    finally:
        router.discard()

    assert (_count(handle, "rpm", "tight"), _count(handle, "rpd", "tight")) == (0, 0)


@pytest.mark.asyncio
async def test_concurrent_requests_respect_the_rpm_limit() -> None:
    router: Final = _router(_deployment("concurrent", "served", rpm=2))
    try:
        results: Final = await asyncio.gather(
            *(router.acompletion(model="limited", messages=_MESSAGES) for _ in range(4)), return_exceptions=True
        )
    finally:
        router.discard()

    assert sorted(type(result).__name__ for result in results) == [
        "ModelResponse",
        "ModelResponse",
        "RateLimitError",
        "RateLimitError",
    ]


@pytest.mark.asyncio
async def test_turning_model_rate_limits_off_and_on_at_runtime_stops_and_resumes_enforcing() -> None:
    router: Final = _router(_deployment("toggled", "served", rpm=1))
    try:
        await router.acompletion(model="limited", messages=_MESSAGES)
        router.update_settings(optional_pre_call_checks=[])
        await router.acompletion(model="limited", messages=_MESSAGES)
        router.update_settings(optional_pre_call_checks=["enforce_model_rate_limits"])
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=_MESSAGES)
    finally:
        router.discard()

@pytest.mark.asyncio
async def test_turning_io_token_rate_limits_off_and_on_at_runtime_stops_and_resumes_enforcing() -> None:
    router: Final = _router(_deployment("io-toggled", "served", itpm=1))
    messages: Final = [{"role": "user", "content": "a prompt past one token"}]
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=messages)
        router.update_settings(optional_pre_call_checks=[])
        await router.acompletion(model="limited", messages=messages)
        router.update_settings(optional_pre_call_checks=["enforce_model_rate_limits"])
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=messages)
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_a_streamed_response_counts_its_tokens_against_the_deployments_tpm() -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _router(_deployment("streamed", "streamed answer", tpm=1), handle=handle)
    try:
        stream: Final = await router.acompletion(model="limited", messages=_MESSAGES, stream=True)
        async for _ in stream:  # pyright: ignore[reportGeneralTypeIssues]
            pass
        await _until(lambda: _count(handle, "tpm", "streamed") > 0)
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="limited", messages=_MESSAGES, stream=True)
    finally:
        router.discard()


async def _until(holds: Callable[[], bool]) -> None:
    for _ in range(200):
        if holds():
            return
        await asyncio.sleep(0.01)
    pytest.fail("the condition never held")


@pytest.mark.parametrize("daily_reset_time", ["8am", "08:00:30", "08:00+05:00", "25:00"])
def test_router_rejects_a_daily_reset_time_that_is_not_hh_mm(daily_reset_time: str):
    with pytest.raises(ValueError, match="daily_reset_time"):
        Router(
            model_list=[
                {
                    "model_name": "daily-group",
                    "litellm_params": {"model": "gpt-4.1-mini", "rpd": 2, "daily_reset_time": daily_reset_time},
                }
            ]
        )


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
            {"tpd": 1000}, {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}, id="tpd-refusal"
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
    billed: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}

    try:
        with respx.mock(assert_all_called=False) as upstream:
            route = upstream.post(url__startswith="https://").mock(
                return_value=httpx.Response(200, json={"candidates": [answer], "usageMetadata": billed})
            )
            with pytest.raises((litellm.ContentPolicyViolationError, litellm.UnprocessableEntityError)):
                await router.aimage_generation(model="image", prompt="a single small red dot")
            with pytest.raises(litellm.RateLimitError):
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
            with pytest.raises(litellm.RateLimitError):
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
            with pytest.raises(litellm.RateLimitError):
                await router.aimage_generation(model="image", prompt="a single small red dot")
    finally:
        router.discard()

    assert refusing.call_count == 1


_SERVED_IMAGE: Final = {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]}}
_SERVED_USAGE: Final = {"promptTokenCount": 200, "candidatesTokenCount": 100, "totalTokenCount": 300}


def _refuser_with_a_backup() -> Router:
    return Router(
        model_list=[_gemini_image_deployment("refuser", {}), _gemini_image_deployment("backup", {"tpm": 599})],
        fallbacks=[{"refuser": ["backup"]}],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )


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
            with pytest.raises(litellm.RateLimitError):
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
            with pytest.raises(litellm.RateLimitError):
                router.image_generation(model="backup", prompt="a single small red dot")
    finally:
        router.discard()

    assert serving.call_count == 2


def _lone_router(answer: str, **limits: int) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "limited",
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "k", "mock_response": answer, **limits},
                "model_info": {"id": "lone"},
            }
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=0,
    )


async def _first_refusal(call: Callable[[], Awaitable[object]]) -> litellm.RateLimitError:
    """The refusal ``call`` meets once the tokens of the calls before it are counted."""
    for _ in range(100):
        try:
            await call()
        except litellm.RateLimitError as refusal:
            return refusal
        await asyncio.sleep(0.02)
    pytest.fail("the deployment was never refused")


@pytest.mark.asyncio
async def test_a_messages_reply_counts_its_tokens_against_the_deployments_tpd() -> None:
    router: Final = _lone_router("served", tpd=1)
    messages: Final = [{"role": "user", "content": "hi"}]
    try:
        await router.aanthropic_messages(model="limited", messages=messages, max_tokens=10)
        await _first_refusal(lambda: router.aanthropic_messages(model="limited", messages=messages, max_tokens=10))
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_a_fully_read_sync_stream_counts_its_tokens_against_the_deployments_tpm() -> None:
    router: Final = _lone_router("streamed answer", tpm=1)
    messages: Final = [{"role": "user", "content": "hi"}]

    async def read_a_sync_stream() -> None:
        for _ in router.completion(model="limited", messages=messages, stream=True):  # pyright: ignore[reportGeneralTypeIssues]  # a stream
            pass

    try:
        await read_a_sync_stream()
        await _first_refusal(read_a_sync_stream)
    finally:
        router.discard()
