"""
Tests for separate ITPM/OTPM deployment rate limits (enforce_model_rate_limits).
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Final, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from starlette.websockets import WebSocket

import litellm
import litellm.router_rust.core as router_rust_core
import litellm.router_rust.steps.rate_limits as rate_limit_steps
from litellm import Router
from litellm._internal_context import current_service_target
from litellm.exceptions import APIConnectionError
from litellm.litellm_core_utils.internal_call_metadata import ROUTER_IO_RESERVATION_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, CounterIncrement, UsageCounter
from litellm.router import router_arguments
from litellm.router_config import build_router_config
from litellm.router_rust.invoke.streaming import (
    _RECORDINGS,  # pyright: ignore[reportPrivateUsage]  # await stream settlement tasks
)
from litellm.router_rust.routing_stores import AddLimitUsageStep
from litellm.router_rust.steps.rate_limits import IoTakes
from litellm.router_rust.tokens_used import TokensUsed, reply_tokens, usage_tokens
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
    NO_MAX_TOKENS_TPM_RESERVATION_FRACTION,
    _async_increment_all,
    async_io_token_facts,
    async_socket_opening_facts,
    build_io_token_rate_limit_headers,
    claim_router_reservation,
    deployment_has_io_token_limits,
    explicit_max_tokens,
    opens_new_socket,
    stash_router_reservation,
    strip_reservation_keys,
)
from litellm.types.llms.openai import InputTokensDetails, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import get_utc_datetime
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, UsageHost

MANTLE_OPUS = "bedrock_mantle/anthropic.claude-opus-4-7"
MANTLE_OPUS_MAX_OUTPUT = litellm.get_model_info(model=MANTLE_OPUS)["max_output_tokens"]
UNMAPPED_MODEL = "openai/litellm-io-unmapped-model"
UNMAPPED_MODEL_DEFAULT_MAX_OUTPUT = 4096
AZURE_BASE_MODEL = "azure/gpt-5"
AZURE_BASE_MODEL_MAX_OUTPUT = litellm.get_model_info(model=AZURE_BASE_MODEL)["max_output_tokens"]


def _io(deployment_id: str, model: str, kind: Literal["itpm", "otpm"], window: str) -> UsageCounter:
    return UsageCounter("global_router", deployment_id, model, window, kind)


@pytest.mark.asyncio
async def test_retry_cancellation_does_not_refund_a_completed_io_settlement() -> None:
    usage = FakeUsageHandle(redis={})
    counter = _io("dep", "openai/test", "itpm", "10-30")
    takes = IoTakes(usage)

    async def answer(raw: Mapping[str, object]) -> None:
        step = rate_limit_steps.CACHE_STEP.validate_python(raw)
        assert isinstance(step, AddLimitUsageStep)
        await usage.increment(step.counter.counter(), step.amount, int(step.ttl))

    def write(amount: int) -> dict[str, object]:
        return {
            "op": "add_limit_usage",
            "counter": {"deployment_id": "dep", "model": "openai/test", "kind": "itpm", "window": "10-30"},
            "amount": amount,
            "ttl": 60,
        }

    await takes.answer(write(10), answer)
    takes.handed_over()
    await takes.answer(write(-10), answer)

    release = takes.release()
    if release is not None:
        await release

    assert usage.get_local(counter) == 0

    takes.begin_attempt()
    await takes.answer(write(10), answer)
    release = takes.release()
    if release is not None:
        await release

    assert usage.get_local(counter) == 0


@pytest.mark.asyncio
async def test_public_router_cancellation_during_retry_sleep_does_not_refund_handed_off_usage(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(500, json={"error": {"message": "upstream failed", "type": "server_error"}}),
            httpx.Response(200, json=_CHAT_REPLY),
        ]
    )
    handle: Final = FakeUsageHandle(redis={})
    sleeping: Final = asyncio.Event()

    class BlockedRetryHost(UsageHost):
        async def sleep(self, seconds: float) -> None:
            sleeping.set()
            await asyncio.Event().wait()

    router: Final = _io_router(
        _held_deployment(_GPT_4O_MINI, itpm=1000, otpm=1000), handle, 1, retry_after=1, host_factory=BlockedRetryHost
    )
    call = asyncio.create_task(_chat(max_tokens=50)(router))
    try:
        await asyncio.wait_for(sleeping.wait(), timeout=10)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    finally:
        router.retire()

    assert provider.call_count == 1
    assert _windows_count(handle, "held", _GPT_4O_MINI, _minute_windows()) == (0, 0)


_TEST_MINUTE: Final = "12-34"


class _TargetCheckingUsage(FakeUsageHandle):
    async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        assert current_service_target() == ROUTER_USAGE_TARGET
        return await super().increment(counter, value, ttl_seconds)


def _router_with_io_token_limit(
    model: str,
    handle: FakeUsageHandle | None = None,
    *,
    default_litellm_params: Mapping[str, object] | None = None,
    itpm: int = 1,
    otpm: int = 100,
) -> Router:
    deployment: Final = {
        "model_name": "held",
        "litellm_params": {"model": model, "api_key": "sk-fake", "itpm": itpm, "otpm": otpm},
        "model_info": {"id": "held"},
    }
    return Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[deployment],
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=0,
                default_litellm_params=default_litellm_params,
            )
        ),
        UsageHost(handle if handle is not None else FakeUsageHandle(redis={})),
    )


@pytest.mark.asyncio
async def test_router_core_io_rollback_runs_under_router_usage_target() -> None:
    usage: Final = _TargetCheckingUsage(redis={})
    counter: Final = _io("dep", "model", "otpm", "12-34")

    await rate_limit_steps._refund(usage, ((counter, 1),))

    assert usage.get_local(counter) == -1
    assert current_service_target() is None


@pytest.mark.asyncio
async def test_async_default_max_tokens_over_otpm_limit_refuses_before_provider(
    respx_mock: respx.MockRouter,
) -> None:
    provider = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_REPLY)
    )
    router = _router_with_io_token_limit(
        "openai/gpt-4o-mini",
        default_litellm_params={"max_tokens": 500},
        itpm=1000,
        otpm=100,
    )
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(model="held", messages=[{"role": "user", "content": "hello"}])
    finally:
        router.retire()

    assert provider.call_count == 0


@pytest.mark.asyncio
async def test_sync_default_max_tokens_over_otpm_limit_refuses_before_provider(
    respx_mock: respx.MockRouter,
) -> None:
    provider = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_REPLY)
    )
    router = _router_with_io_token_limit(
        "openai/gpt-4o-mini",
        default_litellm_params={"max_tokens": 500},
        itpm=1000,
        otpm=100,
    )
    try:
        with pytest.raises(litellm.RateLimitError):
            router.completion(model="held", messages=[{"role": "user", "content": "hello"}])
    finally:
        router.retire()

    assert provider.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_smaller_explicit_max_tokens_is_admitted_with_its_cap(
    asynchronous: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_REPLY)
    )
    router = _router_with_io_token_limit(
        "openai/gpt-4o-mini",
        default_litellm_params={"max_tokens": 500},
        itpm=1000,
        otpm=100,
    )
    try:
        if asynchronous:
            response = await router.acompletion(
                model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50
            )
        else:
            response = router.completion(model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50)
    finally:
        router.retire()

    assert response.choices[0].message.content == "hi"
    assert provider.call_count == 1
    assert json.loads(provider.calls[0].request.content)["max_tokens"] == 50


class _FailingKind(FakeUsageHandle):
    """A usage store whose increments of one counter kind fail, as a transient Redis error would."""


@pytest.mark.asyncio
async def test_pre_call_io_increment_runs_under_router_usage_target() -> None:
    usage: Final = _TargetCheckingUsage(redis={})
    counter: Final = _io("dep", "model", "otpm", "12-34")

    await _async_increment_all(usage, ((counter, 1),))

    assert usage.get_local(counter) == 1
    assert current_service_target() is None


class TestIOTokenRateLimitHelpers:
    def test_deployment_has_io_token_limits(self):
        assert deployment_has_io_token_limits({"litellm_params": {"itpm": 100, "otpm": 50}})
        assert not deployment_has_io_token_limits({"litellm_params": {"model": "x"}})

    @pytest.mark.parametrize(
        "request_kwargs, expected",
        [
            ({"max_tokens": 0}, 0),
            ({"max_completion_tokens": 12}, 12),
            ({"max_output_tokens": 9}, 9),
            ({"max_tokens": 5, "max_completion_tokens": 12}, 5),
            ({"max_tokens": None, "max_output_tokens": 9}, 9),
            ({"max_tokens": [100]}, None),
            ({"messages": []}, None),
            (None, None),
        ],
    )
    def testexplicit_max_tokens_reads_every_output_cap_key(
        self, request_kwargs: dict[str, object] | None, expected: int | None
    ):
        assert explicit_max_tokens(request_kwargs) == expected

    def test_build_io_token_rate_limit_headers(self):
        headers = build_io_token_rate_limit_headers(
            itpm_limit=200,
            otpm_limit=40,
            current_itpm=15,
            current_otpm=4,
        )
        assert headers["x-ratelimit-limit-input-tokens"] == 200
        assert headers["x-ratelimit-remaining-input-tokens"] == 185
        assert headers["x-ratelimit-limit-output-tokens"] == 40
        assert headers["x-ratelimit-remaining-output-tokens"] == 36


def _reply_using(prompt_tokens: int, completion_tokens: int) -> ModelResponse:
    return ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


_CACHED_RESPONSES_USAGE: Final = ResponseAPIUsage(
    input_tokens=50, output_tokens=5, total_tokens=55, input_tokens_details=InputTokensDetails(cached_tokens=30)
)


class TestIoUsage:
    @pytest.mark.parametrize(
        ("response", "used"),
        [
            pytest.param(_reply_using(3, 0), (3, 0), id="chat_usage"),
            pytest.param(
                ModelResponse(
                    choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}]
                ),
                (0, 0),
                id="chat_without_usage",
            ),
            pytest.param({"type": "message", "usage": {"total_tokens": 13}}, (0, 0), id="total_tokens_only"),
            pytest.param({"type": "message", "role": "assistant", "content": []}, (0, 0), id="messages_without_usage"),
            pytest.param(
                {
                    "type": "message",
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 1,
                        "cache_creation_input_tokens": 4,
                    },
                },
                (3 + 4, 2),
                id="anthropic_cache_read_and_write",
            ),
            pytest.param(
                ResponsesAPIResponse(id="resp_cached", created_at=0, output=[], usage=_CACHED_RESPONSES_USAGE),
                (50 - 30, 5),
                id="responses_usage_object",
            ),
            pytest.param({"usage": _CACHED_RESPONSES_USAGE.model_dump()}, (50 - 30, 5), id="responses_usage_dict"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_response_is_charged_its_uncached_input_and_its_output_or_nothing_without_a_split(
        self, response: object, used: tuple[int, int]
    ):
        assert await _turn_settled_on(reply_tokens(response)) == used

    @pytest.mark.parametrize(
        ("usage", "used"),
        [
            pytest.param(_CACHED_RESPONSES_USAGE, (50 - 30, 5), id="responses_usage"),
            pytest.param(None, (0, 0), id="no_usage"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_websocket_turn_is_charged_its_uncached_input_and_its_output(
        self, usage: object, used: tuple[int, int]
    ):
        assert await _turn_settled_on(usage_tokens(usage)) == used

    def test_a_reservation_a_client_writes_on_any_metadata_channel_is_stripped(self):
        forged: Final = {ROUTER_IO_RESERVATION_KEY: {"id": "forged", "reservation": {}}}
        kwargs: Final[dict[str, object]] = {
            "metadata": {**forged, "user_api_key_hash": "kept"},
            "litellm_metadata": dict(forged),
            "litellm_params": {"metadata": dict(forged), "litellm_metadata": dict(forged)},
        }

        strip_reservation_keys(kwargs)

        assert kwargs == {
            "metadata": {"user_api_key_hash": "kept"},
            "litellm_metadata": {},
            "litellm_params": {"metadata": {}, "litellm_metadata": {}},
        }


ROUTER_IO_MODEL: Final = "anthropic/claude-haiku-5-5"
RouterCall = Callable[[Router, str | Exception], Awaitable[tuple[int, int]]]


def _router_with_io_limits() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "limited",
                "litellm_params": {"model": ROUTER_IO_MODEL, "api_key": "sk-test", "itpm": 50000, "otpm": 50000},
            }
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=1,
    )


def _current_minute() -> str:
    return get_utc_datetime().strftime("%H-%M")


def _minute_windows() -> tuple[str, ...]:
    return tuple(f"{index // 60:02d}-{index % 60:02d}" for index in range(24 * 60))


def _counter(router: Router, kind: Literal["itpm", "otpm"], minutes: frozenset[str]) -> int:
    deployment: Final = router.model_list[0]
    usage: Final = router._core._usage  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the store the router counts io tokens in
    return sum(
        int(
            usage.get_local(_io(deployment["model_info"]["id"], deployment["litellm_params"]["model"], kind, minute))
            or 0
        )
        for minute in minutes
    )


async def _io_counters_since(router: Router, first_minute: str) -> tuple[int, int]:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    minutes: Final = frozenset({first_minute, _current_minute()})
    return _counter(router, "itpm", minutes), _counter(router, "otpm", minutes)


async def _sdk_chat(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.acompletion(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        mock_response=mock_response,
    )
    return response.usage.prompt_tokens, response.usage.completion_tokens


async def _proxy_chat(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.acompletion(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response.usage.prompt_tokens, response.usage.completion_tokens


async def _proxy_responses(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.aresponses(
        model="limited",
        input="hello there",
        max_output_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response.usage.input_tokens, response.usage.output_tokens


async def _proxy_messages(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.aanthropic_messages(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response["usage"]["input_tokens"], response["usage"]["output_tokens"]


ProxyCallSharingLogging = Callable[[Router, str | Exception, LiteLLMLoggingObject], Awaitable[object]]
PROXY_MESSAGES: Final = [{"role": "user", "content": "hello there"}]


def _logging_obj_shared_across_attempts(original_function: str) -> LiteLLMLoggingObject:
    logging_obj, _ = litellm.utils.function_setup(
        original_function,
        litellm.utils.Rules(),
        datetime.now(),
        model="limited",
        messages=PROXY_MESSAGES,
        litellm_call_id="proxy-call",
    )
    return logging_obj


async def _proxy_chat_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.acompletion(
        model="limited",
        messages=PROXY_MESSAGES,
        max_tokens=100,
        metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


async def _proxy_responses_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.aresponses(
        model="limited",
        input="hello there",
        max_output_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


async def _proxy_messages_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.aanthropic_messages(
        model="limited",
        messages=PROXY_MESSAGES,
        max_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


class TestRouterIOTokenIntegration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call",
        [_sdk_chat, _proxy_chat, _proxy_responses, _proxy_messages],
        ids=["sdk_chat", "proxy_chat_metadata", "proxy_responses_litellm_metadata", "proxy_messages_litellm_metadata"],
    )
    async def test_success_reconciles_io_counters_to_real_usage(self, call: RouterCall):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        usage: Final = await call(router, "hi")

        assert await _io_counters_since(router, first_minute) == usage

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("usage", "usage_attribute", "expected_usage", "expected_counters"),
        [
            pytest.param(
                {
                    "type": "tokens",
                    "input_tokens": 175,
                    "output_tokens": 64,
                    "total_tokens": 239,
                    "input_token_details": {"audio_tokens": 175, "text_tokens": 0},
                },
                "total_tokens",
                239,
                (175, 64),
                id="token-usage-settles",
            ),
            pytest.param(
                {"type": "duration", "seconds": 18},
                "seconds",
                18,
                None,
                id="duration-usage-retains-reservation",
            ),
        ],
    )
    async def test_streamed_transcription_settles_io_counters_to_terminal_usage(
        self,
        respx_mock: respx.MockRouter,
        monkeypatch: pytest.MonkeyPatch,
        usage: dict[str, object],
        usage_attribute: str,
        expected_usage: int,
        expected_counters: tuple[int, int] | None,
    ) -> None:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        terminal_event: Final = {
            "type": "transcript.text.done",
            "text": "Good morning",
            "usage": usage,
        }
        route: Final = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").respond(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                f'event: transcript.text.delta\ndata: {{"type":"transcript.text.delta","delta":"Good morning"}}\n\n'
                f"event: transcript.text.done\ndata: {json.dumps(terminal_event)}\n\n"
                "data: [DONE]\n\n"
            ).encode(),
        )
        router: Final = Router(
            model_list=[
                {
                    "model_name": "limited-transcription",
                    "litellm_params": {
                        "model": "openai/gpt-4o-mini-transcribe-2025-12-15",
                        "api_key": "sk-test",
                        "itpm": 50_000,
                        "otpm": 50_000,
                    },
                }
            ],
            optional_pre_call_checks=["enforce_model_rate_limits"],
            num_retries=0,
        )
        first_minute: Final = _current_minute()

        try:
            stream: Final = await router.atranscription(
                model="limited-transcription", file=("sample.wav", b"audio"), stream=True
            )
            reserved_counters: Final = await _io_counters_since(router, first_minute)
            if expected_counters is None:
                assert reserved_counters[0] > 0
                assert reserved_counters[1] > 0
            events: Final = [event async for event in stream]

            assert [event.type for event in events] == ["transcript.text.delta", "transcript.text.done"]
            assert events[-1].usage is not None
            assert getattr(events[-1].usage, usage_attribute) == expected_usage
            await asyncio.gather(*_RECORDINGS)
            expected_after_stream: Final = reserved_counters if expected_counters is None else expected_counters
            assert await _io_counters_since(router, first_minute) == expected_after_stream
            assert route.call_count == 1
        finally:
            router.retire()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call", "mock_error"),
        [
            (
                _proxy_responses,
                litellm.InternalServerError(message="mock 500", llm_provider="anthropic", model=ROUTER_IO_MODEL),
            ),
            (_proxy_messages, "litellm.InternalServerError"),
        ],
        ids=["proxy_responses_litellm_metadata", "proxy_messages_litellm_metadata"],
    )
    async def test_retried_failure_refunds_each_io_reservation_once(
        self, call: RouterCall, mock_error: str | Exception
    ):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error)

        assert await _io_counters_since(router, first_minute) == (0, 0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call", "original_function", "mock_error"),
        [
            (_proxy_chat_sharing_logging, "acompletion", "litellm.InternalServerError"),
            (
                _proxy_responses_sharing_logging,
                "aresponses",
                litellm.InternalServerError(message="mock 500", llm_provider="anthropic", model=ROUTER_IO_MODEL),
            ),
            (_proxy_messages_sharing_logging, "anthropic_messages", "litellm.InternalServerError"),
        ],
        ids=["proxy_chat", "proxy_responses", "proxy_messages"],
    )
    async def test_retried_failure_sharing_one_logging_object_refunds_every_attempt(
        self, call: ProxyCallSharingLogging, original_function: str, mock_error: str | Exception
    ):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error, _logging_obj_shared_across_attempts(original_function))

        assert await _io_counters_since(router, first_minute) == (0, 0)

    @pytest.mark.asyncio
    async def test_model_group_info_aggregates_io_limits(self):
        router = Router(
            model_list=[
                {
                    "model_name": "opus",
                    "litellm_params": {
                        "model": "bedrock_mantle/anthropic.claude-opus-4-7",
                        "itpm": 100,
                        "otpm": 20,
                    },
                }
            ],
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )
        info = router.get_model_group_info("opus")
        assert info is not None
        assert info.itpm == 100
        assert info.otpm == 20


_RESERVATION: Final = {"input": {"counter": {"deployment_id": "d"}, "tokens": 0}, "output": None}


@pytest.mark.parametrize("channel", ["metadata", "litellm_metadata"])
def test_a_stashed_reservation_is_claimed_once_however_many_copies_of_its_metadata_are_logged(channel: str) -> None:
    request: Final[dict[str, object]] = {channel: {}}
    stash_router_reservation(request, channel, _RESERVATION)
    logged_copy: Final = {"litellm_params": {"metadata": dict(request[channel])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict

    claims: Final = tuple(claim_router_reservation(kwargs) for kwargs in (request, request, logged_copy))

    assert claims == (_RESERVATION, None, None)


def test_a_claimed_reservation_stays_claimed_however_many_others_are_claimed_after_it() -> None:
    def stashed() -> dict[str, object]:
        request: Final[dict[str, object]] = {"metadata": {}}
        stash_router_reservation(request, "metadata", _RESERVATION)
        return request

    first: Final = stashed()
    logged_copy: Final = {"litellm_params": {"metadata": dict(first["metadata"])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict
    claimed_first: Final = claim_router_reservation(first)
    others: Final = sum(claim_router_reservation(stashed()) is not None for _ in range(10_001))

    assert (claimed_first, others, claim_router_reservation(logged_copy)) == (_RESERVATION, 10_001, None)


_TURN_MODEL: Final = "openai/gpt-5-mini"
_EMPTY_TURN: Final[Mapping[str, object]] = MappingProxyType({})
_EMPTY_TURN_TOKENS: Final = MappingProxyType({"itpm": 1, "otpm": 0})


async def _turn_settled_on(used: TokensUsed) -> tuple[int, int]:
    """The input and output tokens a websocket turn that reserved nothing is charged once it settles on ``used``."""
    deployment: Final = {
        "model_name": "ws-turn",
        "litellm_params": {"model": _TURN_MODEL, "itpm": 1000, "otpm": 1000},
        "model_info": {"id": "ws-turn-io"},
    }
    handle: Final = FakeUsageHandle()
    minutes: Final = _this_minute_and_next()
    router: Final = _io_router(deployment, handle)
    try:
        turn: Final = await router._core.admit_io_turn(deployment, _EMPTY_TURN)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
        held: Final = _windows_count(handle, "ws-turn-io", _TURN_MODEL, minutes)
        reservation: Final = claim_router_reservation({"litellm_params": {"metadata": dict(turn)}})
        await router._core.settle_io(reservation, used)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # as TurnUsageRecorder settles a turn
    finally:
        router.discard()
    settled: Final = _windows_count(handle, "ws-turn-io", _TURN_MODEL, minutes)
    return settled[0] - held[0], settled[1] - held[1]


def _turn_deployment(kind: str) -> dict[str, object]:
    return {
        "model_name": "ws-turn",
        "litellm_params": {"model": _TURN_MODEL, kind: 100},
        "model_info": {"id": f"ws-turn-{kind}"},
    }


def _turn_windows(
    kind: Literal["itpm", "otpm"],
    used: float,
    deployment_id: str = "",
    minutes: tuple[str, str] | None = None,
) -> dict[UsageCounter, float]:
    """``used`` tokens in every minute a turn admitted now may read."""
    owner: Final = deployment_id or f"ws-turn-{kind}"
    return {_io(owner, _TURN_MODEL, kind, minute): used for minute in (minutes or _this_minute_and_next())}


async def _admit_turn(
    handle: FakeUsageHandle, deployment: Mapping[str, object], turn_params: Mapping[str, object] = _EMPTY_TURN
) -> Mapping[str, object]:
    """What a Responses websocket's later turn on ``deployment`` carries, admitted by a router counting in ``handle``."""
    router: Final = _io_router(deployment, handle)
    try:
        return await router._core.admit_io_turn(deployment, turn_params)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the admission a websocket's later turns go through
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [100, 101, 250])
async def test_turn_admission_refuses_once_the_minutes_tokens_reach_the_limit(
    kind: Literal["itpm", "otpm"], used: int
) -> None:
    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(FakeUsageHandle(local=_turn_windows(kind, used)), _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [0, 1, 99])
async def test_an_admitted_turn_reserves_nothing_and_counts_its_actual_tokens(
    kind: Literal["itpm", "otpm"], used: int
) -> None:
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, used, minutes=minutes))
    deployment: Final = _turn_deployment(kind)
    before: Final = _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL, minutes)
    router: Final = _io_router(deployment, handle)
    try:
        turn: Final = await router._core.admit_io_turn(deployment, _EMPTY_TURN)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
        held: Final = _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL, minutes)
        reservation: Final = claim_router_reservation({"litellm_params": {"metadata": dict(turn)}})
        await router._core.settle_io(reservation, reply_tokens(_reply_using(5, 2)))  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # as TurnUsageRecorder settles a turn
    finally:
        router.discard()

    counted: Final = {"itpm": (before[0] + 5, before[1]), "otpm": (before[0], before[1] + 2)}[kind]
    assert (held, _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL, minutes)) == (before, counted)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        {
            "model_name": "ws-turn",
            "litellm_params": {"model": _TURN_MODEL, "tpm": 1},
            "model_info": {"id": "ws-turn-unlimited"},
        },
        {"model_name": "ws-turn", "litellm_params": {"model": _TURN_MODEL, "otpm": 1}},
    ],
)
async def test_a_turn_without_io_token_counters_is_admitted_with_nothing_to_settle(
    deployment: dict[str, object],
) -> None:
    assert await _admit_turn(FakeUsageHandle(), deployment) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_refused_on_this_instance_s_count_when_reading_the_shared_counter_fails(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 100), redis={}, redis_down=True)

    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(handle, _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_admitted_once_the_shared_counter_drops_below_the_limit_this_instance_last_read(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 100), redis=_turn_windows(kind, 99))

    assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_refused_when_another_instance_filled_the_shared_minute(
    kind: Literal["itpm", "otpm"],
) -> None:
    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(FakeUsageHandle(redis=_turn_windows(kind, 100)), _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_admitted_on_this_instance_s_count_when_the_shared_counter_is_unreachable(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 99), redis={}, breaker_open=True)

    assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment(kind))


_ITPM_350_DEPLOYMENT: Final = {
    "model_name": "ws-io",
    "litellm_params": {"model": _TURN_MODEL, "itpm": 350},
    "model_info": {"id": "ws-itpm-350"},
}
_INPUT_PAST_40_TOKENS: Final = "Write one plain sentence about how the ocean tides follow the moon. " * 4


@pytest.mark.asyncio
@pytest.mark.parametrize(("used", "admitted"), [(99, True), (100, False)])
async def test_a_warmup_turn_is_not_refused_for_its_own_input(used: int, admitted: bool) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows("itpm", used))
    warmup: Final = {"input": _INPUT_PAST_40_TOKENS * 4, "generate": False}

    if admitted:
        assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment("itpm"), warmup)
        return
    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(handle, _turn_deployment("itpm"), warmup)


_SOCKET: Final = WebSocket({"type": "websocket"}, AsyncMock(), AsyncMock())
_SOCKET_TURN: Final = MappingProxyType({"websocket": _SOCKET, "first_message": "{}", "input": _INPUT_PAST_40_TOKENS})


@pytest.mark.parametrize(
    ("request_kwargs", "opens"),
    [
        pytest.param(_SOCKET_TURN, True, id="first_turn"),
        pytest.param({"input": _INPUT_PAST_40_TOKENS}, False, id="http"),
        pytest.param({"first_message": "x", "input": _INPUT_PAST_40_TOKENS}, False, id="no_socket"),
        pytest.param({**_SOCKET_TURN, "websocket": "x"}, False, id="not_a_socket"),
        pytest.param({**_SOCKET_TURN, "first_message": None}, False, id="no_first_message"),
        pytest.param({**_SOCKET_TURN, "previous_response_id": "resp_1"}, False, id="continued"),
    ],
)
def test_only_a_new_socket_s_first_turn_is_sized_for_routing(request_kwargs: Mapping[str, object], opens: bool) -> None:
    assert opens_new_socket(request_kwargs) is opens


def _socket_deployment(deployment_id: str) -> dict[str, object]:
    return {
        "model_name": "g",
        "litellm_params": {"model": _TURN_MODEL, "itpm": 100},
        "model_info": {"id": deployment_id},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("used_a", "used_b", "request_kwargs", "picked"),
    [
        (90, 0, _SOCKET_TURN, {"b"}),
        (100, 90, _SOCKET_TURN, {"a"}),
        (90, 90, _SOCKET_TURN, {"a", "b"}),
        (90, 0, {"input": _INPUT_PAST_40_TOKENS}, {"a", "b"}),
        (90, 0, {**_SOCKET_TURN, "generate": False}, {"a", "b"}),
    ],
)
async def test_a_new_socket_is_routed_to_a_deployment_with_room_for_its_first_turn(
    used_a: int, used_b: int, request_kwargs: Mapping[str, object], picked: set[str]
) -> None:
    handle: Final = FakeUsageHandle(local={**_turn_windows("itpm", used_a, "a"), **_turn_windows("itpm", used_b, "b")})
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[_socket_deployment("a"), _socket_deployment("b")],
                optional_pre_call_checks=["enforce_model_rate_limits"],
            )
        ),
        UsageHost(handle),
    )
    try:
        picks: Final = [
            await router.async_get_available_deployment(model="g", messages=None, request_kwargs=dict(request_kwargs))
            for _ in range(40)
        ]
    finally:
        router.discard()

    assert {deployment["model_info"]["id"] for deployment in picks} == picked


def _typed_user_message(text: str) -> dict[str, object]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


_TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP: Final[Mapping[str, object]] = MappingProxyType(
    {"input": _INPUT_PAST_40_TOKENS * 10, "max_output_tokens": 1000}
)


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_below_the_limit_is_admitted_whatever_its_input_and_output_cap() -> None:
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle(local=_turn_windows("otpm", 99, minutes=minutes))
    before: Final = _windows_count(handle, "ws-turn-otpm", _TURN_MODEL, minutes)

    turn: Final = await _admit_turn(handle, _turn_deployment("otpm"), _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP)

    assert (ROUTER_IO_RESERVATION_KEY in turn, _windows_count(handle, "ws-turn-otpm", _TURN_MODEL, minutes)) == (
        True,
        before,
    )


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_at_the_limit_is_refused_without_changing_usage() -> None:
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle(local=_turn_windows("otpm", 100, minutes=minutes))
    before: Final = _windows_count(handle, "ws-turn-otpm", _TURN_MODEL, minutes)

    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(handle, _turn_deployment("otpm"), _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP)

    assert _windows_count(handle, "ws-turn-otpm", _TURN_MODEL, minutes) == before


_HELD_DEPLOYMENT: Final = {
    "litellm_params": {"model": ROUTER_IO_MODEL, "itpm": 50000, "otpm": 50000},
    "model_info": {"id": "held-id"},
    "model_name": "limited",
}


class _HeldIncrement(FakeUsageHandle):
    """A connected usage store holding the first increment matching ``holds`` until ``release`` is set."""

    def __init__(self, holds: Callable[[UsageCounter, float], bool]) -> None:
        super().__init__(redis={})
        self._holds: Final = holds
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        if not self.holding.is_set() and self._holds(counter, value):
            self.holding.set()
            await self.release.wait()
        return self.increment_sync(counter, value, ttl_seconds)


def _anthropic_reply() -> dict[str, object]:
    return {
        "id": "msg_held",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }


@pytest.mark.parametrize(
    "attempts",
    [("hang",), ("503", "hang")],
    ids=["cancelled_while_waiting_on_the_provider", "cancelled_on_its_retry"],
)
@pytest.mark.asyncio
async def test_a_cancelled_request_sharing_one_logging_object_hands_back_every_reservation(
    attempts: tuple[str, ...], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    waiting_on_provider: Final = asyncio.Event()
    script: Final = iter((*attempts, "ok"))

    async def upstream(_: httpx.Request) -> httpx.Response:
        match next(script):
            case "503":
                return httpx.Response(
                    503, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
                )
            case "hang":
                waiting_on_provider.set()
                await asyncio.Event().wait()
        return httpx.Response(200, json=_anthropic_reply())

    respx_mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=upstream)
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[object]] = asyncio.create_task(
        router.acompletion(
            model="limited",
            messages=PROXY_MESSAGES,
            max_tokens=100,
            metadata={"user_api_key_hash": "hashed-key"},
            litellm_call_id="proxy-call",
            litellm_logging_obj=_logging_obj_shared_across_attempts("acompletion"),
        )
    )
    await waiting_on_provider.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    assert await _io_counters_since(router, first_minute) == (0, 0)
    assert await _proxy_chat(router, "hi") == await _io_counters_since(router, first_minute)


@pytest.mark.asyncio
async def test_a_request_cancelled_after_its_provider_answered_keeps_the_tokens_it_spent_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    answered: Final = asyncio.Event()

    class SlowSuccessHook(CustomLogger):
        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            answered.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, SlowSuccessHook()])
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[tuple[int, int]]] = asyncio.create_task(_proxy_chat(router, "hi"))
    await answered.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    _, otpm = await _io_counters_since(router, first_minute)
    assert otpm == 100


class _FirstChunkNeverArrives(httpx.AsyncByteStream):
    def __init__(self, reading: asyncio.Event) -> None:
        self._reading: Final = reading

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self._reading.set()
        await asyncio.Event().wait()
        yield b""


@pytest.mark.asyncio
async def test_a_stream_cancelled_before_its_first_chunk_hands_back_its_reservation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    reading_first_chunk: Final = asyncio.Event()
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_FirstChunkNeverArrives(reading_first_chunk)
        )
    )
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[object]] = asyncio.create_task(
        router.acompletion(
            model="limited",
            messages=PROXY_MESSAGES,
            max_tokens=100,
            stream=True,
            metadata={"user_api_key_hash": "hashed-key"},
        )
    )
    await reading_first_chunk.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    assert await _io_counters_since(router, first_minute) == (0, 0)


@pytest.mark.asyncio
async def test_a_turn_counts_under_mains_redis_keys() -> None:
    store: Final = connect(None).router_usage()
    deployment: Final = {
        "model_name": "claude",
        "litellm_params": {"model": "bedrock/claude", "itpm": 100, "otpm": 100},
        "model_info": {"id": "dep-1"},
    }
    minutes: Final = _this_minute_and_next()
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(model_list=[deployment], optional_pre_call_checks=["enforce_model_rate_limits"])
        ),
        UsageHost(store),  # pyright: ignore[reportArgumentType]  # the native memory store in place of the double
    )
    try:
        turn: Final = await router._core.admit_io_turn(deployment, _EMPTY_TURN)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
        await router._core.settle_io(
            claim_router_reservation({"metadata": dict(turn)}), reply_tokens(_reply_using(5, 2))
        )  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see above
    finally:
        router.discard()

    assert store.snapshot() in [
        {f"global_router:dep-1:bedrock/claude:itpm:{minute}": 5, f"global_router:dep-1:bedrock/claude:otpm:{minute}": 2}
        for minute in minutes
    ]


def _this_minute_and_next() -> tuple[str, str]:
    now: Final = get_utc_datetime()
    return now.strftime("%H-%M"), (now + timedelta(minutes=1)).strftime("%H-%M")


def _io_router(
    deployment: Mapping[str, object],
    handle: FakeUsageHandle,
    num_retries: int = 0,
    retry_after: int = 0,
    *,
    host_factory: Callable[[FakeUsageHandle], UsageHost] = UsageHost,
) -> Router:
    """A router serving ``deployment`` under ``enforce_model_rate_limits``, counting in ``handle``."""
    return Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[dict(deployment)],
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=num_retries,
                retry_after=retry_after,
            )
        ),
        host_factory(handle),
    )


class _SaturatedITPMHandle(FakeUsageHandle):
    def current_sync(self, counter: UsageCounter, limit: float) -> float | None:
        if counter.kind == "itpm":
            return limit
        return super().current_sync(counter, limit)


@pytest.mark.asyncio
async def test_moderation_does_not_apply_io_token_rate_limits(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = _router_with_io_token_limit("openai/omni-moderation-latest")
    route: Final = respx_mock.post("https://api.openai.com/v1/moderations").respond(
        200,
        json={
            "id": "modr-1",
            "model": "omni-moderation-latest",
            "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
        },
    )
    try:
        response: Final = await router.amoderation(model="held", input="safe scripted text")
    finally:
        router.retire()

    assert response.id == "modr-1"
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_rerank_does_not_apply_io_token_rate_limits(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "cohere/rerank-v5.0-pro"
    handle: Final = _SaturatedITPMHandle(redis={})

    async def nonzero_io_facts(
        _deployment: Mapping[str, object], _request: Mapping[str, object]
    ) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "input_tokens": 3,
                "requested_output": None,
                "responses": False,
                "catalog_max_output": None,
                "output_share": NO_MAX_TOKENS_TPM_RESERVATION_FRACTION,
            }
        )

    monkeypatch.setattr(router_rust_core, "async_io_token_facts", nonzero_io_facts)
    router: Final = _router_with_io_token_limit(model, handle)
    route: Final = respx_mock.post("https://api.cohere.com/v2/rerank").respond(
        200,
        json={
            "id": "rerank-1",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "meta": {"api_version": {"version": "2"}},
        },
    )
    try:
        response: Final = await router.arerank(
            model="held", query="safe scripted text", documents=["first document", "second document"]
        )
    finally:
        router.retire()

    assert response.results[0]["index"] == 0
    assert route.call_count == 1


def _windows_count(
    handle: FakeUsageHandle, deployment_id: str, model: str, minutes: tuple[str, ...]
) -> tuple[int, int]:
    matching: Final = tuple(
        (counter, value)
        for counter, value in handle.local.items()
        if counter.deployment_id == deployment_id and counter.model == model and counter.kind in ("itpm", "otpm")
    )
    assert all(counter.window in minutes for counter, _ in matching)
    return (
        int(sum(value for counter, value in matching if counter.kind == "itpm")),
        int(sum(value for counter, value in matching if counter.kind == "otpm")),
    )


_ITPM_350_ROUTED: Final = {
    "model_name": "ws-io",
    "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "sk-fake", "itpm": 350},
    "model_info": {"id": "ws-itpm-350"},
}


async def _http_itpm_350_refusal(request_input: object) -> None:
    """Verify an HTTP Responses request refuses input past its ITPM headroom."""
    handle: Final = FakeUsageHandle()
    minutes: Final = _this_minute_and_next()
    for minute in minutes:
        handle.local[_io("ws-itpm-350", "openai/gpt-5-mini", "itpm", minute)] = 310
    router: Final = _io_router(_ITPM_350_ROUTED, handle)
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.aresponses(model="ws-io", input=request_input)
    finally:
        router.discard()
    assert _windows_count(handle, "ws-itpm-350", "openai/gpt-5-mini", minutes) == (620, 0)


@pytest.mark.asyncio
async def test_a_socket_opening_is_sized_on_its_first_turn_s_input_with_no_output_to_reserve() -> None:
    facts: Final = await async_socket_opening_facts(
        _ITPM_350_DEPLOYMENT, {"input": _INPUT_PAST_40_TOKENS, "max_output_tokens": 1000}
    )

    assert (facts["opens_socket"], facts["requested_output"], facts["input_tokens"] > 40) == (True, None, True)


@pytest.mark.asyncio
async def test_a_socket_opening_skips_unlimited_candidates_and_keeps_token_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[
                    {
                        "model_name": "mixed",
                        "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake", "itpm": 100},
                        "model_info": {"id": "limited-first"},
                    },
                    {
                        "model_name": "mixed",
                        "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake"},
                        "model_info": {"id": "unlimited"},
                    },
                    {
                        "model_name": "mixed",
                        "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake", "itpm": 100},
                        "model_info": {"id": "limited-last"},
                    },
                ],
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=0,
            )
        ),
        UsageHost(FakeUsageHandle()),
    )
    candidates: Final = ["limited-first", "unlimited", "limited-last"]
    tokenized: list[str] = []
    active = 0
    peak_active = 0

    async def estimate(deployment: Mapping[str, object], _request: Mapping[str, object]) -> int:
        nonlocal active, peak_active
        model_info = deployment.get("model_info")
        assert isinstance(model_info, Mapping)
        deployment_id = str(model_info.get("id"))
        tokenized.append(deployment_id)
        assert deployment_id != "unlimited"
        active += 1
        peak_active = max(peak_active, active)
        try:
            await asyncio.sleep(0)
            return {"limited-first": 31, "limited-last": 73}[deployment_id]
        finally:
            active -= 1

    monkeypatch.setattr(router_rust_core, "opens_new_socket", lambda _request: True)
    monkeypatch.setattr(router_rust_core, "async_turn_input_tokens", estimate)
    try:
        tokens: Final = await router._core._io_turn_tokens(  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # verify host candidate alignment
            {"candidates": candidates}, {"first_message": _INPUT_PAST_40_TOKENS}
        )
    finally:
        router.retire()

    assert tokens == [31, 0, 73]
    assert set(tokenized) == {"limited-first", "limited-last"}
    assert peak_active == 2


@pytest.mark.asyncio
async def test_native_socket_selection_accepts_mixed_candidate_token_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[
                    {
                        "model_name": "mixed",
                        "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake", "itpm": 1},
                        "model_info": {"id": "limited"},
                    },
                    {
                        "model_name": "mixed",
                        "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake"},
                        "model_info": {"id": "unlimited"},
                    },
                ],
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=0,
            )
        ),
        UsageHost(FakeUsageHandle()),
    )
    tokenized: list[str] = []

    async def estimate(deployment: Mapping[str, object], _request: Mapping[str, object]) -> int:
        model_info = deployment.get("model_info")
        assert isinstance(model_info, Mapping)
        deployment_id = str(model_info.get("id"))
        tokenized.append(deployment_id)
        assert deployment_id == "limited"
        return 2

    monkeypatch.setattr(router_rust_core, "opens_new_socket", lambda _request: True)
    monkeypatch.setattr(router_rust_core, "async_turn_input_tokens", estimate)
    try:
        selected = await router._core.select(  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # exercise native selection and host serialization
            "mixed", request_kwargs={"first_message": _INPUT_PAST_40_TOKENS}, kind="pick"
        )
    finally:
        router.retire()

    assert isinstance(selected, Mapping)
    model_info = selected.get("model_info")
    assert isinstance(model_info, Mapping)
    assert model_info.get("id") == "unlimited"
    assert tokenized == ["limited"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_input",
    [_INPUT_PAST_40_TOKENS, [_INPUT_PAST_40_TOKENS]],
    ids=["string", "list"],
)
async def test_an_http_request_whose_input_exceeds_itpm_is_refused(request_input: object) -> None:
    await _http_itpm_350_refusal(request_input)


@pytest.mark.asyncio
async def test_a_conversation_item_list_larger_than_itpm_is_not_refused_on_http_or_a_socket_turn() -> None:
    conversation: Final = [_typed_user_message(_INPUT_PAST_40_TOKENS * 100)]
    router: Final = _io_router(_ITPM_350_ROUTED, FakeUsageHandle())
    try:
        served: Final = await router.aresponses(model="ws-io", input=conversation, mock_response="hi")
        turn: Final = await router._core.admit_io_turn(_ITPM_350_ROUTED, {"input": conversation})  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
    finally:
        router.discard()

    assert (served is not None, ROUTER_IO_RESERVATION_KEY in turn) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_field",
    [
        pytest.param({"prompt": "x"}, id="prompt"),
        pytest.param({"messages": [{"role": "user", "content": "x"}]}, id="messages"),
    ],
)
async def test_an_extra_frame_field_does_not_shrink_a_socket_turn_s_input_estimate(
    extra_field: Mapping[str, object],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows("itpm", 310, "ws-itpm-350"))
    before: Final = dict(handle.local)

    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(handle, _ITPM_350_ROUTED, {"input": _INPUT_PAST_40_TOKENS, **extra_field})

    assert handle.local == before


_GPT_4O_MINI: Final = "openai/gpt-4o-mini"
_GPT_4O_MINI_MAX_OUTPUT: Final = litellm.get_model_info(model=_GPT_4O_MINI)["max_output_tokens"]
_CHAT_REPLY: Final = {
    "id": "chatcmpl-held",
    "object": "chat.completion",
    "created": 1767268830,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_fallback_max_tokens_is_used_for_token_admission(
    asynchronous: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle(redis={})
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[
                    {
                        "model_name": "primary",
                        "litellm_params": {
                            "model": _GPT_4O_MINI,
                            "api_key": "sk-fake",
                            "max_tokens": 600,
                            "itpm": 1000,
                            "otpm": 1000,
                        },
                        "model_info": {"id": "primary-id"},
                    },
                    {
                        "model_name": "backup",
                        "litellm_params": {
                            "model": _GPT_4O_MINI,
                            "api_key": "sk-fake",
                            "max_tokens": 400,
                            "itpm": 1000,
                            "otpm": 100,
                        },
                        "model_info": {"id": "backup-id"},
                    },
                ],
                fallbacks=[{"primary": [{"model": "backup", "max_tokens": 50}]}],
                default_litellm_params={"max_tokens": 500},
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=0,
            )
        ),
        UsageHost(handle),
    )
    requests: Final[list[dict[str, object]]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        assert isinstance(body, dict)
        requests.append(body)
        if body.get("max_tokens") == 500:
            return httpx.Response(500, json={"error": {"message": "scripted outage", "type": "server_error"}})
        return httpx.Response(200, json=_CHAT_REPLY)

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=respond)
    try:
        if asynchronous:
            await router.acompletion(model="primary", messages=[{"role": "user", "content": "hello"}])
        else:
            router.completion(model="primary", messages=[{"role": "user", "content": "hello"}])
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    finally:
        router.discard()

    assert tuple(body.get("max_tokens") for body in requests) == (500, 50)
    assert _windows_count(handle, "backup-id", _GPT_4O_MINI, minutes) == (3, 1)


_RESPONSES_REPLY: Final = {
    "id": "resp_held",
    "object": "response",
    "created_at": 1767268830,
    "status": "completed",
    "model": "gpt-4o-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_held",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
}


class _HeldProvider:
    """A provider that holds every request until ``release`` is set, then answers ``reply``."""

    def __init__(self, reply: Mapping[str, object]) -> None:
        self._reply: Final = reply
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def __call__(self, _: httpx.Request) -> httpx.Response:
        self.holding.set()
        await self.release.wait()
        return httpx.Response(200, json=dict(self._reply))


async def _reserved_while_the_provider_holds(
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    call: Callable[[Router], Awaitable[object]],
    reply: Mapping[str, object],
) -> tuple[int, int]:
    """The input and output tokens a request holds from its deployment's windows while its provider works."""
    minutes: Final = _this_minute_and_next()
    provider: Final = _HeldProvider(reply)
    respx_mock.route().mock(side_effect=provider)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(deployment, handle)
    params: Final = deployment["litellm_params"]
    assert isinstance(params, dict)
    try:
        served: Final[asyncio.Task[object]] = asyncio.create_task(call(router))
        await asyncio.wait_for(provider.holding.wait(), timeout=10)
        held: Final = _windows_count(handle, "held", str(params["model"]), minutes)
        provider.release.set()
        await served
    finally:
        router.discard()
    return held


def _held_deployment(model: str, **params: object) -> dict[str, object]:
    return {
        "model_name": "held",
        "litellm_params": {"model": model, "api_key": "sk-fake", "itpm": 10_000_000, "otpm": 10_000_000, **params},
        "model_info": {"id": "held"},
    }


def _chat(**request: object) -> Callable[[Router], Awaitable[object]]:
    async def call(router: Router) -> object:
        return await router.acompletion(model="held", messages=[{"role": "user", "content": "hello"}], **request)  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped

    return call


def _responses(**request: object) -> Callable[[Router], Awaitable[object]]:
    async def call(router: Router) -> object:
        return await router.aresponses(model="held", input="hello there, how are you today?", **request)  # pyright: ignore[reportUnknownMemberType]  # Router.aresponses kwargs are untyped

    return call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "call", "reply", "reserved_output"),
    [
        pytest.param(_held_deployment(_GPT_4O_MINI), _chat(), _CHAT_REPLY, _GPT_4O_MINI_MAX_OUTPUT, id="catalog_max"),
        pytest.param(
            _held_deployment(UNMAPPED_MODEL), _chat(), _CHAT_REPLY, UNMAPPED_MODEL_DEFAULT_MAX_OUTPUT, id="unmapped"
        ),
        pytest.param(_held_deployment(_GPT_4O_MINI), _chat(max_tokens=300), _CHAT_REPLY, 300, id="max_tokens"),
        pytest.param(
            _held_deployment(_GPT_4O_MINI),
            _chat(max_completion_tokens=120),
            _CHAT_REPLY,
            120,
            id="max_completion_tokens",
        ),
        pytest.param(
            _held_deployment(_GPT_4O_MINI), _responses(max_output_tokens=70), _RESPONSES_REPLY, 70, id="responses_cap"
        ),
        pytest.param(_held_deployment(_GPT_4O_MINI, max_tokens=55), _chat(), _CHAT_REPLY, 55, id="chat_deployment_cap"),
        pytest.param(
            _held_deployment(_GPT_4O_MINI, max_output_tokens=55),
            _responses(),
            _RESPONSES_REPLY,
            55,
            id="responses_deployment_cap",
        ),
        pytest.param(
            _held_deployment(_GPT_4O_MINI, max_tokens=55),
            _responses(),
            _RESPONSES_REPLY,
            _GPT_4O_MINI_MAX_OUTPUT,
            id="a_chat_cap_on_a_responses_request",
        ),
    ],
)
async def test_a_request_reserves_its_own_output_cap_else_its_deployments_else_its_models(
    deployment: Mapping[str, object],
    call: Callable[[Router], Awaitable[object]],
    reply: Mapping[str, object],
    reserved_output: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    reserved_input, output = await _reserved_while_the_provider_holds(respx_mock, deployment, call, reply)

    assert (reserved_input > 1, output) == (True, reserved_output)


@pytest.mark.asyncio
async def test_a_deployments_base_model_does_not_size_its_output_reservation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    azure: Final = {"api_base": "https://litellm-io.openai.azure.com", "api_version": "2024-10-21"}

    async def reserved(model_info: Mapping[str, str]) -> tuple[int, int]:
        deployment: Final = {
            **_held_deployment("azure/litellm-io-custom-deployment", **azure),
            "model_info": {"id": "held", **model_info},
        }
        return await _reserved_while_the_provider_holds(respx_mock, deployment, _chat(), _CHAT_REPLY)

    with_base_model: Final = await reserved({"base_model": AZURE_BASE_MODEL})
    without_base_model: Final = await reserved({})

    assert with_base_model[1] == without_base_model[1] != AZURE_BASE_MODEL_MAX_OUTPUT


@pytest.mark.asyncio
async def test_a_custom_azure_deployment_name_estimates_its_input_on_its_base_models_tokenizer() -> None:
    request: Final = {"messages": [{"role": "user", "content": "Japanese and Hindi multilingual text" * 20}]}
    named: Final = await async_io_token_facts(
        {"litellm_params": {"model": "azure/my-gpt-6", "base_model": "azure/gpt-6.1-sol"}}, request
    )
    served: Final = await async_io_token_facts({"litellm_params": {"model": "azure/gpt-6.1-sol"}}, request)

    assert named["input_tokens"] == served["input_tokens"] > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize("max_tokens", [2**63 - 1, 2**63])
async def test_an_output_cap_too_large_for_the_store_to_count_is_refused_taking_nothing(
    asynchronous: bool, max_tokens: int
) -> None:
    handle: Final = FakeUsageHandle()
    minutes: Final = _this_minute_and_next()
    router: Final = _io_router(
        {
            "model_name": "capped",
            "litellm_params": {"model": MANTLE_OPUS, "api_key": "sk-fake", "otpm": 50},
            "model_info": {"id": "oversized-cap-id"},
        },
        handle,
    )
    request: Final = {"model": "capped", "messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens}
    try:

        async def call() -> None:
            if asynchronous:
                await router.acompletion(**request)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]  # Router.acompletion kwargs are untyped
            else:
                router.completion(**request)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]  # see above

        with pytest.raises(litellm.RateLimitError):
            await call()
    finally:
        router.discard()

    assert _windows_count(handle, "oversized-cap-id", MANTLE_OPUS, minutes) == (0, 0)


@pytest.mark.asyncio
async def test_cancelled_call_cleanup_keeps_prior_usage_after_rollback() -> None:
    counter: Final = _io("d", "m", "otpm", "12-34")
    store: Final = FakeUsageHandle(local={counter: 90}, redis={})
    takes: Final = IoTakes(store)

    async def increment(raw: Mapping[str, object]) -> object:
        return await store.increment(counter, int(raw["amount"]), 60)

    async def increment_batch(raw: Mapping[str, object]) -> object:
        increments: Final = raw["increments"]
        assert isinstance(increments, list)
        return await asyncio.gather(*(store.increment(counter, int(item["amount"]), 60) for item in increments))

    await takes.answer({"op": "add_limit_usage", "counter": asdict(counter), "amount": 10, "ttl": 60}, increment)
    assert store.get_local(counter) == 100

    await takes.answer(
        {"op": "add_limit_usages", "increments": [{"counter": asdict(counter), "amount": -10, "ttl": 60}]},
        increment_batch,
    )
    assert store.get_local(counter) == 90

    cleanup: Final = takes.release()
    assert cleanup is not None
    await cleanup

    assert store.get_local(counter) == 90


@pytest.mark.asyncio
async def test_a_cancelled_pending_refund_does_not_refund_the_reservation_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter: Final = _io("d", "m", "otpm", "12-34")

    class HeldRefundStore(FakeUsageHandle):
        def __init__(self) -> None:
            super().__init__(local={counter: 90}, redis={})
            self.holding: Final = asyncio.Event()
            self.release: Final = asyncio.Event()

        async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
            if value == -10 and not self.holding.is_set():
                self.holding.set()
                await self.release.wait()
            return await super().increment(counter, value, ttl_seconds)

    background: asyncio.Queue[asyncio.Task[None]] = asyncio.Queue()
    schedule_release: Final = rate_limit_steps.release_in_background

    def capture_release(release: Coroutine[object, object, None]) -> asyncio.Task[None]:
        task = schedule_release(release)
        background.put_nowait(task)
        return task

    monkeypatch.setattr(rate_limit_steps, "release_in_background", capture_release)
    store: Final = HeldRefundStore()
    takes: Final = IoTakes(store)

    async def increment(raw: Mapping[str, object]) -> object:
        return await store.increment(counter, int(raw["amount"]), 60)

    async def increment_batch(raw: Mapping[str, object]) -> object:
        increments: Final = raw["increments"]
        assert isinstance(increments, list)
        return await asyncio.gather(*(store.increment(counter, int(item["amount"]), 60) for item in increments))

    await takes.answer({"op": "add_limit_usage", "counter": asdict(counter), "amount": 10, "ttl": 60}, increment)
    assert store.get_local(counter) == 100

    refund: Final = asyncio.create_task(
        takes.answer(
            {"op": "add_limit_usages", "increments": [{"counter": asdict(counter), "amount": -10, "ttl": 60}]},
            increment_batch,
        )
    )
    await store.holding.wait()
    refund.cancel()
    with pytest.raises(asyncio.CancelledError):
        await refund

    cleanup: Final = takes.release()
    store.release.set()
    pending: Final = tuple(background.get_nowait() for _ in range(background.qsize()))
    assert pending
    await asyncio.gather(*pending)
    if cleanup is not None:
        await cleanup

    assert store.get_local(counter) == 90


@pytest.mark.asyncio
async def test_concurrent_requests_share_the_output_window_without_overshooting_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    minutes: Final = _this_minute_and_next()
    provider: Final = _HeldProvider(_CHAT_REPLY)
    respx_mock.route().mock(side_effect=provider)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(
        {
            "model_name": "held",
            "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake", "otpm": 10},
            "model_info": {"id": "held"},
        },
        handle,
    )
    try:
        calls: Final = [asyncio.create_task(_chat(max_tokens=4)(router)) for _ in range(8)]
        await _until(lambda: sum(call.done() for call in calls) == 6)
        held: Final = _windows_count(handle, "held", _GPT_4O_MINI, minutes)
        provider.release.set()
        outcomes: Final = await asyncio.gather(*calls, return_exceptions=True)
    finally:
        router.discard()

    assert held == (0, 8)
    assert sorted(type(outcome).__name__ for outcome in outcomes) == ["ModelResponse"] * 2 + ["RateLimitError"] * 6


async def _until(holds: Callable[[], bool]) -> None:
    for _ in range(500):
        if holds():
            return
        await asyncio.sleep(0.01)
    pytest.fail("the condition never held")


def test_a_sync_call_reserves_and_settles_its_io_tokens_on_what_it_used() -> None:
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment(MANTLE_OPUS), handle)
    try:
        served: Final = router.completion(
            model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=10, mock_response="hi"
        )
    finally:
        router.discard()

    usage: Final = served.usage  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse
    assert _windows_count(handle, "held", MANTLE_OPUS, minutes) == (usage.prompt_tokens, usage.completion_tokens)


@pytest.mark.asyncio
async def test_a_request_cancelled_mid_reservation_hands_back_what_it_reserved() -> None:
    minutes: Final = _this_minute_and_next()
    held_store: Final = _HeldIncrement(lambda counter, value: counter.kind == "otpm" and value > 0)
    router: Final = _io_router(_held_deployment(MANTLE_OPUS), held_store)
    try:
        call: Final[asyncio.Task[object]] = asyncio.create_task(_chat(max_tokens=100, mock_response="hi")(router))
        await held_store.holding.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        held_store.release.set()
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        router.discard()

    assert _windows_count(held_store, "held", MANTLE_OPUS, minutes) == (0, 0)


class _HeldPipeline(FakeUsageHandle):
    """A connected usage store holding its first pipelined increment until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(redis={})
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def increment_pipeline(self, increments: Sequence[CounterIncrement]) -> list[float]:  # pyright: ignore[reportIncompatibleMethodOverride]  # awaited like the future it returns
        if not self.holding.is_set():
            self.holding.set()
            await self.release.wait()
        return await super().increment_pipeline(increments)


@pytest.mark.asyncio
async def test_a_request_cancelled_after_its_reservation_but_before_its_attempt_hands_it_back() -> None:
    minutes: Final = _this_minute_and_next()
    held_store: Final = _HeldPipeline()
    router: Final = _io_router(_held_deployment(MANTLE_OPUS, rpm=5), held_store)
    try:
        call: Final[asyncio.Task[object]] = asyncio.create_task(_chat(max_tokens=100, mock_response="hi")(router))
        await held_store.holding.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        held_store.release.set()
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        router.discard()

    assert _windows_count(held_store, "held", MANTLE_OPUS, minutes) == (0, 0)


@pytest.mark.asyncio
async def test_a_request_whose_output_cap_cannot_be_read_is_served_reserving_nothing() -> None:
    minutes: Final = _this_minute_and_next()
    handle: Final = FakeUsageHandle(redis={})
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        served: Final = await _chat(max_tokens="not a number", mock_response="hi")(router)
    finally:
        router.discard()

    assert (
        served.choices[0].message.content,
        _windows_count(handle, "held", "openai/gpt-4.1-mini", minutes),
    ) == ("hi", (0, 0))  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse


async def _settled(handle: FakeUsageHandle, model: str) -> tuple[int, int]:
    """All IO counters after the stream's recording tasks finish."""
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    await _await_recordings()
    return _all_io_totals(handle, "held", model)


async def _await_recordings() -> None:
    while recordings := tuple(_RECORDINGS):
        await asyncio.gather(*recordings)


def _all_io_totals(handle: FakeUsageHandle, deployment_id: str, model: str) -> tuple[int, int]:
    matching: Final = tuple(
        (counter, value)
        for counter, value in handle.local.items()
        if counter.deployment_id == deployment_id and counter.model == model
    )
    return (
        int(sum(value for counter, value in matching if counter.kind == "itpm")),
        int(sum(value for counter, value in matching if counter.kind == "otpm")),
    )


_STREAMED_RESPONSE: Final = {
    **_RESPONSES_REPLY,
    "id": "resp_streamed",
    "usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 3, "total_tokens": 12},
}


def _responses_event_stream(_: httpx.Request) -> httpx.Response:
    events: Final = (
        {"type": "response.created", "response": {**_STREAMED_RESPONSE, "status": "in_progress", "usage": None}},
        {"type": "response.completed", "response": _STREAMED_RESPONSE},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
    )


def _responses_stream(router: Router) -> Awaitable[object]:
    return router.aresponses(model="held", input="hello", stream=True)  # pyright: ignore[reportUnknownMemberType, reportReturnType]  # Router.aresponses kwargs are untyped


def _messages_stream(router: Router) -> Awaitable[object]:
    return router.aanthropic_messages(  # pyright: ignore[reportUnknownMemberType, reportReturnType]  # Router.aanthropic_messages kwargs are untyped
        model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50, stream=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("open_stream", [_responses_stream, _messages_stream], ids=["responses", "messages"])
async def test_a_streamed_reply_settles_its_reservation_on_its_uncached_input_and_output(
    open_stream: Callable[[Router], Awaitable[object]], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_responses_event_stream)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = await open_stream(router)
        _ = [item async for item in stream]  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # a stream
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini")
    finally:
        router.discard()

    assert settled == (9 - 4, 3)


@pytest.mark.asyncio
async def test_stream_settlement_updates_each_router_usage_store_after_recording_tasks_finish(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model: Final = "openai/gpt-4.1-mini"
    first_id: Final = "router-one"
    second_id: Final = "router-two"
    deployment: Final = {
        "model_name": "held",
        "litellm_params": {"model": model, "api_key": "sk-fake", "itpm": 350, "otpm": 32768},
        "model_info": {"id": first_id},
    }
    first_handle: Final = FakeUsageHandle(redis={})
    second_handle: Final = FakeUsageHandle(redis={})
    first_router: Final = _io_router(deployment, first_handle)
    second_router: Final = _io_router({**deployment, "model_info": {"id": second_id}}, second_handle)
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_responses_event_stream)
    try:
        first_stream: Final = await _responses_stream(first_router)
        async for _ in first_stream:  # pyright: ignore[reportGeneralTypeIssues]  # a Responses stream
            pass
        second_stream: Final = await _responses_stream(second_router)
        async for _ in second_stream:  # pyright: ignore[reportGeneralTypeIssues]  # a Responses stream
            pass
        await _await_recordings()
        first_usage: Final = _all_io_totals(first_handle, first_id, model)
        second_usage: Final = _all_io_totals(second_handle, second_id, model)
    finally:
        first_router.discard()
        second_router.discard()

    assert route.call_count == 2
    assert first_usage == (5, 3)
    assert second_usage == (5, 3)


@pytest.mark.asyncio
async def test_a_streamed_response_settles_its_reservation_on_the_tokens_it_used() -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = await router.acompletion(  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped
            model="held",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="a streamed answer",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # a CustomStreamWrapper
        usage: Final = chunks[-1].usage  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the final chunk carries the usage
        used: Final = (usage.prompt_tokens, usage.completion_tokens)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # see above
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini")
    finally:
        router.discard()

    assert settled == used


class _CutAfterOneChunk(httpx.AsyncByteStream, httpx.SyncByteStream):
    """An OpenAI chat stream that sends one chunk, then loses the connection."""

    def __iter__(self) -> Iterator[bytes]:
        chunk: Final = {
            "id": "chatcmpl-cut",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4.1-mini",
            "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "a"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        raise httpx.ReadError("connection lost")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self:
            yield frame


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
async def test_a_cut_chat_stream_counts_the_usage_already_received(sync: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini", api_base="https://cut.invalid/v1"), handle)
    try:
        with respx.mock(assert_all_called=False) as provider:
            _ = provider.post("https://cut.invalid/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200, stream=_CutAfterOneChunk(), headers={"content-type": "text/event-stream"}
                )
            )
            if sync:
                sync_stream: Final = router.completion(
                    model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50, stream=True
                )
                assert isinstance(sync_stream, CustomStreamWrapper)
                with pytest.raises(APIConnectionError):
                    _ = list(sync_stream)
            else:
                stream: Final = await router.acompletion(
                    model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50, stream=True
                )
                assert isinstance(stream, CustomStreamWrapper)
                with pytest.raises(APIConnectionError):
                    _ = [chunk async for chunk in stream]
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini")
    finally:
        router.discard()

    assert settled == (17, 3)


class _MessagesCutAfterMessageStart(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        message_start: Final = {
            "type": "message_start",
            "message": {
                "id": "msg-cut",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 17, "output_tokens": 0},
            },
        }
        yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n".encode()
        raise httpx.ReadError("connection lost")


@pytest.mark.asyncio
async def test_a_messages_stream_failure_settles_usage_reported_at_message_start(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "ssl_security_level", "DEFAULT@SECLEVEL=1")
    model: Final = "anthropic/claude-haiku-5-5"
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment(model, api_base="https://anthropic.invalid"), handle)
    route: Final = respx_mock.post("https://anthropic.invalid/v1/messages").mock(
        return_value=httpx.Response(
            200,
            stream=_MessagesCutAfterMessageStart(),
            headers={"content-type": "text/event-stream"},
        )
    )
    try:
        stream: Final = await router.aanthropic_messages(
            model="held",
            messages=PROXY_MESSAGES,
            max_tokens=100,
            stream=True,
        )
        reserved: Final = _all_io_totals(handle, "held", model)
        assert reserved[0] > 0
        assert reserved[1] > 0

        with pytest.raises(httpx.ReadError):
            async for _ in stream:
                pass

        settled: Final = await _settled(handle, model)
    finally:
        router.discard()

    assert route.call_count == 1
    assert settled == (17, 0)


def test_a_sync_stream_settles_its_reservation_on_the_tokens_it_used() -> None:
    minutes: Final = _minute_windows()
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = router.completion(  # pyright: ignore[reportUnknownMemberType]  # Router.completion kwargs are untyped
            model="held",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="a streamed answer",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = list(stream)  # pyright: ignore[reportArgumentType, reportUnknownVariableType]  # a CustomStreamWrapper
    finally:
        router.discard()

    usage: Final = chunks[-1].usage  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the final chunk carries the usage
    assert _windows_count(handle, "held", "openai/gpt-4.1-mini", minutes) == (
        usage.prompt_tokens,
        usage.completion_tokens,
    )  # pyright: ignore[reportUnknownMemberType]  # see above
