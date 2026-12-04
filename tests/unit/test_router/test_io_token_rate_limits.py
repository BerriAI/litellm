"""
Tests for separate ITPM/OTPM deployment rate limits (enforce_model_rate_limits).
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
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
from litellm.litellm_core_utils.internal_call_metadata import IO_TOKEN_RESERVATION_ID_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, CounterIncrement, RouterUsageStore, UsageCounter
from litellm.router import router_arguments
from litellm.router_api import ChangeSet
from litellm.router_config import build_router_config
from litellm.router_rust.invoke.streaming import (
    _RECORDINGS,  # pyright: ignore[reportPrivateUsage]  # await actual stream settlement tasks
)
from litellm.router_rust.routing_stores import AddLimitUsageStep
from litellm.router_rust.steps.rate_limits import IoTakes
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
    ITPM_COUNTER_KEY,
    ITPM_RESERVED_KEY,
    NO_MAX_TOKENS_TPM_RESERVATION_FRACTION,
    OTPM_COUNTER_KEY,
    OTPM_RESERVED_KEY,
    _async_increment_all,
    _reservation_value,
    async_admit_io_token_turn,
    async_admit_socket_opening,
    async_io_token_reconcile_success,
    build_io_token_rate_limit_headers,
    deployment_has_io_token_limits,
    estimate_input_tokens,
    explicit_max_tokens,
    get_io_token_rate_limit_request_kwargs,
    io_token_reconcile_success,
    io_token_refund_failure,
    refund_stale_reservation_before_retry,
    set_io_token_rate_limit_request_kwargs,
    tokenizer_and_served_models,
)
from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck
from litellm.types.llms.openai import InputTokensDetails, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, Usage
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, UsageHost, usage_store

MANTLE_OPUS = "bedrock_mantle/anthropic.claude-opus-4-7"
MANTLE_OPUS_MAX_OUTPUT = litellm.get_model_info(model=MANTLE_OPUS)["max_output_tokens"]
UNMAPPED_MODEL = "openai/litellm-io-unmapped-model"
UNMAPPED_MODEL_DEFAULT_MAX_OUTPUT = 4096
AZURE_BASE_MODEL = "azure/gpt-5"
AZURE_BASE_MODEL_MAX_OUTPUT = litellm.get_model_info(model=AZURE_BASE_MODEL)["max_output_tokens"]


def _memory_usage() -> RouterUsageStore:
    return RouterUsageStore(connect(None).router_usage())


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

    def __init__(self, failing: str) -> None:
        super().__init__()
        self.failing: Final = failing

    def increment_sync(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        if counter.kind == self.failing:
            raise RuntimeError("transient cache error")
        return super().increment_sync(counter, value, ttl_seconds)


def _counter_in(value: object) -> UsageCounter:
    """The counter a reservation stashed in the request metadata."""
    assert isinstance(value, dict)
    return UsageCounter(**value)


class TestIOTokenRateLimitHelpers:
    def test_deployment_has_io_token_limits(self):
        assert deployment_has_io_token_limits({"litellm_params": {"itpm": 100, "otpm": 50}})
        assert not deployment_has_io_token_limits({"litellm_params": {"model": "x"}})

    def test_reservation_value_minimal_when_estimate_fails(self):
        # A failed/empty estimate (0) must reserve a minimal slot, not the
        # entire limit - otherwise one request whose estimate failed fills
        # the whole bucket and blocks every concurrent request until it
        # completes and reconciles.
        assert _reservation_value(0, 100) == 1
        assert _reservation_value(0, 1) == 1
        # A real non-zero estimate is reserved as-is.
        assert _reservation_value(42, 100) == 42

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


class TestEnforceModelRateLimitsIOTokens:
    @pytest.mark.asyncio
    async def test_reservation_read_prefers_top_level_metadata_over_litellm_params(self):
        usage = _memory_usage()
        check = ModelRateLimitingCheck(usage=usage)
        minute = _TEST_MINUTE
        itpm_key = _io("io-lp-id", "bedrock_mantle/test", "itpm", minute)
        usage.increment_local(CounterIncrement(itpm_key, 20, 60))

        # Production kwargs commonly carry litellm_params.metadata; the stashed
        # reservation lives in the top-level metadata and must still be found.
        kwargs = {
            "standard_logging_object": {
                "model_id": "io-lp-id",
                "hidden_params": {"litellm_model_name": "bedrock_mantle/test"},
                "metadata": {},
            },
            "metadata": {ITPM_RESERVED_KEY: 20, ITPM_COUNTER_KEY: asdict(itpm_key)},
            "litellm_params": {"metadata": {"user_api_key_hash": "abc123"}},
        }
        await check.async_log_failure_event(kwargs, None, None, None)

        current = usage.get_local(itpm_key)
        assert current == 0

    @pytest.mark.asyncio
    async def test_reconcile_runs_via_success_event_without_model_id(self):
        usage = _memory_usage()
        check = ModelRateLimitingCheck(usage=usage)
        itpm_key = _io("io-noid", "bedrock_mantle/test", "itpm", "12-34")
        usage.increment_local(CounterIncrement(itpm_key, 10, 60))

        # standard_logging_object has no model_id (only the TPM path needs it);
        # IO reconciliation must still run off the stashed cache key.
        kwargs = {
            "standard_logging_object": {
                "hidden_params": {"litellm_model_name": "bedrock_mantle/test"},
                "metadata": {},
            },
            "metadata": {ITPM_RESERVED_KEY: 10, ITPM_COUNTER_KEY: asdict(itpm_key)},
        }
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=3, completion_tokens=0, total_tokens=3),
        )
        await check.async_log_success_event(kwargs, response, None, None)

        assert usage.get_local(itpm_key) == 3

    @pytest.mark.asyncio
    async def test_failure_clears_reservation_so_retry_is_not_poisoned(self):
        usage = _memory_usage()
        check = ModelRateLimitingCheck(usage=usage)
        minute = _TEST_MINUTE
        itpm_key = _io("io-first", "bedrock_mantle/test", "itpm", minute)
        usage.increment_local(CounterIncrement(itpm_key, 8, 60))

        # Shared request metadata carrying the first (IO) deployment's reservation.
        metadata = {ITPM_RESERVED_KEY: 8, ITPM_COUNTER_KEY: asdict(itpm_key)}
        fail_kwargs = {
            "metadata": metadata,
            "standard_logging_object": {
                "model_id": "io-first",
                "hidden_params": {"litellm_model_name": "bedrock_mantle/test"},
                "metadata": {},
            },
        }
        await check.async_log_failure_event(fail_kwargs, None, None, None)

        assert usage.get_local(itpm_key) == 0
        assert ITPM_RESERVED_KEY not in metadata
        assert ITPM_COUNTER_KEY not in metadata

        # Retry succeeds on a non-IO fallback deployment reusing the same metadata.
        retry_kwargs = {
            "metadata": metadata,
            "standard_logging_object": {
                "model_id": "non-io-second",
                "hidden_params": {"litellm_model_name": "openai/gpt-4o-mini"},
                "metadata": {},
                "total_tokens": 12,
            },
        }
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=6, completion_tokens=6, total_tokens=12),
        )
        await check.async_log_success_event(retry_kwargs, response, None, None)

        assert usage.get_local(itpm_key) == 0

    @pytest.mark.asyncio
    async def test_stale_reservation_refunded_before_retry_overwrites_it(self):
        """
        A retry reuses the same mutable kwargs dict for the next deployment.
        If deployment A's failure event hasn't run yet (e.g. it was scheduled
        as a background task) when the retry calls
        set_io_token_rate_limit_request_kwargs for deployment B, the router
        must first synchronously refund + clear A's reservation via
        refund_stale_reservation_before_retry - otherwise A's counter stays
        elevated by the reservation until its TTL expires, and the
        now-orphaned sentinels must not leak into B's accounting either.
        """
        usage = _memory_usage()
        minute = _TEST_MINUTE
        itpm_key_a = _io("io-retry-a", "bedrock_mantle/test-a", "itpm", minute)
        usage.increment_local(CounterIncrement(itpm_key_a, 9, 60))

        # Deployment A's still-unreconciled reservation, stashed on the shared
        # kwargs dict the retry loop reuses.
        shared_kwargs = {"metadata": {ITPM_RESERVED_KEY: 9, ITPM_COUNTER_KEY: asdict(itpm_key_a)}}

        # Router calls this before overwriting kwargs for deployment B's attempt -
        # simulating the fix landing ahead of set_io_token_rate_limit_request_kwargs.
        refund_stale_reservation_before_retry(usage, shared_kwargs)

        # A's reservation is refunded immediately, not left stranded for a
        # background failure task that may run arbitrarily later (or never,
        # if the sentinels get cleared out from under it first).
        assert usage.get_local(itpm_key_a) == 0
        assert ITPM_RESERVED_KEY not in shared_kwargs["metadata"]
        assert ITPM_COUNTER_KEY not in shared_kwargs["metadata"]

        # A's own (now-late) failure event finds nothing left to refund and
        # is a safe no-op, since the sentinels were already cleared above.
        io_token_refund_failure(usage, shared_kwargs)
        assert usage.get_local(itpm_key_a) == 0

        # The retry proceeds to stash deployment B's own reservation on the
        # same dict; it starts clean, unaffected by A's cleared sentinels.
        set_io_token_rate_limit_request_kwargs(shared_kwargs, metadata_channel="metadata")
        itpm_key_b = _io("io-retry-b", "bedrock_mantle/test-b", "itpm", minute)
        shared_kwargs["metadata"][ITPM_RESERVED_KEY] = 4
        shared_kwargs["metadata"][ITPM_COUNTER_KEY] = asdict(itpm_key_b)
        usage.increment_local(CounterIncrement(itpm_key_b, 4, 60))
        assert usage.get_local(itpm_key_b) == 4

    @pytest.mark.asyncio
    async def test_client_supplied_reservation_keys_are_stripped(self):
        # metadata is caller-controlled; the server-only reservation sentinels
        # must be removed before the router captures the request kwargs.
        forged = {
            "metadata": {ITPM_RESERVED_KEY: 999999, ITPM_COUNTER_KEY: asdict(_io("attacker", "key", "itpm", "00-00"))},
            "litellm_metadata": {OTPM_RESERVED_KEY: 7},
            "litellm_params": {"metadata": {OTPM_COUNTER_KEY: asdict(_io("attacker", "key", "otpm", "00-00"))}},
        }
        set_io_token_rate_limit_request_kwargs(forged, metadata_channel="metadata")
        stored = get_io_token_rate_limit_request_kwargs()

        assert ITPM_RESERVED_KEY not in stored["metadata"]
        assert ITPM_COUNTER_KEY not in stored["metadata"]
        assert OTPM_RESERVED_KEY not in stored["litellm_metadata"]
        assert OTPM_COUNTER_KEY not in stored["litellm_params"]["metadata"]

    @pytest.mark.asyncio
    async def test_forged_reservation_cannot_decrement_counter(self):
        usage = _memory_usage()
        check = ModelRateLimitingCheck(usage=usage)
        victim_key = _io("victim", "model", "itpm", "00-00")
        usage.increment_local(CounterIncrement(victim_key, 100, 60))

        # A caller forges a reservation pointing at another deployment's counter.
        kwargs = {
            "metadata": {ITPM_RESERVED_KEY: 100, ITPM_COUNTER_KEY: asdict(victim_key)},
            "standard_logging_object": {
                "model_id": "m",
                "hidden_params": {"litellm_model_name": "model"},
                "metadata": {},
                "total_tokens": 2,
            },
        }
        # The router sanitizes the request kwargs before the call runs.
        set_io_token_rate_limit_request_kwargs(kwargs, metadata_channel="metadata")
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        await check.async_log_success_event(kwargs, response, None, None)

        # The forged reservation was stripped, so the victim counter is untouched.
        assert usage.get_local(victim_key) == 100

    @pytest.mark.asyncio
    async def test_reconcile_clears_stash_even_when_increment_errors(self):
        usage = usage_store(_FailingKind("itpm"))
        metadata = {ITPM_RESERVED_KEY: 5, ITPM_COUNTER_KEY: asdict(_io("x", "model", "itpm", "00-00"))}
        kwargs = {"metadata": metadata}
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=3, completion_tokens=0, total_tokens=3),
        )

        await async_io_token_reconcile_success(usage, kwargs, response)

        assert ITPM_RESERVED_KEY not in metadata
        assert ITPM_COUNTER_KEY not in metadata

    @pytest.mark.asyncio
    async def test_reconcile_uses_reservation_minute_key(self):
        usage = _memory_usage()
        # Reservation was made on a fixed minute key; a call that finishes in a
        # later minute must reconcile against that same key, never a key built
        # from the response-time minute.
        itpm_key = _io("io-min-id", "bedrock_mantle/test", "itpm", "99-99")
        usage.increment_local(CounterIncrement(itpm_key, 10, 60))

        kwargs = {"metadata": {ITPM_RESERVED_KEY: 10, ITPM_COUNTER_KEY: asdict(itpm_key)}}
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=4, completion_tokens=0, total_tokens=4),
        )
        await async_io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_sync_reconcile", [False, True])
    async def test_reconcile_charges_usage_above_the_reservation_to_the_minute_it_finished_in(
        self, use_sync_reconcile: bool, monkeypatch: pytest.MonkeyPatch
    ):
        usage: Final = _memory_usage()
        reserved_minute_key: Final = _io("io-late-id", "bedrock_mantle/test", "otpm", "99-99")
        usage.increment_local(CounterIncrement(reserved_minute_key, 10, 60))
        kwargs: Final = {
            "metadata": {ITPM_RESERVED_KEY: 0, OTPM_RESERVED_KEY: 10, OTPM_COUNTER_KEY: asdict(reserved_minute_key)}
        }
        response: Final = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
            usage=Usage(prompt_tokens=4, completion_tokens=25, total_tokens=29),
        )
        finished_at: Final = datetime(2025, 1, 2, 12, 35, tzinfo=timezone.utc)
        monkeypatch.setattr(
            "litellm.router_utils.pre_call_checks.io_token_rate_limit_check.get_utc_datetime", lambda: finished_at
        )

        if use_sync_reconcile:
            io_token_reconcile_success(usage, kwargs, response)
        else:
            await async_io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(reserved_minute_key) == 10
        assert usage.get_local(_io("io-late-id", "bedrock_mantle/test", "otpm", "12-35")) == 25 - 10

    @pytest.mark.asyncio
    async def test_reconcile_missing_usage_keeps_reservation(self):
        usage = _memory_usage()
        itpm_key = _io("io-missing-usage", "bedrock_mantle/test", "itpm", "00-00")
        otpm_key = _io("io-missing-usage", "bedrock_mantle/test", "otpm", "00-00")
        usage.increment_local(CounterIncrement(itpm_key, 8, 60))
        usage.increment_local(CounterIncrement(otpm_key, 5, 60))

        kwargs = {
            "metadata": {
                ITPM_RESERVED_KEY: 8,
                OTPM_RESERVED_KEY: 5,
                ITPM_COUNTER_KEY: asdict(itpm_key),
                OTPM_COUNTER_KEY: asdict(otpm_key),
            }
        }
        response = ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}],
        )

        await async_io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 8
        assert usage.get_local(otpm_key) == 5
        assert ITPM_RESERVED_KEY not in kwargs["metadata"]

    @pytest.mark.asyncio
    async def test_reconcile_total_tokens_only_keeps_reservation(self):
        """
        A response usage object with only total_tokens (no prompt/completion
        breakdown) can't be split into input/output, so it must be treated the
        same as missing usage: keep the reservation instead of resolving to
        (0, 0) and refunding it in full.
        """
        usage = _memory_usage()
        itpm_key = _io("io-total-only", "bedrock_mantle/test", "itpm", "00-00")
        otpm_key = _io("io-total-only", "bedrock_mantle/test", "otpm", "00-00")
        usage.increment_local(CounterIncrement(itpm_key, 8, 60))
        usage.increment_local(CounterIncrement(otpm_key, 5, 60))

        kwargs = {
            "metadata": {
                ITPM_RESERVED_KEY: 8,
                OTPM_RESERVED_KEY: 5,
                ITPM_COUNTER_KEY: asdict(itpm_key),
                OTPM_COUNTER_KEY: asdict(otpm_key),
            }
        }
        response = {"type": "message", "usage": {"total_tokens": 13}}

        await async_io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 8
        assert usage.get_local(otpm_key) == 5

    def test_reconcile_standard_logging_total_tokens_only_keeps_reservation(self):
        usage = _memory_usage()
        itpm_key = _io("io-slo-total-only", "bedrock_mantle/test", "itpm", "00-00")
        usage.set_local(itpm_key, 10)

        kwargs = {
            "metadata": {ITPM_RESERVED_KEY: 10, ITPM_COUNTER_KEY: asdict(itpm_key)},
            "standard_logging_object": {"total_tokens": 4},
        }
        response = {"type": "message", "role": "assistant", "content": []}

        io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 10

    @pytest.mark.asyncio
    async def test_reconcile_falls_back_to_standard_logging_object(self):
        usage = _memory_usage()
        itpm_key = _io("io-slo-fallback", "bedrock_mantle/test", "itpm", "00-00")
        usage.increment_local(CounterIncrement(itpm_key, 10, 60))

        kwargs = {
            "metadata": {ITPM_RESERVED_KEY: 10, ITPM_COUNTER_KEY: asdict(itpm_key)},
            "standard_logging_object": {
                "prompt_tokens": 4,
                "completion_tokens": 0,
                "total_tokens": 4,
            },
        }
        response = {"type": "message", "role": "assistant", "content": []}

        await async_io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 4

    def test_sync_reconcile_anthropic_dict_usage_counts_uncached_input_once(self):
        usage = _memory_usage()
        itpm_key = _io("io-anthropic", "bedrock_mantle/test", "itpm", "00-00")
        otpm_key = _io("io-anthropic", "bedrock_mantle/test", "otpm", "00-00")
        usage.set_local(itpm_key, 10)
        usage.set_local(otpm_key, 4)

        kwargs = {
            "metadata": {
                ITPM_RESERVED_KEY: 10,
                OTPM_RESERVED_KEY: 4,
                ITPM_COUNTER_KEY: asdict(itpm_key),
                OTPM_COUNTER_KEY: asdict(otpm_key),
            }
        }
        response = {
            "type": "message",
            "usage": {
                "input_tokens": 3,
                "output_tokens": 2,
                "cache_read_input_tokens": 1,
                "cache_creation_input_tokens": 4,
            },
        }

        io_token_reconcile_success(usage, kwargs, response)

        assert usage.get_local(itpm_key) == 3 + 4
        assert usage.get_local(otpm_key) == 2

    @pytest.mark.asyncio
    async def test_failure_refunds_itpm_reservation(self):
        usage = _memory_usage()
        check = ModelRateLimitingCheck(usage=usage)
        minute = _TEST_MINUTE
        itpm_key = _io("io-refund-id", "bedrock_mantle/test", "itpm", minute)
        usage.increment_local(CounterIncrement(itpm_key, 20, 60))

        reservation = {ITPM_RESERVED_KEY: 20, ITPM_COUNTER_KEY: asdict(itpm_key)}
        kwargs = {
            "standard_logging_object": {
                "model_id": "io-refund-id",
                "hidden_params": {"litellm_model_name": "bedrock_mantle/test"},
                "metadata": dict(reservation),
            },
            "metadata": dict(reservation),
        }
        await check.async_log_failure_event(kwargs, None, None, None)

        current = usage.get_local(itpm_key)
        assert current == 0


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


def _minute_windows() -> tuple[str, ...]:
    return tuple(f"{index // 60:02d}-{index % 60:02d}" for index in range(24 * 60))


def _counter(router: Router, kind: Literal["itpm", "otpm"]) -> int:
    deployment: Final = router.model_list[0]
    usage: Final = router._core._usage  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the store the router counts io tokens in
    return sum(
        int(
            usage.get_local(_io(deployment["model_info"]["id"], deployment["litellm_params"]["model"], kind, minute))
            or 0
        )
        for minute in _minute_windows()
    )


async def _io_counters_since(router: Router) -> tuple[int, int]:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    return _counter(router, "itpm"), _counter(router, "otpm")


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
        _TURN_AT,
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


class _SaturatedITPMHandle(FakeUsageHandle):
    def current_sync(self, counter: UsageCounter, limit: float) -> float | None:
        if counter.kind == "itpm":
            return limit
        return super().current_sync(counter, limit)


@pytest.mark.asyncio
async def test_moderation_does_not_apply_io_token_rate_limits(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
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
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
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
            model="held",
            query="safe scripted text",
            documents=["first document", "second document"],
        )
    finally:
        router.retire()

    assert response.results[0]["index"] == 0
    assert route.call_count == 1


class TestRouterIOTokenIntegration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call",
        [_sdk_chat, _proxy_chat, _proxy_responses, _proxy_messages],
        ids=["sdk_chat", "proxy_chat_metadata", "proxy_responses_litellm_metadata", "proxy_messages_litellm_metadata"],
    )
    async def test_success_reconciles_io_counters_to_real_usage(self, call: RouterCall):
        router: Final = _router_with_io_limits()

        usage: Final = await call(router, "hi")

        assert await _io_counters_since(router) == usage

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

        try:
            stream: Final = await router.atranscription(
                model="limited-transcription", file=("sample.wav", b"audio"), stream=True
            )
            reserved_counters: Final = await _io_counters_since(router)
            if expected_counters is None:
                assert reserved_counters[0] > 0
                assert reserved_counters[1] > 0
            events: Final = [event async for event in stream]

            assert [event.type for event in events] == ["transcript.text.delta", "transcript.text.done"]
            assert events[-1].usage is not None
            assert getattr(events[-1].usage, usage_attribute) == expected_usage
            await asyncio.gather(*_RECORDINGS)
            expected_after_stream: Final = reserved_counters if expected_counters is None else expected_counters
            assert await _io_counters_since(router) == expected_after_stream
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

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error)

        assert await _io_counters_since(router) == (0, 0)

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

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error, _logging_obj_shared_across_attempts(original_function))

        assert await _io_counters_since(router) == (0, 0)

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


class TestContextSlotRetention:
    def test_setter_stores_kwargs_only_for_io_limited_deployments(self):
        """
        The context slot pins the entire request kwargs (messages included)
        for the lifetime of the surrounding asyncio context, and pooled
        resources created mid-request (e.g. redis connections) capture that
        context, extending the pin far past the request. Only ITPM/OTPM
        pre-call checks read the slot, so the setter must store None for
        deployments without io token limits and still clear reservation
        sentinels from kwargs either way.
        """
        kwargs = {
            "messages": [{"role": "user", "content": "x" * 1000}],
            "metadata": {ITPM_RESERVED_KEY: 999, ITPM_COUNTER_KEY: asdict(_io("forged", "model", "itpm", "00-00"))},
        }
        set_io_token_rate_limit_request_kwargs(kwargs, store_in_context=False, metadata_channel="metadata")
        assert get_io_token_rate_limit_request_kwargs() is None
        assert ITPM_RESERVED_KEY not in kwargs["metadata"]
        assert ITPM_COUNTER_KEY not in kwargs["metadata"]

        set_io_token_rate_limit_request_kwargs(kwargs, store_in_context=True, metadata_channel="metadata")
        assert get_io_token_rate_limit_request_kwargs() is kwargs

        set_io_token_rate_limit_request_kwargs(kwargs, store_in_context=False, metadata_channel="metadata")
        assert get_io_token_rate_limit_request_kwargs() is None


def _reply_using(prompt_tokens: int, completion_tokens: int) -> ModelResponse:
    return ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _proxy_success_kwargs(reservation: Mapping[str, object]) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {**reservation, "user_api_key_hash": "hashed-key"}},
        "standard_logging_object": {
            "hidden_params": {"litellm_model_name": "openai/gpt-5-mini"},
            "metadata": {"user_api_key_hash": "hashed-key"},
        },
    }


async def _deliver_success(
    check: ModelRateLimitingCheck, delivery: str, kwargs: dict[str, object], reply: object
) -> None:
    if delivery == "async":
        await check.async_log_success_event(kwargs, reply, None, None)
        return
    check.log_success_event(kwargs, reply, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deliveries",
    [("async",), ("sync",), ("async", "async"), ("async", "sync"), ("sync", "async"), ("sync", "sync")],
)
async def test_success_settles_a_reservation_held_only_in_litellm_params_metadata_exactly_once(
    deliveries: tuple[str, ...],
) -> None:
    usage: Final = _memory_usage()
    check: Final = ModelRateLimitingCheck(usage=usage)
    itpm_key: Final = _io("proxy-shape", "openai/gpt-5-mini", "itpm", "12-34")
    otpm_key: Final = _io("proxy-shape", "openai/gpt-5-mini", "otpm", "12-34")
    usage.increment_local(CounterIncrement(itpm_key, 40, 60))
    usage.increment_local(CounterIncrement(otpm_key, 4096, 60))
    kwargs: Final = _proxy_success_kwargs(
        {
            ITPM_RESERVED_KEY: 40,
            OTPM_RESERVED_KEY: 4096,
            ITPM_COUNTER_KEY: asdict(itpm_key),
            OTPM_COUNTER_KEY: asdict(otpm_key),
        }
    )

    for delivery in deliveries:
        await _deliver_success(check, delivery, kwargs, _reply_using(prompt_tokens=7, completion_tokens=3))

    assert usage.get_local(itpm_key) == 7
    assert usage.get_local(otpm_key) == 3


_TURN_AT: Final = datetime(2026, 1, 1, 12, 34, 56, tzinfo=timezone.utc)
_EMPTY_TURN: Final[Mapping[str, object]] = MappingProxyType({})
_EMPTY_TURN_TOKENS: Final = MappingProxyType({"itpm": 1, "otpm": 0})
_ACTUAL_TOKENS: Final = {"itpm": 5, "otpm": 2}


def _turn_deployment(kind: str) -> dict[str, object]:
    return {"litellm_params": {"model": "openai/gpt-5-mini", kind: 100}, "model_info": {"id": f"ws-turn-{kind}"}}


def _turn_key(kind: Literal["itpm", "otpm"], minute: str = "12-34") -> UsageCounter:
    return _io(f"ws-turn-{kind}", "openai/gpt-5-mini", kind, minute)


@pytest.fixture
def settled_on_the_turn_s_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "litellm.router_utils.pre_call_checks.io_token_rate_limit_check.get_utc_datetime", lambda: _TURN_AT
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [100, 101, 250])
async def test_turn_admission_refuses_once_the_minutes_tokens_reach_the_limit(kind: str, used: int) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key(kind), used, 60))

    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={used + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [0, 1, 99])
async def test_an_admitted_turn_reserves_nothing_and_counts_its_actual_tokens(kind: str, used: int) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key(kind), used, 60))
    actual: Final = _ACTUAL_TOKENS

    reservation: Final = await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)
    counter_key: Final = _counter_in(reservation[ITPM_COUNTER_KEY if kind == "itpm" else OTPM_COUNTER_KEY])
    assert usage.get_local(counter_key) == used
    await async_io_token_reconcile_success(
        usage, _proxy_success_kwargs(reservation), _reply_using(actual["itpm"], actual["otpm"])
    )

    assert usage.get_local(counter_key) == used + actual[kind]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        {"litellm_params": {"model": "openai/gpt-5-mini", "tpm": 1}, "model_info": {"id": "ws-turn-unlimited"}},
        {"litellm_params": {"model": "openai/gpt-5-mini", "otpm": 1}},
    ],
)
async def test_a_turn_without_io_token_counters_is_admitted_with_nothing_to_settle(
    deployment: dict[str, object],
) -> None:
    assert await async_admit_io_token_turn(_memory_usage(), deployment, _TURN_AT, _EMPTY_TURN) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_refused_on_this_instance_s_count_when_reading_the_shared_counter_fails(
    kind: Literal["itpm", "otpm"],
) -> None:
    usage: Final = usage_store(FakeUsageHandle(local={_turn_key(kind): 100}, redis={}, redis_down=True))

    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={100 + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("delivery", ["async", "sync"])
async def test_a_turn_finishing_in_the_next_minute_counts_its_actual_tokens_on_that_minute(
    kind: str, delivery: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "litellm.router_utils.pre_call_checks.io_token_rate_limit_check.get_utc_datetime",
        lambda: datetime(2026, 1, 1, 12, 35, 10, tzinfo=timezone.utc),
    )
    usage: Final = _memory_usage()
    reservation: Final = await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)

    await _deliver_success(
        ModelRateLimitingCheck(usage=usage),
        delivery,
        _proxy_success_kwargs(reservation),
        _reply_using(_ACTUAL_TOKENS["itpm"], _ACTUAL_TOKENS["otpm"]),
    )

    assert [usage.get_local(_turn_key(kind, minute)) for minute in ("12-34", "12-35")] == [
        None,
        _ACTUAL_TOKENS[kind],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_admitted_once_the_shared_counter_drops_below_the_limit_this_instance_last_read(
    kind: str,
) -> None:
    usage: Final = usage_store(FakeUsageHandle(local={_turn_key(kind): 100}, redis={_turn_key(kind): 99}))

    admitted: Final = await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)

    assert _counter_in(admitted[ITPM_COUNTER_KEY if kind == "itpm" else OTPM_COUNTER_KEY]) == _turn_key(kind)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "responses_reply",
    [
        pytest.param(
            ResponsesAPIResponse(
                id="resp_cached",
                created_at=0,
                output=[],
                usage=ResponseAPIUsage(
                    input_tokens=50,
                    output_tokens=5,
                    total_tokens=55,
                    input_tokens_details=InputTokensDetails(cached_tokens=30),
                ),
            ),
            id="usage_object",
        ),
        pytest.param(
            {
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 5,
                    "total_tokens": 55,
                    "input_tokens_details": {"cached_tokens": 30},
                }
            },
            id="usage_dict",
        ),
    ],
)
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
async def test_a_turn_counts_only_its_uncached_responses_input_toward_itpm(responses_reply: object) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key("itpm"), 10, 60))

    reservation: Final = await async_admit_io_token_turn(usage, _turn_deployment("itpm"), _TURN_AT, _EMPTY_TURN)
    await async_io_token_reconcile_success(usage, _proxy_success_kwargs(reservation), responses_reply)

    assert usage.get_local(_turn_key("itpm")) == 10 + 50 - 30


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_refused_when_another_instance_filled_the_shared_minute(kind: str) -> None:
    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={100 + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await async_admit_io_token_turn(
            usage_store(FakeUsageHandle(redis={_turn_key(kind): 100})), _turn_deployment(kind), _TURN_AT, _EMPTY_TURN
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_admitted_on_this_instance_s_count_when_the_shared_counter_is_unreachable(
    kind: str,
) -> None:
    usage: Final = usage_store(FakeUsageHandle(local={_turn_key(kind): 99}, redis={}, breaker_open=True))

    admitted: Final = await async_admit_io_token_turn(usage, _turn_deployment(kind), _TURN_AT, _EMPTY_TURN)

    assert _counter_in(admitted[ITPM_COUNTER_KEY if kind == "itpm" else OTPM_COUNTER_KEY]) == _turn_key(kind)


_ITPM_350_DEPLOYMENT: Final = {
    "litellm_params": {"model": "openai/gpt-5-mini", "itpm": 350},
    "model_info": {"id": "ws-itpm-350"},
}
_ITPM_350_KEY: Final = _io("ws-itpm-350", "openai/gpt-5-mini", "itpm", "12-34")
_INPUT_PAST_40_TOKENS: Final = "Write one plain sentence about how the ocean tides follow the moon. " * 4


@pytest.mark.asyncio
@pytest.mark.parametrize(("used", "admitted"), [(99, True), (100, False)])
async def test_a_warmup_turn_is_not_refused_for_its_own_input(used: int, admitted: bool) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key("itpm"), used, 60))
    warmup: Final = {"input": _INPUT_PAST_40_TOKENS * 4, "generate": False}

    if admitted:
        await async_admit_io_token_turn(usage, _turn_deployment("itpm"), _TURN_AT, warmup)
        return
    with pytest.raises(litellm.RateLimitError):
        await async_admit_io_token_turn(usage, _turn_deployment("itpm"), _TURN_AT, warmup)


def _socket_deployment(deployment_id: str) -> dict[str, object]:
    return {"litellm_params": {"model": "openai/gpt-5-mini", "itpm": 100}, "model_info": {"id": deployment_id}}


_SOCKET_TURN: Final = {
    "websocket": WebSocket({"type": "websocket"}, AsyncMock(), AsyncMock()),
    "first_message": "{}",
    "input": _INPUT_PAST_40_TOKENS,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("used_a", "used_b", "request_kwargs", "kept"),
    [
        (90, 0, _SOCKET_TURN, ["b"]),
        (90, 90, _SOCKET_TURN, ["a", "b"]),
        (100, 90, _SOCKET_TURN, ["a"]),
        (90, 0, {"input": _INPUT_PAST_40_TOKENS}, ["a", "b"]),
        (90, 0, {"first_message": "x", "input": _INPUT_PAST_40_TOKENS}, ["a", "b"]),
        (90, 0, {"websocket": "x", "first_message": "x", "input": _INPUT_PAST_40_TOKENS}, ["a", "b"]),
        (90, 0, {**_SOCKET_TURN, "previous_response_id": "resp_1"}, ["a", "b"]),
        (90, 0, {**_SOCKET_TURN, "generate": False}, ["a", "b"]),
    ],
)
async def test_a_socket_turn_is_routed_to_a_deployment_with_room_for_it(
    used_a: int, used_b: int, request_kwargs: Mapping[str, object], kept: list[str]
) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_io("a", "openai/gpt-5-mini", "itpm", "12-34"), used_a, 60))
    usage.increment_local(CounterIncrement(_io("b", "openai/gpt-5-mini", "itpm", "12-34"), used_b, 60))
    check: Final = ModelRateLimitingCheck(usage=usage, clock=lambda: _TURN_AT)

    remaining: Final = await check.async_filter_deployments(
        "g", [_socket_deployment("a"), _socket_deployment("b")], None, dict(request_kwargs)
    )

    assert [deployment["model_info"]["id"] for deployment in remaining] == kept


def _typed_user_message(text: str) -> dict[str, object]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


_TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP: Final[Mapping[str, object]] = MappingProxyType(
    {"input": _INPUT_PAST_40_TOKENS * 10, "max_output_tokens": 1000}
)


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_below_the_limit_is_admitted_whatever_its_input_and_output_cap() -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key("otpm"), 99, 60))

    admitted: Final = await async_admit_io_token_turn(
        usage, _turn_deployment("otpm"), _TURN_AT, _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP
    )

    assert _counter_in(admitted[OTPM_COUNTER_KEY]) == _turn_key("otpm")
    assert usage.get_local(_turn_key("otpm")) == 99


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_at_the_limit_is_refused_reporting_only_the_minutes_count() -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key("otpm"), 100, 60))

    with pytest.raises(litellm.RateLimitError, match=r"OTPM limit=100, current usage=100(\.0)?$"):
        await async_admit_io_token_turn(
            usage, _turn_deployment("otpm"), _TURN_AT, _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP
        )


_HELD_DEPLOYMENT: Final = {
    "litellm_params": {"model": ROUTER_IO_MODEL, "itpm": 50000, "otpm": 50000},
    "model_info": {"id": "held-id"},
    "model_name": "limited",
}


def _held_keys() -> tuple[UsageCounter, UsageCounter]:
    minute: Final = _TEST_MINUTE
    return (
        _io("held-id", ROUTER_IO_MODEL, "itpm", minute),
        _io("held-id", ROUTER_IO_MODEL, "otpm", minute),
    )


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


class _TargetCheckingUsage(FakeUsageHandle):
    async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        assert current_service_target() == ROUTER_USAGE_TARGET
        return await super().increment(counter, value, ttl_seconds)


@pytest.mark.asyncio
async def test_router_core_io_rollback_runs_under_router_usage_target() -> None:
    usage: Final = usage_store(_TargetCheckingUsage(redis={}))
    counter: Final = _io("dep", "model", "otpm", "12-34")

    await rate_limit_steps._refund(usage, ((counter, 1),))

    assert usage.get_local(counter) == -1
    assert current_service_target() is None


@pytest.mark.asyncio
async def test_pre_call_io_increment_runs_under_router_usage_target() -> None:
    usage: Final = usage_store(_TargetCheckingUsage(redis={}))
    counter: Final = _io("dep", "model", "otpm", "12-34")

    await _async_increment_all(usage, ((counter, 1),))

    assert usage.get_local(counter) == 1
    assert current_service_target() is None


async def _counts(usage: RouterUsageStore) -> tuple[int, int]:
    for _ in range(10):
        await asyncio.sleep(0)
    itpm_key, otpm_key = _held_keys()
    itpm: Final = usage.get_local(itpm_key)
    otpm: Final = usage.get_local(otpm_key)
    return (itpm if isinstance(itpm, int) else 0), (otpm if isinstance(otpm, int) else 0)


async def _cancel_twice_while_held(held_store: _HeldIncrement, held: "asyncio.Task[object]") -> None:
    await held_store.holding.wait()
    held.cancel()
    held.cancel()
    with pytest.raises(asyncio.CancelledError):
        await held
    held_store.release.set()


def _stashed(itpm_reserved: int, otpm_reserved: int) -> dict[str, object]:
    itpm_key, otpm_key = _held_keys()
    return {
        "metadata": {
            ITPM_RESERVED_KEY: itpm_reserved,
            OTPM_RESERVED_KEY: otpm_reserved,
            ITPM_COUNTER_KEY: asdict(itpm_key),
            OTPM_COUNTER_KEY: asdict(otpm_key),
        }
    }


async def _reserved(cache: RouterUsageStore, itpm_reserved: int, otpm_reserved: int) -> dict[str, object]:
    itpm_key, otpm_key = _held_keys()
    await cache.increment(itpm_key, itpm_reserved, 60)
    await cache.increment(otpm_key, otpm_reserved, 60)
    return _stashed(itpm_reserved, otpm_reserved)


@pytest.mark.asyncio
async def test_a_refund_cancelled_between_its_decrements_still_hands_back_both() -> None:
    held_store: Final = _HeldIncrement(lambda counter, value: counter.kind == "itpm" and value < 0)
    cache: Final = usage_store(held_store)
    kwargs: Final = await _reserved(cache, 9, 100)

    await _cancel_twice_while_held(
        held_store,
        asyncio.create_task(ModelRateLimitingCheck(cache).async_log_failure_event(kwargs, None, None, None)),
    )

    assert await _counts(cache) == (0, 0)


class _YieldingIncrement(FakeUsageHandle):
    """A connected usage store whose increments yield to the event loop first."""

    def __init__(self) -> None:
        super().__init__(redis={})

    async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        await asyncio.sleep(0)
        return self.increment_sync(counter, value, ttl_seconds)


@pytest.mark.asyncio
async def test_competing_failure_callbacks_hand_a_reservation_back_once() -> None:
    cache: Final = usage_store(_YieldingIncrement())
    kwargs: Final = await _reserved(cache, 9, 100)
    check: Final = ModelRateLimitingCheck(cache)

    await asyncio.gather(*(check.async_log_failure_event(kwargs, None, None, None) for _ in range(2)))

    assert await _counts(cache) == (0, 0)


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
    call: Final["asyncio.Task[object]"] = asyncio.create_task(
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

    assert await _io_counters_since(router) == (0, 0)
    assert await _proxy_chat(router, "hi") == await _io_counters_since(router)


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
    call: Final["asyncio.Task[tuple[int, int]]"] = asyncio.create_task(_proxy_chat(router, "hi"))
    await answered.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    _, otpm = await _io_counters_since(router)
    assert otpm == 100


def _stashed_as(reservation_id: str, itpm_reserved: int, otpm_reserved: int) -> dict[str, object]:
    stashed: Final = _stashed(itpm_reserved, otpm_reserved)
    return {"metadata": {**stashed["metadata"], IO_TOKEN_RESERVATION_ID_KEY: reservation_id}}  # pyright: ignore[reportGeneralTypeIssues]  # the stash is a dict


@pytest.mark.asyncio
async def test_a_settled_reservation_stays_settled_however_many_others_settle_after_it() -> None:
    cache: Final = _memory_usage()
    check: Final = ModelRateLimitingCheck(cache)
    itpm_key, otpm_key = _held_keys()
    await cache.increment(itpm_key, 9, 60)
    await cache.increment(otpm_key, 100, 60)
    first: Final = _stashed_as("first-reservation", 9, 100)
    logged_copy: Final = {"litellm_params": {"metadata": dict(first["metadata"])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict
    await check.async_log_failure_event(first, None, None, None)
    for n in range(10_001):
        io_token_refund_failure(cache, _stashed_as(f"later-reservation-{n}", 0, 0))

    await check.async_log_failure_event(logged_copy, None, None, None)

    assert await _counts(cache) == (0, 0)


@pytest.mark.asyncio
async def test_a_success_event_delivered_twice_settles_its_reservation_once() -> None:
    cache: Final = _memory_usage()
    check: Final = ModelRateLimitingCheck(cache)
    itpm_key, otpm_key = _held_keys()
    await cache.increment(itpm_key, 9, 60)
    await cache.increment(otpm_key, 100, 60)
    first: Final = _stashed_as("duplicate-success-event", 9, 100)
    duplicate: Final = {"litellm_params": {"metadata": dict(first["metadata"])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict
    response: Final = _reply_using(5, 3)

    await check.async_log_success_event(first, response, None, None)
    after_first: Final = await _counts(cache)
    await check.async_log_success_event(duplicate, response, None, None)

    assert (after_first, await _counts(cache)) == ((5, 3), (5, 3))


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
    call: Final["asyncio.Task[object]"] = asyncio.create_task(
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

    assert await _io_counters_since(router) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
async def test_a_stashed_reservation_counts_under_mains_redis_keys() -> None:
    usage: Final = _memory_usage()
    deployment: Final = {
        "litellm_params": {"model": "bedrock/claude", "itpm": 100, "otpm": 100},
        "model_info": {"id": "dep-1"},
    }

    reservation: Final = await async_admit_io_token_turn(usage, deployment, _TURN_AT, _EMPTY_TURN)
    await async_io_token_reconcile_success(usage, _proxy_success_kwargs(reservation), _reply_using(5, 2))

    assert usage.snapshot() == {
        "global_router:dep-1:bedrock/claude:itpm:12-34": 5,
        "global_router:dep-1:bedrock/claude:otpm:12-34": 2,
    }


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


@pytest.mark.asyncio
async def test_an_unregistered_default_deployment_applies_its_io_token_limit() -> None:
    default_deployment: Final = {
        "model_name": "default",
        "litellm_params": {
            "model": "openai/gpt-4.1-mini",
            "api_key": "sk-fake",
            "itpm": 1,
            "otpm": 100,
            "mock_response": "hi",
        },
        "model_info": {"id": "default"},
    }
    unrelated_deployment: Final = {
        "model_name": "configured",
        "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "sk-fake", "mock_response": "hi"},
        "model_info": {"id": "configured"},
    }
    router: Final = _io_router(unrelated_deployment, FakeUsageHandle(redis={}))
    router.apply(ChangeSet(assign={"default_deployment": default_deployment}))
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(
                model="openai/unregistered-model",
                messages=[{"role": "user", "content": "hello " * 100}],
                max_tokens=1,
            )
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_a_wildcard_deployment_applies_its_io_token_limit() -> None:
    deployment: Final = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "api_key": "sk-fake",
            "itpm": 1,
            "otpm": 100,
            "mock_response": "hi",
        },
        "model_info": {"id": "wildcard"},
    }
    router: Final = _io_router(deployment, FakeUsageHandle(redis={}))
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.acompletion(
                model="openai/gpt-4.1-mini",
                messages=[{"role": "user", "content": "hello " * 100}],
                max_tokens=1,
            )
    finally:
        router.retire()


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
    handle: Final = FakeUsageHandle()
    minutes: Final = _minute_windows()
    for minute in minutes:
        handle.local[_io("ws-itpm-350", "openai/gpt-5-mini", "itpm", minute)] = 310
    router: Final = _io_router(_ITPM_350_ROUTED, handle)
    try:
        with pytest.raises(litellm.RateLimitError):
            await router.aresponses(model="ws-io", input=request_input)
    finally:
        router.discard()
    assert _windows_count(handle, "ws-itpm-350", "openai/gpt-5-mini", minutes) == (310 * len(minutes), 0)


async def _socket_itpm_350_refusal(usage: RouterUsageStore, request: Mapping[str, object]) -> None:
    set_io_token_rate_limit_request_kwargs(
        {**request, "metadata": {}}, opens_responses_socket=True, metadata_channel="metadata"
    )
    with pytest.raises(litellm.RateLimitError):
        await async_admit_socket_opening(usage, dict(_ITPM_350_DEPLOYMENT))


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used_by_others", [0, 1, 99])
async def test_a_socket_open_reserves_nothing_and_its_first_turn_counts_its_actual_tokens_on_its_own_minute(
    kind: str, used_by_others: int
) -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_turn_key(kind), used_by_others, 60))
    socket_open: Final[dict[str, object]] = {"metadata": {}}
    set_io_token_rate_limit_request_kwargs(socket_open, opens_responses_socket=True, metadata_channel="metadata")

    await async_admit_socket_opening(usage, _turn_deployment(kind))
    assert usage.get_local(_turn_key(kind)) == used_by_others

    opened_with: Final = socket_open["metadata"]
    assert isinstance(opened_with, dict)
    await async_io_token_reconcile_success(
        usage, _proxy_success_kwargs(opened_with), _reply_using(_ACTUAL_TOKENS["itpm"], _ACTUAL_TOKENS["otpm"])
    )

    assert usage.get_local(_turn_key(kind)) == used_by_others + _ACTUAL_TOKENS[kind]


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
async def test_a_socket_open_whose_input_would_pass_the_itpm_limit_is_refused() -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_ITPM_350_KEY, 310, 60))
    await _http_itpm_350_refusal(_INPUT_PAST_40_TOKENS)
    await _socket_itpm_350_refusal(usage, {"input": _INPUT_PAST_40_TOKENS})
    assert usage.get_local(_ITPM_350_KEY) == 310


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
async def test_a_socket_open_whose_input_fits_under_the_itpm_limit_is_admitted_reserving_nothing() -> None:
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_ITPM_350_KEY, 310, 60))
    socket_open: Final[dict[str, object]] = {"input": "hi", "metadata": {}}
    set_io_token_rate_limit_request_kwargs(socket_open, opens_responses_socket=True, metadata_channel="metadata")

    await async_admit_socket_opening(usage, dict(_ITPM_350_DEPLOYMENT))

    assert usage.get_local(_ITPM_350_KEY) == 310


@pytest.mark.asyncio
async def test_http_string_and_list_inputs_that_exceed_itpm_are_both_refused() -> None:
    await _http_itpm_350_refusal(_INPUT_PAST_40_TOKENS)
    await _http_itpm_350_refusal([_INPUT_PAST_40_TOKENS])


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
async def test_a_conversation_item_list_larger_than_itpm_is_not_refused_on_http_or_a_socket_turn() -> None:
    conversation: Final = [_typed_user_message(_INPUT_PAST_40_TOKENS * 100)]
    router: Final = _io_router(_ITPM_350_ROUTED, FakeUsageHandle())
    try:
        served: Final = await router.aresponses(model="ws-io", input=conversation, mock_response="hi")
    finally:
        router.discard()

    turn: Final = await async_admit_io_token_turn(
        _memory_usage(), _ITPM_350_DEPLOYMENT, _TURN_AT, {"input": conversation}
    )

    assert served is not None
    assert _counter_in(turn[ITPM_COUNTER_KEY]) == _ITPM_350_KEY


@pytest.mark.asyncio
@pytest.mark.usefixtures("settled_on_the_turn_s_minute")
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
    usage: Final = _memory_usage()
    usage.increment_local(CounterIncrement(_ITPM_350_KEY, 310, 60))
    await _http_itpm_350_refusal(_INPUT_PAST_40_TOKENS)

    with pytest.raises(litellm.RateLimitError):
        await async_admit_io_token_turn(
            usage, _ITPM_350_DEPLOYMENT, _TURN_AT, {"input": _INPUT_PAST_40_TOKENS, **extra_field}
        )

    assert usage.get_local(_ITPM_350_KEY) == 310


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
    minutes: Final = _minute_windows()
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
    minutes: Final = _minute_windows()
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
    async def refused_input(params: Mapping[str, object]) -> tuple[str, int]:
        handle: Final = FakeUsageHandle()
        deployment: Final = {
            "model_name": "named",
            "litellm_params": {"api_key": "sk-fake", "itpm": 1, **params},
            "model_info": {"id": "estimated"},
        }
        messages: Final = [{"role": "user", "content": "日本語のテキストとहिन्दी पाठ और русский текст. " * 20}]
        router: Final = _io_router(deployment, handle)
        try:
            with pytest.raises(litellm.RateLimitError):
                await router.acompletion(
                    model="named",
                    messages=messages,
                    max_tokens=5,
                )
        finally:
            router.discard()
        tokenizer_model, _ = tokenizer_and_served_models(deployment)
        return tokenizer_model, estimate_input_tokens({"messages": messages}, model=tokenizer_model)

    named: Final = await refused_input({"model": "azure/my-gpt-6", "base_model": "azure/gpt-6.1-sol"})
    served: Final = await refused_input({"model": "azure/gpt-6.1-sol"})

    assert named == served
    assert named[0] == "azure/gpt-6.1-sol"
    assert served[1] > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize("max_tokens", [2**63 - 1, 2**63])
async def test_an_output_cap_too_large_for_the_store_to_count_is_refused_taking_nothing(
    asynchronous: bool, max_tokens: int
) -> None:
    handle: Final = FakeUsageHandle()
    minutes: Final = _minute_windows()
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

        with pytest.raises(litellm.RateLimitError, match="OTPM limit=50"):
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
        return await store.increment(_counter_in(raw["counter"]), int(raw["amount"]), 60)

    async def increment_batch(raw: Mapping[str, object]) -> object:
        increments: Final = raw["increments"]
        assert isinstance(increments, list)
        return await asyncio.gather(
            *(store.increment(_counter_in(item["counter"]), int(item["amount"]), 60) for item in increments)
        )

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
        return await store.increment(_counter_in(raw["counter"]), int(raw["amount"]), 60)

    async def increment_batch(raw: Mapping[str, object]) -> object:
        increments: Final = raw["increments"]
        assert isinstance(increments, list)
        return await asyncio.gather(
            *(store.increment(_counter_in(item["counter"]), int(item["amount"]), 60) for item in increments)
        )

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
    minutes: Final = _minute_windows()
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
    minutes: Final = _minute_windows()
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
    minutes: Final = _minute_windows()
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
    minutes: Final = _minute_windows()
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
    minutes: Final = _minute_windows()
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
