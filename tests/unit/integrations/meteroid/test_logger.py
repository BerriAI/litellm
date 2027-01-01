import asyncio
import json
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Iterator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import chain
from typing import Any, Final

import httpx
import pytest
import time_machine
from fastapi import HTTPException
from pydantic import ValidationError

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.constants import X_LITELLM_DISABLE_CALLBACKS
from litellm.integrations.custom_logger import CallbackSettingsError
from litellm.integrations.meteroid import MeteroidLogger
from litellm.integrations.meteroid.client import MeteroidClient
from litellm.integrations.meteroid.settings import configured_params, resolve_settings
from litellm.litellm_core_utils.litellm_logging import (
    build_custom_logger_compatible_class,
    callback_disabled_dynamically,
    init_custom_logger_compatible_class_at_startup,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.callback_lifecycle import close_proxy_callbacks
from litellm.types.integrations.meteroid import (
    SETTINGS_REFRESH_SECONDS,
    CustomerSource,
    MeteroidInitParams,
    QueuedCall,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import ModelResponse, StandardCallbackDynamicParams, Usage
from litellm.utils import register_custom_logger_for_event


@dataclass(frozen=True, slots=True)
class Batch:
    """A request the fake Meteroid got: its calls as JSON decodes them."""

    headers: Mapping[str, str]
    url: str
    calls: tuple[Any, ...]


class Meteroid:
    """A fake of Meteroid's LiteLLM endpoint. Each batch gets the next status of ``statuses``, then 200.
    A call billed to the alias ``unknown`` plays a customer Meteroid does not know: it is rejected with a reason."""

    def __init__(self, statuses: tuple[int, ...] = ()) -> None:
        self.statuses: Final[list[int]] = list(statuses)  # mutable-ok: answered in order, popped per batch
        self.batches: Final[list[Batch]] = []  # mutable-ok: the fake records each request it gets
        self.on_batch: Callable[[], None] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        calls: Final = json.loads(request.content)
        self.batches.append(Batch(headers=request.headers, url=str(request.url), calls=tuple(calls)))
        if self.on_batch is not None:
            self.on_batch()
        status: Final = self.statuses.pop(0) if self.statuses else 200
        if status == 0:
            raise httpx.ConnectError("connection refused", request=request)
        if status != 200:
            return httpx.Response(status, json={"code": "unavailable", "request_id": f"req_{len(self.batches)}"})
        rejected: Final = [
            {"index": index, "message": f"Call {call['litellm_call_id']} names no customer Meteroid knows"}
            for index, call in enumerate(calls)
            if call["metadata"].get("user_api_key_customer_org_alias") == "unknown"
        ]
        return httpx.Response(
            200, json={"calls": len(calls) - len(rejected), "events": 0, "ignored": 0, "rejected": rejected}
        )

    def calls(self) -> tuple[Any, ...]:
        return tuple(chain.from_iterable(batch.calls for batch in self.batches))

    def call_ids(self) -> tuple[str, ...]:
        return tuple(call["litellm_call_id"] for call in self.calls())


def _logger(
    handler: Callable[[httpx.Request], object],
    *,
    batch_size: int | None = None,
    flush_interval: float | None = None,
    customer_from: tuple[CustomerSource, ...] | None = None,
    access_check: str | None = None,
    access_timeout: float | None = None,
    access_fail_open: bool | None = None,
) -> MeteroidLogger:
    configured: Final = MeteroidInitParams(
        api_key="mtr_test",
        api_base="https://meteroid.test",
        batch_size=batch_size,
        flush_interval=flush_interval,
        customer_from=customer_from,
        access_check=access_check,
        access_timeout=access_timeout,
        access_fail_open=access_fail_open,
    )
    transport: Final = httpx.MockTransport(handler)
    client: Final = MeteroidClient(
        lambda: resolve_settings(configured),
        http_client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=transport)),
        sync_http_client=HTTPHandler(client=httpx.Client(transport=transport)),
    )
    return MeteroidLogger(
        params=configured, client=client, start_periodic_flush=False, register_at_exit=lambda _flush: None
    )


def _logged(
    call_id: str, customer: str = "acme", start_time: float | None = None, cache_hit: bool | None = None
) -> Mapping[str, object]:
    return {
        "litellm_params": {"acompletion": True},
        "standard_logging_object": {
            "litellm_call_id": call_id,
            "id": "chatcmpl-shared-by-the-provider",
            "model": "test-model",
            "custom_llm_provider": "openai",
            "prompt_tokens": 1200,
            "completion_tokens": 350,
            **({"startTime": start_time} if start_time is not None else {}),
            "endTime": 1795000000.25,
            "messages": [{"role": "user", "content": "SECRET PROMPT"}],
            "metadata": {
                "user_api_key_customer_org_alias": customer,
                "user_api_key_hash": "sk-hash",
                "usage_object": {
                    "prompt_tokens_details": {"cached_tokens": 200},
                    "completion_tokens_details": {"reasoning_tokens": 50},
                },
            },
            **({"cache_hit": cache_hit} if cache_hit is not None else {}),
        },
    }


async def _log(logger: MeteroidLogger, call_id: str, customer: str = "acme", start_time: float | None = None) -> None:
    await logger.async_log_success_event(_logged(call_id, customer, start_time), None, None, None)


def _queue(logger: MeteroidLogger, call_id: str) -> None:
    logger._enqueue(logger._usage_of(_logged(call_id), None))


def _customer_sources_by_call(batches: Iterable[Batch]) -> Iterator[tuple[str, str]]:
    for batch in batches:
        yield from ((call["litellm_call_id"], batch.headers["meteroid-customer-from"]) for call in batch.calls)


def _sent_call_ids(meteroid: Meteroid) -> list[str]:
    return [call["litellm_call_id"] for call in chain.from_iterable(batch.calls for batch in meteroid.batches)]


class _InlineExecutor:
    """Runs LiteLLM's sync success logging in the calling thread, so a test sees it done when the call returns."""

    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


def _proxy_meteroid_logger() -> MeteroidLogger:
    return next(callback for callback in litellm.callbacks if isinstance(callback, MeteroidLogger))


def _queued_call_count(logger: MeteroidLogger) -> int:
    return len(logger.sync_flusher.pending)


async def _settle(logger: MeteroidLogger) -> None:
    if logger._batch_flush_task is not None:
        await logger._batch_flush_task


@pytest.mark.parametrize(
    ("call_type", "response", "billed"),
    [
        ("aresponses", {"background": False}, True),
        ("aget_responses", {"background": False}, False),
        ("acancel_responses", {"background": False}, False),
        # Its create billed nothing, so a read outside the proxy's own tracking is the only bill.
        ("aget_responses", {"background": True}, True),
    ],
)
async def test_reading_a_stored_response_does_not_bill_its_tokens_again(
    call_type: str, response: Mapping[str, object], billed: bool
):
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=1)

    await logger.async_log_success_event({**_logged("the-call"), "call_type": call_type}, response, None, None)
    await _settle(logger)

    assert _sent_call_ids(meteroid) == (["the-call"] if billed else [])


async def test_a_proxied_call_sends_its_usage_and_no_content():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=1, customer_from=("customer_org_alias", "end_user"))
    usage: Final = Usage(
        prompt_tokens=600,
        completion_tokens=50,
        total_tokens=650,
        cache_creation_input_tokens=200,
        cache_read_input_tokens=300,
    )
    response: Final = ModelResponse(
        model="test-model",
        choices=[{"message": {"role": "assistant", "content": "SECRET ANSWER"}}],
        usage=usage,
    )

    await litellm.acompletion(
        model="anthropic/test-model",
        messages=[{"role": "user", "content": "SECRET PROMPT"}],
        mock_response=response,
        callbacks=[logger],
        metadata={"user_api_key_customer_org_alias": "acme"},
    )
    for _ in range(100):
        if meteroid.batches:
            break
        await asyncio.sleep(0.05)
    await _settle(logger)

    [batch] = meteroid.batches
    [call] = batch.calls
    assert call["metadata"]["user_api_key_customer_org_alias"] == "acme"
    assert call["metadata"]["usage_object"]["cache_read_input_tokens"] == 300
    assert call["metadata"]["usage_object"]["cache_creation_input_tokens"] == 200
    assert "SECRET" not in json.dumps([batch.calls for batch in meteroid.batches])
    assert batch.url == "https://meteroid.test/api/v2/events/litellm"
    assert batch.headers["authorization"] == "Bearer mtr_test"
    assert batch.headers["meteroid-customer-from"] == "customer_org_alias,end_user"
    assert batch.headers["meteroid-event-code"] == "llm_tokens"


async def test_a_call_litellm_answered_from_its_cache_is_not_sent():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid)

    await logger.async_log_success_event(_logged("cached", cache_hit=True), None, None, None)
    await _log(logger, "fresh")
    await logger.flush_queue()

    assert meteroid.call_ids() == ("fresh",)


async def test_calls_wait_for_a_full_batch_and_go_in_requests_of_the_batch_size():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=2)

    await _log(logger, "call-1")
    assert meteroid.batches == []
    await _log(logger, "call-2")
    await _log(logger, "call-3")
    await _settle(logger)
    await logger.flush_queue()

    assert [len(batch.calls) for batch in meteroid.batches] == [2, 1]
    assert logger.log_queue == []


async def test_calls_are_keyed_by_litellm_s_call_id_not_the_provider_response_id():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid)

    await _log(logger, "call-1")
    await _log(logger, "call-2")
    await logger.flush_queue()

    assert meteroid.call_ids() == ("call-1", "call-2")


async def test_calls_reusing_one_call_id_are_sent_with_their_own_start():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid)

    await _log(logger, "reused", start_time=1795000000.0)
    await _log(logger, "reused", start_time=1795000001.0)
    await logger.flush_queue()

    assert [call["startTime"] for call in meteroid.batches[0].calls] == [1795000000.0, 1795000001.0]


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503, 0])
async def test_a_batch_meteroid_cannot_take_now_is_sent_again(status: int):
    meteroid: Final = Meteroid(statuses=(status,))
    logger: Final = _logger(meteroid)

    await _log(logger, "call-1")
    await logger.flush_queue()
    assert len(logger.log_queue) == 1
    await logger.flush_queue()

    first, second = (batch.calls for batch in meteroid.batches)
    assert first == second
    assert logger.log_queue == []


async def test_a_batch_meteroid_refuses_is_dropped_not_retried():
    meteroid: Final = Meteroid(statuses=(422,))
    logger: Final = _logger(meteroid)

    await _log(logger, "call-1")
    await logger.flush_queue()
    await logger.flush_queue()

    assert len(meteroid.batches) == 1
    assert logger.log_queue == []


async def test_a_call_meteroid_rejects_is_logged_with_its_reason_and_never_holds_back_the_others(
    caplog: pytest.LogCaptureFixture,
):
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid)

    await _log(logger, "call-1")
    await _log(logger, "call-2", customer="unknown")
    with caplog.at_level("WARNING", logger="LiteLLM"):
        await logger.flush_queue()
    await logger.flush_queue()

    assert len(meteroid.batches) == 1
    assert logger.log_queue == []
    assert "Call call-2 names no customer Meteroid knows" in caplog.text


async def test_a_failure_part_way_resends_only_the_requests_not_taken():
    meteroid: Final = Meteroid(statuses=(200, 503))
    logger: Final = _logger(meteroid, batch_size=2)
    for call in ("call-1", "call-2", "call-3", "call-4", "call-5"):
        _queue(logger, call)

    await logger.flush_queue()
    await logger.flush_queue()

    assert meteroid.call_ids() == ("call-1", "call-2", "call-3", "call-4", "call-3", "call-4", "call-5")
    assert logger.log_queue == []


async def test_calls_waiting_to_be_resent_keep_the_customer_sources_they_were_logged_with(
    monkeypatch: pytest.MonkeyPatch,
):
    meteroid: Final = Meteroid(statuses=(503,))
    with time_machine.travel(1795000000.0, tick=False) as clock:
        logger: Final = _logger(meteroid)
        await _log(logger, "before-the-change")
        await logger.flush_queue()
        monkeypatch.setenv("METEROID_CUSTOMER_FROM", "end_user")
        clock.shift(SETTINGS_REFRESH_SECONDS + 1)
        await _log(logger, "after-the-change")
        await logger.flush_queue()

    sent: Final = dict(_customer_sources_by_call(meteroid.batches[1:]))
    assert sent == {"before-the-change": "customer_org_alias,team_id", "after-the-change": "end_user"}
    assert logger.log_queue == []


async def test_meteroid_refusing_calls_for_a_while_is_one_warning_not_a_traceback_per_flush(
    caplog: pytest.LogCaptureFixture,
):
    meteroid: Final = Meteroid(statuses=(403, 403, 403))
    logger: Final = _logger(meteroid)
    await _log(logger, "call-1")

    with caplog.at_level("WARNING", logger="LiteLLM"):
        for _ in range(4):
            await logger.flush_queue()

    warnings: Final = [record.getMessage() for record in caplog.records]
    assert [message for message in warnings if "not taking calls now" in message] == [warnings[0]], warnings
    assert warnings[-1] == "Meteroid: taking calls again"
    assert all(record.exc_info is None for record in caplog.records)
    assert meteroid.call_ids() == ("call-1",) * 4


async def test_the_queue_drops_its_oldest_calls_beyond_its_cap():
    logger: Final = _logger(Meteroid(), batch_size=100)
    logger.max_queue_size = 2

    for call in ("call-1", "call-2", "call-3"):
        await _log(logger, call)

    assert [call.usage["litellm_call_id"] for call in logger.log_queue] == ["call-2", "call-3"]


async def test_a_queue_overflowing_during_a_flush_never_loses_the_batch_in_flight():
    meteroid: Final = Meteroid(statuses=(503,))
    logger: Final = _logger(meteroid, batch_size=100)
    logger.max_queue_size = 2
    await _log(logger, "call-1")
    arrivals: Final = iter(("call-2", "call-3", "call-4"))

    def three_calls_arrive_while_the_batch_is_out() -> None:
        meteroid.on_batch = None
        for call in arrivals:
            _queue(logger, call)

    meteroid.on_batch = three_calls_arrive_while_the_batch_is_out
    await logger.flush_queue()
    await logger.flush_queue()

    assert [call["litellm_call_id"] for call in meteroid.batches[-1].calls] == ["call-1", "call-4"]
    assert logger.log_queue == []


async def test_a_call_arriving_during_a_successful_flush_is_kept_for_the_next():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=100)
    await _log(logger, "call-1")
    meteroid.on_batch = lambda: _queue(logger, "call-2")

    await logger.flush_queue()

    assert [call.usage["litellm_call_id"] for call in logger.log_queue] == ["call-2"]


async def test_a_graceful_proxy_shutdown_sends_the_calls_of_the_last_flush_window():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=100, flush_interval=3600)
    await _log(logger, "call-1")
    await _log(logger, "call-2")

    await close_proxy_callbacks((logger,))

    assert [call["litellm_call_id"] for call in meteroid.batches[-1].calls] == ["call-1", "call-2"]
    assert logger.log_queue == []


def _sync_logged(call_id: str) -> Mapping[str, object]:
    return {**_logged(call_id), "litellm_params": {}}


def test_a_synchronous_sdk_call_returns_without_waiting_on_meteroid():
    returned: Final = threading.Event()
    release: Final = threading.Event()
    seen_after_return: Final[list[bool]] = []  # mutable-ok: the slow fake records what it saw

    def slow_meteroid(request: httpx.Request) -> httpx.Response:
        release.wait(timeout=10)
        seen_after_return.append(returned.is_set())
        return Meteroid()(request)

    logger: Final = _logger(slow_meteroid, batch_size=1)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    returned.set()
    release.set()
    logger.sync_flusher.drain()

    assert seen_after_return == [True]


def test_synchronous_calls_are_sent_in_batches_from_the_background():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=2, flush_interval=3600)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    logger.log_success_event(_sync_logged("call-2"), None, None, None)
    logger.log_success_event(_sync_logged("call-3"), None, None, None)
    logger.sync_flusher.drain()

    assert [len(batch.calls) for batch in meteroid.batches] == [2, 1]
    assert meteroid.call_ids() == ("call-1", "call-2", "call-3")


def test_synchronous_calls_logged_with_other_customer_sources_go_in_their_own_requests():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=2, flush_interval=3600)
    by_team: Final = QueuedCall({"litellm_call_id": "by-team", "metadata": {}}, ("team_id",))
    by_end_user: Final = QueuedCall({"litellm_call_id": "by-end-user", "metadata": {}}, ("end_user",))

    logger.sync_flusher.put((by_team, by_end_user))
    logger.sync_flusher.drain()

    sent: Final = dict(_customer_sources_by_call(meteroid.batches))
    assert sent == {"by-team": "team_id", "by-end-user": "end_user"}


def test_a_synchronous_sdk_call_sends_the_user_it_names():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=1, flush_interval=3600, customer_from=("end_user",))

    litellm.completion(
        model="openai/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        mock_response="Hi",
        user="acme",
        callbacks=[logger],
    )
    for _ in range(100):
        if meteroid.batches:
            break
        time.sleep(0.05)
    logger.sync_flusher.drain()

    assert [call["model_parameters"]["user"] for call in meteroid.calls()] == ["acme"]
    assert meteroid.batches[0].headers["meteroid-customer-from"] == "end_user"


def test_a_no_log_call_is_still_billed():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid, batch_size=1, flush_interval=3600, customer_from=("end_user",))

    litellm.completion(
        model="openai/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        mock_response="Hi",
        user="acme",
        callbacks=[logger],
        **{"no-log": True},
    )
    for _ in range(100):
        if meteroid.batches:
            break
        time.sleep(0.05)
    logger.sync_flusher.drain()

    assert [call["model_parameters"]["user"] for call in meteroid.calls()] == ["acme"]


@pytest.fixture
def empty_callback_lists(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from litellm.litellm_core_utils import litellm_logging

    for name in (
        "callbacks",
        "input_callback",
        "success_callback",
        "_async_success_callback",
        "failure_callback",
        "_async_failure_callback",
    ):
        monkeypatch.setattr(litellm, name, [])
    built: Final[list[object]] = []  # mutable-ok: LiteLLM's callback factory appends the loggers it builds
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", built)
    yield
    for logger in built:
        if isinstance(logger, MeteroidLogger):
            GLOBAL_LOGGING_WORKER.forget_exit_flush(logger.flush_at_exit)
            logger.sync_flusher.pending.clear()
            logger.sync_flusher.drain()


@pytest.mark.usefixtures("empty_callback_lists")
async def test_registered_proxy_wide_for_logging_it_also_refuses_calls():
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    wallet: Final = Wallet()
    wallet.exhausted = True
    logger: Final = _gated(wallet)
    register_custom_logger_for_event("meteroid", logger, "success")
    register_custom_logger_for_event("meteroid", logger, "success")
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    data: Final[dict[str, object]] = {"model": "test-model", "messages": []}  # mutable-ok: the hook's body

    refusal: Final = await _refusal_of(proxy_logging.pre_call_hook(UserAPIKeyAuth(team_id="acme"), data, "acompletion"))

    assert refusal == (422, "Meteroid: the credit of acme is used up")
    assert len(wallet.requests) == 1, "registered twice, the call is checked once"


@pytest.mark.usefixtures("empty_callback_lists")
def test_a_request_naming_the_callback_does_not_make_it_check_calls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("METEROID_API_KEY", "test-key")
    monkeypatch.setenv("METEROID_API_BASE", "http://127.0.0.1:9")
    monkeypatch.setenv("METEROID_ACCESS_CHECK", "balance")

    litellm.completion(
        model="openai/test-model",
        messages=[{"role": "user", "content": "Hello"}],
        mock_response="Hi",
        success_callback=["meteroid"],
    )

    assert not [callback for callback in litellm.callbacks if isinstance(callback, MeteroidLogger)]


def _queue_calls_until_the_test_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METEROID_API_KEY", "test-key")
    monkeypatch.setenv("METEROID_API_BASE", "http://127.0.0.1:9")
    monkeypatch.setenv("METEROID_FLUSH_INTERVAL", "3600")
    monkeypatch.setattr("litellm.utils.executor", _InlineExecutor())


def _call() -> None:
    litellm.completion(model="openai/test-model", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi")


@pytest.mark.usefixtures("empty_callback_lists")
def test_removed_from_the_admin_ui_after_a_call_it_is_no_callback_anymore(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.proxy_server import ProxyConfig

    _queue_calls_until_the_test_ends(monkeypatch)
    proxy_config: Final = ProxyConfig()
    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": ["meteroid"]}})
    _call()
    logger: Final = _proxy_meteroid_logger()

    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": []}})
    _call()

    assert _queued_call_count(logger) == 1, "only the call before the removal is billed"
    assert not [
        callback
        for callback in (*litellm.logging_callback_manager.get_all_callbacks(), *litellm.input_callback)
        if isinstance(callback, MeteroidLogger)
    ]


@pytest.mark.usefixtures("empty_callback_lists")
def test_removed_from_the_admin_ui_it_still_runs_when_the_config_file_sets_it(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.utils import add_configured_callback_to_specific_event

    _queue_calls_until_the_test_ends(monkeypatch)
    add_configured_callback_to_specific_event("meteroid", "success")
    proxy_config: Final = ProxyConfig()
    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": ["meteroid"]}})
    _call()
    logger: Final = _proxy_meteroid_logger()

    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": []}})
    _call()

    assert _queued_call_count(logger) == 2, "the config file still bills the call after the removal"
    assert [callback for callback in litellm._async_success_callback if isinstance(callback, MeteroidLogger)]


def test_a_full_synchronous_batch_goes_out_without_waiting_for_the_flush_interval():
    meteroid: Final = Meteroid()
    sent: Final = threading.Event()
    meteroid.on_batch = sent.set
    logger: Final = _logger(meteroid, batch_size=2, flush_interval=3600)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    logger.log_success_event(_sync_logged("call-2"), None, None, None)

    assert sent.wait(timeout=10), "a full batch waited for the hour-long interval"
    logger.sync_flusher.drain()


def test_an_async_call_seen_by_the_synchronous_hook_is_not_sent_twice():
    meteroid: Final = Meteroid()
    logger: Final = _logger(meteroid)

    logger.log_success_event(_logged("call-1"), None, None, None)
    logger.flush_at_exit()

    assert meteroid.batches == []


def test_a_synchronous_batch_meteroid_cannot_take_is_kept_and_sent_at_exit():
    meteroid: Final = Meteroid(statuses=(503,))
    logger: Final = _logger(meteroid, batch_size=1, flush_interval=3600)
    first_attempt: Final = threading.Event()
    meteroid.on_batch = first_attempt.set

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    first_attempt.wait(timeout=10)
    logger.flush_at_exit()

    first, second = (batch.calls for batch in meteroid.batches)
    assert first == second
    assert logger.sync_flusher.pending == deque()


def test_the_meteroid_callback_string_builds_one_meteroid_logger(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("METEROID_API_KEY", "mtr_from_env")

    first: Final = build_custom_logger_compatible_class("meteroid", internal_usage_cache=None, llm_router=None)
    second: Final = build_custom_logger_compatible_class("meteroid", internal_usage_cache=None, llm_router=None)

    assert isinstance(first, MeteroidLogger)
    assert second is first
    assert first.settings.api_key == "mtr_from_env"


def test_the_meteroid_callback_refuses_to_start_without_an_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("METEROID_API_KEY", raising=False)

    with pytest.raises(ValueError, match="METEROID_API_KEY"):
        MeteroidLogger()


@pytest.mark.usefixtures("empty_callback_lists")
@pytest.mark.parametrize(
    ("api_key", "access_check", "reason"),
    [(None, "balance", "METEROID_API_KEY"), ("mtr_from_env", "balanse", "METEROID_ACCESS_CHECK=balanse")],
)
def test_wrong_meteroid_settings_stop_the_proxy_at_startup_instead_of_serving_unchecked_calls(
    monkeypatch: pytest.MonkeyPatch, api_key: str | None, access_check: str, reason: str
):
    if api_key is None:
        monkeypatch.delenv("METEROID_API_KEY", raising=False)
    else:
        monkeypatch.setenv("METEROID_API_KEY", api_key)
    monkeypatch.setenv("METEROID_ACCESS_CHECK", access_check)

    with pytest.raises(CallbackSettingsError, match=reason):
        init_custom_logger_compatible_class_at_startup("meteroid", internal_usage_cache=None, llm_router=None)


@pytest.mark.usefixtures("empty_callback_lists")
@pytest.mark.parametrize(
    ("meteroid_params", "reason"),
    [
        ({"batch_size": "many"}, "batch_size: Input should be a valid integer"),
        ({"acces_check": "balance"}, "acces_check: Extra inputs are not permitted"),
        ("balance", "meteroid_params, value: Input should be a valid dictionary"),
    ],
)
def test_wrong_meteroid_params_stop_the_proxy_at_startup(
    monkeypatch: pytest.MonkeyPatch, meteroid_params: object, reason: str
):
    monkeypatch.setenv("METEROID_API_KEY", "mtr_from_env")
    monkeypatch.setattr(litellm, "meteroid_params", meteroid_params)

    with pytest.raises(CallbackSettingsError, match=reason):
        init_custom_logger_compatible_class_at_startup("meteroid", internal_usage_cache=None, llm_router=None)


def test_a_misspelled_meteroid_param_is_named_without_its_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "meteroid_params", {"api_kye": "mtr_secret_value"})

    with pytest.raises(CallbackSettingsError) as refused:
        configured_params()

    # The whole traceback, as the startup log prints it with the pydantic error it was raised from.
    logged: Final = "".join(traceback.format_exception(refused.value))
    assert "api_kye" in logged
    assert "mtr_secret" not in logged


def test_meteroid_params_built_in_code_do_not_show_a_misspelled_value():
    with pytest.raises(ValidationError) as refused:
        MeteroidInitParams.model_validate({"api_kye": "mtr_secret_value"})

    assert "mtr_secret" not in str(refused.value)


@pytest.mark.parametrize(
    ("header", "key_disabled", "skipped"),
    [("meteroid", None, False), ("langfuse, meteroid", None, False), (None, ["meteroid"], True)],
)
def test_a_caller_cannot_turn_billing_off_with_a_header_but_the_key_can(
    monkeypatch: pytest.MonkeyPatch, header: str | None, key_disabled: list[str] | None, skipped: bool
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "allow_dynamic_callback_disabling", True)
    headers: Final = {} if header is None else {X_LITELLM_DISABLE_CALLBACKS: header}
    params: Final = StandardCallbackDynamicParams()
    if key_disabled is not None:
        params["litellm_disabled_callbacks"] = key_disabled

    assert (
        callback_disabled_dynamically(_logger(Meteroid()), {"proxy_server_request": {"headers": headers}}, params)
        is skipped
    )


class Wallet:
    """Meteroid's wallet check, answering ``status`` (a problem+json of ``code``) or ``allowed`` (or ``body`` as given)."""

    def __init__(
        self, status: int = 200, code: str = "not_found", delay: float = 0.0, body: Mapping[str, object] | None = None
    ) -> None:
        self.status = status
        self.body = body
        self.code = code
        self.delay = delay
        self.exhausted = False
        self.requests: Final[list[httpx.Request]] = []  # mutable-ok: the fake records each request it gets

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 200:
            return httpx.Response(
                self.status, json={"code": self.code}, headers={"content-type": "application/problem+json"}
            )
        return httpx.Response(200, json=self.body if self.body is not None else {"allowed": not self.exhausted})


def _gated(wallet: Wallet, access_timeout: float | None = None, access_fail_open: bool | None = None) -> MeteroidLogger:
    return _logger(wallet, access_check="balance:EUR", access_timeout=access_timeout, access_fail_open=access_fail_open)


async def _refusal_of(call: Coroutine[object, object, object]) -> tuple[int, str]:
    """The status and message a refused call gets, from a budget refusal or any other."""
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await call
    error: Final = refused.value
    if isinstance(error, ProxyException):
        return int(error.code), error.message
    return error.status_code, error.detail


async def _call_for(
    logger: MeteroidLogger, customer: str = "acme", cache: DualCache | None = None
) -> dict[str, object] | None:  # mutable-ok: the pre-call hook hands back the request body as a dict
    data: Final = {"model": "test-model", "messages": []}
    return await logger.async_pre_call_hook(UserAPIKeyAuth(team_id=customer), cache or DualCache(), data, "acompletion")


@pytest.mark.parametrize("call_type", ["acancel_batch", "afile_delete", "afile_list", "aretrieve_batch"])
async def test_a_customer_out_of_credit_can_still_manage_batches_and_files(call_type: str):
    wallet: Final = Wallet()
    wallet.exhausted = True
    logger: Final = _gated(wallet)
    data: Final[dict[str, object]] = {"batch_id": "batch_1"}  # mutable-ok: the hook's body

    assert await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, call_type)

    assert wallet.requests == []


async def test_a_customer_out_of_credit_cannot_start_a_batch():
    wallet: Final = Wallet()
    wallet.exhausted = True
    logger: Final = _gated(wallet)
    data: Final[dict[str, object]] = {"input_file_id": "file_1"}  # mutable-ok: the hook's body

    refusal: Final = await _refusal_of(
        logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, "acreate_batch")
    )

    assert refusal == (422, "Meteroid: the credit of acme is used up")


async def test_a_callers_user_does_not_choose_the_customer_by_default():
    wallet: Final = Wallet()
    logger: Final = _gated(wallet)
    data: Final = {"model": "test-model", "user": "someone-else", "messages": []}

    assert await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, "acompletion")

    assert [request.url.path for request in wallet.requests] == ["/api/v2/customers/acme/wallets/check"]


async def test_customer_metadata_in_the_request_body_does_not_choose_the_customer():
    wallet: Final = Wallet()
    logger: Final = _gated(wallet)
    data: Final = {
        "model": "test-model",
        "messages": [],
        "litellm_metadata": {"user_api_key_customer_org_alias": "funded-customer"},
        "metadata": {"user_api_key_team_id": "funded-customer"},
    }

    assert await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, "acompletion")

    assert [request.url.path for request in wallet.requests] == ["/api/v2/customers/acme/wallets/check"]


async def test_a_customer_with_credit_goes_through_after_one_wallet_check():
    wallet: Final = Wallet()
    logger: Final = _gated(wallet)

    assert await _call_for(logger) is not None

    assert [str(request.url) for request in wallet.requests] == [
        "https://meteroid.test/api/v2/customers/acme/wallets/check?currency=EUR"
    ]


@pytest.mark.parametrize(("exhausted", "admitted"), [(False, 60), (True, 0)])
async def test_a_burst_of_a_customers_calls_shares_one_wallet_check(exhausted: bool, admitted: int):
    wallet: Final = Wallet(delay=0.05)
    wallet.exhausted = exhausted
    logger: Final = _gated(wallet)
    cache: Final = DualCache()

    outcomes: Final = await asyncio.gather(*(_call_for(logger, cache=cache) for _ in range(60)), return_exceptions=True)

    assert len(wallet.requests) == 1
    assert sum(1 for outcome in outcomes if isinstance(outcome, dict)) == admitted


async def test_a_caller_that_goes_away_does_not_cancel_the_check_others_wait_on():
    wallet: Final = Wallet(delay=0.05)
    logger: Final = _gated(wallet)
    cache: Final = DualCache()
    leaving: Final = asyncio.ensure_future(_call_for(logger, cache=cache))
    staying: Final = asyncio.ensure_future(_call_for(logger, cache=cache))
    await asyncio.sleep(0)

    leaving.cancel()

    assert await staying is not None
    assert len(wallet.requests) == 1


async def test_the_wallet_check_names_the_customer_by_its_alias_as_sent():
    wallet: Final = Wallet()

    await _call_for(_gated(wallet), customer="team/a b")

    assert [request.url.raw_path for request in wallet.requests] == [
        b"/api/v2/customers/team%2Fa%20b/wallets/check?currency=EUR"
    ]


async def test_an_exhausted_wallet_is_refused_once_the_cached_answer_expires():
    wallet: Final = Wallet()
    logger: Final = _gated(wallet)
    cache: Final = DualCache()

    with time_machine.travel(1795000000, tick=False) as clock:
        await _call_for(logger, cache=cache)
        wallet.exhausted = True
        await _call_for(logger, cache=cache)
        assert len(wallet.requests) == 1
        clock.shift(2)
        refusal: Final = await _refusal_of(_call_for(logger, cache=cache))

    assert refusal == (422, "Meteroid: the credit of acme is used up")


async def test_used_up_credit_follows_the_proxys_budget_status(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 429)
    wallet: Final = Wallet()
    wallet.exhausted = True

    assert await _refusal_of(_call_for(_gated(wallet))) == (429, "Meteroid: the credit of acme is used up")


async def test_meteroid_unable_to_answer_refuses_the_call_by_default():
    logger: Final = _gated(Wallet(status=500))

    assert await _refusal_of(_call_for(logger)) == (503, "Meteroid: the access of acme could not be checked")


async def test_a_call_naming_no_customer_is_refused_when_calls_are_checked():
    wallet: Final = Wallet()
    logger: Final = _gated(wallet, access_fail_open=True)
    data: Final = {"model": "test-model", "messages": []}

    refusal: Final = await _refusal_of(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion"))

    assert refusal == (403, "Meteroid: the call names no customer, looked at customer_org_alias, team_id")
    assert wallet.requests == []


async def test_an_unknown_customer_is_refused_even_when_failing_open():
    logger: Final = _gated(Wallet(status=404), access_fail_open=True)

    assert await _refusal_of(_call_for(logger)) == (403, "Meteroid: no customer acme")


@pytest.mark.parametrize(
    "wallet",
    [Wallet(status=403, code="feature_not_available"), Wallet(status=500), Wallet(delay=5.0)],
    ids=["the wallet check not available", "server error", "timeout"],
)
async def test_meteroid_unable_to_answer_lets_the_call_through_when_failing_open(wallet: Wallet):
    logger: Final = _gated(wallet, access_timeout=0.05, access_fail_open=True)

    assert await _call_for(logger) is not None


@pytest.mark.parametrize(
    "wallet",
    [
        Wallet(status=403, code="feature_not_available"),
        Wallet(status=500),
        Wallet(delay=5.0),
        Wallet(body={"has_access": True}),
    ],
    ids=["the wallet check not available", "server error", "timeout", "an answer without allowed"],
)
async def test_meteroid_unable_to_answer_refuses_the_call_when_failing_closed(wallet: Wallet):
    logger: Final = _gated(wallet, access_timeout=0.05, access_fail_open=False)

    assert await _refusal_of(_call_for(logger)) == (503, "Meteroid: the access of acme could not be checked")


async def test_with_the_access_check_off_nothing_is_checked():
    wallet: Final = Wallet()
    logger: Final = _logger(wallet)

    assert await _call_for(logger) is not None
    assert wallet.requests == []


async def test_balance_alone_checks_the_customers_own_currency():
    wallet: Final = Wallet()

    await _call_for(_logger(wallet, access_check="balance"))

    assert [str(request.url) for request in wallet.requests] == [
        "https://meteroid.test/api/v2/customers/acme/wallets/check"
    ]


class Entitlement:
    """Meteroid's entitlement check, answering ``body`` (or ``status`` as problem+json)."""

    def __init__(self, body: Mapping[str, object] | None = None, status: int = 200) -> None:
        self.body = {"allowed": True, "near_limit": False, **(body or {})}
        self.status = status
        self.requests: Final[list[httpx.Request]] = []  # mutable-ok: the fake records each request it gets

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(
                self.status, content=b'{"code":"not_found"}', headers={"content-type": "application/problem+json"}
            )
        return httpx.Response(200, json=self.body)


def _limited(entitlement: Entitlement, access_fail_open: bool | None = None) -> MeteroidLogger:
    return _logger(entitlement, access_check="feature:llm_access", access_fail_open=access_fail_open)


async def _sized_call_for(
    logger: MeteroidLogger, cache: DualCache | None = None
) -> dict[str, object] | None:  # mutable-ok: the pre-call hook hands back the request body as a dict
    data: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello there"}],
        "max_tokens": 100,
    }
    return await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), cache or DualCache(), data, "acompletion")


async def test_a_feature_check_asks_whether_the_customer_is_still_within_the_limit():
    entitlement: Final = Entitlement()

    assert await _sized_call_for(_limited(entitlement)) is not None

    (request,) = entitlement.requests
    assert request.url.path == "/api/v2/customers/acme/entitlements/llm_access/check"
    assert "requested" not in request.url.params


@pytest.mark.parametrize(
    ("body", "status", "detail"),
    [
        ({"reason": "credit_exhausted", "reason_type": "denied"}, 422, "Meteroid: the credit of acme is used up"),
        (
            {"reason": "limit_reached", "reason_type": "denied"},
            422,
            "Meteroid: acme reached the limit of llm_access on its plan",
        ),
        ({"reason": "not_entitled", "reason_type": "denied"}, 403, "Meteroid: llm_access is not on the plan of acme"),
        ({"reason": "not_subscribed", "reason_type": "denied"}, 403, "Meteroid: llm_access is not on the plan of acme"),
        (
            {"reason": "a_reason_added_later", "reason_type": "denied"},
            403,
            "Meteroid: llm_access is not on the plan of acme",
        ),
    ],
    ids=["out of credit", "limit reached", "not on the plan", "not subscribed", "a new reason"],
)
async def test_a_feature_refusal_says_why(body: Mapping[str, object], status: int, detail: str):
    logger: Final = _limited(Entitlement({"allowed": False, **body}))

    assert await _refusal_of(_sized_call_for(logger)) == (status, detail)


async def test_a_reached_limit_says_when_it_resets():
    logger: Final = _limited(
        Entitlement(
            {"allowed": False, "reason": "limit_reached", "reason_type": "denied", "retry_at": "2026-12-01T00:00:00Z"}
        )
    )

    assert await _refusal_of(_sized_call_for(logger)) == (
        422,
        "Meteroid: acme reached the limit of llm_access on its plan until 2026-12-01",
    )


async def test_an_unknown_customer_or_feature_is_refused():
    assert await _refusal_of(_sized_call_for(_limited(Entitlement(status=404)))) == (
        403,
        "Meteroid: no customer acme, or no feature llm_access",
    )


@pytest.mark.parametrize("reason_type", ["unavailable", "misconfigured"])
async def test_a_feature_check_meteroid_cannot_decide_follows_fail_open(reason_type: str):
    undecided: Final = {"allowed": False, "reason": "usage_unavailable", "reason_type": reason_type}

    assert await _sized_call_for(_limited(Entitlement(undecided), access_fail_open=True)) is not None
    with pytest.raises(HTTPException):
        await _sized_call_for(_limited(Entitlement(undecided)))


async def test_an_allowing_answer_near_the_limit_is_asked_again_every_call():
    entitlement: Final = Entitlement({"near_limit": True})
    logger: Final = _limited(entitlement)
    cache: Final = DualCache()

    await _sized_call_for(logger, cache)
    await _sized_call_for(logger, cache)

    assert len(entitlement.requests) == 2


async def test_an_allowing_answer_far_from_the_limit_is_reused_for_a_second():
    entitlement: Final = Entitlement()
    logger: Final = _limited(entitlement)
    cache: Final = DualCache()

    await _sized_call_for(logger, cache)
    await _sized_call_for(logger, cache)

    assert len(entitlement.requests) == 1
