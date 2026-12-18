import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Coroutine

import httpx
import pytest
import time_machine
from fastapi import HTTPException

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.meteroid import MeteroidLogger
from litellm.integrations.meteroid.client import MeteroidClient
from litellm.litellm_core_utils.litellm_logging import build_custom_logger_compatible_class
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.proxy._types import ProxyException
from litellm.integrations.meteroid.settings import resolve_settings
from litellm.types.integrations.meteroid import MeteroidInitParams
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import register_custom_logger_for_event

ACME_CALL_CLASSES = ("input", "output", "cache_read", "reasoning")


class Meteroid:
    """Meteroid's ingest endpoint: answers each batch with the next of ``statuses``, then 200."""

    def __init__(self, statuses: tuple[int, ...] = ()) -> None:
        self.statuses = list(statuses)
        self.batches: list[dict] = []
        self.on_batch: Callable[[], None] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.batches.append({"headers": dict(request.headers), "url": str(request.url), **body})
        if self.on_batch is not None:
            self.on_batch()
        status = self.statuses.pop(0) if self.statuses else 200
        if status == 0:
            raise httpx.ConnectError("connection refused", request=request)
        if status != 200:
            return httpx.Response(status, json={"code": "unavailable"})
        rejected = [
            {"event_id": event["event_id"], "message": "Unknown customer"}
            for event in body["events"]
            if event["customer"] == "unknown"
        ]
        return httpx.Response(200, json={"accepted": len(body["events"]) - len(rejected), "rejected": rejected})

    def event_ids(self) -> list[str]:
        return [event["event_id"] for batch in self.batches for event in batch["events"]]


def _logger(handler: Callable[[httpx.Request], object], **params: object) -> MeteroidLogger:
    configured = MeteroidInitParams(api_key="mtr_test", api_base="https://meteroid.test", **params)
    transport = httpx.MockTransport(handler)
    client = MeteroidClient(
        lambda: resolve_settings(configured),
        http_client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=transport)),
        sync_http_client=HTTPHandler(client=httpx.Client(transport=transport)),
    )
    return MeteroidLogger(params=configured, client=client, start_periodic_flush=False)


def _logged(call_id: str, customer: str = "acme", start_time: float | None = None) -> dict:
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
        },
    }


async def _log(logger: MeteroidLogger, call_id: str, customer: str = "acme", start_time: float | None = None) -> None:
    await logger.async_log_success_event(_logged(call_id, customer, start_time), None, None, None)


def _queue(logger: MeteroidLogger, call_id: str) -> None:
    logger._enqueue(logger._events_of(_logged(call_id)))


async def _settle(logger: MeteroidLogger) -> None:
    if logger._batch_flush_task is not None:
        await logger._batch_flush_task


async def test_a_proxied_call_is_billed_with_its_token_classes_and_no_content():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=4)
    usage = Usage(
        prompt_tokens=600,
        completion_tokens=50,
        total_tokens=650,
        cache_creation_input_tokens=200,
        cache_read_input_tokens=300,
    )
    response = ModelResponse(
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

    events = meteroid.batches[0]["events"]
    assert {event["properties"]["token_class"]: event["properties"]["tokens"] for event in events} == {
        "input": "100",
        "output": "50",
        "cache_read": "300",
        "cache_write": "200",
    }
    assert {event["customer"] for event in events} == {"acme"}
    assert len({event["properties"]["request_id"] for event in events}) == 1
    assert "SECRET" not in json.dumps(meteroid.batches)
    assert meteroid.batches[0]["headers"]["authorization"] == "Bearer mtr_test"
    assert meteroid.batches[0]["url"] == "https://meteroid.test/api/v2/events/ingest"


async def test_events_wait_for_a_full_batch_and_go_in_requests_of_the_batch_size():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=10)

    await _log(logger, "call-1")
    await _log(logger, "call-2")
    assert meteroid.batches == []
    await _log(logger, "call-3")
    await _settle(logger)

    assert [len(batch["events"]) for batch in meteroid.batches] == [10, 2]
    assert logger.log_queue == []


async def test_events_are_keyed_by_litellm_s_call_id_not_the_provider_response_id():
    meteroid = Meteroid()
    logger = _logger(meteroid)

    await _log(logger, "call-1")
    await _log(logger, "call-2")
    await logger.flush_queue()

    assert meteroid.event_ids() == [f"{call}:{cls}" for call in ("call-1", "call-2") for cls in ACME_CALL_CLASSES]


async def test_calls_reusing_one_call_id_are_each_billed():
    meteroid = Meteroid()
    logger = _logger(meteroid)

    await _log(logger, "reused", start_time=1795000000.0)
    await _log(logger, "reused", start_time=1795000001.0)
    await logger.flush_queue()

    assert meteroid.event_ids() == [
        f"reused:{start}:{c}" for start in (1795000000000000, 1795000001000000) for c in ACME_CALL_CLASSES
    ]


async def test_events_over_a_day_old_are_sent_with_backfilling_allowed():
    meteroid = Meteroid()
    logger = _logger(meteroid)

    with time_machine.travel(1795000000.25 + 3600, tick=False):
        await _log(logger, "fresh")
        await logger.flush_queue()
    with time_machine.travel(1795000000.25 + 2 * 86400, tick=False):
        await _log(logger, "stale")
        await logger.flush_queue()

    assert [batch["allow_backfilling"] for batch in meteroid.batches] == [False, True]
    assert all(batch["allow_partial_failures"] for batch in meteroid.batches)


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503, 0])
async def test_a_batch_meteroid_cannot_take_now_is_sent_again_with_the_same_ids(status: int):
    meteroid = Meteroid(statuses=(status,))
    logger = _logger(meteroid)

    await _log(logger, "call-1")
    await logger.flush_queue()
    assert len(logger.log_queue) == 4
    await logger.flush_queue()

    first, second = (tuple(event["event_id"] for event in batch["events"]) for batch in meteroid.batches)
    assert first == second
    assert logger.log_queue == []


async def test_a_batch_meteroid_refuses_is_dropped_not_retried():
    meteroid = Meteroid(statuses=(422,))
    logger = _logger(meteroid)

    await _log(logger, "call-1")
    await logger.flush_queue()
    await logger.flush_queue()

    assert len(meteroid.batches) == 1
    assert logger.log_queue == []


async def test_events_rejected_one_by_one_never_hold_back_the_others():
    meteroid = Meteroid()
    logger = _logger(meteroid)

    await _log(logger, "call-1")
    await _log(logger, "call-2", customer="unknown")
    await logger.flush_queue()
    await logger.flush_queue()

    assert len(meteroid.batches) == 1
    assert logger.log_queue == []


async def test_a_failure_part_way_resends_only_the_requests_not_taken():
    meteroid = Meteroid(statuses=(200, 503))
    logger = _logger(meteroid, batch_size=4)
    for call in ("call-1", "call-2", "call-3"):
        _queue(logger, call)

    await logger.flush_queue()
    await logger.flush_queue()

    assert meteroid.event_ids() == [
        f"{call}:{c}" for call in ("call-1", "call-2", "call-2", "call-3") for c in ACME_CALL_CLASSES
    ]
    assert logger.log_queue == []


async def test_the_queue_drops_its_oldest_events_beyond_its_cap():
    logger = _logger(Meteroid(), batch_size=100)
    logger.max_queue_size = 6

    await _log(logger, "call-1")
    await _log(logger, "call-2")

    assert [event["event_id"] for event in logger.log_queue] == [
        "call-1:cache_read",
        "call-1:reasoning",
        *(f"call-2:{c}" for c in ACME_CALL_CLASSES),
    ]


async def test_a_queue_overflowing_during_a_flush_never_loses_the_batch_in_flight():
    meteroid = Meteroid(statuses=(503,))
    logger = _logger(meteroid, batch_size=100)
    logger.max_queue_size = 8
    await _log(logger, "call-1")
    arrivals = iter(("call-2", "call-3", "call-4"))

    def three_calls_arrive_while_the_batch_is_out() -> None:
        meteroid.on_batch = None
        for call in arrivals:
            _queue(logger, call)

    meteroid.on_batch = three_calls_arrive_while_the_batch_is_out
    await logger.flush_queue()
    await logger.flush_queue()

    sent_last = [event["event_id"] for event in meteroid.batches[-1]["events"]]
    assert sent_last[:4] == [f"call-1:{c}" for c in ACME_CALL_CLASSES]
    assert {event_id.split(":")[0] for event_id in sent_last} == {"call-1", "call-4"}
    assert logger.log_queue == []


async def test_an_event_arriving_during_a_successful_flush_is_kept_for_the_next():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=100)
    await _log(logger, "call-1")
    meteroid.on_batch = lambda: _queue(logger, "call-2")

    await logger.flush_queue()

    assert [event["event_id"] for event in logger.log_queue] == [f"call-2:{c}" for c in ACME_CALL_CLASSES]


def _sync_logged(call_id: str) -> dict:
    return {**_logged(call_id), "litellm_params": {}}


def test_a_synchronous_sdk_call_returns_without_waiting_on_meteroid():
    returned = threading.Event()
    release = threading.Event()
    seen_after_return: list[bool] = []

    def slow_meteroid(request: httpx.Request) -> httpx.Response:
        release.wait(timeout=10)
        seen_after_return.append(returned.is_set())
        return Meteroid()(request)

    logger = _logger(slow_meteroid, batch_size=4)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    returned.set()
    release.set()
    logger.sync_flusher.drain()

    assert seen_after_return == [True]


def test_synchronous_calls_are_sent_in_batches_from_the_background():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=8, flush_interval=3600)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    logger.log_success_event(_sync_logged("call-2"), None, None, None)
    logger.log_success_event(_sync_logged("call-3"), None, None, None)
    logger.sync_flusher.drain()

    assert [len(batch["events"]) for batch in meteroid.batches] == [8, 4]
    assert meteroid.event_ids() == [f"{call}:{c}" for call in ("call-1", "call-2", "call-3") for c in ACME_CALL_CLASSES]


def test_a_synchronous_sdk_call_is_billed_to_the_user_it_names_when_end_user_is_a_source():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=2, flush_interval=3600, customer_from=("end_user",))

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

    assert {event["customer"] for batch in meteroid.batches for event in batch["events"]} == {"acme"}


def test_a_no_log_call_is_still_billed():
    meteroid = Meteroid()
    logger = _logger(meteroid, batch_size=2, flush_interval=3600, customer_from=("end_user",))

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

    assert {event["customer"] for batch in meteroid.batches for event in batch["events"]} == {"acme"}


@pytest.fixture
def empty_callback_lists(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])


@pytest.mark.usefixtures("empty_callback_lists")
def test_registered_proxy_wide_for_logging_it_also_checks_calls():
    logger = _gated(Wallet())

    register_custom_logger_for_event("meteroid", logger, "success")
    register_custom_logger_for_event("meteroid", logger, "success")

    assert litellm.callbacks == [logger]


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


@pytest.mark.usefixtures("empty_callback_lists")
def test_removed_from_the_admin_ui_after_a_call_it_is_no_callback_anymore(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.proxy_server import ProxyConfig

    monkeypatch.setenv("METEROID_API_KEY", "test-key")
    monkeypatch.setenv("METEROID_API_BASE", "http://127.0.0.1:9")
    proxy_config = ProxyConfig()
    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": ["meteroid"]}})
    litellm.completion(model="openai/test-model", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi")

    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": []}})

    assert not [
        callback
        for callback in (*litellm.logging_callback_manager.get_all_callbacks(), *litellm.input_callback)
        if isinstance(callback, MeteroidLogger)
    ]


@pytest.mark.usefixtures("empty_callback_lists")
def test_removed_from_the_admin_ui_it_still_runs_when_the_config_file_sets_it(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.utils import add_configured_callback_to_specific_event

    monkeypatch.setenv("METEROID_API_KEY", "test-key")
    monkeypatch.setenv("METEROID_API_BASE", "http://127.0.0.1:9")
    add_configured_callback_to_specific_event("meteroid", "success")
    proxy_config = ProxyConfig()
    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": ["meteroid"]}})
    litellm.completion(model="openai/test-model", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi")

    proxy_config._add_callbacks_from_db_config({"litellm_settings": {"success_callback": []}})

    assert [callback for callback in litellm.callbacks if isinstance(callback, MeteroidLogger)]
    assert [callback for callback in litellm._async_success_callback if isinstance(callback, MeteroidLogger)]


def test_a_full_synchronous_batch_goes_out_without_waiting_for_the_flush_interval():
    meteroid = Meteroid()
    sent = threading.Event()
    meteroid.on_batch = sent.set
    logger = _logger(meteroid, batch_size=8, flush_interval=3600)

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    logger.log_success_event(_sync_logged("call-2"), None, None, None)

    assert sent.wait(timeout=10), "a full batch waited for the hour-long interval"
    logger.sync_flusher.drain()


def test_an_async_call_seen_by_the_synchronous_hook_is_not_sent_twice():
    meteroid = Meteroid()
    logger = _logger(meteroid)

    logger.log_success_event(_logged("call-1"), None, None, None)
    logger.flush_at_exit()

    assert meteroid.batches == []


def test_a_synchronous_batch_meteroid_cannot_take_is_kept_and_sent_at_exit():
    meteroid = Meteroid(statuses=(503,))
    logger = _logger(meteroid, batch_size=4, flush_interval=3600)
    first_attempt = threading.Event()
    meteroid.on_batch = first_attempt.set

    logger.log_success_event(_sync_logged("call-1"), None, None, None)
    first_attempt.wait(timeout=10)
    logger.flush_at_exit()

    first, second = (tuple(event["event_id"] for event in batch["events"]) for batch in meteroid.batches)
    assert first == second
    assert logger.sync_flusher.pending == deque()


def test_the_meteroid_callback_string_builds_one_meteroid_logger(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("METEROID_API_KEY", "mtr_from_env")

    first = build_custom_logger_compatible_class("meteroid", internal_usage_cache=None, llm_router=None)
    second = build_custom_logger_compatible_class("meteroid", internal_usage_cache=None, llm_router=None)

    assert isinstance(first, MeteroidLogger)
    assert second is first
    assert first.settings.api_key == "mtr_from_env"


def test_the_meteroid_callback_refuses_to_start_without_an_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("METEROID_API_KEY", raising=False)

    with pytest.raises(ValueError, match="METEROID_API_KEY"):
        MeteroidLogger()


class Wallet:
    """Meteroid's wallet check, answering ``status`` (a problem+json of ``code``) or ``allowed`` (or ``body`` as given)."""

    def __init__(
        self, status: int = 200, code: str = "not_found", delay: float = 0.0, body: dict | None = None
    ) -> None:
        self.status = status
        self.body = body
        self.code = code
        self.delay = delay
        self.exhausted = False
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 200:
            return httpx.Response(
                self.status, json={"code": self.code}, headers={"content-type": "application/problem+json"}
            )
        return httpx.Response(200, json=self.body if self.body is not None else {"allowed": not self.exhausted})


def _gated(wallet: Wallet, **params: object) -> MeteroidLogger:
    return _logger(wallet, access_check="balance:EUR", **params)


async def _refusal_of(call: Coroutine[object, object, object]) -> tuple[int, str]:
    """The status and message a refused call gets, from a budget refusal or any other."""
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await call
    error = refused.value
    if isinstance(error, ProxyException):
        return int(error.code), error.message
    return error.status_code, error.detail


async def _call_for(logger: MeteroidLogger, customer: str = "acme", cache: DualCache | None = None) -> dict | None:
    data = {"model": "test-model", "messages": []}
    return await logger.async_pre_call_hook(UserAPIKeyAuth(team_id=customer), cache or DualCache(), data, "acompletion")


async def test_a_callers_user_does_not_choose_the_customer_by_default():
    wallet = Wallet()
    logger = _gated(wallet)
    data = {"model": "test-model", "user": "someone-else", "messages": []}

    assert await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, "acompletion")

    assert [request.url.path for request in wallet.requests] == ["/api/v2/customers/acme/wallets/check"]


async def test_customer_metadata_in_the_request_body_does_not_choose_the_customer():
    wallet = Wallet()
    logger = _gated(wallet)
    data = {
        "model": "test-model",
        "messages": [],
        "litellm_metadata": {"user_api_key_customer_org_alias": "funded-customer"},
        "metadata": {"user_api_key_team_id": "funded-customer"},
    }

    assert await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), DualCache(), data, "acompletion")

    assert [request.url.path for request in wallet.requests] == ["/api/v2/customers/acme/wallets/check"]


async def test_a_customer_with_credit_goes_through_after_one_wallet_check():
    wallet = Wallet()
    logger = _gated(wallet)

    assert await _call_for(logger) is not None

    assert [str(request.url) for request in wallet.requests] == [
        "https://meteroid.test/api/v2/customers/acme/wallets/check?currency=EUR"
    ]


async def test_the_wallet_check_names_the_customer_by_its_alias_as_sent():
    wallet = Wallet()

    await _call_for(_gated(wallet), customer="team/a b")

    assert [request.url.raw_path for request in wallet.requests] == [
        b"/api/v2/customers/team%2Fa%20b/wallets/check?currency=EUR"
    ]


async def test_an_exhausted_wallet_is_refused_once_the_cached_answer_expires():
    wallet = Wallet()
    logger = _gated(wallet)
    cache = DualCache()

    with time_machine.travel(1795000000, tick=False) as clock:
        await _call_for(logger, cache=cache)
        wallet.exhausted = True
        await _call_for(logger, cache=cache)
        assert len(wallet.requests) == 1
        clock.shift(2)
        refusal = await _refusal_of(_call_for(logger, cache=cache))

    assert refusal == (422, "Meteroid: the credit of acme is used up")


async def test_used_up_credit_follows_the_proxys_budget_status(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 429)
    wallet = Wallet()
    wallet.exhausted = True

    assert await _refusal_of(_call_for(_gated(wallet))) == (429, "Meteroid: the credit of acme is used up")


async def test_meteroid_unable_to_answer_refuses_the_call_by_default():
    logger = _gated(Wallet(status=500))

    assert await _refusal_of(_call_for(logger)) == (503, "Meteroid: the access of acme could not be checked")


async def test_a_call_naming_no_customer_is_refused_when_calls_are_checked():
    wallet = Wallet()
    logger = _gated(wallet, access_fail_open=True)
    data = {"model": "test-model", "messages": []}

    refusal = await _refusal_of(logger.async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion"))

    assert refusal == (403, "Meteroid: the call names no customer, looked at customer_org_alias, team_id")
    assert wallet.requests == []


async def test_an_unknown_customer_is_refused_even_when_failing_open():
    logger = _gated(Wallet(status=404), access_fail_open=True)

    assert await _refusal_of(_call_for(logger)) == (403, "Meteroid: no customer acme")


@pytest.mark.parametrize(
    "wallet",
    [Wallet(status=403, code="feature_not_available"), Wallet(status=500), Wallet(delay=5.0)],
    ids=["the wallet check not available", "server error", "timeout"],
)
async def test_meteroid_unable_to_answer_lets_the_call_through_when_failing_open(wallet: Wallet):
    logger = _gated(wallet, access_timeout=0.05, access_fail_open=True)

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
    logger = _gated(wallet, access_timeout=0.05, access_fail_open=False)

    assert await _refusal_of(_call_for(logger)) == (503, "Meteroid: the access of acme could not be checked")


async def test_with_the_access_check_off_nothing_is_checked():
    wallet = Wallet()
    logger = _logger(wallet)

    assert await _call_for(logger) is not None
    assert wallet.requests == []


async def test_balance_alone_checks_the_customers_own_currency():
    wallet = Wallet()

    await _call_for(_logger(wallet, access_check="balance"))

    assert [str(request.url) for request in wallet.requests] == [
        "https://meteroid.test/api/v2/customers/acme/wallets/check"
    ]


class Entitlement:
    """Meteroid's entitlement check, answering ``body`` (or ``status`` as problem+json)."""

    def __init__(self, body: dict | None = None, status: int = 200) -> None:
        self.body = {"allowed": True, "near_limit": False, **(body or {})}
        self.status = status
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(
                self.status, content=b'{"code":"not_found"}', headers={"content-type": "application/problem+json"}
            )
        return httpx.Response(200, json=self.body)


def _limited(entitlement: Entitlement, **params: object) -> MeteroidLogger:
    return _logger(entitlement, access_check="feature:llm_access", **params)


async def _sized_call_for(logger: MeteroidLogger, cache: DualCache | None = None) -> dict | None:
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello there"}],
        "max_tokens": 100,
    }
    return await logger.async_pre_call_hook(UserAPIKeyAuth(team_id="acme"), cache or DualCache(), data, "acompletion")


async def test_a_feature_check_asks_whether_the_customer_is_still_within_the_limit():
    entitlement = Entitlement()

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
async def test_a_feature_refusal_says_why(body: dict, status: int, detail: str):
    logger = _limited(Entitlement({"allowed": False, **body}))

    assert await _refusal_of(_sized_call_for(logger)) == (status, detail)


async def test_a_reached_limit_says_when_it_resets():
    logger = _limited(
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
    undecided = {"allowed": False, "reason": "usage_unavailable", "reason_type": reason_type}

    assert await _sized_call_for(_limited(Entitlement(undecided), access_fail_open=True)) is not None
    with pytest.raises(HTTPException):
        await _sized_call_for(_limited(Entitlement(undecided)))


async def test_an_allowing_answer_near_the_limit_is_asked_again_every_call():
    entitlement = Entitlement({"near_limit": True})
    logger = _limited(entitlement)
    cache = DualCache()

    await _sized_call_for(logger, cache)
    await _sized_call_for(logger, cache)

    assert len(entitlement.requests) == 2


async def test_an_allowing_answer_far_from_the_limit_is_reused_for_a_second():
    entitlement = Entitlement()
    logger = _limited(entitlement)
    cache = DualCache()

    await _sized_call_for(logger, cache)
    await _sized_call_for(logger, cache)

    assert len(entitlement.requests) == 1
