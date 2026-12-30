import base64
import copy
import hashlib
import hmac
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Final, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import time_machine
from fastapi import FastAPI, HTTPException
from pydantic import JsonValue
from starlette.types import Message, Scope

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException
from litellm.proxy.guardrails.anthropic_inference_hooks.endpoints import INFERENCE_HOOKS_ROUTE, router
from litellm.proxy.guardrails.anthropic_inference_hooks.settings import INFERENCE_HOOKS_REGISTRY
from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
from litellm.proxy.policy_engine.policy_registry import get_policy_registry
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.integrations.slack_alerting import AlertType
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings
from litellm.types.utils import GenericGuardrailAPIInputs

_NOW: Final = 1_700_000_000
_KEY: Final = b"synthetic-key-1"
_SECRET: Final = "whsec_" + base64.b64encode(_KEY).decode()
_CONFIG_TEST: Final = {"type": "prompt", "source": {"application": "config-test"}}


class _WordGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        if any("bluebird" in text for text in inputs["texts"]):
            raise HTTPException(status_code=400, detail="blocked")
        if any("outage" in text for text in inputs["texts"]):
            raise httpx.ConnectError("refused")
        return inputs


class _UnlicensedGuardrail(_WordGuardrail):
    def should_run_guardrail(self, data: object, event_type: GuardrailEventHooks) -> bool:
        raise RuntimeError("tag modes need a license")


class _VerdictLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.verdicts: Final[list[object]] = []
        self.applied: Final[list[object]] = []
        self.request_metadata: Final[list[Mapping[str, object]]] = []

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        self.verdicts.append(payload["metadata"]["spend_logs_metadata"]["anthropic_inference_hook"])
        self.applied.append(payload["metadata"]["applied_guardrails"])
        litellm_params: Final = kwargs["litellm_params"]
        assert isinstance(litellm_params, dict)
        self.request_metadata.append(litellm_params["metadata"])

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self.async_log_success_event(kwargs, response_obj, start_time, end_time)

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> None:
        metadata: Final = request_data["metadata"]
        assert isinstance(metadata, dict)
        self.request_metadata.append(metadata)


class _RejectsKeylessRequests(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: dict[str, object], call_type: str
    ) -> None:
        raise HTTPException(status_code=401, detail="a key is required")


class _ReturnsANewRequest(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "metadata": copy.deepcopy(data["metadata"])}


def _word_guardrail(
    name: str = "words", mode: GuardrailEventHooks = GuardrailEventHooks.pre_call, *, default_on: bool = True
) -> _WordGuardrail:
    return _WordGuardrail(guardrail_name=name, event_hook=mode, default_on=default_on)


@pytest.fixture(autouse=True)
def _route_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    settings: Final = AnthropicInferenceHooksSettings(signing_secret=_SECRET, max_request_size_mb=1)
    monkeypatch.setattr(INFERENCE_HOOKS_REGISTRY, "_settings", settings)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    with time_machine.travel(_NOW, tick=False):
        yield


@pytest.fixture
def _policy_for_every_request() -> Iterator[None]:
    pipeline: Final = {
        "mode": "pre_call",
        "steps": [{"guardrail": "step-only", "on_pass": "allow", "on_fail": "block"}],
    }
    get_policy_registry().load_policies(
        {
            "company-wide": {"guardrails": {"add": ["words", "policy-only"]}},
            "company-pipeline": {"guardrails": {"add": ["step-only"]}, "pipeline": pipeline},
        }
    )
    get_attachment_registry().load_attachments(
        [{"policy": "company-wide", "scope": "*"}, {"policy": "company-pipeline", "scope": "*"}]
    )
    yield
    get_policy_registry().clear()
    get_attachment_registry().clear()


def _app() -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    return app


def _frame(text: str) -> dict[str, JsonValue]:
    return {**_CONFIG_TEST, "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}


def _signed_headers(body: bytes, age: int = 0) -> dict[str, str]:
    sent_at: Final = _NOW - age
    digest: Final = hmac.new(_KEY, f"msg_1.{sent_at}.".encode() + body, hashlib.sha256).digest()
    signature: Final = f"v1,{base64.b64encode(digest).decode()}"
    return {"webhook-id": "msg_1", "webhook-timestamp": str(sent_at), "webhook-signature": signature}


async def _send(text: str) -> httpx.Response:
    body: Final = json.dumps(_frame(text)).encode()
    transport: Final = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy.test") as client:
        return await client.post(INFERENCE_HOOKS_ROUTE, content=body, headers=_signed_headers(body))


async def _answer_to(headers: Mapping[str, str], chunks: Sequence[bytes]) -> tuple[int, int]:
    """The status of a POST whose body arrives in ``chunks``, and how many of them the route read."""
    unread: Final = list(chunks)
    statuses: Final[list[int]] = []
    scope: Final[Scope] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": INFERENCE_HOOKS_ROUTE,
        "raw_path": INFERENCE_HOOKS_ROUTE.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("proxy.test", 80),
    }

    async def receive() -> Message:
        chunk: Final = unread.pop(0)
        return {"type": "http.request", "body": chunk, "more_body": bool(unread)}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    await _app()(scope, receive, send)
    return statuses[0], len(chunks) - len(unread)


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [600, -600, None], ids=["old", "from_the_future", "unsigned"])
async def test_a_request_that_cannot_be_valid_is_rejected_without_reading_its_body(age: int | None) -> None:
    headers: Final = {} if age is None else _signed_headers(b"{}", age)
    assert await _answer_to(headers, (b"{", b"}")) == (401, 0)


@pytest.mark.asyncio
async def test_a_body_over_the_limit_is_not_read_to_its_end() -> None:
    chunks: Final = (b"a" * 400_000,) * 10
    headers: Final = _signed_headers(b"".join(chunks))
    assert await _answer_to(headers, chunks) == (413, 3)
    assert await _answer_to({**headers, "content-length": "4000000"}, chunks) == (413, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "action"), [("about bluebird", "deny"), ("about sparrows", "allow")])
async def test_a_request_check_meant_for_keys_does_not_replace_the_verdict_or_its_log(
    monkeypatch: pytest.MonkeyPatch, text: str, action: str
) -> None:
    log: Final = _VerdictLog()
    monkeypatch.setattr(proxy_server, "general_settings", {"enforced_params": ["user"]})
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail(), log])
    response: Final = await _send(text)
    assert (response.status_code, response.json()["action"]) == (200, action), response.text
    await GLOBAL_LOGGING_WORKER.flush()
    assert [entry["verdict"] for entry in log.verdicts] == [action]


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "action"), [("about bluebird", "deny"), ("about sparrows", "allow")])
async def test_a_callback_that_rejects_the_request_does_not_replace_the_verdict(
    monkeypatch: pytest.MonkeyPatch, text: str, action: str
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail(), _RejectsKeylessRequests()])
    response: Final = await _send(text)
    assert (response.status_code, response.json()["action"]) == (200, action), response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrails", "ran"),
    [((_word_guardrail(),), ["words"]), ((), [])],
    ids=["one_guardrail", "none"],
)
async def test_the_log_names_the_guardrails_that_checked_the_frame(
    monkeypatch: pytest.MonkeyPatch, guardrails: tuple[CustomGuardrail, ...], ran: list[str]
) -> None:
    log: Final = _VerdictLog()
    monkeypatch.setattr(litellm, "callbacks", [*guardrails, log])
    assert (await _send("about sparrows")).json() == {"action": "allow"}
    await GLOBAL_LOGGING_WORKER.flush()
    assert [(entry["guardrails"], entry["scanned"]) for entry in log.verdicts] == [(ran, bool(ran))]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["about bluebird", "about sparrows", "about an outage"])
async def test_the_applied_guardrails_of_the_log_are_the_ones_that_checked_the_frame(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    log: Final = _VerdictLog()
    settings: Final = AnthropicInferenceHooksSettings(signing_secret=_SECRET, guardrails=("listed",))
    monkeypatch.setattr(INFERENCE_HOOKS_REGISTRY, "_settings", settings)
    guardrails: Final = (
        _word_guardrail(),
        _word_guardrail(),
        _word_guardrail("answers-only", GuardrailEventHooks.post_call),
        _word_guardrail("listed", GuardrailEventHooks.post_call, default_on=False),
    )
    monkeypatch.setattr(litellm, "callbacks", [*guardrails, log])
    await _send(text)
    await GLOBAL_LOGGING_WORKER.flush()
    assert log.applied == [["listed", "words"]]


@pytest.mark.asyncio
async def test_a_listed_guardrail_that_is_not_loaded_fails_every_frame_not_blocked_until_it_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: Final = AnthropicInferenceHooksSettings(signing_secret=_SECRET, guardrails=("late",))
    monkeypatch.setattr(INFERENCE_HOOKS_REGISTRY, "_settings", settings)
    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail()])
    clean: Final = await _send("about sparrows")
    assert clean.status_code == 503 and "'late'" in clean.text and "action" not in clean.json(), clean.text
    blocked: Final = await _send("about bluebird")
    assert (blocked.status_code, blocked.json()["action"]) == (200, "deny"), blocked.text

    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail(), _word_guardrail("late", default_on=False)])
    assert (await _send("about sparrows")).json() == {"action": "allow"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "status"), [("about sparrows", 200), ("about bluebird", 200), ("about an outage", 503)]
)
@pytest.mark.parametrize("callbacks", [(), (_RejectsKeylessRequests(),)], ids=["logged", "not_logged"])
async def test_an_answered_frame_is_never_alerted_as_hanging(
    monkeypatch: pytest.MonkeyPatch, text: str, status: int, callbacks: tuple[CustomLogger, ...]
) -> None:
    alerts: Final = ProxyLogging(user_api_key_cache=DualCache())
    alerts.update_values(alerting=["slack"], alerting_threshold=0, alert_types=[AlertType.llm_requests_hanging])
    send_alert: Final = AsyncMock()
    monkeypatch.setattr(alerts.slack_alerting_instance, "send_alert", send_alert)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", alerts)
    monkeypatch.setattr(proxy_server, "general_settings", {"completion_model": "a-model"})
    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail(), *callbacks])

    assert (await _send(text)).status_code == status
    check: Final = alerts.slack_alerting_instance.hanging_request_check
    await check.add_request_to_hanging_request_check({"litellm_call_id": "unfinished", "model": "still-running"})
    await check.send_alerts_for_hanging_requests()
    hanging: Final = tuple(
        call.kwargs["request_model"]
        for call in send_alert.await_args_list
        if call.kwargs["alert_type"] == AlertType.llm_requests_hanging
    )
    assert hanging == ("still-running",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "status", "answer"),
    [("about sparrows", 200, '"allow"'), ("about bluebird", 200, '"deny"'), ("about an outage", 503, "'words'")],
)
@pytest.mark.parametrize("callbacks", [(), (_RejectsKeylessRequests(),)], ids=["logged", "not_logged"])
async def test_an_alert_that_cannot_be_stopped_is_logged_and_does_not_replace_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    text: str,
    status: int,
    answer: str,
    callbacks: tuple[CustomLogger, ...],
) -> None:
    alerts: Final = ProxyLogging(user_api_key_cache=DualCache())
    threshold_from_the_environment: Final = "300"  # text, which the status update cannot add its buffer to
    alerts.update_values(
        alerting=["slack"],
        alerting_threshold=threshold_from_the_environment,
        alert_types=[AlertType.llm_requests_hanging],
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", alerts)
    monkeypatch.setattr(litellm, "callbacks", [_word_guardrail(), *callbacks])

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        response: Final = await _send(text)
    assert response.status_code == status and answer in response.text, response.text
    assert "hanging-request alert" in caplog.text


@pytest.mark.asyncio
async def test_a_guardrail_whose_run_check_fails_fails_every_frame_not_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    unlicensed: Final = _UnlicensedGuardrail(
        guardrail_name="unlicensed", event_hook=GuardrailEventHooks.pre_call, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [unlicensed, _word_guardrail()])
    clean: Final = await _send("about sparrows")
    assert clean.status_code == 503 and "'unlicensed'" in clean.text and "action" not in clean.json(), clean.text
    blocked: Final = await _send("about bluebird")
    assert (blocked.status_code, blocked.json()["action"]) == (200, "deny"), blocked.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("_policy_for_every_request")
@pytest.mark.parametrize("text", ["about bluebird", "about sparrows", "about an outage"])
@pytest.mark.parametrize("callbacks", [(), (_ReturnsANewRequest(),)], ids=["same_request", "request_replaced"])
async def test_the_log_claims_no_policy_and_no_guardrail_that_only_a_policy_names(
    monkeypatch: pytest.MonkeyPatch, text: str, callbacks: tuple[CustomLogger, ...]
) -> None:
    log: Final = _VerdictLog()
    guardrails: Final = (
        _word_guardrail(),
        _word_guardrail("policy-only", default_on=False),
        _word_guardrail("step-only", default_on=False),
    )
    monkeypatch.setattr(litellm, "callbacks", [*guardrails, *callbacks, log])
    await _send(text)
    await GLOBAL_LOGGING_WORKER.flush()
    assert log.applied == [["words"]]
    recorded: Final = str(log.request_metadata)
    assert "anthropic_inference_hook" in recorded
    for claimed in ("policy-only", "step-only", "company-wide", "company-pipeline"):
        assert claimed not in recorded, recorded
