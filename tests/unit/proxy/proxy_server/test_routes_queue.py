"""Behavior pins for ``proxy_server.py`` queue routes.

Pins (PR2):
    - POST /queue/chat/completions
"""

from __future__ import annotations

import asyncio
import itertools
import json
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from queue import SimpleQueue
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest
from fastapi import HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from starlette.types import Message

from litellm import Router
from litellm.exceptions import BadRequestError, ServiceUnavailableError
from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import ProxyLogging

from .conftest import normalize  # type: ignore[import-not-found]

HAPPY_RESPONSE = {
    "id": "chatcmpl-queue",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "queued reply"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    "priority": 0,
}


@pytest.fixture
def queue_no_router(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", None)
    yield


def test_queue_chat_completions_no_router_error(client, auth_as, queue_no_router):
    """Pins ``POST /queue/chat/completions`` (error: no llm_router)."""
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post("/queue/chat/completions", json=payload)
    assert response.status_code == 500
    assert len(response.content) > 0


QUEUE_DEPLOYMENT_ID: Final = "queue-test-deployment"


def _queue_router(
    monkeypatch: pytest.MonkeyPatch, default_priority: int | None, mock_response: str = "queued"
) -> Router:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "openai/gpt-4", "api_key": "sk-queue-test", "mock_response": mock_response},
                "model_info": {"id": QUEUE_DEPLOYMENT_ID},
            }
        ],
        default_priority=default_priority,
    )
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", {}),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    return router


class _QueueRequestLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.requests: Final = SimpleQueue[dict[str, object]]()

    def log_pre_api_call(self, model: str, messages: object, kwargs: dict[str, object]) -> None:
        self.requests.put(kwargs)


def test_a_queued_request_gives_loggers_none_of_the_trusted_callback_vars_the_caller_sent(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    logger: Final = _QueueRequestLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    caller_values: Final = {
        "newrelic_api_key": "caller-newrelic-value",
        "signoz_ingestion_endpoint": "https://collector.caller.example",
        "signoz_ingestion_key": "caller-signoz-value",
        "mixpanel_project_token": "caller-mixpanel-value",
    }
    with auth_as():
        response: Final = client.post(
            "/queue/chat/completions",
            json={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "litellm_trusted_callback_vars": caller_values,
            },
        )
    assert response.status_code == 200, response.text
    dynamic_params: Final = logger.requests.get_nowait()["standard_callback_dynamic_params"]
    assert isinstance(dynamic_params, dict)
    assert {key: dynamic_params.get(key) for key in caller_values} == dict.fromkeys(caller_values)


@pytest.mark.parametrize("storage_mode", [None, "latest_turn"])
@pytest.mark.parametrize(
    ("key_setting", "team_setting", "stored"),
    [(None, False, False), (True, False, False), (False, None, False), (None, None, True), (True, True, True)],
)
def test_queued_requests_apply_authenticated_prompt_storage_policy(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    storage_mode: str | None,
    key_setting: bool | None,
    team_setting: bool | None,
    stored: bool,
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    logger: Final = _QueueRequestLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"store_prompts_in_spend_logs": True, "spend_logs_prompt_storage": storage_mode},
    )
    with auth_as(
        metadata={} if key_setting is None else {"store_prompts_in_spend_logs": key_setting},
        team_metadata={} if team_setting is None else {"store_prompts_in_spend_logs": team_setting},
    ):
        response: Final = client.post(
            "/queue/chat/completions",
            json={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "queue-private-prompt"}],
                "metadata": {
                    "user_api_key_metadata": {"store_prompts_in_spend_logs": not stored},
                    "user_api_key_team_metadata": {"store_prompts_in_spend_logs": not stored},
                },
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "queued"
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    payload: Final = get_logging_payload(
        kwargs=logger.requests.get_nowait(),
        response_obj=litellm.ModelResponse.model_validate(response.json()),
        start_time=now,
        end_time=now,
    )
    assert ("queue-private-prompt" in payload["proxy_server_request"]) is stored
    assert ("queued" in payload["response"]) is stored


@pytest.mark.parametrize(
    ("default_priority", "priority_fields", "expected_priority"),
    [
        (3, {"priority": "high", "drop_params": True}, 3),
        (3, {"priority": "1"}, 1),
        (None, {"priority": 1.0}, 1),
        (3, {"priority": 1}, 1),
        (3, {}, 3),
    ],
    ids=("dropped-word-takes-default", "digit-string", "integral-float", "explicit", "absent-takes-default"),
)
def test_queue_chat_completions_reports_the_priority_the_router_queued_at(
    client,
    auth_as,
    monkeypatch: pytest.MonkeyPatch,
    default_priority: int | None,
    priority_fields: dict[str, object],
    expected_priority: int,
) -> None:
    router: Final = _queue_router(monkeypatch, default_priority)
    payload: Final = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], **priority_fields}
    with patch.object(router.scheduler, "add_request", wraps=router.scheduler.add_request) as add_request:
        with auth_as():
            response: Final = client.post("/queue/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    assert [call.kwargs["request"].priority for call in add_request.await_args_list] == [expected_priority]
    assert response.headers.get("x-litellm-priority") == str(expected_priority)


@pytest.mark.parametrize(
    ("default_priority", "priority_fields", "message"),
    [
        (None, {}, "priority is required"),
        (3, {"priority": "high"}, "priority must be an integer"),
        (None, {"priority": "high", "drop_params": True}, "priority must be an integer, got str 'high'"),
    ],
    ids=("no-priority-and-no-default", "malformed", "dropped-word-and-no-default"),
)
def test_queue_chat_completions_rejects_a_request_it_cannot_queue_as_an_invalid_request(
    client,
    auth_as,
    monkeypatch: pytest.MonkeyPatch,
    default_priority: int | None,
    priority_fields: dict[str, object],
    message: str,
) -> None:
    router: Final = _queue_router(monkeypatch, default_priority)
    payload: Final = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], **priority_fields}
    with patch.object(router.scheduler, "add_request", wraps=router.scheduler.add_request) as add_request:
        with auth_as():
            response: Final = client.post(
                "/queue/chat/completions", json=payload, headers={"x-litellm-call-id": "callers-own-call-id"}
            )
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", "priority")
    assert message in error["message"]
    assert response.headers.get("x-litellm-call-id") == "callers-own-call-id"
    assert add_request.await_count == 0


@pytest.mark.parametrize(
    ("default_priority", "priority_header", "priority_fields", "expected_priority"),
    [
        (5, "0", {"priority": 5}, 0),
        (5, "0", {}, 0),
        (None, "high", {"priority": 1, "drop_params": True}, 1),
        (None, "", {"priority": 1}, 1),
    ],
    ids=("header-beats-body", "header-only", "drop-params-keeps-body", "empty-header-keeps-body"),
)
def test_queue_chat_completions_queues_at_the_priority_header(
    client,
    auth_as,
    monkeypatch: pytest.MonkeyPatch,
    default_priority: int | None,
    priority_header: str,
    priority_fields: dict[str, object],
    expected_priority: int,
) -> None:
    router: Final = _queue_router(monkeypatch, default_priority=default_priority)
    payload: Final = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], **priority_fields}
    with patch.object(router.scheduler, "add_request", wraps=router.scheduler.add_request) as add_request:
        with auth_as():
            response: Final = client.post(
                "/queue/chat/completions", json=payload, headers={"x-litellm-priority": priority_header}
            )
    assert response.status_code == 200, response.text
    assert [call.kwargs["request"].priority for call in add_request.await_args_list] == [expected_priority]
    assert response.headers.get("x-litellm-priority") == str(expected_priority)


def test_queue_chat_completions_rejects_a_malformed_priority_header_like_a_malformed_body_value(
    client, auth_as, monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _queue_router(monkeypatch, default_priority=5)
    payload: Final = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], "priority": 1}
    with patch.object(router.scheduler, "add_request", wraps=router.scheduler.add_request) as add_request:
        with auth_as():
            response: Final = client.post(
                "/queue/chat/completions", json=payload, headers={"x-litellm-priority": "high"}
            )
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", "priority")
    assert "priority must be an integer" in error["message"]
    assert add_request.await_count == 0


def test_streamed_queue_responses_report_the_priority_the_router_queued_at(
    client, auth_as, monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=3)
    payload: Final = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "priority": "1",
        "stream": True,
    }
    with auth_as():
        response: Final = client.post("/queue/chat/completions", json=payload)
    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-priority") == "1"


def test_a_provider_bad_request_on_the_queue_route_keeps_its_own_message(
    client, auth_as, monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=3, mock_response="litellm.ContextWindowExceededError")
    payload: Final = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response: Final = client.post("/queue/chat/completions", json=payload)
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "context window" in error["message"].lower()
    assert "Authentication Error" not in error["message"]


@pytest.mark.parametrize(
    ("key_metadata", "litellm_metadata"),
    [({"tags": ["key-tag"]}, {}), ({}, {"tags": ["key-tag"]})],
    ids=["key_tags_with_empty_bucket", "bucket_tags"],
)
def test_a_queued_call_with_a_litellm_metadata_bucket_still_routes_by_its_tags(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    key_metadata: dict[str, object],
    litellm_metadata: dict[str, object],
) -> None:
    deployments: Final = [
        {
            "model_name": "gpt-4",
            "litellm_params": {
                "model": "openai/gpt-4",
                "api_key": "sk-queue-test",
                "mock_response": reply,
                "tags": [reply],
            },
        }
        for reply in ("key-tag", "default")
    ]
    monkeypatch.setattr(
        proxy_server, "llm_router", Router(model_list=deployments, default_priority=0, enable_tag_filtering=True)
    )
    with auth_as(metadata=key_metadata):
        response: Final = client.post(
            "/queue/chat/completions",
            json={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "litellm_metadata": litellm_metadata,
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "key-tag"


def test_a_queued_spend_row_ignores_key_fields_forged_in_the_litellm_metadata_bucket(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    logger: Final = _QueueRequestLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    with auth_as(team_id="real-team"):
        response: Final = client.post(
            "/queue/chat/completions",
            json={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "hi"}],
                "litellm_metadata": {"user_api_key_team_id": "forged-team", "user_api_key_org_id": "forged-org"},
            },
        )
    assert response.status_code == 200, response.text
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    payload: Final = get_logging_payload(
        kwargs=logger.requests.get_nowait(),
        response_obj=litellm.ModelResponse.model_validate(response.json()),
        start_time=now,
        end_time=now,
    )
    assert payload["team_id"] == "real-team"
    assert payload["organization_id"] != "forged-org"


def test_a_queued_spend_row_stores_the_trace_id_the_caller_sent(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    logger: Final = _QueueRequestLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    with auth_as():
        response: Final = client.post(
            "/queue/chat/completions",
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-litellm-trace-id": "queue-trace-1"},
        )
    assert response.status_code == 200, response.text
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    payload: Final = get_logging_payload(
        kwargs=logger.requests.get_nowait(),
        response_obj=litellm.ModelResponse.model_validate(response.json()),
        start_time=now,
        end_time=now,
    )
    assert payload["session_id"] == "queue-trace-1"


class _RejectsBeforeTheDeployment(CustomLogger):
    def __init__(self, raised_type: type[ServiceUnavailableError | BadRequestError]) -> None:
        super().__init__()
        self.raised_type: Final = raised_type

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> None:
        rejection: Final = self.raised_type(message="budget reached", llm_provider="", model="")
        rejection.headers = {"Retry-After": "17", "X-Check": "kept", "Set-Cookie": "session=1", "Content-Length": "1"}
        raise rejection


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("raised_type", "status_code"), [(ServiceUnavailableError, 503), (BadRequestError, 400)])
def test_a_queued_call_keeps_the_safe_headers_of_a_litellm_error_a_callback_raised(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    raised_type: type[ServiceUnavailableError | BadRequestError],
    status_code: int,
    stream: bool,
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsBeforeTheDeployment(raised_type)])
    with auth_as():
        response: Final = client.post(
            "/queue/chat/completions",
            json={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], "stream": stream},
            headers={"x-litellm-call-id": "queue-call-4"},
        )
    assert response.status_code == status_code, response.text
    relayed: Final = {name: response.headers.get(name) for name in ("retry-after", "x-check", "set-cookie")}
    assert relayed == {"retry-after": "17", "x-check": "kept", "set-cookie": None}, response.headers
    assert response.headers.get_list("x-litellm-call-id") == ["queue-call-4"]
    assert response.headers["content-length"] == str(len(response.content))


class _QueueSuccessLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.responses: Final = SimpleQueue[object]()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.responses.put(response_obj)


_QUEUED_STREAM_SCOPE: Final = {
    "type": "http",
    "asgi": {"version": "3.0", "spec_version": "2.4"},
    "http_version": "1.1",
    "method": "POST",
    "scheme": "http",
    "server": ("testserver", 80),
    "path": "/queue/chat/completions",
    "root_path": "",
    "headers": [(b"content-type", b"application/json")],
    "query_string": b"",
}


def _queued_stream_request(after_body: Callable[[], Awaitable[Message]]) -> Request:
    body: Final = json.dumps({"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    body_read: Final = asyncio.Event()

    async def receive() -> Message:
        if body_read.is_set():
            return await after_body()
        body_read.set()
        return {"type": "http.request", "body": body.encode(), "more_body": False}

    return Request(_QUEUED_STREAM_SCOPE, receive)


async def _still_connected() -> Message:
    await asyncio.Event().wait()
    return {"type": "http.disconnect"}


async def _already_gone() -> Message:
    return {"type": "http.disconnect"}


async def test_a_queued_stream_the_client_abandons_bills_the_reply_it_already_streamed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _queue_router(monkeypatch, default_priority=0, mock_response="queued partial reply")
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    logger: Final = _QueueSuccessLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    request: Final = _queued_stream_request(_still_connected)
    response: Final = await proxy_server.async_queue_request(
        request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth(api_key="sk-queue")
    )
    assert isinstance(response, StreamingResponse)
    delivered: Final = SimpleQueue[bytes]()

    async def send_until_the_client_hangs_up(message: Message) -> None:
        if message["type"] != "http.response.body":
            return
        if delivered.qsize() == 2:
            raise OSError("client hung up")
        delivered.put(bytes(message["body"]))

    with pytest.raises(ClientDisconnect):
        await response(_QUEUED_STREAM_SCOPE, request.receive, send_until_the_client_hangs_up)

    billed: Final = logger.responses.get_nowait()
    assert isinstance(billed, litellm.ModelResponse)
    billed_reply: Final = billed.choices[0].message.content
    assert isinstance(billed_reply, str)
    assert billed_reply
    assert "queued partial reply".startswith(billed_reply)
    assert billed_reply != "queued partial reply"


REFUSED_BY_A_PRE_CALL_HOOK: Final = "refused by a pre-call hook"


class _ChatPipelineObserver(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.provider_calls: Final = SimpleQueue[dict[str, object]]()

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> dict:
        if REFUSED_BY_A_PRE_CALL_HOOK in json.dumps(data.get("messages")):
            raise HTTPException(status_code=403, detail={"error": REFUSED_BY_A_PRE_CALL_HOOK})
        return data

    def log_pre_api_call(self, model: str, messages: object, kwargs: dict[str, object]) -> None:
        self.provider_calls.put(_what_the_provider_and_loggers_saw(kwargs))

    def next_provider_call(self) -> dict[str, object] | None:
        return None if self.provider_calls.empty() else self.provider_calls.get_nowait()


FORGED: Final = "forged-by-the-caller"

CALLER_CONTROL_FIELDS: Final = (
    "mock_response",
    "mock_tool_calls",
    "weights",
    "_excluded_deployment_ids",
    "standard_logging_object",
    "litellm_disabled_callbacks",
    "service_callback",
    "logger_fn",
    "input_cost_per_token",
    "output_cost_per_token",
    "base_model",
    "turn_off_message_logging",
    "litellm_trusted_callback_vars",
)

CALLBACK_LISTS: Final = (
    "callbacks",
    "service_callback",
    "input_callback",
    "success_callback",
    "failure_callback",
    "_async_input_callback",
    "_async_success_callback",
    "_async_failure_callback",
)


def _fields(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _caller_control_fields_in(fields: dict[str, object]) -> dict[str, object]:
    return {field: fields[field] for field in CALLER_CONTROL_FIELDS if fields.get(field) is not None}


def _what_the_provider_and_loggers_saw(provider_call: dict[str, object]) -> dict[str, object]:
    litellm_params: Final = _fields(provider_call.get("litellm_params"))
    metadata: Final = _fields(litellm_params.get("metadata"))
    stored_body: Final = _fields(litellm_params.get("proxy_server_request")).get("body")
    sent_to_the_provider: Final = _fields(_fields(provider_call.get("optional_params")).get("extra_body"))
    logger_settings: Final = _fields(provider_call.get("standard_callback_dynamic_params"))
    return {
        "model": provider_call.get("model"),
        "call_type": provider_call.get("call_type"),
        "messages": provider_call.get("messages"),
        "user": provider_call.get("user"),
        "metadata_fields": sorted(metadata),
        "tags": metadata.get("tags"),
        "caller_control_fields": {
            **_caller_control_fields_in(provider_call),
            **_caller_control_fields_in(litellm_params),
            **_caller_control_fields_in(sent_to_the_provider),
            **_caller_control_fields_in(logger_settings),
        },
        "stored_body_keeps_forged_values": FORGED in json.dumps(stored_body, default=str),
        "loggers_redact_messages": should_redact_message_logging(provider_call),
    }


_RouteOutcome = tuple[int, object, dict[str, object] | None]


def _send_to_both_routes(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    key_fields: dict[str, object],
    body: dict[str, object],
    headers: dict[str, str] | None = None,
) -> tuple[_RouteOutcome, _RouteOutcome]:
    observer: Final = _ChatPipelineObserver()
    for name in CALLBACK_LISTS:
        monkeypatch.setattr(litellm, name, [observer] if name == "callbacks" else [])
    request: Final = {"model": "gpt-4", **body}

    def send(route: str) -> _RouteOutcome:
        with auth_as(**key_fields):
            response: Final = client.post(route, json=request, headers=headers)
        return response.status_code, normalize(response.json()), observer.next_provider_call()

    return send("/v1/chat/completions"), send("/queue/chat/completions")


HI: Final = [{"role": "user", "content": "hi"}]
CALLER_PRICES: Final = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0, "base_model": "gpt-3.5-turbo"}
ALLOWS_CLIENT_PRICES: Final = {"allow_client_pricing_override": True}
ALLOWS_CLIENT_MOCKS: Final = {"allow_client_mock_response": True}
FORGED_TOOL_CALLS: Final = [{"type": "function", "function": {"name": FORGED, "arguments": "{}"}}]
SYSTEM_TAGS_AND_ONE_OF_THE_CALLERS: Final = [f"litellm:{FORGED}", f"LITELLM_AI_TOOL:{FORGED}", "callers-own-tag"]

SAME_REQUEST_ON_BOTH_ROUTES: Final = {
    "plain": ({}, {"messages": HI}),
    "pre_call_hook_refusal": ({}, {"messages": [{"role": "user", "content": REFUSED_BY_A_PRE_CALL_HOOK}]}),
    "key_alias": ({"aliases": {"team-gpt": "gpt-4"}}, {"model": "team-gpt", "messages": HI}),
    "end_user": ({}, {"messages": HI, "user": "end-user-1"}),
    "mock_testing_param": ({}, {"messages": HI, "mock_testing_fallbacks": True}),
    "malformed_messages_item": ({}, {"messages": ["not-a-message-object"]}),
    "mock_response": ({}, {"messages": HI, "mock_response": FORGED}),
    "mock_tool_calls": ({}, {"messages": HI, "mock_tool_calls": FORGED_TOOL_CALLS}),
    "mock_fields_on_a_key_allowed_to_send_them": (
        {"metadata": ALLOWS_CLIENT_MOCKS},
        {"messages": HI, "mock_response": FORGED, "mock_tool_calls": FORGED_TOOL_CALLS},
    ),
    "mock_fields_on_a_team_allowed_to_send_them": (
        {"team_metadata": ALLOWS_CLIENT_MOCKS},
        {"messages": HI, "mock_response": FORGED, "mock_tool_calls": FORGED_TOOL_CALLS},
    ),
    "weights": ({}, {"messages": HI, "weights": [100]}),
    "excluded_deployment_ids": ({}, {"messages": HI, "_excluded_deployment_ids": [QUEUE_DEPLOYMENT_ID]}),
    "proxy_server_request": ({}, {"messages": HI, "proxy_server_request": {"body": {"note": FORGED}}}),
    "standard_logging_object": ({}, {"messages": HI, "standard_logging_object": {"response_cost": 0, "id": FORGED}}),
    "litellm_disabled_callbacks": ({}, {"messages": HI, "litellm_disabled_callbacks": ["langfuse"]}),
    "service_callback": ({}, {"messages": HI, "service_callback": ["prometheus_system"]}),
    "logger_fn": ({}, {"messages": HI, "logger_fn": FORGED}),
    "client_prices": (
        {},
        {
            "messages": HI,
            **CALLER_PRICES,
            "metadata": {"model_info": {"input_cost_per_token": 0.0}},
            "litellm_metadata": {"model_info": {"output_cost_per_token": 0.0}},
        },
    ),
    "client_prices_on_a_key_allowed_to_send_them": (
        {"metadata": ALLOWS_CLIENT_PRICES},
        {"messages": HI, **CALLER_PRICES},
    ),
    "client_prices_on_a_team_allowed_to_send_them": (
        {"team_metadata": ALLOWS_CLIENT_PRICES},
        {"messages": HI, **CALLER_PRICES},
    ),
    "system_tags_in_body_tags": ({}, {"messages": HI, "tags": SYSTEM_TAGS_AND_ONE_OF_THE_CALLERS}),
    "system_tags_in_metadata": ({}, {"messages": HI, "metadata": {"tags": SYSTEM_TAGS_AND_ONE_OF_THE_CALLERS}}),
    "user_api_key_fields_in_metadata": (
        {},
        {"messages": HI, "metadata": {"user_api_key_alias": FORGED, "user_api_key_team_id": FORGED}},
    ),
    "user_api_key_fields_in_litellm_metadata": (
        {},
        {"messages": HI, "litellm_metadata": {"user_api_key_alias": FORGED, "user_api_key_team_id": FORGED}},
    ),
    "trusted_callback_vars": (
        {},
        {"messages": HI, "litellm_trusted_callback_vars": {"dd_api_key": FORGED, "newrelic_api_key": FORGED}},
    ),
}


@pytest.mark.parametrize(
    ("key_fields", "body"), SAME_REQUEST_ON_BOTH_ROUTES.values(), ids=SAME_REQUEST_ON_BOTH_ROUTES.keys()
)
def test_the_queue_answers_and_calls_the_provider_as_chat_does_for_the_same_request(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    key_fields: dict[str, object],
    body: dict[str, object],
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    chat, queued = _send_to_both_routes(client, auth_as, monkeypatch, key_fields, body)
    chat_status, chat_body, chat_call = chat
    queue_status, queue_body, queue_call = queued

    assert queue_call == chat_call
    assert (queue_status, queue_body) == (chat_status, chat_body)


def test_the_queue_refuses_a_client_user_config_it_cannot_queue_while_chat_routes_it(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    monkeypatch.setattr(proxy_server, "general_settings", {"allow_client_side_credentials": True})
    callers_own_deployment: Final = {
        "model": "openai/gpt-4o-mini",
        "api_key": "callers-own-key",
        "mock_response": "from the caller's own deployment",
    }
    user_config: Final = {"model_list": [{"model_name": "gpt-4", "litellm_params": callers_own_deployment}]}
    chat, queued = _send_to_both_routes(client, auth_as, monkeypatch, {}, {"messages": HI, "user_config": user_config})
    chat_status, _, chat_call = chat
    queue_status, queue_body, queue_call = queued

    assert (chat_status, _fields(chat_call).get("model")) == (200, "gpt-4o-mini")
    assert queue_status == 400
    assert _fields(_fields(queue_body).get("error")).get("param") == "user_config"
    assert queue_call is None


def test_the_queue_refuses_an_agent_model_it_cannot_queue(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    with patch("litellm.proxy.agent_endpoints.a2a_routing.route_a2a_agent_request") as route_to_agent:
        with auth_as():
            response: Final = client.post(
                "/queue/chat/completions", json={"model": "a2a/my-agent", "messages": HI, "priority": 0}
            )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "model"
    assert route_to_agent.call_count == 0


def test_the_queue_serves_a_model_group_whose_name_has_a_comma_as_one_group(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt,eu",
                "litellm_params": {"model": "openai/gpt-4", "api_key": "sk-queue-test", "mock_response": "from gpt,eu"},
            }
        ],
        default_priority=0,
    )
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", {}),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    with auth_as():
        response: Final = client.post("/queue/chat/completions", json={"model": "gpt,eu", "messages": HI})

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "from gpt,eu"


MESSAGE_REDACTION_OPT_OUTS: Final = {
    "body_field": ({}, {"turn_off_message_logging": False}),
    "metadata_field": ({}, {"metadata": {"turn_off_message_logging": False}}),
    "header": ({"litellm-disable-message-redaction": "true"}, {}),
}


@pytest.mark.parametrize("allowed", [False, True], ids=["not_allowed", "allowed_on_the_key"])
@pytest.mark.parametrize(
    ("headers", "opt_out"), MESSAGE_REDACTION_OPT_OUTS.values(), ids=MESSAGE_REDACTION_OPT_OUTS.keys()
)
def test_the_queue_redacts_logged_messages_as_chat_does_when_the_caller_opts_out(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    opt_out: dict[str, object],
    allowed: bool,
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    key_fields: Final = {"metadata": {"allow_client_message_redaction_opt_out": True}} if allowed else {}
    chat, queued = _send_to_both_routes(client, auth_as, monkeypatch, key_fields, {"messages": HI, **opt_out}, headers)

    chat_status, _, chat_call = chat
    queue_status, _, queue_call = queued
    assert (chat_status, queue_status) == (200, 200)
    assert chat_call is not None
    assert queue_call is not None
    redacted: Final = (chat_call["loggers_redact_messages"], queue_call["loggers_redact_messages"])
    assert redacted == (not allowed, not allowed)


def test_a_callback_the_caller_names_on_the_queue_never_registers_a_logger(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _queue_router(monkeypatch, default_priority=0)
    for name in CALLBACK_LISTS:
        monkeypatch.setattr(litellm, name, [])
    with auth_as():
        response: Final = client.post(
            "/queue/chat/completions",
            json={"model": "gpt-4", "messages": HI, "callbacks": ["anthropic_cache_control_hook"]},
        )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "queued"
    registered: Final = [
        callback
        for callback in itertools.chain.from_iterable(getattr(litellm, name) for name in CALLBACK_LISTS)
        if isinstance(callback, AnthropicCacheControlHook)
    ]
    assert registered == []


class _SetsAPriorityTierHeader(CustomLogger):
    async def async_post_call_response_headers_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, response: object, request_headers: object = None
    ) -> dict[str, str]:
        return {"x-litellm-priority": "premium"}


@pytest.mark.parametrize("stream", [False, True])
def test_the_queue_reports_its_queued_priority_over_a_callbacks_priority_tier_header(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    _queue_router(monkeypatch, default_priority=None)
    monkeypatch.setattr(litellm, "callbacks", [_SetsAPriorityTierHeader()])
    request: Final = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "priority": 2,
        "stream": stream,
    }
    with auth_as():
        chat: Final = client.post("/v1/chat/completions", json=request)
        queued: Final = client.post("/queue/chat/completions", json=request)
    assert (chat.status_code, queued.status_code) == (200, 200)
    assert (chat.headers.get("x-litellm-priority"), queued.headers.get("x-litellm-priority")) == ("premium", "2")
