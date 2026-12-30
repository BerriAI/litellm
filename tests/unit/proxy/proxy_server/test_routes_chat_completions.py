"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from queue import SimpleQueue
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import common_request_processing, proxy_server

from .conftest import normalize  # type: ignore[import-not-found]

HAPPY_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hello from mock"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def patched_chat(monkeypatch):
    """Stub chat-completions pipeline at ProxyBaseLLMRequestProcessing."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    async def _fake_process(self, *args, **kwargs):
        return dict(HAPPY_RESPONSE)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _fake_process,
    )
    yield


@pytest.fixture
def patched_chat_error(monkeypatch):
    """Variant that makes the pipeline raise -> 400 via _handle_llm_api_exception."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    from litellm.proxy._types import ProxyException

    async def _raise(self, *args, **kwargs):
        raise ValueError("boom")

    async def _handler(self, *, e, user_api_key_dict, proxy_logging_obj):
        return ProxyException(message="boom", type="bad_request_error", param="model", code=400)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _raise,
    )
    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "handle_llm_api_exception",
        _handler,
    )
    yield


_CHAT_PATHS = [
    "/v1/chat/completions",
    "/chat/completions",
    "/engines/gpt-4/chat/completions",
    "/openai/deployments/gpt-4/chat/completions",
]


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_happy_path(client, auth_as, patched_chat, path):
    """Pins all four ``POST .../chat/completions`` aliases (happy path).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "chat.completion",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello from mock"},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_an_azure_chat_stream_cut_answers_the_client_with_the_error_line_alone(client, auth_as, azure_stream_cut):
    payload = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with auth_as():
        response = client.post("/v1/chat/completions", json=payload)
    _, error_frame, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert json.loads(error_frame.removeprefix("data: "))["error"]["message"] == (
        "litellm.APIConnectionError: AzureException APIConnectionError - Response payload is not completed"
    )
    assert done == "data: [DONE]"


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_pipeline_error(client, auth_as, patched_chat_error, path):
    """Pins all four ``POST .../chat/completions`` aliases (error: 400).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 400
    assert "error" in response.json() or response.text != ""


_USAGE_API_BASE: Final = "https://stream-usage.openai.example/v1"
_PROVIDER_USAGE: Final = MappingProxyType({"prompt_tokens": 50, "completion_tokens": 87, "total_tokens": 137})


def _provider_stream(sent: SimpleQueue[Mapping[str, object]]) -> Callable[[httpx.Request], httpx.Response]:
    def respond(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        sent.put(body)
        stream_options: Final = body.get("stream_options") or {}
        chunk: Final = {"id": "chatcmpl-usage", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o"}
        deltas: Final = (
            {
                **chunk,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
            },
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        )
        usage: Final = ({**chunk, "choices": [], "usage": dict(_PROVIDER_USAGE)},)
        frames: Final = deltas + usage if stream_options.get("include_usage") is True else deltas
        sse: Final = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    return respond


class _BilledTokensLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed: Final = SimpleQueue[tuple[object, object]]()
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        logged: Final = kwargs.get("standard_logging_object")
        assert isinstance(logged, dict)
        self.billed.put((logged.get("prompt_tokens"), logged.get("completion_tokens")))
        self.logged.set()


@pytest.mark.parametrize(
    "stream_fields",
    [
        pytest.param({"extra_body": {"stream_options": {"include_usage": False}}}, id="extra-body-turns-usage-off"),
        pytest.param({"extra_body": {"stream_options": None}}, id="extra-body-nulls-stream-options"),
        pytest.param(
            {"stream_options": {"include_usage": True}, "extra_body": {"stream_options": {"include_usage": False}}},
            id="extra-body-overrides-top-level-usage-request",
        ),
    ],
)
async def _stream_through_the_proxy(
    app,
    auth_as,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    general_settings: Mapping[str, object],
    stream_fields: Mapping[str, object],
    logger: _BilledTokensLogger,
) -> tuple[list[dict[str, object]], Mapping[str, object], tuple[object, object]]:
    sent: Final = SimpleQueue[Mapping[str, object]]()
    respx_mock.post(f"{_USAGE_API_BASE}/chat/completions").mock(side_effect=_provider_stream(sent))
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "openai/gpt-4o", "api_base": _USAGE_API_BASE, "api_key": "usage-key"},
            }
        ]
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [logger])
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", dict(general_settings)),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    payload: Final = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        **stream_fields,
    }

    with auth_as():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as proxy:
            response: Final = await proxy.post("/v1/chat/completions", json=payload)
    await asyncio.wait_for(logger.logged.wait(), timeout=5)
    logger.logged.clear()

    assert response.status_code == 200
    frames: Final = [
        json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line.startswith("data: {")
    ]
    return frames, sent.get_nowait(), logger.billed.get_nowait()


@pytest.mark.parametrize(
    "stream_fields",
    [
        pytest.param({"extra_body": {"stream_options": {"include_usage": False}}}, id="extra-body-turns-usage-off"),
        pytest.param({"extra_body": {"stream_options": None}}, id="extra-body-nulls-stream-options"),
        pytest.param(
            {"stream_options": {"include_usage": True}, "extra_body": {"stream_options": {"include_usage": False}}},
            id="extra-body-overrides-top-level-usage-request",
        ),
    ],
)
async def test_a_chat_stream_whose_extra_body_turns_usage_off_still_bills_the_usage_the_provider_reports(
    app, auth_as, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, stream_fields: dict[str, object]
) -> None:
    frames, sent, billed = await _stream_through_the_proxy(
        app, auth_as, monkeypatch, respx_mock, {}, stream_fields, _BilledTokensLogger()
    )

    assert sent["stream_options"] == {"include_usage": True}
    assert billed == (_PROVIDER_USAGE["prompt_tokens"], _PROVIDER_USAGE["completion_tokens"])
    assert [frame["usage"] for frame in frames if frame.get("usage")] == []


def _usage_frame_choice_counts(frames: list[dict[str, object]]) -> list[object]:
    return [len(frame["choices"]) for frame in frames if frame.get("usage") and isinstance(frame["choices"], list)]


@pytest.mark.parametrize(
    "extra_body_stream_options",
    [pytest.param({"include_usage": False}, id="usage-off"), pytest.param(None, id="null")],
)
async def test_a_proxy_that_always_includes_stream_usage_keeps_the_usage_chunk_shape_when_extra_body_sets_stream_options(
    app,
    auth_as,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    extra_body_stream_options: dict[str, object] | None,
) -> None:
    always_include: Final = {"always_include_stream_usage": True}
    logger: Final = _BilledTokensLogger()
    without_extra_body, _, _ = await _stream_through_the_proxy(
        app, auth_as, monkeypatch, respx_mock, always_include, {}, logger
    )
    with_extra_body, _, _ = await _stream_through_the_proxy(
        app,
        auth_as,
        monkeypatch,
        respx_mock,
        always_include,
        {"extra_body": {"stream_options": extra_body_stream_options}},
        logger,
    )

    assert _usage_frame_choice_counts(without_extra_body)
    assert _usage_frame_choice_counts(with_extra_body) == _usage_frame_choice_counts(without_extra_body)
