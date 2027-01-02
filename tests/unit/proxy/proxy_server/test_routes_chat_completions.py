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
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractContextManager
from queue import SimpleQueue
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import common_request_processing, proxy_server

from .conftest import MISTRAL_STREAM_USAGE, normalize

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

AuthAs = Callable[..., AbstractContextManager[object]]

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


def _streamed_chunks(
    client: TestClient,
    auth_as: AuthAs,
    model: str,
    user_agent: str,
    path: str = "/v1/chat/completions",
    **request: object,
) -> list[dict[str, object]]:
    payload = {"model": model, "messages": [{"role": "user", "content": "ping"}], "stream": True, **request}
    with auth_as():
        response = client.post(path, json=payload, headers={"user-agent": user_agent})
    *chunks, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert done == "data: [DONE]"
    return [json.loads(chunk.removeprefix("data: ")) for chunk in chunks]


def _usage_by_finish_reason(chunks: list[dict[str, object]]) -> list[tuple[object, dict[str, object]]]:
    return [
        (
            chunk["choices"][0]["finish_reason"] if chunk["choices"] else None,
            {key: usage[key] for key in MISTRAL_STREAM_USAGE},
        )
        for chunk in chunks
        if (usage := chunk.get("usage"))
    ]


@pytest.mark.parametrize(
    ("model", "user_agent", "general_settings", "usage"),
    [
        ("mistral-large-4-0", "mistral-client-python/Mistral-Vibe/3.2.9", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-python/3.5.0", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-typescript/4.3.0", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("gpt-5.4-mini", "mistral-client-python/Mistral-Vibe/3.2.9", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-python/Mistral-Vibe/3.2.9", {"always_include_stream_usage": False}, []),
        ("gpt-5.4-mini", "mistral-client-python/Mistral-Vibe/3.2.9", {"always_include_stream_usage": False}, []),
        ("mistral-large-4-0", "OpenAI/Python 2.8.1", {}, []),
        ("gpt-5.4-mini", "OpenAI/Python 2.8.1", {}, []),
    ],
    ids=[
        "vibe-mistral",
        "python-sdk-mistral",
        "typescript-sdk-mistral",
        "vibe-azure",
        "vibe-mistral-admin-turned-usage-off",
        "vibe-azure-admin-turned-usage-off",
        "openai-sdk-mistral",
        "openai-sdk-azure",
    ],
)
def test_a_mistral_sdk_client_gets_usage_on_the_finish_chunk_without_asking_for_it(
    client: TestClient,
    auth_as: AuthAs,
    mistral_and_azure_streams: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    user_agent: str,
    general_settings: dict[str, object],
    usage: list[tuple[object, dict[str, object]]],
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    chunks = _streamed_chunks(client, auth_as, model, user_agent)

    assert _usage_by_finish_reason(chunks) == usage
    assert all(chunk["choices"] for chunk in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert ("prompt_filter_results" in chunks[0]) == (model == "gpt-5.4-mini")


@pytest.mark.parametrize(
    "path",
    [
        "/chat/completions",
        "/engines/mistral-large-4-0/chat/completions",
        "/openai/deployments/mistral-large-4-0/chat/completions",
    ],
)
def test_every_chat_completions_alias_gives_a_mistral_sdk_client_usage(
    client: TestClient, auth_as: AuthAs, mistral_and_azure_streams: list[dict[str, object]], path: str
) -> None:
    chunks = _streamed_chunks(client, auth_as, "mistral-large-4-0", "mistral-client-python/3.5.0", path=path)

    assert _usage_by_finish_reason(chunks) == [("stop", MISTRAL_STREAM_USAGE)]


def test_a_mistral_sdk_client_gets_the_finish_chunk_before_a_callback_error_after_the_reply(
    client: TestClient,
    auth_as: AuthAs,
    mistral_and_azure_streams: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.utils import ProxyLogging

    class _FailsAfterTheReply(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: object, response: AsyncIterator[object], request_data: dict[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise RuntimeError("callback failed after the reply")

    monkeypatch.setattr(litellm, "callbacks", [_FailsAfterTheReply()])
    ProxyLogging._callback_capabilities_cache.clear()
    payload = {"model": "mistral-large-4-0", "messages": [{"role": "user", "content": "ping"}], "stream": True}
    with auth_as():
        response = client.post(
            "/v1/chat/completions", json=payload, headers={"user-agent": "mistral-client-python/3.5.0"}
        )
    ProxyLogging._callback_capabilities_cache.clear()
    raw_frames = response.text.split("\n\n")
    frames = [json.loads(frame.removeprefix("data: ")) for frame in raw_frames if frame.startswith("data: {")]

    assert [frame["choices"][0]["finish_reason"] for frame in frames if frame.get("choices")][-1] == "stop"
    assert "error" in frames[-1]


def _without_ids(chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in chunk.items() if key not in ("id", "created")} for chunk in chunks]


@pytest.mark.parametrize("model", ["mistral-large-4-0", "gpt-5.4-mini"])
@pytest.mark.parametrize(
    ("general_settings", "request_fields", "streams_usage"),
    [
        ({"always_include_stream_usage": True}, {}, True),
        ({}, {"stream_options": {"include_usage": True}}, True),
        ({}, {"stream_options": {"include_usage": False}}, False),
        ({}, {"stream_options": {}}, False),
    ],
    ids=["admin-turned-usage-on", "client-asked-for-usage", "client-turned-usage-off", "client-sent-empty-options"],
)
def test_a_mistral_sdk_client_that_set_stream_usage_gets_the_stream_any_client_gets(
    client: TestClient,
    auth_as: AuthAs,
    mistral_and_azure_streams: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    general_settings: dict[str, object],
    request_fields: dict[str, object],
    streams_usage: bool,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    openai_chunks = _streamed_chunks(client, auth_as, model, "OpenAI/Python 2.8.1", **request_fields)
    mistral_chunks = _streamed_chunks(client, auth_as, model, "mistral-client-python/3.5.0", **request_fields)

    assert _without_ids(mistral_chunks) == _without_ids(openai_chunks)
    assert any(chunk.get("usage") for chunk in mistral_chunks) == streams_usage


def test_a_mistral_sdk_client_gets_the_prompt_test_stream_any_client_gets(
    client: TestClient, auth_as: AuthAs, mistral_and_azure_streams: list[dict[str, object]]
) -> None:
    from litellm.proxy._types import LitellmUserRoles

    def streamed(user_agent: str) -> list[dict[str, object]]:
        with auth_as(LitellmUserRoles.PROXY_ADMIN):
            response = client.post(
                "/prompts/test",
                json={"dotprompt_content": "---\nmodel: mistral-large-4-0\n---\n\nUser: ping"},
                headers={"user-agent": user_agent},
            )
        assert response.status_code == 200
        frames = response.text.split("\n\n")
        return [json.loads(frame.removeprefix("data: ")) for frame in frames if frame.startswith("data: {")]

    openai_chunks = streamed("OpenAI/Python 2.8.1")
    mistral_chunks = streamed("mistral-client-python/3.5.0")

    assert openai_chunks
    assert _without_ids(mistral_chunks) == _without_ids(openai_chunks)


@pytest.mark.parametrize(
    "stream_options",
    [None, {"include_usage": False}, {"include_usage": True}],
    ids=["no-stream-options", "usage-off", "usage-on"],
)
def test_a_mistral_sdk_user_agent_sends_the_provider_the_request_any_client_sends(
    client: TestClient,
    auth_as: AuthAs,
    mistral_and_azure_streams: list[dict[str, object]],
    stream_options: dict[str, object] | None,
) -> None:
    request = {} if stream_options is None else {"stream_options": stream_options}
    for user_agent in ("OpenAI/Python 2.8.1", "mistral-client-python/3.5.0"):
        _streamed_chunks(client, auth_as, "gpt-5.4-mini", user_agent, **request)

    openai_request, mistral_request = mistral_and_azure_streams
    assert mistral_request == openai_request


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
    deployment_model: str = "openai/gpt-4o",
) -> tuple[list[dict[str, object]], Mapping[str, object], tuple[object, object]]:
    sent: Final = SimpleQueue[Mapping[str, object]]()
    respx_mock.post(f"{_USAGE_API_BASE}/chat/completions").mock(side_effect=_provider_stream(sent))
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": deployment_model, "api_base": _USAGE_API_BASE, "api_key": "usage-key"},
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


async def test_an_extra_body_opt_out_hides_the_usage_chunk_on_a_deployment_without_stream_options_support(
    app, auth_as, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    frames, sent, _ = await _stream_through_the_proxy(
        app,
        auth_as,
        monkeypatch,
        respx_mock,
        {},
        {"stream_options": {"include_usage": True}, "extra_body": {"stream_options": {"include_usage": False}}},
        _BilledTokensLogger(),
        deployment_model="deepinfra/openai/gpt-oss-120b",
    )

    assert (sent.get("stream_options") or {}).get("include_usage") is not False
    assert [frame["usage"] for frame in frames if frame.get("usage")] == []


async def test_a_proxy_that_never_includes_stream_usage_sends_the_extra_body_opt_out_as_sent(
    app, auth_as, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _, sent, _ = await _stream_through_the_proxy(
        app,
        auth_as,
        monkeypatch,
        respx_mock,
        {"always_include_stream_usage": False},
        {"extra_body": {"stream_options": {"include_usage": False}}},
        _BilledTokensLogger(),
    )

    assert sent["stream_options"] == {"include_usage": False}


async def test_a_deployment_without_stream_options_support_gets_the_callers_other_stream_options_without_the_opt_out(
    app, auth_as, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    frames, sent, _ = await _stream_through_the_proxy(
        app,
        auth_as,
        monkeypatch,
        respx_mock,
        {},
        {"extra_body": {"stream_options": {"include_usage": False, "continuous_usage_stats": True}}},
        _BilledTokensLogger(),
        deployment_model="deepinfra/openai/gpt-oss-120b",
    )

    assert sent["stream_options"] == {"continuous_usage_stats": True}
    assert [frame["usage"] for frame in frames if frame.get("usage")] == []
