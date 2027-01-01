"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import litellm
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


_STREAM_BODY: Final = (
    'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],'
    '"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}\n\n'
    "data: [DONE]\n\n"
)
_MISTRAL: Final = "mistral/mistral-small-latest"
_OPENAI: Final = "openai/gpt-5.4-mini"
_WILDCARD_OPENAI: Final = "openai/gpt-5.4-nano"
_PROVIDER_URLS: Final = {
    _MISTRAL: "https://api.mistral.ai/v1/chat/completions",
    _OPENAI: "https://api.openai.com/v1/chat/completions",
}
_MALFORMED_STREAM_OPTIONS: Final = [5, "yes", [], True]


@pytest.fixture
def streaming_providers(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> Mapping[str, respx.Route]:
    routes: Final = {
        model: respx_mock.post(url).mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_STREAM_BODY)
        )
        for model, url in _PROVIDER_URLS.items()
    }
    router: Final = litellm.Router(
        model_list=[
            *(
                {"model_name": model, "litellm_params": {"model": model, "api_key": "fake-provider-key"}}
                for model in _PROVIDER_URLS
            ),
            {
                "model_name": "openai-dropping",
                "litellm_params": {"model": _OPENAI, "api_key": "fake-provider-key", "drop_params": True},
            },
            {
                "model_name": "mistral-dropping",
                "litellm_params": {"model": _MISTRAL, "api_key": "fake-provider-key", "drop_params": True},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "fake-provider-key", "drop_params": True},
            },
            {
                "model_name": "openai-configured",
                "litellm_params": {
                    "model": _OPENAI,
                    "api_key": "fake-provider-key",
                    "drop_params": True,
                    "stream_options": {"include_usage": True, "include_obfuscation": False},
                },
            },
        ],
        num_retries=2,
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", {}),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    return routes


def _stream(client, auth_as, model: str, **fields: object) -> httpx.Response:
    payload: Final = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": True, **fields}
    with auth_as():
        return client.post("/v1/chat/completions", json=payload)


def _frames_without_timestamps(text: str) -> list[object]:
    return [
        {key: value for key, value in json.loads(line).items() if key != "created"} if line != "[DONE]" else line
        for line in (frame.removeprefix("data: ") for frame in text.split("\n\n") if frame)
    ]


def _sent_stream_options(route: respx.Route) -> object:
    return json.loads(route.calls.last.request.content).get("stream_options", "<absent>")


@pytest.mark.parametrize("model", list(_PROVIDER_URLS))
@pytest.mark.parametrize("stream_options", _MALFORMED_STREAM_OPTIONS)
def test_a_stream_with_a_non_object_stream_options_is_a_400_that_never_calls_the_provider(
    client, auth_as, streaming_providers, model, stream_options
):
    response: Final = _stream(client, auth_as, model, stream_options=stream_options)

    assert response.status_code == 400
    assert "stream_options: Input should be a valid dictionary" in response.json()["error"]["message"]
    assert streaming_providers[model].call_count == 0


@pytest.mark.parametrize(
    ("model", "drop_fields"),
    [
        (_MISTRAL, {"drop_params": True}),
        (_OPENAI, {"drop_params": True}),
        (_OPENAI, {"additional_drop_params": ["stream_options"]}),
        ("openai-dropping", {}),
        (_WILDCARD_OPENAI, {}),
        ("openai-configured", {}),
        ("mistral-dropping", {}),
    ],
)
@pytest.mark.parametrize("stream_options", _MALFORMED_STREAM_OPTIONS)
@pytest.mark.parametrize(
    "general_settings",
    [{}, {"always_include_stream_usage": True}, {"always_include_stream_usage": False}],
    ids=["default", "always", "never"],
)
def test_a_dropped_non_object_stream_options_is_sent_and_answered_like_an_absent_one(
    client, auth_as, streaming_providers, monkeypatch, model, drop_fields, stream_options, general_settings
):
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    provider: Final = streaming_providers[
        _OPENAI
        if model in ("openai-dropping", _WILDCARD_OPENAI, "openai-configured")
        else _MISTRAL
        if model == "mistral-dropping"
        else model
    ]

    dropped: Final = _stream(client, auth_as, model, stream_options=stream_options, **drop_fields)
    sent_when_dropped: Final = _sent_stream_options(provider)
    absent: Final = _stream(client, auth_as, model, **drop_fields)

    assert dropped.status_code == absent.status_code == 200
    assert _frames_without_timestamps(dropped.text) == _frames_without_timestamps(absent.text)
    assert provider.call_count == 2
    assert sent_when_dropped == _sent_stream_options(provider)


_USAGE_STREAM_BODY: Final = (
    'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}]}\n\n'
    'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m","choices":[],'
    '"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}\n\n'
    "data: [DONE]\n\n"
)


@pytest.mark.parametrize(("model", "provider_body"), [(_MISTRAL, _STREAM_BODY), (_OPENAI, _USAGE_STREAM_BODY)])
@pytest.mark.parametrize("general_settings", [{}, {"always_include_stream_usage": False}], ids=["default", "never"])
def test_a_deployment_that_asks_for_stream_usage_keeps_a_choice_on_every_chunk_its_caller_gets(
    client, auth_as, respx_mock, monkeypatch, model, provider_body, general_settings
):
    respx_mock.post("https://usage.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=provider_body)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "usage-configured",
                "litellm_params": {
                    "model": model,
                    "api_key": "fake-provider-key",
                    "api_base": "https://usage.test/v1",
                    "stream_options": {"include_usage": True},
                },
            }
        ]
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", general_settings),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)

    response: Final = _stream(client, auth_as, "usage-configured")

    assert response.status_code == 200
    frames: Final = [frame for frame in _frames_without_timestamps(response.text) if frame != "[DONE]"]
    assert frames
    assert all(frame["choices"] for frame in frames)


@pytest.mark.parametrize("model", list(_PROVIDER_URLS))
@pytest.mark.parametrize("stream_options", [{"include_usage": True}, None])
def test_a_stream_with_an_object_or_null_stream_options_reaches_the_provider_once(
    client, auth_as, streaming_providers, model, stream_options
):
    response: Final = _stream(client, auth_as, model, stream_options=stream_options)

    assert response.status_code == 200
    assert response.text.endswith("data: [DONE]\n\n")
    assert streaming_providers[model].call_count == 1
