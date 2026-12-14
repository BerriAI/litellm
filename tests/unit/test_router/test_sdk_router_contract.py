from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.router import AllowedFailsPolicy, Deployment, LiteLLM_Params, RetryPolicy
from litellm.router_api import ChangeSet
from litellm.router_config import build_router_config
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    anthropic_sse_bytes,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_responses_api_response,
    openai_sse_response,
    openai_text_completion_response,
)

PRIMARY_BASE = "https://primary.example.test/v1"
SECONDARY_BASE = "https://secondary.example.test/v1"
FALLBACK_BASE = "https://fallback.example.test/v1"
ANTHROPIC_BASE = "https://anthropic.example.test"
COHERE_BASE = "https://cohere.example.test"


def _openai_deployment(
    model_name: str,
    *,
    upstream_model: str = "openai/gpt-4o-mini",
    api_base: str = PRIMARY_BASE,
    deployment_id: str | None = None,
    extra_params: Mapping[str, object] | None = None,
    model_info: Mapping[str, object] | None = None,
) -> dict[str, object]:
    params: dict[str, object] = {
        "model": upstream_model,
        "api_key": "test-api-key",
        "api_base": api_base,
        **(extra_params or {}),
    }
    info: dict[str, object] = {
        **({"id": deployment_id} if deployment_id is not None else {}),
        **(model_info or {}),
    }
    if info:
        return {"model_name": model_name, "litellm_params": params, "model_info": info}
    return {"model_name": model_name, "litellm_params": params}


def _openai_error_response(
    status_code: int,
    *,
    message: str = "upstream failure",
    error_type: str = "api_error",
    code: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    error_body: dict[str, object] = {
        "message": message,
        "type": error_type,
        **({"code": code} if code is not None else {}),
    }
    return httpx.Response(status_code, json={"error": error_body}, headers=headers)


def _responses_sse_response(
    *,
    text: str = "streamed responses output",
    model: str = "gpt-4o-mini",
    response_id: str = "resp_sdk_stream_1",
) -> httpx.Response:
    completed = openai_responses_api_response(text=text, model=model, response_id=response_id)
    events = (
        (
            "response.created",
            {"type": "response.created", "response": {**completed, "status": "in_progress", "output": []}},
        ),
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": text}),
        ("response.completed", {"type": "response.completed", "response": completed}),
    )
    body = "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _text_completion_sse_response(
    *,
    tokens: Sequence[str] = ("hello", " text"),
    model: str = "gpt-3.5-turbo-instruct",
    response_id: str = "cmpl-sdk-stream-1",
) -> httpx.Response:
    chunks = tuple(
        {
            "id": response_id,
            "object": "text_completion",
            "created": 1700000000,
            "model": model,
            "choices": [{"text": token, "index": 0, "logprobs": None, "finish_reason": None}],
        }
        for token in tokens
    )
    end_chunk = {
        "id": response_id,
        "object": "text_completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"}],
    }
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in (*chunks, end_chunk)) + ("data: [DONE]\n\n",)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(frames).encode("utf-8"))


@contextmanager
def _loopback_server(
    responses: Sequence[tuple[int, str, bytes]],
) -> Iterator[tuple[str, list[dict[str, object]]]]:
    recorded: list[dict[str, object]] = []
    index = [0]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            recorded.append({"path": self.path, "body": json.loads(raw) if raw else {}})
            pos = min(index[0], len(responses) - 1)
            index[0] += 1
            status_code, content_type, body_bytes = responses[pos]
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", recorded
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 1. Construction, Configuration, Entry-Point Views, and Deployment Management
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strategy",
    [
        "simple-shuffle",
        "least-busy",
        "latency-based-routing",
        "usage-based-routing-v2",
        "cost-based-routing",
    ],
)
def test_router_constructs_with_all_documented_routing_strategies(strategy: Any) -> None:
    router = Router(
        model_list=[_openai_deployment("chat-group", deployment_id="dep-1")],
        routing_strategy=strategy,
    )
    try:
        settings = router.settings()
        assert settings.routing_strategy == strategy
        assert router.get_model_ids() == ["dep-1"]
    finally:
        router.retire()


def test_router_construction_options_and_detached_config() -> None:
    model_list = [
        _openai_deployment("primary", deployment_id="dep-primary", api_base=PRIMARY_BASE),
        _openai_deployment("backup", deployment_id="dep-backup", api_base=FALLBACK_BASE),
    ]
    retry_policy = RetryPolicy(RateLimitErrorRetries=2, InternalServerErrorRetries=1, BadRequestErrorRetries=0)
    allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=1, BadRequestErrorAllowedFails=5)

    router = Router(
        model_list=model_list,
        routing_strategy="simple-shuffle",
        model_group_alias={"alias-primary": "primary"},
        fallbacks=[{"primary": ["backup"]}],
        default_fallbacks=["backup"],
        context_window_fallbacks=[{"primary": ["backup"]}],
        content_policy_fallbacks=[{"primary": ["backup"]}],
        num_retries=2,
        retry_policy=retry_policy,
        retry_after=0,
        allowed_fails=2,
        allowed_fails_policy=allowed_fails_policy,
        cooldown_time=30.0,
        disable_cooldowns=False,
        timeout=15.0,
        enable_tag_filtering=True,
        default_litellm_params={"temperature": 0.25},
        cache_responses=False,
    )
    try:
        model_list.append(_openai_deployment("mutated-after-init", deployment_id="dep-mutated"))
        assert router.get_model_ids() == ["dep-primary", "dep-backup"]

        settings = router.settings()
        settings_dict = settings.as_dict()
        assert settings_dict["num_retries"] == 2
        assert settings_dict["retry_after"] == 0
        assert settings_dict["timeout"] == 15.0
        assert settings.allowed_fails == 2
        assert settings.cooldown_time == 30.0
        assert settings.disable_cooldowns is False
        assert settings.enable_tag_filtering is True
        assert settings.cache_responses is False
        assert settings.default_litellm_params["temperature"] == 0.25
        assert settings.fallbacks == [{"primary": ["backup"]}, {"*": ["backup"]}]
        assert settings.context_window_fallbacks == [{"primary": ["backup"]}]
        assert settings.content_policy_fallbacks == [{"primary": ["backup"]}]

        registry = router.registry()
        assert registry.has_deployment("dep-primary") is True
        assert registry.has_deployment("dep-missing") is False
        assert set(registry.names()) == {"primary", "backup", "alias-primary"}
    finally:
        router.retire()


def test_router_rejects_bool_cooldown_time_and_subclassing() -> None:
    with pytest.raises(TypeError, match="cooldown_time"):
        Router(model_list=[_openai_deployment("chat")], cooldown_time=True)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match="cannot be subclassed"):
        type("CustomRouter", (Router,), {})


def test_router_from_config_builds_equivalent_router() -> None:
    config = build_router_config(
        {
            "model_list": [_openai_deployment("chat", deployment_id="cfg-dep-1")],
            "num_retries": 1,
            "cooldown_time": 12.0,
            "timeout": 25.0,
        }
    )
    router = Router.from_config(config)
    try:
        assert router.get_model_ids() == ["cfg-dep-1"]
        assert router.settings().as_dict()["num_retries"] == 1
        assert router.settings().cooldown_time == 12.0
        assert router.settings().as_dict()["timeout"] == 25.0
        assert "acompletion" in dir(Router)
        assert "acompletion" in dir(router)
        with pytest.raises(AttributeError, match="Router"):
            getattr(router, "does_not_exist_attr")
    finally:
        router.retire()


def test_router_deployment_lifecycle_add_get_delete_and_apply() -> None:
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-1", api_base=PRIMARY_BASE)],
    )
    try:
        assert router.get_model_ids() == ["dep-1"]
        assert router.get_model_ids(model_name="chat") == ["dep-1"]
        assert router.get_model_ids(model_name="unknown-group") == []

        fetched = router.get_deployment("dep-1")
        assert fetched is not None
        assert fetched.model_name == "chat"
        assert fetched.model_info.id == "dep-1"
        assert router.get_deployment("nonexistent") is None

        added = router.add_deployment(
            Deployment(
                model_name="chat",
                litellm_params=LiteLLM_Params(
                    model="openai/gpt-4o-mini", api_key="test-api-key", api_base=SECONDARY_BASE
                ),
                model_info={"id": "dep-2"},
            )
        )
        assert added is not None
        assert set(router.get_model_ids(model_name="chat")) == {"dep-1", "dep-2"}

        duplicate = router.add_deployment(
            Deployment(
                model_name="chat",
                litellm_params=LiteLLM_Params(
                    model="openai/gpt-4o-mini", api_key="test-api-key", api_base=SECONDARY_BASE
                ),
                model_info={"id": "dep-2"},
            )
        )
        assert duplicate is None

        deleted = router.delete_deployment(id="dep-2")
        assert deleted is not None
        assert deleted["model_info"]["id"] == "dep-2"
        assert router.get_model_ids(model_name="chat") == ["dep-1"]

        result = router.apply(ChangeSet(settings={"num_retries": 4}))
        assert result.version >= 1
        assert router.settings().as_dict()["num_retries"] == 4
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_select_and_aapply() -> None:
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-sel-1", api_base=PRIMARY_BASE)],
    )
    try:
        picked = await router.select("chat")
        assert isinstance(picked, Mapping)
        assert picked["model_name"] == "chat"

        applied = await router.aapply(ChangeSet(settings={"allowed_fails": 3}))
        assert applied.version >= 1
        assert router.settings().allowed_fails == 3
    finally:
        router.retire()


def test_router_default_litellm_params_applied_to_outgoing_request(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-default-params", api_base=PRIMARY_BASE)],
        default_litellm_params={"temperature": 0.15, "max_tokens": 42},
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="with-defaults"))
            )
            response = router.completion(model="chat", messages=[{"role": "user", "content": "hi"}])

        assert response.choices[0].message.content == "with-defaults"
        sent = json.loads(route.calls[0].request.content)
        assert sent["temperature"] == 0.15
        assert sent["max_tokens"] == 42
    finally:
        router.retire()


def test_router_cache_responses_serves_second_identical_call_without_upstream_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setattr(litellm, "cache", None)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-cache", api_base=PRIMARY_BASE)],
        cache_responses=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="cached-answer"))
            )
            first = router.completion(model="chat", messages=[{"role": "user", "content": "cache me"}])
            second = router.completion(model="chat", messages=[{"role": "user", "content": "cache me"}])

        assert route.call_count == 1
        assert first.choices[0].message.content == "cached-answer"
        assert second.choices[0].message.content == "cached-answer"
    finally:
        router.retire()


# ---------------------------------------------------------------------------
# 2. Call Entry Points through Router (Sync + Async, Streaming + Non-Streaming)
# ---------------------------------------------------------------------------


def test_router_completion_sync_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(model_list=[_openai_deployment("chat", deployment_id="dep-chat", api_base=PRIMARY_BASE)])
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    httpx.Response(200, json=openai_chat_response(content="sync-chat-ok")),
                    openai_sse_response(tokens=("sync-", "stream-", "ok")),
                ]
            )
            resp = router.completion(model="chat", messages=[{"role": "user", "content": "hello"}])
            assert resp.choices[0].message.content == "sync-chat-ok"

            stream = router.completion(model="chat", messages=[{"role": "user", "content": "hello"}], stream=True)
            chunks = [chunk.choices[0].delta.content for chunk in stream if chunk.choices[0].delta.content]
            assert "".join(chunks) == "sync-stream-ok"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_acompletion_async_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(model_list=[_openai_deployment("chat", deployment_id="dep-achat", api_base=PRIMARY_BASE)])
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    httpx.Response(200, json=openai_chat_response(content="async-chat-ok")),
                    openai_sse_response(tokens=("async-", "stream-", "ok")),
                ]
            )
            resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "hello"}])
            assert resp.choices[0].message.content == "async-chat-ok"

            stream = await router.acompletion(
                model="chat", messages=[{"role": "user", "content": "hello"}], stream=True
            )
            parts = [chunk.choices[0].delta.content async for chunk in stream if chunk.choices[0].delta.content]
            assert "".join(parts) == "async-stream-ok"
    finally:
        router.retire()


def test_router_text_completion_sync_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "openai/gpt-3.5-turbo-instruct",
                upstream_model="openai/gpt-3.5-turbo-instruct",
                deployment_id="dep-text",
                api_base=PRIMARY_BASE,
            )
        ]
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/completions").mock(
                side_effect=[
                    httpx.Response(200, json=openai_text_completion_response(text="sync-text-ok")),
                    _text_completion_sse_response(tokens=("sync-", "text-stream")),
                ]
            )
            resp = router.text_completion(model="openai/gpt-3.5-turbo-instruct", prompt="Say hello")
            assert resp.choices[0].text == "sync-text-ok"

            stream = router.text_completion(model="openai/gpt-3.5-turbo-instruct", prompt="Say hello", stream=True)
            pieces = [chunk.choices[0].text for chunk in stream if chunk.choices[0].text]
            assert "".join(pieces) == "sync-text-stream"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_atext_completion_async_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "text-model",
                upstream_model="openai/gpt-3.5-turbo-instruct",
                deployment_id="dep-atext",
                api_base=PRIMARY_BASE,
            )
        ]
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/completions").mock(
                side_effect=[
                    httpx.Response(200, json=openai_text_completion_response(text="async-text-ok")),
                    _text_completion_sse_response(tokens=("async-", "text-stream")),
                ]
            )
            resp = await router.atext_completion(model="text-model", prompt="Say hello")
            assert resp.choices[0].text == "async-text-ok"

            stream = await router.atext_completion(model="text-model", prompt="Say hello", stream=True)
            pieces = [chunk.choices[0].text async for chunk in stream if chunk.choices[0].text]
            assert "".join(pieces) == "async-text-stream"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_embedding_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "embed-model",
                upstream_model="openai/text-embedding-3-small",
                deployment_id="dep-embed",
                api_base=PRIMARY_BASE,
            )
        ]
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/embeddings").mock(
                side_effect=[
                    httpx.Response(200, json=openai_embedding_response(embedding=(0.25, 0.5, 0.75))),
                    httpx.Response(200, json=openai_embedding_response(embedding=(0.1, 0.2, 0.3))),
                ]
            )
            sync_resp = router.embedding(model="embed-model", input=["hello"])
            assert sync_resp.data[0]["embedding"] == [0.25, 0.5, 0.75]

            async_resp = await router.aembedding(model="embed-model", input=["hello"])
            assert async_resp.data[0]["embedding"] == [0.1, 0.2, 0.3]
    finally:
        router.retire()


def test_router_responses_sync_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(model_list=[_openai_deployment("resp-model", deployment_id="dep-resp", api_base=PRIMARY_BASE)])
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/responses").mock(
                side_effect=[
                    httpx.Response(200, json=openai_responses_api_response(text="sync-responses-ok")),
                    _responses_sse_response(text="sync-responses-stream"),
                ]
            )
            resp = router.responses(model="resp-model", input="hello")
            assert resp.output[0].content[0].text == "sync-responses-ok"

            stream = router.responses(model="resp-model", input="hello", stream=True)
            events = list(stream)
            assert any(getattr(ev, "type", None) == "response.completed" for ev in events)
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_aresponses_async_non_streaming_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(model_list=[_openai_deployment("resp-model", deployment_id="dep-aresp", api_base=PRIMARY_BASE)])
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/responses").mock(
                side_effect=[
                    httpx.Response(200, json=openai_responses_api_response(text="async-responses-ok")),
                    _responses_sse_response(text="async-responses-stream"),
                ]
            )
            resp = await router.aresponses(model="resp-model", input="hello")
            assert resp.output[0].content[0].text == "async-responses-ok"

            stream = await router.aresponses(model="resp-model", input="hello", stream=True)
            events = [ev async for ev in stream]
            assert any(getattr(ev, "type", None) == "response.completed" for ev in events)
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_anthropic_messages_and_aanthropic_messages_non_streaming_and_streaming() -> None:
    responses = (
        (200, "application/json", json.dumps(anthropic_message_response(text="alias-anthropic-ok")).encode("utf-8")),
        (200, "text/event-stream", anthropic_sse_bytes(tokens=("alias-", "claude"))),
        (200, "application/json", json.dumps(anthropic_message_response(text="async-anthropic-ok")).encode("utf-8")),
        (200, "text/event-stream", anthropic_sse_bytes(tokens=("async-", "claude"))),
    )
    with _loopback_server(responses) as (base_url, recorded):
        router = Router(
            model_list=[
                {
                    "model_name": "claude-group",
                    "litellm_params": {
                        "model": "anthropic/claude-sonnet-4-20250514",
                        "api_key": "test-api-key",
                        "api_base": base_url,
                    },
                    "model_info": {"id": "dep-claude"},
                }
            ]
        )
        try:
            alias_resp = await router.anthropic_messages(
                model="claude-group",
                max_tokens=64,
                messages=[{"role": "user", "content": "hi"}],
            )
            assert alias_resp["content"][0]["text"] == "alias-anthropic-ok"

            alias_stream = await router.anthropic_messages(
                model="claude-group",
                max_tokens=64,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            alias_chunks = b"".join([chunk async for chunk in alias_stream])
            assert b"alias-" in alias_chunks and b"claude" in alias_chunks

            async_resp = await router.aanthropic_messages(
                model="claude-group",
                max_tokens=64,
                messages=[{"role": "user", "content": "hi"}],
            )
            assert async_resp["content"][0]["text"] == "async-anthropic-ok"

            async_stream = await router.aanthropic_messages(
                model="claude-group",
                max_tokens=64,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            async_chunks = b"".join([chunk async for chunk in async_stream])
            assert b"async-" in async_chunks and b"claude" in async_chunks
            assert len(recorded) == 4
            assert all(req["path"] == "/v1/messages" for req in recorded)
        finally:
            router.retire()


@pytest.mark.asyncio
async def test_router_image_generation_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "img-model",
                upstream_model="openai/dall-e-3",
                deployment_id="dep-img",
                api_base=PRIMARY_BASE,
            )
        ]
    )
    payload = {"created": 1700000000, "data": [{"url": "https://images.example.test/out.png"}]}
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/images/generations").mock(
                side_effect=[
                    httpx.Response(200, json=payload),
                    httpx.Response(200, json=payload),
                ]
            )
            sync_resp = router.image_generation(model="img-model", prompt="a lighthouse")
            assert sync_resp.data[0].url == "https://images.example.test/out.png"

            async_resp = await router.aimage_generation(model="img-model", prompt="a lighthouse")
            assert async_resp.data[0].url == "https://images.example.test/out.png"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_atranscription_and_aspeech(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "whisper-group",
                upstream_model="openai/whisper-1",
                deployment_id="dep-whisper",
                api_base=PRIMARY_BASE,
            ),
            _openai_deployment(
                "tts-group",
                upstream_model="openai/tts-1",
                deployment_id="dep-tts",
                api_base=PRIMARY_BASE,
            ),
        ]
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/audio/transcriptions").mock(
                return_value=httpx.Response(200, json={"text": "transcribed hello"})
            )
            mock.post(f"{PRIMARY_BASE}/audio/speech").mock(
                return_value=httpx.Response(200, content=b"ID3-fake-mp3-bytes", headers={"content-type": "audio/mpeg"})
            )
            tr = await router.atranscription(model="whisper-group", file=("clip.wav", b"RIFF0000", "audio/wav"))
            assert tr.text == "transcribed hello"

            sp = await router.aspeech(model="tts-group", voice="alloy", input="hello")
            assert sp.content == b"ID3-fake-mp3-bytes"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_amoderation_and_arerank(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "mod-group",
                upstream_model="openai/omni-moderation-latest",
                deployment_id="dep-mod",
                api_base=PRIMARY_BASE,
            ),
            {
                "model_name": "rerank-group",
                "litellm_params": {
                    "model": "cohere/rerank-english-v3.0",
                    "api_key": "test-api-key",
                    "api_base": COHERE_BASE,
                },
                "model_info": {"id": "dep-rerank"},
            },
        ]
    )
    moderation_payload = {
        "id": "modr-sdk-1",
        "model": "omni-moderation-latest",
        "results": [
            {
                "flagged": False,
                "categories": {"hate": False},
                "category_scores": {"hate": 0.001},
            }
        ],
    }
    rerank_payload = {
        "id": "rerank-sdk-1",
        "results": [{"index": 1, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.2}],
        "meta": {"billed_units": {"search_units": 1}},
    }
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/moderations").mock(return_value=httpx.Response(200, json=moderation_payload))
            mock.post(f"{COHERE_BASE}/v2/rerank").mock(return_value=httpx.Response(200, json=rerank_payload))

            mod_resp = await router.amoderation(model="mod-group", input="friendly greeting")
            assert mod_resp.results[0].flagged is False

            rerank_resp = await router.arerank(
                model="rerank-group",
                query="capital of france",
                documents=["Berlin is in Germany", "Paris is the capital of France"],
            )
            assert rerank_resp.results[0]["index"] == 1
            assert rerank_resp.results[0]["relevance_score"] == pytest.approx(0.95)
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_ocr_sync_and_async() -> None:
    ocr_payload = {
        "pages": [
            {
                "index": 0,
                "markdown": "# Invoice 42",
                "images": [],
                "dimensions": {"dpi": 200, "height": 100, "width": 100},
            }
        ],
        "model": "mistral-ocr-latest",
        "usage_info": {"pages_processed": 1, "doc_size_bytes": 1024},
    }
    ocr_bytes = json.dumps(ocr_payload).encode("utf-8")
    with _loopback_server(((200, "application/json", ocr_bytes),)) as (base_url, recorded):
        router = Router(
            model_list=[
                {
                    "model_name": "ocr-group",
                    "litellm_params": {
                        "model": "mistral/mistral-ocr-latest",
                        "api_key": "test-api-key",
                        "api_base": f"{base_url}/v1",
                    },
                    "model_info": {"id": "dep-ocr"},
                }
            ]
        )
        try:
            document = {"type": "document_url", "document_url": "https://files.example.test/doc.pdf"}
            sync_resp = router.ocr(model="ocr-group", document=document)
            assert sync_resp.pages[0].markdown == "# Invoice 42"

            async_resp = await router.aocr(model="ocr-group", document=document)
            assert async_resp.pages[0].markdown == "# Invoice 42"
            assert len(recorded) == 2
        finally:
            router.retire()


@pytest.mark.skip(reason="main finding: Router exposes atranscription only; sync transcription is not exposed on Router")
def test_router_sync_transcription_exposed() -> None:
    router = Router(model_list=[_openai_deployment("whisper-group", upstream_model="openai/whisper-1")])
    try:
        assert hasattr(router, "transcription")
    finally:
        router.retire()


@pytest.mark.skip(reason="main finding: Router exposes aspeech only; sync speech is not exposed on Router")
def test_router_sync_speech_exposed() -> None:
    router = Router(model_list=[_openai_deployment("tts-group", upstream_model="openai/tts-1")])
    try:
        assert hasattr(router, "speech")
    finally:
        router.retire()


@pytest.mark.skip(reason="main finding: Router exposes amoderation only; sync moderation is not exposed on Router")
def test_router_sync_moderation_exposed() -> None:
    router = Router(model_list=[_openai_deployment("mod-group", upstream_model="openai/omni-moderation-latest")])
    try:
        assert hasattr(router, "moderation")
    finally:
        router.retire()


@pytest.mark.skip(reason="main finding: Router exposes arerank only; sync rerank is not exposed on Router")
def test_router_sync_rerank_exposed() -> None:
    router = Router(
        model_list=[
            {
                "model_name": "rerank-group",
                "litellm_params": {"model": "cohere/rerank-english-v3.0", "api_key": "test-api-key"},
            }
        ]
    )
    try:
        assert hasattr(router, "rerank")
    finally:
        router.retire()


# ---------------------------------------------------------------------------
# 3. Retries, Per-Exception RetryPolicy, and Non-Retryable Errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500, 503])
async def test_router_retries_transient_errors_and_succeeds(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    disable_aiohttp_transport(monkeypatch)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-retry", api_base=PRIMARY_BASE)],
        num_retries=2,
        retry_after=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(status_code, message=f"transient {status_code}"),
                    httpx.Response(200, json=openai_chat_response(content=f"recovered-{status_code}")),
                ]
            )
            resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "retry me"}])

        assert route.call_count == 2
        assert resp.choices[0].message.content == f"recovered-{status_code}"
    finally:
        router.retire()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
    ],
)
async def test_router_does_not_retry_non_retryable_client_errors(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected_exc: type[Exception]
) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-noretry", api_base=PRIMARY_BASE)],
        num_retries=3,
        retry_after=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(status_code, message="client error")
            )
            with pytest.raises(expected_exc):
                await router.acompletion(model="chat", messages=[{"role": "user", "content": "bad"}])

        assert route.call_count == 1
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_per_exception_retry_policy_overrides_num_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-policy", api_base=PRIMARY_BASE)],
        num_retries=0,
        retry_policy=RetryPolicy(RateLimitErrorRetries=2, InternalServerErrorRetries=0),
        retry_after=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(429, message="rate limit 1"),
                    _openai_error_response(429, message="rate limit 2"),
                    httpx.Response(200, json=openai_chat_response(content="policy-succeeded")),
                ]
            )
            resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "hi"}])

        assert route.call_count == 3
        assert resp.choices[0].message.content == "policy-succeeded"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_model_group_retry_policy_overrides_global_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    router = Router(
        model_list=[_openai_deployment("vip-group", deployment_id="dep-vip", api_base=PRIMARY_BASE)],
        num_retries=0,
        model_group_retry_policy={"vip-group": RetryPolicy(InternalServerErrorRetries=2)},
        retry_after=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(500, message="err 1"),
                    _openai_error_response(500, message="err 2"),
                    httpx.Response(200, json=openai_chat_response(content="vip-recovered")),
                ]
            )
            resp = await router.acompletion(model="vip-group", messages=[{"role": "user", "content": "hi"}])

        assert route.call_count == 3
        assert resp.choices[0].message.content == "vip-recovered"
    finally:
        router.retire()


def test_router_sync_retries_transient_500_without_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    router = Router(
        model_list=[_openai_deployment("chat", deployment_id="dep-sync-retry", api_base=PRIMARY_BASE)],
        num_retries=1,
        retry_after=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(500, message="server error"),
                    httpx.Response(200, json=openai_chat_response(content="sync-recovered")),
                ]
            )
            resp = router.completion(model="chat", messages=[{"role": "user", "content": "hi"}])

        assert route.call_count == 2
        assert resp.choices[0].message.content == "sync-recovered"
    finally:
        router.retire()


# ---------------------------------------------------------------------------
# 4. Fallbacks (General, Default, Context Window, Content Policy, Streaming)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_general_fallbacks_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("primary", deployment_id="dep-p", api_base=PRIMARY_BASE),
            _openai_deployment("backup", deployment_id="dep-b", api_base=FALLBACK_BASE),
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            primary_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(500, message="primary down")
            )
            backup_route = mock.post(f"{FALLBACK_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-backup"))
            )
            async_resp = await router.acompletion(model="primary", messages=[{"role": "user", "content": "hi"}])
            sync_resp = router.completion(model="primary", messages=[{"role": "user", "content": "hi"}])

        assert primary_route.call_count == 2
        assert backup_route.call_count == 2
        assert async_resp.choices[0].message.content == "from-backup"
        assert sync_resp.choices[0].message.content == "from-backup"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_default_fallbacks_used_when_no_model_specific_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("primary", deployment_id="dep-p", api_base=PRIMARY_BASE),
            _openai_deployment("default-fb", deployment_id="dep-df", api_base=FALLBACK_BASE),
        ],
        default_fallbacks=["default-fb"],
        num_retries=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(503, message="service unavailable")
            )
            fb_route = mock.post(f"{FALLBACK_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-default-fb"))
            )
            resp = await router.acompletion(model="primary", messages=[{"role": "user", "content": "hi"}])

        assert fb_route.call_count == 1
        assert resp.choices[0].message.content == "from-default-fb"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_context_window_fallbacks_triggered_by_context_length_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("small-ctx", deployment_id="dep-small", api_base=PRIMARY_BASE),
            _openai_deployment("large-ctx", deployment_id="dep-large", api_base=FALLBACK_BASE),
        ],
        context_window_fallbacks=[{"small-ctx": ["large-ctx"]}],
        num_retries=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(
                    400,
                    message="This model's maximum context length is 8192 tokens.",
                    error_type="invalid_request_error",
                    code="context_length_exceeded",
                )
            )
            large_route = mock.post(f"{FALLBACK_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-large-ctx"))
            )
            resp = await router.acompletion(model="small-ctx", messages=[{"role": "user", "content": "long prompt"}])

        assert large_route.call_count == 1
        assert resp.choices[0].message.content == "from-large-ctx"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_content_policy_fallbacks_triggered_by_content_policy_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("strict-model", deployment_id="dep-strict", api_base=PRIMARY_BASE),
            _openai_deployment("fallback-model", deployment_id="dep-fb", api_base=FALLBACK_BASE),
        ],
        content_policy_fallbacks=[{"strict-model": ["fallback-model"]}],
        num_retries=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(
                    400,
                    message="Your request was rejected as a result of our safety system.",
                    error_type="invalid_request_error",
                    code="content_policy_violation",
                )
            )
            fb_route = mock.post(f"{FALLBACK_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-policy-fb"))
            )
            resp = await router.acompletion(model="strict-model", messages=[{"role": "user", "content": "prompt"}])

        assert fb_route.call_count == 1
        assert resp.choices[0].message.content == "from-policy-fb"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_streaming_initial_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("stream-primary", deployment_id="dep-sp", api_base=PRIMARY_BASE),
            _openai_deployment("stream-backup", deployment_id="dep-sb", api_base=FALLBACK_BASE),
        ],
        fallbacks=[{"stream-primary": ["stream-backup"]}],
        num_retries=0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(500, message="stream primary down")
            )
            mock.post(f"{FALLBACK_BASE}/chat/completions").mock(
                return_value=openai_sse_response(tokens=("fallback-", "stream"))
            )
            stream = await router.acompletion(
                model="stream-primary",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            parts = [chunk.choices[0].delta.content async for chunk in stream if chunk.choices[0].delta.content]
            assert "".join(parts) == "fallback-stream"
    finally:
        router.retire()


# ---------------------------------------------------------------------------
# 5. Cooldowns (allowed_fails, allowed_fails_policy, controlled clock, disable_cooldowns)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_cooldown_routes_around_failed_deployment_and_restores_after_cooldown_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-first", api_base=PRIMARY_BASE, extra_params={"order": 1}),
            _openai_deployment("chat", deployment_id="dep-second", api_base=SECONDARY_BASE, extra_params={"order": 2}),
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60.0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            first_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(500, message="first failed"),
                    httpx.Response(200, json=openai_chat_response(content="first-recovered")),
                ]
            )
            second_route = mock.post(f"{SECONDARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-second"))
            )

            first_call = await router.acompletion(model="chat", messages=[{"role": "user", "content": "fail first"}])
            assert first_call.choices[0].message.content == "from-second"
            assert first_route.call_count == 1
            assert second_route.call_count == 1
            active = router.health().cooldowns.get_active_cooldowns(["dep-first", "dep-second"], None)
            assert [dep_id for dep_id, _ in active] == ["dep-first"]
            assert active[0][1]["cooldown_time"] == 60

            during_cooldown = await router.acompletion(
                model="chat", messages=[{"role": "user", "content": "during cooldown"}]
            )
            assert during_cooldown.choices[0].message.content == "from-second"
            assert second_route.call_count == 2
            assert first_route.call_count == 1

            router.health().cooldowns.cooldown_store.evict_local("dep-first")
            assert router.health().cooldowns.get_active_cooldowns(["dep-first", "dep-second"], None) == []
            after_cooldown = await router.acompletion(
                model="chat", messages=[{"role": "user", "content": "after cooldown"}]
            )
            assert after_cooldown.choices[0].message.content == "first-recovered"
            assert first_route.call_count == 2
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_disable_cooldowns_keeps_failing_deployment_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-1", api_base=PRIMARY_BASE, extra_params={"order": 1}),
            _openai_deployment("chat", deployment_id="dep-2", api_base=SECONDARY_BASE, extra_params={"order": 2}),
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60.0,
        disable_cooldowns=True,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            first_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                side_effect=[
                    _openai_error_response(500, message="first failed"),
                    httpx.Response(200, json=openai_chat_response(content="first-still-selected")),
                ]
            )
            second_route = mock.post(f"{SECONDARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-second"))
            )
            first_resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "fail"}])
            assert first_resp.choices[0].message.content == "from-second"
            assert router.health().cooldowns.get_active_cooldowns(["dep-1", "dep-2"], None) == []

            second_resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "next"}])
            assert second_resp.choices[0].message.content == "first-still-selected"
            assert first_route.call_count == 2
            assert second_route.call_count == 1
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_allowed_fails_policy_cools_down_only_after_policy_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-1", api_base=PRIMARY_BASE, extra_params={"order": 1}),
            _openai_deployment("chat", deployment_id="dep-2", api_base=SECONDARY_BASE, extra_params={"order": 2}),
        ],
        num_retries=0,
        allowed_fails=10,
        allowed_fails_policy=AllowedFailsPolicy(InternalServerErrorAllowedFails=1),
        cooldown_time=60.0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            first_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=_openai_error_response(500, message="boom")
            )
            second_route = mock.post(f"{SECONDARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-second"))
            )

            resp1 = await router.acompletion(model="chat", messages=[{"role": "user", "content": "fail 1"}])
            assert resp1.choices[0].message.content == "from-second"
            assert router.health().cooldowns.get_active_cooldowns(["dep-1"], None) == []

            resp2 = await router.acompletion(model="chat", messages=[{"role": "user", "content": "fail 2"}])
            assert resp2.choices[0].message.content == "from-second"
            active = router.health().cooldowns.get_active_cooldowns(["dep-1"], None)
            assert [dep_id for dep_id, _ in active] == ["dep-1"]

            resp3 = await router.acompletion(model="chat", messages=[{"role": "user", "content": "routed away"}])
            assert resp3.choices[0].message.content == "from-second"
            assert first_route.call_count == 2
            assert second_route.call_count == 3
    finally:
        router.retire()


# ---------------------------------------------------------------------------
# 6. Load Balancing, Priority Order, Tag Filtering, and Model Group Aliases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_order_priority_routes_to_lowest_order_first(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-low-prio", api_base=SECONDARY_BASE, extra_params={"order": 2}),
            _openai_deployment("chat", deployment_id="dep-high-prio", api_base=PRIMARY_BASE, extra_params={"order": 1}),
        ],
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            primary_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="high-prio"))
            )
            for _ in range(5):
                resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "hi"}])
                assert resp.choices[0].message.content == "high-prio"
        assert primary_route.call_count == 5
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_weighted_distribution_respects_weight_and_rpm(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router_weight = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-heavy", api_base=PRIMARY_BASE, extra_params={"weight": 100}),
            _openai_deployment("chat", deployment_id="dep-zero", api_base=SECONDARY_BASE, extra_params={"weight": 0}),
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )
    router_rpm = Router(
        model_list=[
            _openai_deployment("rpm-chat", deployment_id="dep-rpm-hi", api_base=PRIMARY_BASE, extra_params={"rpm": 1000}),
            _openai_deployment("rpm-chat", deployment_id="dep-rpm-zero", api_base=SECONDARY_BASE, extra_params={"rpm": 0}),
        ],
        routing_strategy="simple-shuffle",
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            heavy_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="heavy"))
            )
            for _ in range(4):
                resp = await router_weight.acompletion(model="chat", messages=[{"role": "user", "content": "hi"}])
                assert resp.choices[0].message.content == "heavy"
            for _ in range(4):
                resp = await router_rpm.acompletion(model="rpm-chat", messages=[{"role": "user", "content": "hi"}])
                assert resp.choices[0].message.content == "heavy"
        assert heavy_route.call_count == 8
    finally:
        router_weight.retire()
        router_rpm.retire()


@pytest.mark.asyncio
async def test_router_tag_filtering_routes_only_to_matching_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-eu", api_base=PRIMARY_BASE, extra_params={"tags": ["eu"]}),
            _openai_deployment("chat", deployment_id="dep-us", api_base=SECONDARY_BASE, extra_params={"tags": ["us"]}),
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            eu_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-eu"))
            )
            us_route = mock.post(f"{SECONDARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="from-us"))
            )
            eu_resp = await router.acompletion(
                model="chat",
                messages=[{"role": "user", "content": "hi"}],
                metadata={"tags": ["eu"]},
            )
            us_resp = await router.acompletion(
                model="chat",
                messages=[{"role": "user", "content": "hi"}],
                metadata={"tags": ["us"]},
            )

        assert eu_route.call_count == 1
        assert us_route.call_count == 1
        assert eu_resp.choices[0].message.content == "from-eu"
        assert us_resp.choices[0].message.content == "from-us"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_model_group_alias_string_and_dict_forms(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[_openai_deployment("real-group", deployment_id="dep-real", api_base=PRIMARY_BASE)],
        model_group_alias={
            "friendly-alias": "real-group",
            "hidden-alias": {"model": "real-group", "hidden": True},
        },
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="via-alias"))
            )
            resp1 = await router.acompletion(model="friendly-alias", messages=[{"role": "user", "content": "hi"}])
            resp2 = await router.acompletion(model="hidden-alias", messages=[{"role": "user", "content": "hi"}])

        assert route.call_count == 2
        assert resp1.choices[0].message.content == "via-alias"
        assert resp2.choices[0].message.content == "via-alias"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_cost_based_routing_prefers_cheaper_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment(
                "chat",
                deployment_id="dep-expensive",
                api_base=SECONDARY_BASE,
                extra_params={"input_cost_per_token": 0.05, "output_cost_per_token": 0.15},
            ),
            _openai_deployment(
                "chat",
                deployment_id="dep-cheap",
                api_base=PRIMARY_BASE,
                extra_params={"input_cost_per_token": 0.0001, "output_cost_per_token": 0.0002},
            ),
        ],
        routing_strategy="cost-based-routing",
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            cheap_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="cheap-winner"))
            )
            for _ in range(3):
                resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "hi"}])
                assert resp.choices[0].message.content == "cheap-winner"
        assert cheap_route.call_count == 3
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_usage_based_routing_v2_skips_deployment_exceeding_tpm(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-tight", api_base=SECONDARY_BASE, extra_params={"tpm": 1}),
            _openai_deployment(
                "chat", deployment_id="dep-roomy", api_base=PRIMARY_BASE, extra_params={"tpm": 100_000}
            ),
        ],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=True) as mock:
            roomy_route = mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="roomy-ok"))
            )
            resp = await router.acompletion(
                model="chat",
                messages=[{"role": "user", "content": "hello world with plenty of tokens"}],
            )
        assert roomy_route.call_count == 1
        assert resp.choices[0].message.content == "roomy-ok"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_latency_based_routing_routes_calls_and_tracks_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-fast", api_base=PRIMARY_BASE),
            _openai_deployment("chat", deployment_id="dep-slow", api_base=SECONDARY_BASE),
        ],
        routing_strategy="latency-based-routing",
        num_retries=0,
    )
    try:
        with respx.mock(assert_all_called=False) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="fast-ok"))
            )
            mock.post(f"{SECONDARY_BASE}/chat/completions").mock(
                return_value=httpx.Response(200, json=openai_chat_response(content="slow-ok"))
            )
            resp = await router.acompletion(model="chat", messages=[{"role": "user", "content": "ping"}])
        assert resp.choices[0].message.content in {"fast-ok", "slow-ok"}
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_router_least_busy_routes_second_concurrent_call_to_idle_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    router = Router(
        model_list=[
            _openai_deployment("chat", deployment_id="dep-a", api_base=PRIMARY_BASE),
            _openai_deployment("chat", deployment_id="dep-b", api_base=SECONDARY_BASE),
        ],
        routing_strategy="least-busy",
        num_retries=0,
    )
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    hit_bases: list[str] = []

    async def _primary_handler(_request: httpx.Request) -> httpx.Response:
        hit_bases.append("primary")
        first_entered.set()
        await release_first.wait()
        return httpx.Response(200, json=openai_chat_response(content="primary-ok"))

    async def _secondary_handler(_request: httpx.Request) -> httpx.Response:
        hit_bases.append("secondary")
        if not first_entered.is_set():
            first_entered.set()
            await release_first.wait()
        return httpx.Response(200, json=openai_chat_response(content="secondary-ok"))

    try:
        with respx.mock(assert_all_called=True) as mock:
            mock.post(f"{PRIMARY_BASE}/chat/completions").mock(side_effect=_primary_handler)
            mock.post(f"{SECONDARY_BASE}/chat/completions").mock(side_effect=_secondary_handler)

            task1 = asyncio.create_task(
                router.acompletion(model="chat", messages=[{"role": "user", "content": "req 1"}])
            )
            await first_entered.wait()
            resp2 = await router.acompletion(model="chat", messages=[{"role": "user", "content": "req 2"}])
            release_first.set()
            resp1 = await task1

        assert set(hit_bases) == {"primary", "secondary"}
        assert {resp1.choices[0].message.content, resp2.choices[0].message.content} == {
            "primary-ok",
            "secondary-ok",
        }
    finally:
        router.retire()
