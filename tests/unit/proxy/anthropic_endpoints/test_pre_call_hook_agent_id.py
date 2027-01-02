"""Regression tests for propagating pre_call_hook agent_id mutations on /v1/messages."""

import asyncio
import json
import threading
from collections.abc import Iterator, Mapping
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final, Literal

import httpx
import pytest
from fastapi import FastAPI

import litellm
import litellm.proxy.proxy_server as proxy_server
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2.field_sources import HookArgs
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import router as messages_router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.spend_tracking.rust_spend_log_inputs import spend_log_success_input
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import ProxyLogging
from litellm.types.integrations.custom_logger_v2 import Outcome

_HookMode = Literal["both", "metadata", "top_level", "litellm_metadata", "replace_litellm_metadata", "noop"]


class _LoopbackUpstream:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, object]]] = []
        recorded = self.requests

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode())
                recorded.append((self.path, body))
                stream = bool(body.get("stream"))
                if self.path.endswith("/messages"):
                    if stream:
                        payload = (
                            "event: message_start\n"
                            'data: {"type":"message_start","message":{"id":"msg_1","type":"message",'
                            '"role":"assistant","content":[],"model":"claude-haiku-4-5",'
                            '"usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
                            "event: content_block_start\n"
                            'data: {"type":"content_block_start","index":0,'
                            '"content_block":{"type":"text","text":""}}\n\n'
                            "event: content_block_delta\n"
                            'data: {"type":"content_block_delta","index":0,'
                            '"delta":{"type":"text_delta","text":"hi"}}\n\n'
                            "event: content_block_stop\n"
                            'data: {"type":"content_block_stop","index":0}\n\n'
                            "event: message_delta\n"
                            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                            '"usage":{"output_tokens":2}}\n\n'
                            "event: message_stop\n"
                            'data: {"type":"message_stop"}\n\n'
                        ).encode()
                        content_type = "text/event-stream"
                    else:
                        payload = json.dumps(
                            {
                                "id": "msg_1",
                                "type": "message",
                                "role": "assistant",
                                "model": "claude-haiku-4-5",
                                "content": [{"type": "text", "text": "hi"}],
                                "stop_reason": "end_turn",
                                "usage": {"input_tokens": 5, "output_tokens": 2},
                            }
                        ).encode()
                        content_type = "application/json"
                elif self.path.endswith("/chat/completions"):
                    if stream:
                        payload = (
                            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
                            '"model":"my-model","choices":[{"index":0,"delta":{"role":"assistant",'
                            '"content":"hi"},"finish_reason":null}]}\n\n'
                            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
                            '"model":"my-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
                            '"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
                            "data: [DONE]\n\n"
                        ).encode()
                        content_type = "text/event-stream"
                    else:
                        payload = json.dumps(
                            {
                                "id": "chatcmpl-1",
                                "object": "chat.completion",
                                "created": 1,
                                "model": "my-model",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "hi"},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                            }
                        ).encode()
                        content_type = "application/json"
                elif self.path.endswith("/responses"):
                    resp_obj = {
                        "id": "resp_1",
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "model": "gpt-4o",
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_r1",
                                "status": "completed",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
                            }
                        ],
                        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                    }
                    if stream:
                        created_event = json.dumps(
                            {
                                "type": "response.created",
                                "response": {**resp_obj, "status": "in_progress", "output": []},
                            }
                        )
                        delta_event = json.dumps(
                            {
                                "type": "response.output_text.delta",
                                "item_id": "msg_r1",
                                "output_index": 0,
                                "content_index": 0,
                                "delta": "hi",
                            }
                        )
                        completed_event = json.dumps({"type": "response.completed", "response": resp_obj})
                        payload = (
                            f"event: response.created\ndata: {created_event}\n\n"
                            f"event: response.output_text.delta\ndata: {delta_event}\n\n"
                            f"event: response.completed\ndata: {completed_event}\n\n"
                        ).encode()
                        content_type = "text/event-stream"
                    else:
                        payload = json.dumps(resp_obj).encode()
                        content_type = "application/json"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture(scope="module")
def loopback_upstream() -> Iterator[_LoopbackUpstream]:
    upstream: Final = _LoopbackUpstream()
    try:
        yield upstream
    finally:
        upstream.close()


class _HeaderAgentHook(CustomLogger):
    def __init__(self, mode: _HookMode) -> None:
        super().__init__()
        self.mode = mode
        self.captured: list[tuple[dict[str, object], object, datetime, datetime]] = []
        self.logged = asyncio.Event()

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: object,
        data: dict[str, object],
        call_type: str,
    ) -> dict[str, object]:
        proxy_request = data.get("proxy_server_request")
        headers = proxy_request.get("headers", {}) if isinstance(proxy_request, Mapping) else {}
        agent = headers.get("x-litellm-metadata-agent-id") if isinstance(headers, Mapping) else None
        if isinstance(agent, str) and agent:
            if self.mode in ("metadata", "both"):
                existing_meta = data.get("metadata")
                meta = existing_meta if isinstance(existing_meta, dict) else {}
                meta["agent_id"] = agent
                data["metadata"] = meta
            if self.mode in ("top_level", "both"):
                data["agent_id"] = agent
            if self.mode == "litellm_metadata":
                litellm_meta = data.get("litellm_metadata")
                if isinstance(litellm_meta, dict):
                    litellm_meta["agent_id"] = "direct-litellm-agent"
                existing_meta = data.get("metadata")
                meta = existing_meta if isinstance(existing_meta, dict) else {}
                meta["agent_id"] = agent
                data["metadata"] = meta
            if self.mode == "replace_litellm_metadata":
                litellm_meta = data.get("litellm_metadata")
                replaced = dict(litellm_meta) if isinstance(litellm_meta, dict) else {}
                replaced["agent_id"] = agent
                data["litellm_metadata"] = replaced
        return data

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self.captured.append((kwargs, response_obj, start_time, end_time))
        self.logged.set()


async def _send_messages_request(
    *,
    upstream: _LoopbackUpstream,
    model_target: str,
    stream: bool,
    hook_mode: _HookMode,
    monkeypatch: pytest.MonkeyPatch,
    request_body_extra: Mapping[str, object] | None = None,
    headers: Mapping[str, str] | None = None,
    auth: UserAPIKeyAuth | None = None,
) -> tuple[httpx.Response, str, dict[str, object], tuple[dict[str, object], object, datetime, datetime]]:
    upstream.requests.clear()
    hook: Final = _HeaderAgentHook(hook_mode)
    router: Final = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": model_target, "api_key": "sk-test", "api_base": upstream.base_url},
            }
        ]
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=proxy_server.user_api_key_cache)
    proxy_logging.llm_router = router

    monkeypatch.setattr(litellm, "callbacks", [hook])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    litellm.logging_callback_manager._reset_all_callbacks()
    litellm.logging_callback_manager.add_litellm_callback(hook)
    GLOBAL_LOGGING_WORKER.start()

    app: Final = FastAPI()
    app.include_router(messages_router)
    caller_auth: Final = auth or UserAPIKeyAuth(api_key="sk-caller", user_id="u1")
    app.dependency_overrides[user_api_key_auth] = lambda: caller_auth

    body: dict[str, object] = {
        "model": "test-model",
        "max_tokens": 16,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if request_body_extra:
        body.update(request_body_extra)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response: Final = await client.post("/v1/messages", json=body, headers=dict(headers or {}))
            _ = response.content
        await GLOBAL_LOGGING_WORKER.flush()
        await asyncio.wait_for(hook.logged.wait(), timeout=2.0)
        assert upstream.requests, "upstream did not receive a request"
        return response, upstream.requests[-1][0], upstream.requests[-1][1], hook.captured[-1]
    finally:
        litellm.logging_callback_manager._reset_all_callbacks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_target", "expected_upstream_path"),
    [
        pytest.param("anthropic/claude-haiku-4-5", "/v1/messages", id="anthropic-native"),
        pytest.param("hosted_vllm/my-model", "/chat/completions", id="openai-chat-bridge"),
        pytest.param("openai/gpt-4o", "/responses", id="openai-responses-bridge"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("hook_mode", ["both", "metadata", "top_level"])
async def test_pre_call_hook_agent_id_reaches_spend_logs_on_messages(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
    model_target: str,
    expected_upstream_path: str,
    stream: bool,
    hook_mode: _HookMode,
) -> None:
    response, upstream_path, upstream_body, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target=model_target,
        stream=stream,
        hook_mode=hook_mode,
        monkeypatch=monkeypatch,
        headers={"x-litellm-metadata-agent-id": "agent-from-hook"},
    )

    assert response.status_code == 200
    assert upstream_path.endswith(expected_upstream_path)
    assert "agent_id" not in upstream_body
    assert upstream_body.get("metadata") is None

    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] == "agent-from-hook"

    rust_input: Final = spend_log_success_input(
        HookArgs(
            outcome=Outcome.success,
            request=kwargs,
            result=response_obj,
            start_time=start_time,
            end_time=end_time,
        )
    )
    assert rust_input is not None
    identity: Final = rust_input.document["identity"]
    assert isinstance(identity, Mapping)
    assert identity["agent_id"] == "agent-from-hook"


@pytest.mark.asyncio
async def test_pre_call_hook_preserves_caller_anthropic_metadata_user_id(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, _, upstream_body, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="anthropic/claude-haiku-4-5",
        stream=False,
        hook_mode="metadata",
        monkeypatch=monkeypatch,
        request_body_extra={"metadata": {"user_id": "caller-user-123"}},
        headers={"x-litellm-metadata-agent-id": "agent-from-hook"},
    )

    assert response.status_code == 200
    assert upstream_body.get("metadata") == {"user_id": "caller-user-123"}
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] == "agent-from-hook"


@pytest.mark.asyncio
async def test_untrusted_client_metadata_agent_id_without_hook_is_not_promoted(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, _, _, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="anthropic/claude-haiku-4-5",
        stream=False,
        hook_mode="noop",
        monkeypatch=monkeypatch,
        request_body_extra={"metadata": {"agent_id": "client-forged-agent"}},
    )

    assert response.status_code == 200
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] is None


@pytest.mark.asyncio
async def test_direct_litellm_metadata_agent_id_takes_precedence_over_metadata_alias(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, _, _, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="anthropic/claude-haiku-4-5",
        stream=False,
        hook_mode="litellm_metadata",
        monkeypatch=monkeypatch,
        headers={"x-litellm-metadata-agent-id": "fallback-meta-agent"},
    )

    assert response.status_code == 200
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] == "direct-litellm-agent"


@pytest.mark.asyncio
async def test_key_bound_billing_agent_id_stays_authoritative_when_hook_sets_agent_id(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, _, _, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="anthropic/claude-haiku-4-5",
        stream=False,
        hook_mode="both",
        monkeypatch=monkeypatch,
        headers={"x-litellm-metadata-agent-id": "hook-override-agent"},
        auth=UserAPIKeyAuth(api_key="sk-agent-key", user_id="u1", agent_id="key-bound-agent"),
    )

    assert response.status_code == 200
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload.get("billing_agent_id") == "key-bound-agent"
    assert payload["agent_id"] == "hook-override-agent"

    rust_input: Final = spend_log_success_input(
        HookArgs(
            outcome=Outcome.success,
            request=kwargs,
            result=response_obj,
            start_time=start_time,
            end_time=end_time,
        )
    )
    assert rust_input is not None
    identity: Final = rust_input.document["identity"]
    assert isinstance(identity, Mapping)
    assert identity["agent_id"] == "key-bound-agent"


@pytest.mark.asyncio
async def test_pre_call_hook_overwrite_strips_prior_client_agent_id_aliases(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_path, upstream_body, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="hosted_vllm/my-model",
        stream=False,
        hook_mode="both",
        monkeypatch=monkeypatch,
        request_body_extra={"agent_id": "client-top", "metadata": {"user_id": "caller-u1", "agent_id": "client-meta"}},
        headers={"x-litellm-metadata-agent-id": "internal-agent"},
    )

    assert response.status_code == 200
    assert upstream_path.endswith("/chat/completions")
    assert "agent_id" not in upstream_body
    upstream_meta: Final = upstream_body.get("metadata")
    assert not isinstance(upstream_meta, Mapping) or "agent_id" not in upstream_meta
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] == "internal-agent"


@pytest.mark.asyncio
async def test_hook_replacing_litellm_metadata_dict_syncs_logging_object(
    loopback_upstream: _LoopbackUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_path, _, (kwargs, response_obj, start_time, end_time) = await _send_messages_request(
        upstream=loopback_upstream,
        model_target="anthropic/claude-haiku-4-5",
        stream=False,
        hook_mode="replace_litellm_metadata",
        monkeypatch=monkeypatch,
        headers={"x-litellm-metadata-agent-id": "replaced-dict-agent"},
    )

    assert response.status_code == 200
    assert upstream_path.endswith("/v1/messages")
    payload: Final = get_logging_payload(kwargs, response_obj, start_time, end_time)
    assert payload["agent_id"] == "replaced-dict-agent"
