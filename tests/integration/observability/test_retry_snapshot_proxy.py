from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import anthropic
import httpx2 as httpx
import openai
import pytest
import yaml
from anthropic.types import MessageParam
from integration._support.client import Gateway, eventually
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

_THINKING_REJECTION: Final = "messages.1.content.0: Invalid `signature` in `thinking` block"


def _has_thinking_block(messages: object) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, Mapping) and block.get("type") == "thinking" for block in content
        ):
            return True
    return False


def _anthropic_sse_reply(message_id: str, text: str) -> Reply:
    events: Final = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 6},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    chunks: Final = tuple(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events)
    return Reply(content_type="text/event-stream", chunks=chunks)


def _openai_chat_sse_reply(response_id: str, text: str) -> Reply:
    first: Final = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    second: Final = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    }
    chunks: Final = (
        f"data: {json.dumps(first)}\n\n".encode(),
        f"data: {json.dumps(second)}\n\n".encode(),
        b"data: [DONE]\n\n",
    )
    return Reply(content_type="text/event-stream", chunks=chunks)


def _openai_responses_sse_reply(response_id: str, text: str) -> Reply:
    response_obj: Final = {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {
                "id": f"msg_{response_id}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
    }
    chunks: Final = (
        f"event: response.created\ndata: {json.dumps({'type': 'response.created', 'response': {**response_obj, 'status': 'in_progress', 'output': []}})}\n\n".encode(),
        f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'item_id': f'msg_{response_id}', 'output_index': 0, 'content_index': 0, 'delta': text})}\n\n".encode(),
        f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': response_obj})}\n\n".encode(),
    )
    return Reply(content_type="text/event-stream", chunks=chunks)


def _thinking_messages(marker: str) -> list[MessageParam]:
    return [
        {"role": "user", "content": f"probe {marker}"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "prior reasoning", "signature": "sig-invalid"},
                {"type": "text", "text": "prior answer"},
            ],
        },
        {"role": "user", "content": f"continue {marker}"},
    ]


class _SinkControl:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status_code = 200
        self.events_by_id: dict[str, list[dict[str, object]]] = {}  # mutable-ok: sink accumulator
        self.error_ids_by_status: dict[int, set[str]] = {}  # mutable-ok: sink error accumulator

    def set_status(self, code: int) -> None:
        with self._lock:
            self.status_code = code

    def handle(self, request: Request) -> Reply:
        with self._lock:
            code = self.status_code
        try:
            payload = json.loads(request.body)
        except json.JSONDecodeError:
            payload = []
        items = payload if isinstance(payload, list) else [payload]
        with self._lock:
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    if code >= 400:
                        self.error_ids_by_status.setdefault(code, set()).add(item["id"])
                    else:
                        self.events_by_id.setdefault(item["id"], []).append(item)
        return Reply(status=code, body=b'{"ok":true}' if code < 400 else b'{"error":"sink_rejected"}')

    def events_for(self, response_id: str) -> list[dict[str, object]]:
        with self._lock:
            return list(self.events_by_id.get(response_id, []))

    def error_ids_for(self, status_code: int) -> set[str]:
        with self._lock:
            return set(self.error_ids_by_status.get(status_code, set()))


class _UpstreamTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[Request] = []  # mutable-ok: wire accumulator

    def handle(self, request: Request) -> Reply:
        with self._lock:
            self.requests.append(request)
        body: Final = json.loads(request.body)
        target: Final = request.target

        if target.endswith("/v1/messages") or target.endswith("/messages"):
            messages: Final = body.get("messages", [])
            raw_text: Final = json.dumps(messages)
            if "trigger-non-recoverable-400" in raw_text:
                return Reply(
                    status=400,
                    body=json.dumps(
                        {"type": "error", "error": {"type": "invalid_request_error", "message": "fatal 400 error"}}
                    ).encode(),
                )
            if "trigger-auth-401" in raw_text:
                return Reply(
                    status=401,
                    body=json.dumps(
                        {"type": "error", "error": {"type": "authentication_error", "message": "fatal 401 error"}}
                    ).encode(),
                )
            if _has_thinking_block(messages):
                return Reply(
                    status=400,
                    body=json.dumps(
                        {"type": "error", "error": {"type": "invalid_request_error", "message": _THINKING_REJECTION}}
                    ).encode(),
                )
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"
            if body.get("stream") is True:
                return _anthropic_sse_reply(msg_id, f"anthropic-stream-{msg_id}")
            return Reply(
                body=json.dumps(
                    {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": [{"type": "text", "text": f"anthropic-ok-{msg_id}"}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 12, "output_tokens": 6},
                    }
                ).encode()
            )

        if "/responses" in target:
            resp_id = f"resp_{uuid.uuid4().hex[:16]}"
            if body.get("stream") is True:
                return _openai_responses_sse_reply(resp_id, f"responses-stream-{resp_id}")
            return Reply(
                body=json.dumps(
                    {
                        "id": resp_id,
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "model": "gpt-4o-mini",
                        "output": [
                            {
                                "id": f"msg_{resp_id}",
                                "type": "message",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {"type": "output_text", "text": f"responses-ok-{resp_id}", "annotations": []}
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
                    }
                ).encode()
            )

        chat_id = f"chatcmpl_{uuid.uuid4().hex[:16]}"
        if body.get("stream") is True:
            return _openai_chat_sse_reply(chat_id, f"chat-stream-{chat_id}")
        return Reply(
            body=json.dumps(
                {
                    "id": chat_id,
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"chat-ok-{chat_id}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
                }
            ).encode()
        )

    def requests_containing(self, marker: str) -> list[Request]:
        needle: Final = marker.encode()
        with self._lock:
            return [req for req in self.requests if needle in req.body]


@dataclass(frozen=True, slots=True)
class ProxyRig:
    owned: OwnedProxy
    base_url: str
    upstream: Wire
    upstream_tracker: _UpstreamTracker
    sink: Wire
    sink_control: _SinkControl
    anthropic_model: str
    openai_model: str
    key: str


@pytest.fixture(scope="module")
def retry_proxy_rig(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProxyRig]:
    tmp_path: Final = tmp_path_factory.mktemp("retry_snapshot_proxy")
    upstream_tracker: Final = _UpstreamTracker()
    sink_control: Final = _SinkControl()
    anthropic_model: Final = "audit-claude-retry"
    openai_model: Final = "audit-openai-retry"

    with wire_server(upstream_tracker.handle) as upstream, wire_server(sink_control.handle) as sink:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["model_list"] = [
            {
                "model_name": anthropic_model,
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-6",
                    "api_base": upstream.url,
                    "api_key": "synthetic-anthropic-key",
                },
            },
            {
                "model_name": openai_model,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": upstream.url + "/v1",
                    "api_key": "synthetic-openai-key",
                },
            },
        ]
        config["litellm_settings"] = {
            **config.get("litellm_settings", {}),
            "callbacks": ["generic_api"],
            "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
        }
        cfg_path: Final = tmp_path / "retry_proxy.yaml"
        cfg_path.write_text(yaml.safe_dump(config))
        with owned_proxy_process(
            session_gateway,
            tmp_path,
            {"GENERIC_LOGGER_ENDPOINT": sink.url},
            config=cfg_path,
            workers=2,
        ) as owned:
            eventually(owned.worker_pids, lambda pids: len(pids) == 2, seconds=20)
            with owned.gateway.scenario() as scenario:
                key: Final = scenario.key(models=[anthropic_model, openai_model])
                yield ProxyRig(
                    owned=owned,
                    base_url=str(owned.gateway.client.base_url).rstrip("/"),
                    upstream=upstream,
                    upstream_tracker=upstream_tracker,
                    sink=sink,
                    sink_control=sink_control,
                    anthropic_model=anthropic_model,
                    openai_model=openai_model,
                    key=key,
                )


def _wait_spend_row(rig: ProxyRig, response_id: str) -> Mapping[str, object]:
    rows: Final = eventually(
        lambda: rig.owned.gateway.rows(
            'SELECT request_id, status, prompt_tokens, completion_tokens FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
            (response_id,),
        ),
        lambda values: len(values) == 1,
        seconds=30,
    )
    return rows[0]


def test_proxy_messages_raw_httpx_retry_logs_to_postgres_and_sink(retry_proxy_rig: ProxyRig) -> None:
    marker: Final = uuid.uuid4().hex
    response: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={"x-api-key": retry_proxy_rig.key, "anthropic-version": "2023-06-01"},
        json={
            "model": retry_proxy_rig.anthropic_model,
            "max_tokens": 128,
            "messages": _thinking_messages(marker),
        },
        timeout=30,
    )
    assert response.status_code == 200, response.text
    body: Final = response.json()
    response_id: Final = body["id"]
    assert body["content"][0]["text"] == f"anthropic-ok-{response_id}"
    upstream_reqs: Final = retry_proxy_rig.upstream_tracker.requests_containing(marker)
    assert len(upstream_reqs) == 2
    assert _has_thinking_block(json.loads(upstream_reqs[0].body).get("messages"))
    assert not _has_thinking_block(json.loads(upstream_reqs[1].body).get("messages"))
    row: Final = _wait_spend_row(retry_proxy_rig, response_id)
    assert row["status"] == "success"
    events: Final = eventually(
        lambda: retry_proxy_rig.sink_control.events_for(response_id), lambda items: len(items) == 1, seconds=15
    )
    assert events[0]["status"] == "success"


def test_proxy_messages_anthropic_sdk_sync_non_stream_and_stream_retry(retry_proxy_rig: ProxyRig) -> None:
    client: Final = anthropic.Anthropic(
        base_url=retry_proxy_rig.base_url,
        api_key=retry_proxy_rig.key,
    )
    marker_sync: Final = uuid.uuid4().hex
    msg: Final = client.messages.create(
        model=retry_proxy_rig.anthropic_model,
        max_tokens=128,
        messages=_thinking_messages(marker_sync),
    )
    assert msg.id.startswith("msg_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_sync)) == 2
    _wait_spend_row(retry_proxy_rig, msg.id)
    eventually(lambda: retry_proxy_rig.sink_control.events_for(msg.id), lambda items: len(items) == 1, seconds=15)

    marker_stream: Final = uuid.uuid4().hex
    with client.messages.stream(
        model=retry_proxy_rig.anthropic_model,
        max_tokens=128,
        messages=_thinking_messages(marker_stream),
    ) as stream:
        final_message: Final = stream.get_final_message()
    assert final_message.id.startswith("msg_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_stream)) == 2
    _wait_spend_row(retry_proxy_rig, final_message.id)
    eventually(
        lambda: retry_proxy_rig.sink_control.events_for(final_message.id), lambda items: len(items) == 1, seconds=15
    )


@pytest.mark.asyncio
async def test_proxy_messages_anthropic_sdk_async_non_stream_and_stream_retry(retry_proxy_rig: ProxyRig) -> None:
    client: Final = anthropic.AsyncAnthropic(
        base_url=retry_proxy_rig.base_url,
        api_key=retry_proxy_rig.key,
    )
    marker_async: Final = uuid.uuid4().hex
    msg: Final = await client.messages.create(
        model=retry_proxy_rig.anthropic_model,
        max_tokens=128,
        messages=_thinking_messages(marker_async),
    )
    assert msg.id.startswith("msg_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_async)) == 2
    _wait_spend_row(retry_proxy_rig, msg.id)

    marker_stream: Final = uuid.uuid4().hex
    async with client.messages.stream(
        model=retry_proxy_rig.anthropic_model,
        max_tokens=128,
        messages=_thinking_messages(marker_stream),
    ) as stream:
        final_message: Final = await stream.get_final_message()
    assert final_message.id.startswith("msg_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_stream)) == 2
    _wait_spend_row(retry_proxy_rig, final_message.id)


def test_proxy_chat_and_responses_openai_sdk_sync_non_stream_and_stream(retry_proxy_rig: ProxyRig) -> None:
    client: Final = openai.OpenAI(
        base_url=f"{retry_proxy_rig.base_url}/v1",
        api_key=retry_proxy_rig.key,
    )
    marker_chat: Final = uuid.uuid4().hex
    chat: Final = client.chat.completions.create(
        model=retry_proxy_rig.openai_model,
        messages=[{"role": "user", "content": f"chat {marker_chat}"}],
    )
    assert chat.id.startswith("chatcmpl_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_chat)) == 1
    _wait_spend_row(retry_proxy_rig, chat.id)
    eventually(lambda: retry_proxy_rig.sink_control.events_for(chat.id), lambda items: len(items) == 1, seconds=15)

    marker_chat_stream: Final = uuid.uuid4().hex
    chat_stream_id: str | None = None
    with client.chat.completions.create(
        model=retry_proxy_rig.openai_model,
        messages=[{"role": "user", "content": f"chat-stream {marker_chat_stream}"}],
        stream=True,
        stream_options={"include_usage": True},
    ) as stream:
        for chunk in stream:
            if chunk.id:
                chat_stream_id = chunk.id
    assert chat_stream_id is not None and chat_stream_id.startswith("chatcmpl_")
    _wait_spend_row(retry_proxy_rig, chat_stream_id)
    eventually(
        lambda: retry_proxy_rig.sink_control.events_for(chat_stream_id), lambda items: len(items) == 1, seconds=15
    )

    marker_resp: Final = uuid.uuid4().hex
    resp: Final = client.responses.create(
        model=retry_proxy_rig.openai_model,
        input=f"responses {marker_resp}",
    )
    assert resp.id.startswith("resp_")
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_resp)) == 1
    _wait_spend_row(retry_proxy_rig, resp.id)
    eventually(lambda: retry_proxy_rig.sink_control.events_for(resp.id), lambda items: len(items) == 1, seconds=15)

    marker_resp_stream: Final = uuid.uuid4().hex
    resp_stream_id: str | None = None
    with client.responses.create(
        model=retry_proxy_rig.openai_model,
        input=f"responses-stream {marker_resp_stream}",
        stream=True,
    ) as rstream:
        for event in rstream:
            event_resp = getattr(event, "response", None)
            if event_resp is not None and getattr(event_resp, "id", None):
                resp_stream_id = event_resp.id
    assert resp_stream_id is not None and resp_stream_id.startswith("resp_")
    _wait_spend_row(retry_proxy_rig, resp_stream_id)
    eventually(
        lambda: retry_proxy_rig.sink_control.events_for(resp_stream_id), lambda items: len(items) == 1, seconds=15
    )


def test_proxy_sad_paths_unauth_provider_errors_malformed_inputs_and_key_health(retry_proxy_rig: ProxyRig) -> None:
    unauth: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={"anthropic-version": "2023-06-01"},
        json={
            "model": retry_proxy_rig.anthropic_model,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"unauth-{uuid.uuid4().hex}"}],
        },
        timeout=15,
    )
    assert unauth.status_code == 401, unauth.text

    marker_400: Final = f"trigger-non-recoverable-400-{uuid.uuid4().hex}"
    bad_req: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={"x-api-key": retry_proxy_rig.key, "anthropic-version": "2023-06-01"},
        json={
            "model": retry_proxy_rig.anthropic_model,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": marker_400}],
        },
        timeout=15,
    )
    assert bad_req.status_code == 400, bad_req.text
    assert "fatal 400 error" in bad_req.text
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_400)) == 1

    marker_401: Final = f"trigger-auth-401-{uuid.uuid4().hex}"
    auth_err: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={"x-api-key": retry_proxy_rig.key, "anthropic-version": "2023-06-01"},
        json={
            "model": retry_proxy_rig.anthropic_model,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": marker_401}],
        },
        timeout=15,
    )
    assert auth_err.status_code == 401, auth_err.text
    assert "fatal 401 error" in auth_err.text
    assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker_401)) == 1

    for bad_metadata in ({"user_id": ""}, {"user_id": "x" * 5120}):
        malformed: Final = httpx.post(
            f"{retry_proxy_rig.base_url}/v1/messages",
            headers=[
                ("x-api-key", retry_proxy_rig.key),
                ("anthropic-version", "2023-06-01"),
                ("x-litellm-audit-tag", "dup-value"),
                ("x-litellm-audit-tag", "dup-value"),
            ],
            json={
                "model": retry_proxy_rig.anthropic_model,
                "max_tokens": 32,
                "metadata": bad_metadata,
                "messages": _thinking_messages(uuid.uuid4().hex),
            },
            timeout=15,
        )
        assert malformed.status_code in (200, 400, 422), malformed.text

    health: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/key/health",
        headers={"Authorization": f"Bearer {retry_proxy_rig.key}"},
        timeout=15,
    )
    assert health.status_code == 200, health.text


def test_proxy_sink_403_and_404_do_not_break_retry_or_spend_logging(retry_proxy_rig: ProxyRig) -> None:
    try:
        for sink_status in (403, 404):
            retry_proxy_rig.sink_control.set_status(sink_status)
            marker = uuid.uuid4().hex
            response = httpx.post(
                f"{retry_proxy_rig.base_url}/v1/messages",
                headers={"x-api-key": retry_proxy_rig.key, "anthropic-version": "2023-06-01"},
                json={
                    "model": retry_proxy_rig.anthropic_model,
                    "max_tokens": 64,
                    "messages": _thinking_messages(marker),
                },
                timeout=20,
            )
            assert response.status_code == 200, response.text
            response_id = response.json()["id"]
            assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker)) == 2
            _wait_spend_row(retry_proxy_rig, response_id)
            eventually(
                lambda code=sink_status: retry_proxy_rig.sink_control.error_ids_for(code),
                lambda ids, rid=response_id: rid in ids,
                seconds=15,
            )
    finally:
        retry_proxy_rig.sink_control.set_status(200)


def test_proxy_edge_null_empty_missing_metadata_and_idempotent_repeated_retries(retry_proxy_rig: ProxyRig) -> None:
    seen_ids: set[str] = set()
    for extra in ({}, {"metadata": {}}, {"metadata": None}):
        marker = uuid.uuid4().hex
        payload: dict[str, object] = {
            "model": retry_proxy_rig.anthropic_model,
            "max_tokens": 64,
            "messages": _thinking_messages(marker),
            **extra,
        }
        response = httpx.post(
            f"{retry_proxy_rig.base_url}/v1/messages",
            headers={"x-api-key": retry_proxy_rig.key, "anthropic-version": "2023-06-01"},
            json=payload,
            timeout=20,
        )
        assert response.status_code == 200, response.text
        response_id = response.json()["id"]
        assert response_id not in seen_ids
        seen_ids.add(response_id)
        assert len(retry_proxy_rig.upstream_tracker.requests_containing(marker)) == 2
        _wait_spend_row(retry_proxy_rig, response_id)
        eventually(
            lambda rid=response_id: retry_proxy_rig.sink_control.events_for(rid),
            lambda items: len(items) == 1,
            seconds=15,
        )

    identical_marker: Final = uuid.uuid4().hex
    identical_payload: Final = {
        "model": retry_proxy_rig.anthropic_model,
        "max_tokens": 64,
        "messages": _thinking_messages(identical_marker),
    }
    first: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={
            "x-api-key": retry_proxy_rig.key,
            "anthropic-version": "2023-06-01",
            "Cache-Control": "no-cache",
        },
        json=identical_payload,
        timeout=20,
    )
    second: Final = httpx.post(
        f"{retry_proxy_rig.base_url}/v1/messages",
        headers={
            "x-api-key": retry_proxy_rig.key,
            "anthropic-version": "2023-06-01",
            "Cache-Control": "no-cache",
        },
        json=identical_payload,
        timeout=20,
    )
    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    first_id: Final = first.json()["id"]
    second_id: Final = second.json()["id"]
    assert first_id != second_id
    for rid in (first_id, second_id):
        _wait_spend_row(retry_proxy_rig, rid)
        eventually(
            lambda target_id=rid: retry_proxy_rig.sink_control.events_for(target_id),
            lambda items: len(items) == 1,
            seconds=15,
        )
