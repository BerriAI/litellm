from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx
import pytest
import respx
import websockets
from fastapi import WebSocketDisconnect

import litellm
from litellm.realtime_api.main import (
    live_guardrails_configured,
    realtime_health_check,
    with_resolved_session_model,
)
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-realtime-key"
TEST_EPHEMERAL_KEY = "test-ephemeral-token"


@dataclass
class _FakeClientWebSocket:
    incoming: list[str]
    sent: list[str] = field(default_factory=list)
    closed: list[tuple[int, str]] = field(default_factory=list)
    scope: dict[str, object] = field(default_factory=lambda: {"headers": [], "query_string": b""})
    _index: int = 0

    async def receive_text(self) -> str:
        if self._index < len(self.incoming):
            msg = self.incoming[self._index]
            self._index += 1
            return msg
        await asyncio.sleep(0.02)
        raise WebSocketDisconnect(code=1000)

    async def receive(self) -> dict[str, object]:
        if self._index < len(self.incoming):
            msg = self.incoming[self._index]
            self._index += 1
            return {"type": "websocket.receive", "text": msg}
        await asyncio.sleep(0.02)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send_text(self, data: str) -> None:
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))


@dataclass
class _FakeUpstreamWebSocket:
    server_events: list[str]
    received: list[str | bytes] = field(default_factory=list)
    closed: bool = False
    _index: int = 0

    async def send(self, data: str | bytes) -> None:
        self.received.append(data)

    async def recv(self) -> str:
        if self._index < len(self.server_events):
            event = self.server_events[self._index]
            self._index += 1
            return event
        await asyncio.sleep(0.02)
        raise websockets.exceptions.ConnectionClosedOK(None, None)

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iter_events()

    async def _iter_events(self) -> AsyncIterator[str]:
        while self._index < len(self.server_events):
            event = self.server_events[self._index]
            self._index += 1
            yield event
        await asyncio.sleep(0.02)

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> _FakeUpstreamWebSocket:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()


@pytest.mark.asyncio
async def test_arealtime_openai_relays_messages_over_fake_websocket_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_connect: list[tuple[str, dict[str, object]]] = []
    upstream_ws = _FakeUpstreamWebSocket(
        server_events=[
            json.dumps({"type": "session.created", "session": {"id": "sess_1"}}),
            json.dumps({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}),
        ]
    )
    client_ws = _FakeClientWebSocket(
        incoming=[json.dumps({"type": "session.update", "session": {"instructions": "Be brief"}})]
    )

    def _fake_connect(url: str, **kwargs: object) -> _FakeUpstreamWebSocket:
        captured_connect.append((url, dict(kwargs)))
        return upstream_ws

    monkeypatch.setattr(websockets, "connect", _fake_connect)

    await litellm._arealtime(
        model="openai/gpt-4o-realtime-preview",
        websocket=client_ws,
        api_key=TEST_API_KEY,
    )

    assert len(captured_connect) == 1
    url, connect_kwargs = captured_connect[0]
    assert url.startswith("wss://api.openai.com/v1/realtime")
    assert "model=gpt-4o-realtime-preview" in url
    headers = connect_kwargs.get("additional_headers") or connect_kwargs.get("extra_headers")
    assert isinstance(headers, dict)
    assert headers.get("Authorization") == f"Bearer {TEST_API_KEY}"

    assert any("session.created" in msg for msg in client_ws.sent)
    assert any("session.update" in str(msg) for msg in upstream_ws.received)


@pytest.mark.asyncio
async def test_arealtime_unsupported_provider_raises_error() -> None:
    client_ws = _FakeClientWebSocket(incoming=[])

    with pytest.raises((ValueError, litellm.BadRequestError)):
        await litellm._arealtime(
            model="cohere/command-r",
            websocket=client_ws,
            api_key=TEST_API_KEY,
        )


@pytest.mark.asyncio
async def test_realtime_health_check_openai_healthy_and_error_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_urls: list[str] = []

    def _connect_healthy(url: str, **kwargs: object) -> _FakeUpstreamWebSocket:
        captured_urls.append(url)
        return _FakeUpstreamWebSocket(
            server_events=[json.dumps({"type": "session.created", "session": {"id": "sess_hc"}})]
        )

    monkeypatch.setattr(websockets, "connect", _connect_healthy)
    ok = await realtime_health_check(
        model="gpt-4o-realtime-preview",
        custom_llm_provider="openai",
        api_key=TEST_API_KEY,
    )
    assert ok is True
    assert captured_urls[0].startswith("wss://api.openai.com/v1/realtime")

    def _connect_auth_error(url: str, **kwargs: object) -> _FakeUpstreamWebSocket:
        return _FakeUpstreamWebSocket(
            server_events=[
                json.dumps(
                    {
                        "type": "error",
                        "error": {"code": "invalid_api_key", "message": "Incorrect API key"},
                    }
                )
            ]
        )

    monkeypatch.setattr(websockets, "connect", _connect_auth_error)
    with pytest.raises(Exception, match="Incorrect API key"):
        await realtime_health_check(
            model="gpt-4o-realtime-preview",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )


@pytest.mark.asyncio
async def test_acreate_realtime_client_secret_posts_session_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "value": TEST_EPHEMERAL_KEY,
        "expires_at": 1700000600,
        "session": {"id": "sess_cs_1", "model": "gpt-4o-realtime-preview"},
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/realtime/client_secrets").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = await litellm.acreate_realtime_client_secret(
            model="openai/gpt-4o-realtime-preview",
            session={"type": "realtime", "model": "openai/gpt-4o-realtime-preview"},
            expires_after={"anchor": "created_at", "seconds": 600},
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, httpx.Response)
    assert result.json()["value"] == TEST_EPHEMERAL_KEY
    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["expires_after"] == {"anchor": "created_at", "seconds": 600}
    assert body["session"]["model"] == "gpt-4o-realtime-preview"


@pytest.mark.asyncio
async def test_acreate_realtime_transcription_session_posts_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "id": "tsess_1",
        "client_secret": {"value": TEST_EPHEMERAL_KEY, "expires_at": 1700000600},
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/realtime/transcription_sessions").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = await litellm.acreate_realtime_transcription_session(
            model="openai/gpt-4o-transcribe",
            transcription_session={
                "input_audio_format": "pcm16",
                "input_audio_transcription": {"model": "openai/gpt-4o-transcribe"},
            },
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, httpx.Response)
    assert result.json()["id"] == "tsess_1"
    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["input_audio_format"] == "pcm16"
    assert body["input_audio_transcription"]["model"] == "gpt-4o-transcribe"


@pytest.mark.asyncio
async def test_arealtime_calls_sends_sdp_and_returns_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    sdp_offer = b"v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\n"
    sdp_answer = "v=0\r\no=- 9 8 IN IP4 127.0.0.1\r\n"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/realtime/calls").mock(
            return_value=httpx.Response(200, text=sdp_answer, headers={"content-type": "application/sdp"})
        )

        result = await litellm.arealtime_calls(
            openai_ephemeral_key=TEST_EPHEMERAL_KEY,
            sdp_body=sdp_offer,
            model="openai/gpt-4o-realtime-preview",
        )

    assert isinstance(result, httpx.Response)
    assert result.text == sdp_answer
    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_EPHEMERAL_KEY}"


def test_realtime_public_helpers_resolve_session_model_and_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail

    resolved = with_resolved_session_model(
        {"type": "transcription", "input_audio_transcription": {"model": "alias"}},
        "gpt-4o-transcribe",
    )
    assert resolved["input_audio_transcription"]["model"] == "gpt-4o-transcribe"

    monkeypatch.setattr(litellm, "callbacks", [])
    assert live_guardrails_configured({}) is False

    guardrail = CustomGuardrail(guardrail_name="pii-mask", default_on=True)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    assert live_guardrails_configured({"metadata": {"guardrails": ["pii-mask"]}}) is True
