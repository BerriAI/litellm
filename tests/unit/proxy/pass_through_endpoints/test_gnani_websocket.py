import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

import pytest

from litellm.llms.gnani.text_to_speech.websocket import SynthesisRequest, SynthesisState
from litellm.proxy.pass_through_endpoints.gnani_websocket import (
    GnaniDeployment,
    UpstreamSocket,
    _GnaniConnect,
    _stream_turn,
)

START: Final = json.dumps({"type": "start", "request_id": "connection"})
AUDIO: Final = json.dumps({"type": "audio", "data": {"chunk_index": 1, "audio": "YXVkaW8=", "is_final": False}})
FINAL_CHUNK: Final = json.dumps({"type": "complete", "data": {"chunk_index": 2, "audio": "", "is_final": True}})
COMPLETE: Final = json.dumps({"type": "complete", "request_id": "connection", "message": "Streaming completed"})
DEPLOYMENT: Final = GnaniDeployment("gnani/timbre-v3.0", "wss://example.test/api/v1/tts", "<API_KEY>", 0.001, 30, {})
REQUEST: Final = SynthesisRequest(text="Hello", voice="Shivani")


class ProviderSocket:
    def __init__(self, frames: tuple[str, ...]) -> None:
        self.incoming: asyncio.Queue[str] = asyncio.Queue()
        self.requests: asyncio.Queue[str] = asyncio.Queue()
        self.closed = asyncio.Event()
        for frame in frames:
            self.incoming.put_nowait(frame)

    async def send(self, message: str) -> None:
        await self.requests.put(message)

    async def recv(self) -> str:
        return await self.incoming.get()

    @asynccontextmanager
    async def connect(self, deployment: GnaniDeployment) -> AsyncIterator[UpstreamSocket]:
        try:
            yield self
        finally:
            self.closed.set()


@pytest.mark.asyncio
async def test_audio_reaches_the_client_before_the_provider_completes() -> None:
    provider: Final = ProviderSocket((START, AUDIO))
    client: Final[asyncio.Queue[str]] = asyncio.Queue()
    state: Final = SynthesisState()
    task: Final = asyncio.create_task(_stream_turn(client.put, REQUEST, DEPLOYMENT, state, provider.connect))
    try:
        assert await client.get() == START
        assert await client.get() == AUDIO
        assert not task.done()
        assert json.loads(await provider.requests.get()) == {
            "text": "Hello",
            "voice": "Shivani",
            "model": "timbre-v3.0",
        }
        await provider.incoming.put(FINAL_CHUNK)
        await provider.incoming.put(COMPLETE)
        result: Final = await task
        assert result.frames == (FINAL_CHUNK, COMPLETE)
        assert not result.close
        assert provider.closed.is_set()
        assert client.empty()
    finally:
        task.cancel()
        _ = await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_duplicate_completions_are_confined_to_their_original_upstream_connection() -> None:
    first: Final = ProviderSocket((START, AUDIO, FINAL_CHUNK, FINAL_CHUNK, COMPLETE, COMPLETE))
    second: Final = ProviderSocket((START, AUDIO, COMPLETE))
    client: Final[asyncio.Queue[str]] = asyncio.Queue()
    first_state: Final = SynthesisState()
    second_state: Final = SynthesisState()
    first_result: Final = await _stream_turn(client.put, REQUEST, DEPLOYMENT, first_state, first.connect)
    second_result: Final = await _stream_turn(client.put, REQUEST, DEPLOYMENT, second_state, second.connect)
    assert first_result.frames == (FINAL_CHUNK, COMPLETE)
    assert second_result.frames == (COMPLETE,)
    assert first.closed.is_set() and second.closed.is_set()
    assert (first_state.audio_bytes, second_state.audio_bytes) == (5, 5)
    assert await first.incoming.get() == COMPLETE
    assert tuple(client.get_nowait() for _ in range(client.qsize())) == (START, AUDIO, START, AUDIO)


@pytest.mark.asyncio
async def test_cancellation_after_audio_closes_the_provider_and_keeps_the_billable_state() -> None:
    provider: Final = ProviderSocket((START, AUDIO))
    client: Final[asyncio.Queue[str]] = asyncio.Queue()
    state: Final = SynthesisState()
    task: Final = asyncio.create_task(_stream_turn(client.put, REQUEST, DEPLOYMENT, state, provider.connect))
    assert await client.get() == START
    assert await client.get() == AUDIO
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.closed.is_set()
    assert state.sent and not state.refused
    assert state.audio_bytes == 5


@pytest.mark.asyncio
async def test_provider_rejection_closes_only_that_upstream_and_refunds_the_turn() -> None:
    refusal: Final = json.dumps({"type": "error", "message": "Invalid voice"})
    provider: Final = ProviderSocket((refusal,))
    client: Final[asyncio.Queue[str]] = asyncio.Queue()
    state: Final = SynthesisState()
    result: Final = await _stream_turn(client.put, REQUEST, DEPLOYMENT, state, provider.connect)
    assert result.frames == (refusal,)
    assert not result.close
    assert state.refused and state.audio_bytes == 0
    assert provider.closed.is_set()
    assert client.empty()


@pytest.mark.asyncio
async def test_bad_audio_closes_the_turn_before_forwarding_invalid_bytes() -> None:
    malformed: Final = json.dumps({"type": "audio", "data": {"chunk_index": 1, "audio": "invalid!"}})
    provider: Final = ProviderSocket((START, malformed, COMPLETE))
    client: Final[asyncio.Queue[str]] = asyncio.Queue()
    state: Final = SynthesisState()
    result: Final = await _stream_turn(client.put, REQUEST, DEPLOYMENT, state, provider.connect)
    assert result.close
    assert json.loads(result.frames[0])["status"] == 502
    assert client.get_nowait() == START
    assert client.empty()
    assert provider.closed.is_set()


def test_handshake_failures_never_redirect_the_provider_credential() -> None:
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    error: Final = InvalidStatus(Response(302, "Found", Headers({"Location": "wss://other.example/tts"})))
    assert _GnaniConnect(DEPLOYMENT.target).process_redirect(error) is error


@pytest.mark.parametrize("model", ("gnani/timbre-v2.5", "gnani/timbre-v3.0"))
@pytest.mark.parametrize("rate", (0.0, 0.001))
def test_configured_character_prices_preserve_explicit_zero_and_native_capabilities(model: str, rate: float) -> None:
    import litellm
    from litellm.proxy.pass_through_endpoints.gnani_websocket import configured_deployment, request_cost

    model_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "speech",
                "litellm_params": {"model": model, "api_key": "<API_KEY>", "input_cost_per_character": rate},
            }
        ]
    )
    deployment: Final = configured_deployment("speech", model_router)
    assert isinstance(deployment, GnaniDeployment)
    assert deployment.character_rate == rate
    assert deployment.target == "wss://api.vachana.ai/api/v1/tts"
    assert request_cost({"model": "speech", "text": "अ [laughing]"}, model_router) == len("अ [laughing]") * rate


def test_missing_character_price_is_refused_instead_of_being_treated_as_free(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.llms.gnani.text_to_speech.websocket import ProtocolError
    from litellm.proxy.pass_through_endpoints.gnani_websocket import configured_deployment

    monkeypatch.setitem(
        litellm.model_cost,
        "gnani/test-unpriced",
        {
            "litellm_provider": "gnani",
            "mode": "audio_speech",
            "provider_specific_entry": {"gnani_supports_websocket_tts": 1},
        },
    )
    model_router: Final = litellm.Router(
        model_list=[
            {"model_name": "speech", "litellm_params": {"model": "gnani/test-unpriced", "api_key": "<API_KEY>"}}
        ]
    )
    deployment: Final = configured_deployment("speech", model_router)
    assert isinstance(deployment, ProtocolError)
    assert "input_cost_per_character" in deployment.message


def test_missing_provider_credentials_are_reported_before_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.llms.gnani.text_to_speech.websocket import ProtocolError
    from litellm.proxy.pass_through_endpoints.gnani_websocket import configured_deployment

    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    model_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "speech",
                "litellm_params": {"model": "gnani/timbre-v3.0", "api_key": "", "input_cost_per_character": 0.001},
            }
        ]
    )
    deployment: Final = configured_deployment("speech", model_router)
    assert isinstance(deployment, ProtocolError)
    assert deployment.status == 503
    assert "GNANI_API_KEY" in deployment.message
