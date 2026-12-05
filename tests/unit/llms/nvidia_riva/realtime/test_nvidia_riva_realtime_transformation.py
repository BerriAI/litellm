import asyncio
import base64
import contextlib
import json
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Final
from unittest.mock import MagicMock

import grpc
import pytest

from litellm.llms.nvidia_riva.common_utils import NvidiaRivaException
from litellm.llms.nvidia_riva.realtime.backend import NvidiaRivaRealtimeProtocolError
from litellm.llms.nvidia_riva.realtime.transformation import (
    INTERIM_EVENT_TYPE,
    NvidiaRivaRealtimeConfig,
    NvidiaRivaRealtimeOptions,
    nvidia_riva_realtime_health_check,
)
from litellm.types.realtime import RealtimeResponseTransformInput
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

from .conftest import RivaServer

MODEL: Final = "riva-asr"
PCM: Final = b"\x01\x02" * 1600
COMPLETED: Final = "conversation.item.input_audio_transcription.completed"
DELTA: Final = "conversation.item.input_audio_transcription.delta"
EMPTY_TRANSFORM_INPUT: Final[RealtimeResponseTransformInput] = {
    "session_configuration_request": None,
    "current_output_item_id": None,
    "current_response_id": None,
    "current_delta_chunks": None,
    "current_item_chunks": None,
    "current_conversation_id": None,
    "current_delta_type": None,
}


def _event(event_type: str, **fields: object) -> str:
    return json.dumps({"type": event_type, **fields})


def _append(pcm: bytes = PCM) -> str:
    return _event("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())


def _session_update(language: str | None = None, rate: int | None = 16000, **audio_format: object) -> str:
    transcription: dict[str, object] = {"model": MODEL}
    if language is not None:
        transcription["language"] = language
    fmt: dict[str, object] = {"type": "audio/pcm", **audio_format}
    if rate is not None:
        fmt["rate"] = rate
    return _event(
        "session.update",
        session={"type": "transcription", "audio": {"input": {"format": fmt, "transcription": transcription}}},
    )


class ProviderSession:
    def __init__(self, config: NvidiaRivaRealtimeConfig) -> None:
        self.config = config
        self.backend: object = None

    async def send(self, message: str) -> None:
        for frame in self.config.transform_realtime_request(message, MODEL):
            await self.backend.send(frame)

    async def events_until(self, *types: str) -> list[dict[str, object]]:
        seen: list[dict[str, object]] = []
        while not seen or seen[-1]["type"] not in types:
            frame = await asyncio.wait_for(self.backend.recv(), timeout=5)
            seen.extend(self.config.transform_realtime_response(frame, MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT)["response"])
        return seen


@asynccontextmanager
async def _session(riva: RivaServer, **options: object) -> AsyncIterator[ProviderSession]:
    session = ProviderSession(NvidiaRivaRealtimeConfig(options=NvidiaRivaRealtimeOptions(**options)))
    backend = await session.config.open_backend(riva.target, session.config.validate_environment({}, MODEL))
    async with backend:
        session.backend = backend
        yield session


async def _turn(session: ProviderSession, chunks: int = 2) -> list[dict[str, object]]:
    for _ in range(chunks):
        await session.send(_append())
    await session.send(_event("input_audio_buffer.commit"))
    return await session.events_until(COMPLETED, "error")


def _types(events: list[dict[str, object]]) -> list[object]:
    return [event["type"] for event in events]


def test_nvidia_riva_deployments_get_a_realtime_config_from_their_params():
    config = ProviderConfigManager.get_provider_realtime_config(
        model=MODEL,
        provider=LlmProviders.NVIDIA_RIVA,
        litellm_params={"model": "nvidia_riva/riva-asr", "language_code": "hi-IN", "interim_results": True},
    )
    assert isinstance(config, NvidiaRivaRealtimeConfig)
    assert config.options.language_code == "hi-IN"
    assert config.options.interim_results is True


async def test_session_language_and_rate_reach_riva_with_the_audio_unchanged(riva: RivaServer):
    async with _session(riva) as session:
        await session.send(_session_update("hi", 16000))
        await _turn(session)
    (streaming_config,) = riva.fake.configs
    assert streaming_config.interim_results is True
    assert streaming_config.config.language_code == "hi-IN"
    assert streaming_config.config.sample_rate_hertz == 16000
    assert streaming_config.config.profanity_filter is False
    assert streaming_config.config.enable_automatic_punctuation is True
    assert riva.fake.audio == [PCM, PCM]


async def test_without_a_session_update_the_deployment_language_and_openai_rate_apply(riva: RivaServer):
    async with _session(riva, language_code="hi-IN") as session:
        await _turn(session)
    assert riva.fake.configs[0].config.language_code == "hi-IN"
    assert riva.fake.configs[0].config.sample_rate_hertz == 24000


async def test_final_results_become_append_only_deltas_and_the_turn_completes_with_usage(riva: RivaServer):
    riva.fake.final_every = 2
    async with _session(riva) as session:
        await session.send(_session_update(rate=16000))
        events = await _turn(session, chunks=4)
    deltas = [event["delta"] for event in events if event["type"] == DELTA]
    assert deltas == ["Hello riva.", " Streaming hello."]
    assert _types(events)[0] == "input_audio_buffer.speech_started"
    assert _types(events)[-2:] == ["input_audio_buffer.speech_stopped", COMPLETED]
    assert events[-1]["transcript"] == "Hello riva. Streaming hello."
    assert events[-1]["usage"] == {"type": "duration", "seconds": 0.4}


@pytest.mark.parametrize("interim_results", [True, False])
async def test_interim_hypotheses_are_sent_only_when_the_deployment_opts_in(riva: RivaServer, interim_results: bool):
    async with _session(riva, interim_results=interim_results) as session:
        events = await _turn(session)
    interims = [event["transcript"] for event in events if event["type"] == INTERIM_EVENT_TYPE]
    assert interims == (["hello", "hello riva"] if interim_results else [])


async def test_each_commit_is_a_new_item_and_language_can_change_between_turns(riva: RivaServer):
    async with _session(riva) as session:
        await session.send(_session_update("en"))
        first = await _turn(session)
        await session.send(_session_update("hi"))
        second = await _turn(session)
    assert [config.config.language_code for config in riva.fake.configs] == ["en-US", "hi-IN"]
    assert first[-1]["item_id"] != second[-1]["item_id"]
    assert second[-1]["transcript"] == "Hello riva."


async def test_clear_drops_the_open_turn_and_acknowledges_it(riva: RivaServer):
    async with _session(riva) as session:
        await session.send(_append())
        await session.events_until("input_audio_buffer.speech_started")
        await session.send(_event("input_audio_buffer.clear"))
        cleared = await session.events_until("input_audio_buffer.cleared")
        after = await _turn(session)
    assert COMPLETED not in _types(cleared)
    assert _types(cleared)[-2:] == ["input_audio_buffer.speech_stopped", "input_audio_buffer.cleared"]
    assert after[-1]["transcript"] == "Hello riva."


async def test_clear_without_audio_is_still_acknowledged(riva: RivaServer):
    async with _session(riva) as session:
        await session.send(_event("input_audio_buffer.clear"))
        events = await session.events_until("input_audio_buffer.cleared")
    assert _types(events) == ["input_audio_buffer.cleared"]


async def test_a_turn_without_speech_completes_empty_and_bills_its_audio(riva: RivaServer):
    riva.fake.silent = True
    async with _session(riva) as session:
        await session.send(_session_update(rate=16000))
        events = await _turn(session, chunks=10)
    assert _types(events) == [COMPLETED]
    assert events[0]["transcript"] == ""
    assert events[0]["usage"] == {"type": "duration", "seconds": 1.0}


async def test_a_riva_failure_becomes_an_error_event_and_the_next_turn_recovers(riva: RivaServer):
    riva.fake.fail_with = grpc.StatusCode.UNAVAILABLE
    async with _session(riva) as session:
        failed = await _turn(session)
        riva.fake.fail_with = None
        recovered = await _turn(session)
    assert failed[-1]["type"] == "error"
    assert str(failed[-1]["error"]["message"]).startswith("NVIDIA Riva gRPC error (")
    assert recovered[-1]["transcript"] == "Hello riva."


async def test_nvcf_credentials_reach_riva_as_grpc_metadata(riva: RivaServer):
    config = NvidiaRivaRealtimeConfig(options=NvidiaRivaRealtimeOptions(nvcf_function_id="fn-1", use_ssl=False))
    session = ProviderSession(config)
    backend = await config.open_backend(riva.target, config.validate_environment({}, MODEL, api_key="nvapi-x"))
    async with backend:
        session.backend = backend
        await _turn(session)
    assert ("authorization", "Bearer nvapi-x") in riva.fake.metadata[0]
    assert ("function-id", "fn-1") in riva.fake.metadata[0]


async def test_nvcf_deployments_use_tls_unless_told_otherwise(riva: RivaServer):
    async with _session(riva, nvcf_function_id="fn-1") as session:
        events = await _turn(session)
    assert events[-1]["type"] == "error"
    assert riva.fake.configs == []


@pytest.mark.parametrize(
    "update",
    [
        _event("session.update", session={"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcmu"}}}}),
        _session_update(channels=2),
    ],
    ids=["g711", "stereo"],
)
def test_audio_other_than_mono_pcm16_is_rejected(update: str):
    with pytest.raises(NvidiaRivaRealtimeProtocolError):
        NvidiaRivaRealtimeConfig().transform_realtime_request(update, MODEL)


def test_audio_that_is_not_base64_pcm16_is_rejected():
    with pytest.raises(NvidiaRivaRealtimeProtocolError):
        NvidiaRivaRealtimeConfig().transform_realtime_request(_event("input_audio_buffer.append", audio="?"), MODEL)


@pytest.mark.parametrize(
    ("api_base", "target"),
    [
        ("10.0.0.5:50051", "10.0.0.5:50051"),
        ("grpc://10.0.0.5:50051", "10.0.0.5:50051"),
        ("https://riva.example.com:443/", "riva.example.com:443"),
    ],
)
def test_api_base_is_used_as_a_grpc_target(api_base: str, target: str):
    assert NvidiaRivaRealtimeConfig().get_complete_url(api_base, MODEL) == target


def test_api_base_is_required():
    with pytest.raises(ValueError, match="api_base"):
        NvidiaRivaRealtimeConfig().get_complete_url(None, MODEL)


def test_audio_of_an_unfinished_turn_is_billed_when_the_session_closes():
    config = NvidiaRivaRealtimeConfig()
    config.transform_realtime_request(_session_update(rate=16000), MODEL)
    config.transform_realtime_request(_append(PCM * 5), MODEL)
    assert config.unbilled_usage_on_session_close(MODEL) == {"type": "duration", "seconds": 0.5}
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)
    assert config.unbilled_usage_on_session_close(MODEL) is None


async def test_health_check_passes_when_riva_finishes_a_short_stream(riva: RivaServer):
    assert await nvidia_riva_realtime_health_check(MODEL, riva.target, None, NvidiaRivaRealtimeOptions()) is True


async def test_health_check_fails_when_riva_is_down(riva: RivaServer):
    riva.fake.fail_with = grpc.StatusCode.UNAVAILABLE
    with pytest.raises(NvidiaRivaException, match="NVIDIA Riva gRPC error"):
        await nvidia_riva_realtime_health_check(MODEL, riva.target, None, NvidiaRivaRealtimeOptions())


async def test_the_proxy_realtime_handler_streams_a_transcription_over_a_websocket(riva: RivaServer):
    from fastapi import FastAPI, WebSocket
    from fastapi.testclient import TestClient

    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    server_done = threading.Event()
    server_errors: list[BaseException] = []
    app = FastAPI()

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        await websocket.accept()
        logging_obj = MagicMock()
        logging_obj.litellm_trace_id = "sess_proxy"
        try:
            await asyncio.wait_for(
                BaseLLMHTTPHandler().async_realtime(
                    model=MODEL,
                    websocket=websocket,
                    logging_obj=logging_obj,
                    provider_config=NvidiaRivaRealtimeConfig(options=NvidiaRivaRealtimeOptions(interim_results=True)),
                    headers={},
                    api_base=riva.target,
                    query_params={"intent": "transcription"},
                ),
                timeout=10,
            )
        except BaseException as error:  # noqa: BLE001  # asserted below
            server_errors.append(error)
        finally:
            server_done.set()
            with contextlib.suppress(Exception):
                await websocket.close()

    def client() -> list[Mapping[str, object]]:
        received: list[Mapping[str, object]] = []
        with TestClient(app).websocket_connect("/v1/realtime") as ws:
            received.append(ws.receive_json())
            ws.send_text(_session_update("en", 16000))
            ws.send_text(_append())
            ws.send_text(_append())
            ws.send_text(_event("input_audio_buffer.commit"))
            while received[-1]["type"] != COMPLETED:
                received.append(ws.receive_json())
            ws.close()
            assert server_done.wait(timeout=10), "the proxy session did not end after the client hung up"
        return received

    events = await asyncio.wait_for(asyncio.to_thread(client), timeout=30)

    assert server_errors == [], f"the proxy session ended with {server_errors!r}"
    assert _types(events)[0] == "session.created"
    assert INTERIM_EVENT_TYPE in _types(events)
    assert events[-1]["transcript"] == "Hello riva."
    assert riva.fake.audio == [PCM, PCM]
