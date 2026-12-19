import asyncio
import json
from datetime import datetime, timezone
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend
from litellm.llms.elevenlabs.common_utils import ElevenLabsException
from litellm.llms.elevenlabs.realtime.dialogue import ElevenLabsDialogueConfig
from litellm.llms.elevenlabs.realtime.transformation import ElevenLabsProtocolError
from litellm.types.llms.elevenlabs import ElevenLabsDialogueOptions
from litellm.types.llms.openai import OpenAIRealtimeEvents
from litellm.types.realtime import RealtimeResponseTransformInput
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject, LlmProviders
from litellm.utils import ProviderConfigManager
from tests.unit.llms.elevenlabs.realtime.test_elevenlabs_realtime_backend import FakeUpstream, RecordingConnect

MODEL: Final = "eleven_v4_turbo"
STATE: Final[RealtimeResponseTransformInput] = {
    "session_configuration_request": None,
    "current_output_item_id": None,
    "current_response_id": None,
    "current_delta_chunks": None,
    "current_item_chunks": None,
    "current_conversation_id": None,
    "current_delta_type": None,
}


@pytest.fixture
def logger() -> Logging:
    return Logging(
        model=MODEL,
        messages=[],
        stream=True,
        call_type="_arealtime",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="test-dialogue",
        function_id="test-dialogue",
    )


def _append(*texts: str) -> str:
    content: Final = tuple({"type": "input_text", "text": text} for text in texts)
    return json.dumps({"type": "conversation.item.create", "item": {"role": "user", "content": content}})


async def _send(config: ElevenLabsDialogueConfig, backend: RealtimeBackend, message: str) -> None:
    for frame in config.transform_realtime_request(message, MODEL):
        await backend.send(frame)


def _events(config: ElevenLabsDialogueConfig, logger: Logging, frame: str) -> tuple[OpenAIRealtimeEvents, ...]:
    result: Final = config.transform_realtime_response(frame, MODEL, logger, STATE)["response"]
    return tuple(result) if isinstance(result, list) else (result,)


def test_dialogue_uses_the_deployed_model_and_only_the_supported_query_fields(local_model_cost_map: None) -> None:
    config: Final = ProviderConfigManager.get_provider_realtime_config(
        f"elevenlabs/{MODEL}",
        LlmProviders.ELEVENLABS,
        litellm_params={
            "voice": "speaker",
            "language_code": "es",
            "enable_logging": False,
            "output_format": "mp3_44100_128",
            "api_key": "<API_KEY>",
            "model_id": "other",
        },
    )
    assert config is not None
    url: Final = urlsplit(config.get_complete_url("https://regional.example/v1/?model_id=other", MODEL))
    assert (url.scheme, url.netloc, url.path) == ("wss", "regional.example", "/v1/text-to-dialogue/stream-input")
    assert parse_qs(url.query) == {
        "model_id": [MODEL],
        "language_code": ["es"],
        "enable_logging": ["false"],
        "output_format": ["mp3_44100_128"],
    }
    setup, text = config.transform_realtime_request(_append("One", " two"), MODEL)
    assert json.loads(setup) == {"voices": ["speaker"]}
    assert json.loads(text) == {
        "inputs": [{"voice_id": "speaker", "text": "One"}, {"voice_id": "speaker", "text": " two"}]
    }


def test_only_the_deployment_credential_reaches_elevenlabs(monkeypatch: pytest.MonkeyPatch) -> None:
    config: Final = ElevenLabsDialogueConfig()
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    headers: Final = {"Authorization": "<CLIENT_KEY>", "Xi-Api-Key": "<CLIENT_KEY>", "X-Trace": "trace"}
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        config.validate_environment(headers, MODEL)
    assert config.validate_environment(headers, MODEL, "<API_KEY>") == {
        "xi-api-key": "<API_KEY>",
        "X-Trace": "trace",
    }


def test_session_cannot_change_the_routed_model_or_registered_voice() -> None:
    config: Final = ElevenLabsDialogueConfig()
    with pytest.raises(ElevenLabsProtocolError, match="model"):
        config.transform_realtime_request('{"type":"session.update","session":{"model":"other"}}', MODEL)
    (registration,) = config.transform_realtime_request('{"type":"session.update","session":{"voice":"one"}}', MODEL)
    assert json.loads(registration) == {"voices": ["one"]}
    assert config.transform_realtime_request('{"type":"session.update","session":{}}', MODEL) == ()
    assert (
        config.transform_realtime_request(
            '{"type":"session.update","session":{"audio":{"output":{"voice":"one"}}}}', MODEL
        )
        == ()
    )
    with pytest.raises(ElevenLabsProtocolError, match="voice"):
        config.transform_realtime_request('{"type":"session.update","session":{"voice":"two"}}', MODEL)
    (text,) = config.transform_realtime_request(_append("Hi"), MODEL)
    assert json.loads(text) == {"inputs": [{"voice_id": "one", "text": "Hi"}]}


@pytest.mark.parametrize("control", ("keep_alive", "flush", "close_socket"))
def test_mixed_control_frames_cannot_silently_discard_input(control: str) -> None:
    config: Final = ElevenLabsDialogueConfig()
    with pytest.raises(ElevenLabsProtocolError):
        config.transform_realtime_request(json.dumps({control: True, "inputs": [{"text": "Hi"}]}), MODEL)
    registration, text = config.transform_realtime_request(_append("Next"), MODEL)
    assert json.loads(text)["inputs"] == [{"voice_id": json.loads(registration)["voices"][0], "text": "Next"}]


async def test_pipelined_turns_and_interrupted_text_are_billed_once_without_audio_tokens(
    local_model_cost_map: None,
    logger: Logging,
) -> None:
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(upstream))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("Hola ", "mundo."))
        await _send(config, backend, '{"type":"response.create"}')
        await _send(config, backend, '{"keep_alive":true}')
        await _send(config, backend, _append("你好"))
        await _send(config, backend, '{"flush":true}')
        await _send(config, backend, _append("Last"))
        first: Final = _events(config, logger, '{"is_final_audio_for_turn":true}')
        second: Final = _events(config, logger, '{"is_final_audio_for_turn":true}')
    interrupted: Final = config.unbilled_response_on_session_close(MODEL)
    assert interrupted is not None
    assert interrupted["response"]["status"] == "incomplete"
    assert config.unbilled_response_on_session_close(MODEL) is None
    assert json.loads(upstream.sent[3]) == {"keep_alive": True}
    assert json.loads(upstream.sent[4])["inputs"][0]["new_turn"] is True
    logged: Final = logger.normalize_logging_result([*first, *second, interrupted])
    assert isinstance(logged, LiteLLMRealtimeStreamLoggingObject)
    assert [
        event["response"]["usage"]["input_characters"] for event in logged.results if event["type"] == "response.done"
    ] == [len("Hola mundo."), len("你好"), len("Last")]
    characters: Final = len("Hola mundo.你好Last")
    assert logged.usage.input_characters == characters
    assert logged.usage.total_tokens == 0
    cost: Final = litellm.completion_cost(
        model=f"elevenlabs/{MODEL}",
        custom_llm_provider="elevenlabs",
        call_type="_arealtime",
        completion_response=logged,
    )
    assert cost == pytest.approx(characters * litellm.get_model_info(f"elevenlabs/{MODEL}")["input_cost_per_character"])


async def test_audio_turn_emits_a_complete_realtime_response_lifecycle(logger: Logging) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("Hello"))
        events: Final = _events(config, logger, '{"audio":"AQI=","is_final_audio_for_turn":true}')
    event_types: Final = tuple(event["type"] for event in events)
    assert event_types == (
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    )
    response_ids: Final = {event["response_id"] for event in events if "response_id" in event}
    response_ids.add(events[0]["response"]["id"])
    response_ids.add(events[-1]["response"]["id"])
    assert len(response_ids) == 1
    assert events[-1]["response"]["output"] == [
        {
            "id": events[1]["item"]["id"],
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_audio", "transcript": None}],
        }
    ]


def test_response_cancel_returns_an_explicit_error_without_closing_the_session() -> None:
    config: Final = ElevenLabsDialogueConfig()
    with pytest.raises(ElevenLabsProtocolError, match=r"response.cancel is not supported"):
        config.transform_realtime_request('{"type":"response.cancel"}', MODEL)
    assert config.transform_realtime_request(_append("Still open"), MODEL)


async def test_a_failed_write_does_not_count_as_synthesized_text() -> None:
    class FailingInput(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            if "inputs" in json.loads(message):
                raise ConnectionClosedError(rcvd=Close(1011, ""), sent=None)
            await super().send(message)

    upstream: Final = FailingInput()
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(upstream))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        with pytest.raises(ConnectionClosedError):
            await _send(config, backend, _append("This did not reach the server"))
    assert config.unbilled_response_on_session_close(MODEL) is None
    assert upstream.closed


@pytest.mark.parametrize("completion_during_flush", (False, True))
async def test_a_turn_completed_during_flush_starts_the_next_turn_and_bills_each_once(
    completion_during_flush: bool, logger: Logging
) -> None:
    flush_sent: Final = asyncio.Event()
    resume_send: Final = asyncio.Event()

    class BackpressuredUpstream(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            await super().send(message)
            if json.loads(message).get("flush"):
                flush_sent.set()
                await resume_send.wait()

    upstream: Final = BackpressuredUpstream()
    config: Final = ElevenLabsDialogueConfig(
        ElevenLabsDialogueOptions(voice="speaker"), connect=RecordingConnect(upstream)
    )
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("First"))
        await backend.recv()
        sending: Final = asyncio.create_task(_send(config, backend, '{"type":"response.create"}'))
        try:
            await asyncio.wait_for(flush_sent.wait(), 2)
            if not completion_during_flush:
                resume_send.set()
                await sending
            upstream.incoming.put_nowait('{"audio":"AQI=","is_final_audio_for_turn":true}')
            first: Final = _events(config, logger, await backend.recv())
            resume_send.set()
            await sending
            await _send(config, backend, _append("Second", " segment"))
            await _send(config, backend, '{"type":"session.close"}')
            upstream.incoming.put_nowait('{"audio":"AwQ=","is_final":true}')
            second: Final = _events(config, logger, await backend.recv())
        finally:
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)

    assert json.loads(upstream.sent[3]) == {
        "inputs": [
            {"text": "Second", "voice_id": "speaker", "new_turn": True},
            {"text": " segment", "voice_id": "speaker"},
        ]
    }
    assert first[-1]["response"]["id"] != second[-1]["response"]["id"]
    assert [
        first[-1]["response"]["usage"]["input_characters"],
        second[-1]["response"]["usage"]["input_characters"],
    ] == [
        len("First"),
        len("Second segment"),
    ]
    assert config.unbilled_response_on_session_close(MODEL) is None


async def test_provider_refusal_is_redacted_and_does_not_create_spend(logger: Logging) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("Hello"))
        (error,) = _events(
            config, logger, '{"error":"authentication_required","message":"private details","code":1008}'
        )
    assert error["type"] == "error"
    assert error["error"]["code"] == "authentication_required"
    assert "private details" not in str(error)
    refusal: Final = config.session_refusal()
    assert isinstance(refusal, ElevenLabsException)
    assert refusal.status_code == 401
    assert config.unbilled_response_on_session_close(MODEL) is None


@pytest.mark.parametrize("refused", (True, False))
async def test_health_probe_registers_one_voice_and_closes_without_synthesizing(
    local_model_cost_map: None,
    refused: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "<API_KEY>")
    upstream: Final = FakeUpstream()
    connect: Final = RecordingConnect(upstream)
    config: Final = ElevenLabsDialogueConfig(ElevenLabsDialogueOptions(voice="probe"), connect=connect)
    upstream.incoming.put_nowait('{"is_final_audio_for_turn":true}')
    upstream.incoming.put_nowait('{"error":"quota_exceeded","code":1008}' if refused else '{"is_final":true}')
    if refused:
        with pytest.raises(ElevenLabsException) as error:
            await config.health_check(MODEL, None, None)
        assert error.value.status_code == 429
    else:
        assert await config.health_check(MODEL, None, None)
    assert connect.calls[0][1] == {"xi-api-key": "<API_KEY>"}
    assert [json.loads(frame) for frame in upstream.sent] == [{"voices": ["probe"]}, {"close_socket": True}]
    assert upstream.closed


async def test_a_rejected_followup_keeps_the_first_turn_and_does_not_bill_the_rejected_text(logger: Logging) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("First"))
        await _send(config, backend, '{"type":"response.create"}')
        events: Final = _events(config, logger, '{"audio":"AQI=","is_final_audio_for_turn":true}')
        delta: Final = next(event for event in events if event["type"] == "response.output_audio.delta")
        audio_done: Final = next(event for event in events if event["type"] == "response.output_audio.done")
        done: Final = events[-1]
        assert delta["delta"] == "AQI="
        assert audio_done["response_id"] == done["response"]["id"]
        assert done["response"]["usage"]["input_characters"] == len("First")
        await _send(config, backend, _append("Rejected"))
        (error,) = _events(config, logger, '{"error":"quota_exceeded","code":1008}')
        assert error["type"] == "error"
    assert config.session_refusal() is None
    assert config.unbilled_response_on_session_close(MODEL) is None


async def test_socket_final_drains_turns_without_individual_end_markers(logger: Logging) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("First"))
        await _send(config, backend, '{"type":"response.create"}')
        await _send(config, backend, _append("Second"))
        await _send(config, backend, '{"type":"session.close"}')
        events: Final = _events(config, logger, '{"audio":"AQI=","is_final":true}')
        delta: Final = next(event for event in events if event["type"] == "response.output_audio.delta")
        audio_done: Final = next(event for event in events if event["type"] == "response.output_audio.done")
        done: Final = events[-1]
    assert delta["response_id"] == audio_done["response_id"] == done["response"]["id"]
    assert done["response"]["usage"]["input_characters"] == len("FirstSecond")
    assert _events(config, logger, '{"is_final":true}') == ()
    assert config.unbilled_response_on_session_close(MODEL) is None


async def test_interrupted_audio_does_not_bill_a_queued_turn_that_never_started(logger: Logging) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("First"))
        await _send(config, backend, '{"type":"response.create"}')
        events: Final = _events(config, logger, '{"audio":"AQI="}')
        delta: Final = next(event for event in events if event["type"] == "response.output_audio.delta")
        await _send(config, backend, _append("Rejected"))
        await _send(config, backend, '{"type":"response.create"}')
        error_events: Final = _events(config, logger, '{"error":"quota_exceeded","code":1008}')
        assert error_events[-1]["type"] == "error"
        assert error_events[-1]["error"]["code"] == "quota_exceeded"
        incomplete: Final = next(event for event in error_events if event["type"] == "response.done")
        assert incomplete["response"]["id"] == delta["response_id"]
        assert incomplete["response"]["status"] == "incomplete"
    interrupted: Final = config.unbilled_response_on_session_close(MODEL)
    assert interrupted is None
    assert config.unbilled_response_on_session_close(MODEL) is None


def test_adding_realtime_synthesis_preserves_the_existing_speech_health_check(local_model_cost_map: None) -> None:
    from litellm.proxy.health_check import resolve_health_check_mode

    params: Final = {"model": f"elevenlabs/{MODEL}"}
    assert resolve_health_check_mode({}, params) == "audio_speech"
    assert resolve_health_check_mode({"mode": "realtime"}, params) == "realtime"
