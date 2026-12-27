import asyncio
import json
import re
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


def _realtime_config_for_row(model: str, supports_dialogue: bool, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(
        litellm.model_cost,
        f"elevenlabs/{model}",
        {
            "litellm_provider": "elevenlabs",
            "mode": "audio_speech",
            "elevenlabs_supports_realtime_dialogue": supports_dialogue,
        },
    )
    monkeypatch.delenv("ELEVENLABS_API_BASE", raising=False)
    config: Final = ProviderConfigManager.get_provider_realtime_config(
        f"elevenlabs/{model}", LlmProviders.ELEVENLABS, litellm_params={"voice": "speaker"}
    )
    assert config is not None
    return config.get_complete_url(None, model)


def test_a_cost_map_row_with_the_dialogue_flag_streams_speech_whatever_its_name(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = urlsplit(_realtime_config_for_row("eleven_v9_preview", True, monkeypatch))
    assert (url.netloc, url.path) == ("api.elevenlabs.io", "/v1/text-to-dialogue/stream-input")
    assert parse_qs(url.query)["model_id"] == ["eleven_v9_preview"]


def test_eleven_v4_turbo_is_refused_on_realtime_once_its_row_drops_the_dialogue_flag(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="Unsupported ElevenLabs realtime model"):
        _realtime_config_for_row(MODEL, False, monkeypatch)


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
    with pytest.raises(ElevenLabsProtocolError, match="voice"):
        config.transform_realtime_request('{"type":"session.update","session":{"voice":"two"}}', MODEL)
    (text,) = config.transform_realtime_request(_append("Hi"), MODEL)
    assert json.loads(text) == {"inputs": [{"voice_id": "one", "text": "Hi"}]}


@pytest.mark.parametrize(
    ("session", "ignored"),
    (
        ({"instructions": "Sound cheerful"}, "instructions"),
        ({"output_audio_format": "g711_ulaw"}, "output_audio_format"),
        ({"audio": {"output": {"format": {"type": "audio/pcmu"}}}}, "audio.output.format"),
        ({"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}, "audio.output.format"),
        ({"audio": {"output": {"speed": 1.5}}}, "audio.output.speed"),
        ({"turn_detection": {"type": "server_vad"}}, "turn_detection"),
        ({"modalities": ["text"]}, "modalities"),
    ),
)
def test_a_session_setting_elevenlabs_cannot_apply_is_refused_unless_drop_params(
    session: dict[str, object], ignored: str
) -> None:
    update: Final = json.dumps({"type": "session.update", "session": {"voice": "one", **session}})
    with pytest.raises(ElevenLabsProtocolError, match=ignored):
        ElevenLabsDialogueConfig().transform_realtime_request(update, MODEL)
    (registration,) = ElevenLabsDialogueConfig(drop_params=True).transform_realtime_request(update, MODEL)
    assert json.loads(registration) == {"voices": ["one"]}


@pytest.mark.parametrize(
    "session",
    (
        {"output_audio_format": "pcm16", "modalities": ["audio", "text"], "instructions": ""},
        {"type": "realtime", "output_modalities": ["audio"], "audio": {"output": {"format": {"type": "audio/pcm"}}}},
        {"audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}}}, "tools": []},
        {"output_audio_format": "pcm_24000"},
    ),
)
def test_settings_that_match_the_deployment_register_the_voice(session: dict[str, object]) -> None:
    update: Final = json.dumps({"type": "session.update", "session": {"voice": "one", **session}})
    (registration,) = ElevenLabsDialogueConfig().transform_realtime_request(update, MODEL)
    assert json.loads(registration) == {"voices": ["one"]}


@pytest.mark.parametrize(
    ("output_format", "reported"),
    (("pcm_24000", "pcm16"), ("ulaw_8000", "g711_ulaw"), ("mp3_44100_128", "mp3_44100_128")),
)
def test_the_session_reports_its_output_format_by_a_name_session_update_accepts(
    output_format: str, reported: str
) -> None:
    config: Final = ElevenLabsDialogueConfig(ElevenLabsDialogueOptions(voice="one", output_format=output_format))
    created: Final = config.transform_session_created_event(MODEL, "session")
    update: Final = json.dumps({"type": "session.update", "session": {"voice": "one", "output_audio_format": reported}})

    assert created["session"]["output_audio_format"] == reported
    assert [json.loads(frame) for frame in config.transform_realtime_request(update, MODEL)] == [{"voices": ["one"]}]


async def test_an_early_keep_alive_does_not_lock_in_the_default_voice() -> None:
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(
        ElevenLabsDialogueOptions(voice="default"), connect=RecordingConnect(upstream)
    )
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, '{"keep_alive":true}')
        await _send(config, backend, '{"type":"session.update","session":{"audio":{"output":{"voice":"chosen"}}}}')
        await _send(config, backend, '{"keep_alive":true}')
        await _send(config, backend, _append("Hello"))

    assert [json.loads(frame) for frame in upstream.sent] == [
        {"voices": ["chosen"]},
        {"keep_alive": True},
        {"inputs": [{"voice_id": "chosen", "text": "Hello"}]},
    ]


async def test_every_session_update_is_answered_while_the_voice_is_registered_once(logger: Logging) -> None:
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(upstream))
    config.transform_session_created_event(MODEL, "session")
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, '{"type":"session.update","session":{"voice":"one"}}')
        first: Final = await backend.recv()
        waiting: Final = asyncio.ensure_future(backend.recv())
        await asyncio.sleep(0)
        for session in ("{}", '{"audio":{"output":{"voice":"one"}}}'):
            await _send(config, backend, f'{{"type":"session.update","session":{session}}}')
        later: Final = (await asyncio.wait_for(waiting, 1), await asyncio.wait_for(backend.recv(), 1))

    assert upstream.sent == ['{"voices": ["one"]}']
    replies: Final = tuple(event for frame in (first, *later) for event in _events(config, logger, frame))
    assert [event["type"] for event in replies] == ["session.updated"] * 3
    assert {event["session"]["voice"] for event in replies} == {"one"}


@pytest.mark.parametrize(
    "response",
    (
        {"instructions": "Whisper"},
        {"voice": "two"},
        {"output_modalities": ["text"]},
        {"audio": {"output": {"format": {"type": "audio/pcmu"}}}},
        {"metadata": {"topic": "weather"}},
    ),
)
async def test_response_options_elevenlabs_cannot_apply_are_refused_unless_drop_params(
    response: dict[str, object],
) -> None:
    create: Final = json.dumps({"type": "response.create", "response": response})
    with pytest.raises(ElevenLabsProtocolError, match="drop_params"):
        ElevenLabsDialogueConfig().transform_realtime_request(create, MODEL)
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(upstream), drop_params=True)
    async with await config.open_backend("wss://example.test", {}) as backend:
        await _send(config, backend, _append("Hi"))
        await _send(config, backend, create)

    assert upstream.sent[-1] == '{"flush":true}'


async def test_response_options_that_match_the_session_flush_the_turn() -> None:
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(upstream))
    create: Final = {"output_modalities": ["audio"], "audio": {"output": {"voice": "one", "format": "pcm16"}}}
    async with await config.open_backend("wss://example.test", {}) as backend:
        await _send(config, backend, '{"type":"session.update","session":{"voice":"one"}}')
        await _send(config, backend, _append("Hi"))
        await _send(config, backend, json.dumps({"type": "response.create", "response": create}))

    assert upstream.sent[-1] == '{"flush":true}'


def test_an_unsupported_client_event_is_dropped_only_with_drop_params() -> None:
    cancel: Final = '{"type":"response.cancel"}'
    with pytest.raises(ElevenLabsProtocolError, match=r"response\.cancel is not supported"):
        ElevenLabsDialogueConfig().transform_realtime_request(cancel, MODEL)
    assert ElevenLabsDialogueConfig(drop_params=True).transform_realtime_request(cancel, MODEL) == ()


def test_response_create_without_new_text_is_answered_with_an_error_and_the_session_continues() -> None:
    config: Final = ElevenLabsDialogueConfig()
    with pytest.raises(ElevenLabsProtocolError, match=r"conversation\.item\.create"):
        config.transform_realtime_request('{"type":"response.create"}', MODEL)
    registration, text = config.transform_realtime_request(_append("Hi"), MODEL)
    assert json.loads(text) == {"inputs": [{"voice_id": json.loads(registration)["voices"][0], "text": "Hi"}]}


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
        await _send(config, backend, '{"type":"response.create"}')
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
    assert events[-1]["response"]["id"] == events[0]["response"]["id"]
    assert {event["response_id"] for event in events if "response_id" in event} == {events[0]["response"]["id"]}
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


def test_an_empty_text_fragment_sends_nothing_and_later_text_is_still_spoken() -> None:
    config: Final = ElevenLabsDialogueConfig(ElevenLabsDialogueOptions(voice="speaker"))
    assert config.transform_realtime_request(_append(""), MODEL) == ()
    assert config.transform_realtime_request(_append("", ""), MODEL) == ()
    setup, text = config.transform_realtime_request(_append("Spoken"), MODEL)
    assert json.loads(setup) == {"voices": ["speaker"]}
    assert json.loads(text) == {"inputs": [{"voice_id": "speaker", "text": "Spoken"}]}


@pytest.mark.parametrize(
    "item",
    [
        {"role": "user", "content": []},
        {"role": "user", "content": [{"type": "input_audio", "audio": ""}]},
        {"role": "assistant", "content": [{"type": "input_text", "text": ""}]},
    ],
)
def test_an_item_that_is_not_user_text_is_still_refused(item: dict[str, object]) -> None:
    config: Final = ElevenLabsDialogueConfig()
    with pytest.raises(ElevenLabsProtocolError, match="Send a user message with input_text content"):
        config.transform_realtime_request(json.dumps({"type": "conversation.item.create", "item": item}), MODEL)


async def test_unflushed_text_is_billed_on_disconnect_once_elevenlabs_speaks_or_starts_generating_it(
    logger: Logging,
) -> None:
    silent: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    silent_backend: Final = await silent.open_backend("wss://example.test", {})
    async with silent_backend:
        await _send(silent, silent_backend, _append("Never spoken"))

    speaking: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    speaking_backend: Final = await speaking.open_backend("wss://example.test", {})
    async with speaking_backend:
        await _send(speaking, speaking_backend, _append("Already speaking"))
        *_, delta = _events(speaking, logger, '{"audio":"AQI="}')

    queued: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    queued_backend: Final = await queued.open_backend("wss://example.test", {})
    async with queued_backend:
        await _send(queued, queued_backend, _append("First"))
        await _send(queued, queued_backend, '{"type":"response.create"}')
        _events(queued, logger, '{"audio":"AQI="}')
        await _send(queued, queued_backend, _append("Typed next"))

    long_text: Final = ("Our long story begins in a small ", "harbor town where the boats leave at dawn. ")
    buffered: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    buffered_backend: Final = await buffered.open_backend("wss://example.test", {})
    async with buffered_backend:
        for text in long_text:
            await _send(buffered, buffered_backend, _append(text))

    few_words: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    few_words_backend: Final = await few_words.open_backend("wss://example.test", {})
    async with few_words_backend:
        await _send(few_words, few_words_backend, _append("Supercalifragilisticexpialidocious is long. "))

    assert silent.unbilled_response_on_session_close(MODEL) is None
    assert few_words.unbilled_response_on_session_close(MODEL) is None
    generating: Final = buffered.unbilled_response_on_session_close(MODEL)
    assert generating is not None
    assert generating["response"]["usage"]["input_characters"] == "".join(long_text).index("dawn.")
    spoken: Final = speaking.unbilled_response_on_session_close(MODEL)
    assert spoken is not None
    assert spoken["response"]["id"] == delta["response_id"]
    assert spoken["response"]["usage"]["input_characters"] == len("Already speaking")
    first_only: Final = queued.unbilled_response_on_session_close(MODEL)
    assert first_only is not None
    assert first_only["response"]["usage"]["input_characters"] == len("First")


@pytest.mark.parametrize(
    "tail", ("And so it is, and so it was. ", "Supercalifragilisticexpialidocious, extraordinarily. ")
)
@pytest.mark.parametrize("end", ("hang-up", "error", "flush-then-error", "flush-then-hang-up"))
async def test_a_cut_off_turn_bills_unflushed_text_only_through_where_elevenlabs_started_generating(
    end: str, tail: str, logger: Logging
) -> None:
    spoken: Final = "The tide keeps rolling in. The gulls keep circling the pier. "
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("Hello there. "))
        await _send(config, backend, '{"type":"response.create"}')
        _events(config, logger, '{"audio":"AQI=","is_final_audio_for_turn":true}')
        await _send(config, backend, _append(spoken))
        _events(config, logger, '{"audio":"AQI="}')
        await _send(config, backend, _append(tail))
        _events(config, logger, '{"audio":"AQI="}')
        if end.startswith("flush"):
            await _send(config, backend, '{"type":"response.create"}')
        if end.endswith("error"):
            events: Final = _events(config, logger, '{"error":"something_went_wrong","code":1011}')
            done: Final = next(e for e in events if e["type"] == "response.done")
            assert done["response"]["usage"]["input_characters"] == spoken.index("pier.")
            return
    closed: Final = config.unbilled_response_on_session_close(MODEL)
    assert closed is not None
    flushed_in_full: Final = end == "flush-then-hang-up"
    assert closed["response"]["usage"]["input_characters"] == (
        len(spoken + tail) if flushed_in_full else spoken.index("pier.")
    )


async def test_an_elevenlabs_error_bills_only_what_elevenlabs_was_generating_at_the_last_audio(logger: Logging) -> None:
    first: Final = "The tide keeps rolling in. The gulls keep circling the pier. "
    later: Final = "Meanwhile the evening ferry crossed the bay carrying travelers back to the island. "
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append(first))
        _events(config, logger, '{"audio":"AQI="}')
        await _send(config, backend, _append(later))
        await _send(config, backend, '{"type":"response.create"}')
        events: Final = _events(config, logger, '{"error":"something_went_wrong","code":1011}')
    done: Final = next(e for e in events if e["type"] == "response.done")
    assert done["response"]["usage"]["input_characters"] == first.index("pier.")


async def test_elevenlabs_closing_the_socket_after_audio_bills_only_what_it_was_generating_at_the_last_audio(
    logger: Logging,
) -> None:
    class ClosingUpstream(FakeUpstream):
        async def recv(self, decode: bool | None = None) -> str | bytes:
            raise ConnectionClosedError(rcvd=Close(1011, ""), sent=None)

    first: Final = "The tide keeps rolling in. The gulls keep circling the pier. "
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(ClosingUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append(first))
        _events(config, logger, '{"audio":"AQI="}')
        await _send(
            config,
            backend,
            _append("Meanwhile the evening ferry crossed the bay carrying travelers back to the island. "),
        )
        assert "voices" in json.loads(await backend.recv())
        with pytest.raises(ConnectionClosedError):
            await backend.recv()
    closed: Final = config.unbilled_response_on_session_close(MODEL)
    assert closed is not None
    assert closed["response"]["usage"]["input_characters"] == first.index("pier.")


_HARBOR: Final = "The harbor bell rang twice as the first boat came back to the dock. "


@pytest.mark.parametrize(
    ("typed", "held_back"),
    (
        pytest.param((_HARBOR, "I am so glad we did it at all, ok? "), "ok?", id="tail-starts-generation"),
        pytest.param((_HARBOR, "The seagulls finally came down to rest. "), "rest.", id="seven-word-tail"),
        pytest.param((_HARBOR, "I am so glad we did it at all. "), "dock.", id="tail-under-40-characters"),
        pytest.param(
            (_HARBOR, "Extraordinary circumstances necessitated unprecedented international cooperation. "),
            "dock.",
            id="tail-under-8-words",
        ),
        pytest.param(
            (_HARBOR, "The sleepy gulls sat on the pier. "), "pier.", id="trailing-space-reaches-40-characters"
        ),
        pytest.param((_HARBOR, "The sleepy gulls sat on the pier."), "dock.", id="tail-without-trailing-space"),
        pytest.param(tuple(re.findall(r"\S+\s*", _HARBOR)), "first", id="one-word-per-message"),
        pytest.param(tuple(re.findall(r"\s*\S+", _HARBOR)), "boat", id="one-word-per-message-leading-spaces"),
        pytest.param(tuple(re.findall(r"\S+|\s+", _HARBOR)), "first", id="spaces-sent-separately"),
        pytest.param(("The harbor bell rang twice as the first", "ly "), "firstly", id="word-finished-later"),
        pytest.param(
            ("Extraordinary circumstances necessitated truly unprecedented international coop", "eration. "),
            None,
            id="word-split-across-messages",
        ),
    ),
)
async def test_a_hang_up_bills_unflushed_text_through_the_last_word_elevenlabs_held_back(
    typed: tuple[str, ...], held_back: str | None
) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        for text in typed:
            await _send(config, backend, _append(text))
    closed: Final = config.unbilled_response_on_session_close(MODEL)
    if held_back is None:
        assert closed is None
        return
    assert closed is not None
    assert closed["response"]["usage"]["input_characters"] == "".join(typed).rindex(held_back)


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


async def test_a_turn_over_two_thousand_characters_reaches_elevenlabs_whole_in_frames_it_reads_in_full() -> None:
    upstream: Final = FakeUpstream()
    config: Final = ElevenLabsDialogueConfig(
        ElevenLabsDialogueOptions(voice="speaker"), connect=RecordingConnect(upstream)
    )
    long_text: Final = "A sentence of several words. " * 150
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("First"))
        await _send(config, backend, '{"type":"response.create"}')
        await _send(config, backend, _append(long_text, "Then more."))

    second_turn: Final = [json.loads(frame)["inputs"] for frame in upstream.sent[3:]]
    parts: Final = [part for inputs in second_turn for part in inputs]
    # ElevenLabs speaks at most 2,000 characters of one request (ttd-websocket API reference, 2026-12-19)
    assert all(sum(len(part["text"]) for part in inputs) <= 2000 for inputs in second_turn)
    assert "".join(part["text"] for part in parts) == long_text + "Then more."
    assert [part.get("new_turn", False) for part in parts] == [True, *(False for _ in parts[1:])]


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


@pytest.mark.parametrize(
    ("frame", "status_code", "error_type", "client_message"),
    (
        (
            '{"error":"too_many_concurrent_requests","message":"limit details","code":1008}',
            429,
            "rate_limit_exceeded",
            "ElevenLabs dialogue limit exceeded",
        ),
        (
            '{"error":"system_busy","message":"busy details","code":1008}',
            429,
            "rate_limit_exceeded",
            "ElevenLabs dialogue limit exceeded",
        ),
        (
            '{"error":"voice_not_found","message":"voice details","code":1008}',
            400,
            "invalid_request_error",
            "ElevenLabs rejected the dialogue request: voice_not_found",
        ),
    ),
)
async def test_provider_refusal_tells_the_client_why_without_the_provider_text(
    logger: Logging, frame: str, status_code: int, error_type: str, client_message: str
) -> None:
    config: Final = ElevenLabsDialogueConfig(connect=RecordingConnect(FakeUpstream()))
    backend: Final = await config.open_backend("wss://example.test", {})
    async with backend:
        await _send(config, backend, _append("Hello"))
        (error,) = _events(config, logger, frame)
    assert error["type"] == "error"
    assert error["error"] == {"type": error_type, "message": client_message, "code": json.loads(frame)["error"]}
    refusal: Final = config.session_refusal()
    assert isinstance(refusal, ElevenLabsException)
    assert refusal.status_code == status_code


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
