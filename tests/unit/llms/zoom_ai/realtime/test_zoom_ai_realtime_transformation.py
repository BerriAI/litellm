import json
from collections.abc import Mapping
from types import TracebackType
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeTranscriptionProtocolError
from litellm.llms.zoom_ai.realtime.transformation import (
    ZoomAIThinkProvider,
    ZoomAIVoiceAgentBackend,
    zoom_ai_think_provider,
)

_JSON: Final = TypeAdapter(object)
_TOOL: Final[Mapping[str, object]] = {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}
_BYOL: Final = ZoomAIThinkProvider.model_validate(
    {"byol_provider": "anthropic", "byol_model": "claude-haiku-5-5", "byol_api_key": "<BYOL_KEY>"}
)
_LISTEN_24K: Final = {"format": {"type": "pcm16", "rate": 24000}}
_BYOL_THINK: Final = {
    "provider": {"type": "anthropic", "model": "claude-haiku-5-5", "headers": {"X-Api-Key": "<BYOL_KEY>"}}
}
_ZOOM_SESSION_CREATED: Final = {
    "type": "session.created",
    "session": {
        "id": "sess_1",
        "listen": {
            "format": {"type": "pcm16", "rate": 16000},
            "transcription": {"language": "en"},
            "turn_detection": {"create_response": True, "interrupt_response": True},
        },
        "think": {"instructions": "", "provider": {"type": "zoom", "model": "gemma-4"}, "tool_choice": "auto"},
        "speak": {"format": {"type": "pcm16", "rate": 16000}, "voice": "jenna"},
    },
}


class _FakeZoomSocket:
    def __init__(self, *server_messages: str | bytes) -> None:
        self.sent: list[str | bytes] = []  # mutable-ok: records what the backend sends
        self._server_messages: Final = iter(server_messages)

    async def __aenter__(self) -> "_FakeZoomSocket":
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        return None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def recv(self, decode: bool | None = None) -> str | bytes:
        return next(self._server_messages)

    async def close(self) -> None:
        return None

    def sent_events(self) -> list[object]:  # mutable-ok: decoded copy for assertions
        return [_JSON.validate_json(message) for message in self.sent]


async def _send_all(backend: ZoomAIVoiceAgentBackend, *events: Mapping[str, object]) -> None:
    for event in events:
        await backend.send(json.dumps(event))


@pytest.mark.asyncio
async def test_a_ga_session_update_reaches_zoom_as_listen_think_and_speak() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom),
        {
            "type": "session.update",
            "event_id": "evt_1",
            "session": {
                "type": "realtime",
                "model": "voice-agent",
                "instructions": "Be brief.",
                "tools": [_TOOL],
                "tool_choice": "auto",
                "max_output_tokens": 200,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "transcription": {"language": "en"},
                        "turn_detection": {"type": "server_vad", "interrupt_response": False},
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 16000}, "voice": "ava"},
                },
            },
        },
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "event_id": "evt_1",
            "session": {
                "listen": {
                    "format": {"type": "pcm16", "rate": 16000},
                    "transcription": {"language": "en"},
                    "turn_detection": {"interrupt_response": False},
                },
                "think": {
                    "instructions": "Be brief.",
                    "tools": [_TOOL],
                    "tool_choice": "auto",
                    "response_token_limit": 200,
                },
                "speak": {"voice": "ava", "format": {"type": "pcm16", "rate": 16000}},
            },
        }
    ]


@pytest.mark.asyncio
async def test_input_audio_is_read_at_the_client_rate_across_updates_and_at_24_khz_when_it_names_none() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom),
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm"}}}}},
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}}}},
        {"type": "session.update", "session": {"instructions": "Be brief."}},
    )

    assert [event["session"]["listen"] for event in zoom.sent_events()] == [
        _LISTEN_24K,
        {"format": {"type": "pcm16", "rate": 8000}},
        {"format": {"type": "pcm16", "rate": 8000}},
    ]


@pytest.mark.asyncio
async def test_a_text_only_session_stays_text_only_across_later_updates() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom),
        {"type": "session.update", "session": {"output_modalities": ["text"]}},
        {"type": "session.update", "session": {"instructions": "Now answer in French."}},
        {"type": "session.update", "session": {"output_modalities": ["audio"]}},
    )

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": None}},
        {
            "type": "session.update",
            "session": {"listen": _LISTEN_24K, "think": {"instructions": "Now answer in French."}, "speak": None},
        },
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}},
    ]


@pytest.mark.asyncio
async def test_under_drop_params_turning_server_vad_off_stops_zoom_answering_and_interrupting_on_its_own() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom, drop_params=True),
        {"type": "session.update", "session": {"audio": {"input": {"turn_detection": None}}}},
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {
                    **_LISTEN_24K,
                    "turn_detection": {"create_response": False, "interrupt_response": False},
                },
                "think": {},
                "speak": {},
            },
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "param"),
    (
        ({"audio": {"input": {"format": {"type": "audio/pcmu"}}}}, "audio.input.format"),
        ({"audio": {"input": {"noise_reduction": {"type": "near_field"}}}}, "audio.input.noise_reduction"),
        ({"audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}}, "audio.input.transcription.model"),
        ({"audio": {"input": {"transcription": {"prompt": "LiteLLM"}}}}, "audio.input.transcription.prompt"),
        ({"audio": {"input": {"turn_detection": None}}}, "audio.input.turn_detection"),
        ({"audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}}, "audio.input.turn_detection.type"),
        ({"audio": {"input": {"turn_detection": {"threshold": 0.7}}}}, "audio.input.turn_detection.threshold"),
        ({"audio": {"input": {"turn_detection": {"silence_duration_ms": 200}}}}, "audio.input.turn_detection.silence_duration_ms"),
        ({"audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}}}}, "audio.output.format"),
        ({"audio": {"output": {"format": {"type": "audio/pcm"}}}}, "audio.output.format"),
        ({"audio": {"output": {"voice": "Marin"}}}, "audio.output.voice"),
        ({"audio": {"output": {"speed": 1.5}}}, "audio.output.speed"),
        ({"truncation": "disabled"}, "truncation"),
        ({"prompt": {"id": "pmpt_1"}}, "prompt"),
        ({"tracing": "auto"}, "tracing"),
        ({"include": ["item.input_audio_transcription.logprobs"]}, "include"),
    ),
)
async def test_a_setting_zoom_cannot_honor_is_refused_and_leaves_the_session_as_it_was(
    setting: Mapping[str, object], param: str
) -> None:
    zoom: Final = _FakeZoomSocket()
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    with pytest.raises(RealtimeTranscriptionProtocolError, match=rf"cannot honor session\.{param}\. Set drop_params"):
        await _send_all(backend, {"type": "session.update", "session": {"output_modalities": ["text"], **setting}})
    await _send_all(backend, {"type": "response.create"})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {}}},
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_a_refusal_names_every_setting_zoom_cannot_honor() -> None:
    with pytest.raises(
        RealtimeTranscriptionProtocolError, match=r"cannot honor session\.audio\.output\.voice, session\.tracing\."
    ):
        await _send_all(
            ZoomAIVoiceAgentBackend(_FakeZoomSocket()),
            {"type": "session.update", "session": {"tracing": "auto", "audio": {"output": {"voice": "alloy"}}}},
        )


@pytest.mark.asyncio
async def test_default_values_of_settings_zoom_cannot_honor_pass() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom),
        {
            "type": "session.update",
            "session": {
                "truncation": "auto",
                "tracing": None,
                "include": [],
                "audio": {
                    "input": {
                        "noise_reduction": None,
                        "transcription": {"model": None, "prompt": ""},
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 500,
                            "idle_timeout_ms": None,
                        },
                    },
                    "output": {"speed": 1, "format": {"type": "audio/pcm", "rate": 16000}},
                },
            },
        },
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {"listen": _LISTEN_24K, "think": {}, "speak": {"format": {"type": "pcm16", "rate": 16000}}},
        }
    ]


@pytest.mark.asyncio
async def test_drop_params_drops_every_setting_zoom_cannot_honor_and_keeps_the_rest() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom, drop_params=True),
        {
            "type": "session.update",
            "session": {
                "instructions": "Be brief.",
                "tracing": "auto",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcma"},
                        "noise_reduction": {"type": "far_field"},
                        "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                        "turn_detection": {"type": "semantic_vad", "eagerness": "low", "create_response": False},
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin", "speed": 1.2},
                },
            },
        },
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {**_LISTEN_24K, "transcription": {"language": "en"}, "turn_detection": {"create_response": False}},
                "think": {"instructions": "Be brief."},
                "speak": {},
            },
        }
    ]


@pytest.mark.asyncio
async def test_a_client_that_skips_session_update_still_opens_a_zoom_session_first() -> None:
    zoom: Final = _FakeZoomSocket()
    item: Final = {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
    }

    await _send_all(ZoomAIVoiceAgentBackend(zoom), item, {"type": "response.create"})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}},
        item,
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_a_session_zoom_refused_the_first_update_of_opens_with_defaults_before_the_next_event() -> None:
    zoom: Final = _FakeZoomSocket(
        json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "unsupported voice 'bob'"}})
    )
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)
    item: Final = {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
    }

    await _send_all(backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}})
    await backend.recv()
    await _send_all(backend, item, {"type": "response.create"})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {"voice": "bob"}}},
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {}}},
        item,
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_the_byol_key_goes_in_every_session_update_until_zoom_accepts_it() -> None:
    zoom: Final = _FakeZoomSocket(
        json.dumps({"type": "error", "error": {"message": "unsupported voice 'bob'"}}),
        json.dumps({"type": "session.updated", "session": {"id": "sess_1"}}),
    )
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    await _send_all(backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}})
    await backend.recv()
    await _send_all(backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "ava"}}}})
    await backend.recv()
    await _send_all(backend, {"type": "session.update", "session": {"instructions": "Be brief."}})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {"voice": "bob"}}},
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {"voice": "ava"}}},
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {"instructions": "Be brief."}, "speak": {}}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "forwarded"),
    (
        (True, {"type": "response.create", "event_id": "evt_2"}),
        (False, {"type": "response.create", "event_id": "evt_2", "response": {"instructions": "Shout."}}),
    ),
)
async def test_a_response_override_zoom_refuses_is_dropped_only_under_drop_params(
    drop_params: bool, forwarded: Mapping[str, object]
) -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom, drop_params=drop_params),
        {"type": "session.update", "session": {}},
        {"type": "response.create", "event_id": "evt_2", "response": {"instructions": "Shout."}},
    )

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}},
        forwarded,
    ]


@pytest.mark.asyncio
async def test_binary_frames_are_forwarded_untouched() -> None:
    zoom: Final = _FakeZoomSocket()

    await ZoomAIVoiceAgentBackend(zoom).send(b"\x00\x01")

    assert zoom.sent == [b"\x00\x01"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("think_provider", "model"), ((None, "voice-agent"), (_BYOL, "voice-agent-byol"))
)
async def test_zoom_session_events_reach_the_client_as_ga_sessions_naming_the_billed_tier(
    think_provider: ZoomAIThinkProvider | None, model: str
) -> None:
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(json.dumps(_ZOOM_SESSION_CREATED)), think_provider=think_provider
    )

    event: Final = _JSON.validate_json(await backend.recv(decode=False))

    assert event == {
        "type": "session.created",
        "session": {
            "type": "realtime",
            "object": "realtime.session",
            "id": "sess_1",
            "model": model,
            "output_modalities": ["audio"],
            "instructions": "",
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 16000},
                    "transcription": {"language": "en"},
                    "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True},
                },
                "output": {"format": {"type": "audio/pcm", "rate": 16000}, "voice": "jenna"},
            },
        },
    }


@pytest.mark.asyncio
async def test_a_text_only_zoom_session_reads_as_text_output() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(json.dumps({"type": "session.updated", "session": {"think": {}, "speak": None}}))
    )

    assert _JSON.validate_json(await backend.recv()) == {
        "type": "session.updated",
        "session": {
            "type": "realtime",
            "object": "realtime.session",
            "model": "voice-agent",
            "output_modalities": ["text"],
            "audio": {},
        },
    }


@pytest.mark.asyncio
async def test_server_events_come_out_of_zoom_payload_envelope() -> None:
    delta: Final = {"type": "response.output_text.delta", "delta": "Paris"}
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(json.dumps({"type": "response.output_text.delta", "payload": delta}), json.dumps(delta))
    )

    assert [_JSON.validate_json(await backend.recv()), _JSON.validate_json(await backend.recv())] == [delta, delta]


@pytest.mark.asyncio
async def test_zoom_beta_item_created_event_reaches_the_client_under_its_ga_name() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(json.dumps({"type": "conversation.item.created", "item": {"id": "item_1"}}))
    )

    assert _JSON.validate_json(await backend.recv()) == {"type": "conversation.item.added", "item": {"id": "item_1"}}


def test_a_voice_agent_deployment_uses_zoom_built_in_llm() -> None:
    assert zoom_ai_think_provider("voice-agent", {"model": "zoom_ai/voice-agent", "api_key": "<ZOOM_KEY>"}) is None


def test_byol_params_on_the_standard_voice_agent_are_refused_so_billing_matches_the_model() -> None:
    with pytest.raises(ValueError, match="need model zoom_ai/voice-agent-byol") as rejection:
        zoom_ai_think_provider("voice-agent", {"byol_api_key": "<BYOL_KEY>"})

    assert "<BYOL_KEY>" not in str(rejection.value)


def test_a_byol_deployment_without_its_llm_is_refused_naming_the_missing_params() -> None:
    with pytest.raises(ValueError, match=r"voice-agent-byol needs a valid byol_provider, byol_model, byol_api_key\.") as rejection:
        zoom_ai_think_provider("voice-agent-byol", {"model": "zoom_ai/voice-agent-byol", "api_key": "<ZOOM_KEY>"})

    assert "pydantic" not in str(rejection.value)


def test_a_rejected_byol_config_never_echoes_the_key() -> None:
    with pytest.raises(ValueError, match="needs a valid byol_provider, byol_model") as rejection:
        zoom_ai_think_provider(
            "voice-agent-byol", {"api_key": "<ZOOM_KEY>", "byol_provider": "gemini", "byol_api_key": "<BYOL_KEY>"}
        )

    assert "<BYOL_KEY>" not in str(rejection.value)
    assert "<ZOOM_KEY>" not in str(rejection.value)
    assert "<BYOL_KEY>" not in repr(zoom_ai_think_provider(
        "voice-agent-byol", {"byol_provider": "openai", "byol_model": "gpt-5.5", "byol_api_key": "<BYOL_KEY>"}
    ))
