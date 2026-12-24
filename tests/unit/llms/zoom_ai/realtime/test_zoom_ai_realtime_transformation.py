import base64
import json
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import TypeAdapter
from websockets.exceptions import ConnectionClosed

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeTranscriptionProtocolError
from litellm.llms.zoom_ai.realtime.transformation import (
    ZoomAIThinkProvider,
    ZoomAIVoiceAgentBackend,
    zoom_ai_think_provider,
)
from litellm.types.guardrails import GuardrailEventHooks

_JSON: Final = TypeAdapter(object)
_TOOL: Final[Mapping[str, object]] = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {}},
}
_BYOL: Final = ZoomAIThinkProvider.model_validate(
    {"byol_provider": "anthropic", "byol_model": "claude-haiku-5-5", "byol_api_key": "<BYOL_KEY>"}
)
_LISTEN_24K: Final = {"format": {"type": "pcm16", "rate": 24000}}
_BYOL_THINK: Final = {
    "provider": {"type": "anthropic", "model": "claude-haiku-5-5", "headers": {"X-Api-Key": "<BYOL_KEY>"}}
}
_SESSION_UPDATED: Final = json.dumps({"type": "session.updated", "session": {"id": "sess_1"}})
_REFUSED_VOICE: Final = json.dumps(
    {"type": "error", "error": {"type": "invalid_request_error", "message": "unsupported voice 'bob'"}}
)
_NO_ACTIVE_RESPONSE: Final = json.dumps(
    {"type": "error", "error": {"type": "invalid_request_error", "message": "No active response to cancel"}}
)
_APPEND: Final = {"type": "input_audio_buffer.append", "audio": "AAAA"}
_GUARDRAIL_UPDATE: Final = {
    "type": "session.update",
    "event_id": "litellm_guardrail_1",
    "session": {
        "type": "realtime",
        "audio": {"input": {"turn_detection": {"type": "server_vad", "create_response": False}}},
    },
}
_GATED_TURNS: Final = {"create_response": False, "interrupt_response": True}
_GATED_SESSION_UPDATED: Final = json.dumps(
    {"type": "session.updated", "session": {"id": "sess_1", "listen": {"turn_detection": _GATED_TURNS}}}
)
_ITEM: Final = {
    "type": "conversation.item.create",
    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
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
    def __init__(self, *server_messages: str | bytes | Callable[[Sequence[str | bytes]], str]) -> None:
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
        message: Final = next(self._server_messages)
        return message(self.sent) if callable(message) else message

    async def close(self) -> None:
        return None

    def sent_events(self) -> list[object]:  # mutable-ok: decoded copy for assertions
        return [_JSON.validate_json(message) for message in self.sent]


def _zoom_error_for_the_unknown_item_deleted_last(sent: Sequence[str | bytes]) -> str:
    deletes: Final = [event for event in map(_JSON.validate_json, sent) if _is_item_delete(event)]
    item_id: Final = deletes[-1]["item_id"]
    return json.dumps(
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": f"unknown conversation item: '{item_id}'"},
        }
    )


def _is_item_delete(event: object) -> bool:
    return isinstance(event, dict) and event.get("type") == "conversation.item.delete"


async def _send_all(backend: ZoomAIVoiceAgentBackend, *events: Mapping[str, object]) -> None:
    for event in events:
        await backend.send(json.dumps(event))


def _append_of_size(size: int) -> Mapping[str, object]:
    envelope: Final = len(json.dumps({"type": "input_audio_buffer.append", "audio": ""}))
    return {"type": "input_audio_buffer.append", "audio": "A" * (size - envelope)}


async def _send_each_and_read_zoom_answer(backend: ZoomAIVoiceAgentBackend, *events: Mapping[str, object]) -> None:
    for event in events:
        await backend.send(json.dumps(event))
        await backend.recv()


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
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "ava"},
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
                    "turn_detection": {"create_response": True, "interrupt_response": False},
                },
                "think": {
                    "instructions": "Be brief.",
                    "tools": [_TOOL],
                    "tool_choice": "auto",
                    "response_token_limit": 200,
                },
                "speak": {"voice": "ava"},
            },
        }
    ]


@pytest.mark.asyncio
async def test_input_audio_is_read_at_the_client_rate_across_updates_and_at_24_khz_when_it_names_none() -> None:
    zoom: Final = _FakeZoomSocket(*(_SESSION_UPDATED,) * 3)

    await _send_each_and_read_zoom_answer(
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
    zoom: Final = _FakeZoomSocket(*(_SESSION_UPDATED,) * 3)

    await _send_each_and_read_zoom_answer(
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
async def test_under_drop_params_a_turn_detection_sent_after_turning_it_off_turns_zoom_answers_back_on() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED, _SESSION_UPDATED)

    await _send_each_and_read_zoom_answer(
        ZoomAIVoiceAgentBackend(zoom, drop_params=True),
        {"type": "session.update", "session": {"audio": {"input": {"turn_detection": None}}}},
        {"type": "session.update", "session": {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}}},
    )

    assert [event["session"]["listen"]["turn_detection"] for event in zoom.sent_events()] == [
        {"create_response": False, "interrupt_response": False},
        {"create_response": True, "interrupt_response": True},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "param"),
    (
        ({"audio": {"input": {"noise_reduction": {"type": "near_field"}}}}, "audio.input.noise_reduction"),
        ({"audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}}, "audio.input.transcription.model"),
        ({"audio": {"input": {"transcription": {"prompt": "LiteLLM"}}}}, "audio.input.transcription.prompt"),
        ({"audio": {"input": {"turn_detection": None}}}, "audio.input.turn_detection"),
        ({"audio": {"input": {"turn_detection": {"type": "near_field_vad"}}}}, "audio.input.turn_detection.type"),
        ({"audio": {"input": {"turn_detection": {"threshold": 0.7}}}}, "audio.input.turn_detection.threshold"),
        (
            {"audio": {"input": {"turn_detection": {"silence_duration_ms": 200}}}},
            "audio.input.turn_detection.silence_duration_ms",
        ),
        ({"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}, "audio.output.format"),
        ({"audio": {"output": {"voice": "Marin"}}}, "audio.output.voice"),
        ({"audio": {"output": {"speed": 1.5}}}, "audio.output.speed"),
        ({"truncation": "disabled"}, "truncation"),
        ({"prompt": {"id": "pmpt_1"}}, "prompt"),
        ({"tracing": "auto"}, "tracing"),
        ({"include": ["item.input_audio_transcription.logprobs"]}, "include"),
        ({"reasoning": {"effort": "low", "summary": "auto"}}, "reasoning"),
        ({"parallel_tool_calls": False}, "parallel_tool_calls"),
    ),
)
async def test_a_setting_zoom_cannot_honor_is_refused_and_leaves_the_session_as_it_was(
    setting: Mapping[str, object], param: str
) -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    with pytest.raises(RealtimeTranscriptionProtocolError, match=rf"cannot honor session\.{param}\. Set drop_params"):
        await _send_all(backend, {"type": "session.update", "session": {"output_modalities": ["text"], **setting}})
    await _send_each_and_read_zoom_answer(backend, {"type": "response.create"})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {}}},
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", (False, True))
@pytest.mark.parametrize(
    ("setting", "param"),
    (
        ({"audio": {"input": {"format": {"type": "audio/pcmu"}}}}, "audio.input.format"),
        ({"audio": {"input": {"format": {"type": "audio/pcma"}}}}, "audio.input.format"),
        ({"audio": {"output": {"format": {"type": "audio/pcmu"}}}}, "audio.output.format"),
    ),
)
async def test_an_audio_encoding_zoom_cannot_read_or_speak_is_refused_even_under_drop_params(
    setting: Mapping[str, object], param: str, drop_params: bool
) -> None:
    zoom: Final = _FakeZoomSocket()

    with pytest.raises(RealtimeTranscriptionProtocolError, match=rf"cannot honor session\.{param}$"):
        await _send_all(
            ZoomAIVoiceAgentBackend(zoom, drop_params=drop_params), {"type": "session.update", "session": setting}
        )

    assert zoom.sent_events() == []


@pytest.mark.asyncio
async def test_semantic_vad_and_a_reasoning_effort_reach_zoom_without_drop_params() -> None:
    zoom: Final = _FakeZoomSocket()

    await _send_all(
        ZoomAIVoiceAgentBackend(zoom),
        {
            "type": "session.update",
            "session": {
                "reasoning": {"effort": "low"},
                "audio": {
                    "input": {"turn_detection": {"type": "semantic_vad", "eagerness": "auto", "create_response": False}}
                },
            },
        },
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {**_LISTEN_24K, "turn_detection": {"create_response": False, "interrupt_response": True}},
                "think": {"reasoning": {"effort": "low"}},
                "speak": {},
            },
        }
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
                    "output": {"speed": 1, "format": {"type": "audio/pcm", "rate": 24000}},
                },
            },
        },
    )

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {**_LISTEN_24K, "turn_detection": {"create_response": True, "interrupt_response": True}},
                "think": {},
                "speak": {},
            },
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
                "listen": {
                    **_LISTEN_24K,
                    "transcription": {"language": "en"},
                    "turn_detection": {"create_response": False, "interrupt_response": True},
                },
                "think": {"instructions": "Be brief."},
                "speak": {},
            },
        }
    ]


class _SpokenInputGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return inputs


@pytest.mark.asyncio
async def test_with_a_spoken_input_guardrail_the_clients_first_update_still_sets_language_and_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _SpokenInputGuardrail(
                guardrail_name="spoken_input",
                event_hook=GuardrailEventHooks.realtime_input_transcription,
                default_on=True,
            )
        ],
    )
    client: Final = AsyncMock()
    client.scope = {"headers": []}
    client.receive_text = AsyncMock(
        side_effect=[
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "instructions": "Be brief.",
                        "reasoning": {"effort": "low"},
                        "audio": {"input": {"transcription": {"language": "es"}}},
                    },
                }
            ),
            ConnectionClosed(None, None),
        ]
    )
    zoom: Final = _FakeZoomSocket()

    await RealTimeStreaming(client, ZoomAIVoiceAgentBackend(zoom), MagicMock()).client_ack_messages()

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {
                    **_LISTEN_24K,
                    "transcription": {"language": "es"},
                    "turn_detection": {"create_response": False, "interrupt_response": True},
                },
                "think": {"instructions": "Be brief.", "reasoning": {"effort": "low"}},
                "speak": {},
            },
        }
    ]


@pytest.mark.asyncio
async def test_a_guardrail_update_ahead_of_audio_goes_in_the_session_zoom_opens_with() -> None:
    zoom: Final = _FakeZoomSocket(_GATED_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(backend, _GUARDRAIL_UPDATE, _APPEND)
    await backend.recv()

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {"listen": {**_LISTEN_24K, "turn_detection": _GATED_TURNS}, "think": {}, "speak": {}},
        },
        _APPEND,
    ]


@pytest.mark.asyncio
async def test_a_guardrail_update_behind_the_opening_session_holds_audio_until_zoom_accepts_it() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED, _GATED_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    opening_update: Final = {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}}
    gate_update: Final = {
        "type": "session.update",
        "session": {"listen": {**_LISTEN_24K, "turn_detection": _GATED_TURNS}, "think": {}, "speak": {}},
    }

    await _send_all(backend, _APPEND, _GUARDRAIL_UPDATE)
    await backend.recv()
    sent_before_zoom_accepts_the_gate: Final = zoom.sent_events()
    await backend.recv()

    assert sent_before_zoom_accepts_the_gate == [opening_update, gate_update]
    assert zoom.sent_events() == [opening_update, gate_update, _APPEND]


@pytest.mark.parametrize(
    ("client_events", "zoom_answers"),
    [
        ((_GUARDRAIL_UPDATE, _APPEND), (_SESSION_UPDATED,)),
        ((_APPEND, _GUARDRAIL_UPDATE), (_SESSION_UPDATED, _SESSION_UPDATED)),
        ((_APPEND, _GUARDRAIL_UPDATE), (_SESSION_UPDATED, _REFUSED_VOICE)),
    ],
    ids=["gate_in_opening_update", "gate_follows_opening_update", "zoom_refuses_the_gate"],
)
@pytest.mark.asyncio
async def test_a_guarded_session_ends_before_held_audio_reaches_zoom_when_zoom_keeps_answering_on_its_own(
    client_events: tuple[Mapping[str, object], ...], zoom_answers: tuple[str, ...]
) -> None:
    zoom: Final = _FakeZoomSocket(*zoom_answers)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(backend, *client_events)
    for _ in zoom_answers[1:]:
        await backend.recv()
    with pytest.raises(RealtimeTranscriptionProtocolError, match="kept answering speech on its own"):
        await backend.recv()

    assert _APPEND not in zoom.sent_events()


@pytest.mark.asyncio
async def test_a_guarded_session_ends_when_a_later_zoom_answer_turns_answering_on_its_own_back_on() -> None:
    zoom: Final = _FakeZoomSocket(_GATED_SESSION_UPDATED, _SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(backend, _GUARDRAIL_UPDATE, _APPEND)
    await backend.recv()
    await backend.send(json.dumps({"type": "session.update", "session": {"instructions": "Be brief."}}))

    with pytest.raises(RealtimeTranscriptionProtocolError, match="kept answering speech on its own"):
        await backend.recv()


@pytest.mark.asyncio
async def test_a_first_update_with_null_audio_settings_still_opens_zoom_with_the_guardrail_gate() -> None:
    zoom: Final = _FakeZoomSocket(_GATED_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(
        backend, _GUARDRAIL_UPDATE, {"type": "session.update", "session": {"audio": None, "instructions": "Be brief."}}
    )
    await backend.recv()

    assert zoom.sent_events() == [
        {
            "type": "session.update",
            "session": {
                "listen": {**_LISTEN_24K, "turn_detection": _GATED_TURNS},
                "think": {"instructions": "Be brief."},
                "speak": {},
            },
        }
    ]


_AUTO_RESPONSE_OFF: Final = {"type": "server_vad", "create_response": False}


@pytest.mark.parametrize(
    ("event_id", "session"),
    [
        ("litellm_guardrail_2", {"audio": None, "instructions": "Be brief."}),
        (
            "litellm_guardrail_2",
            {"instructions": "Be brief.", "audio": {"input": {"turn_detection": _AUTO_RESPONSE_OFF}}},
        ),
        (
            "litellm_guardrail_2",
            {"audio": {"input": {"turn_detection": _AUTO_RESPONSE_OFF}, "output": {"voice": "zoom-voice"}}},
        ),
        (
            "litellm_guardrail_2",
            {"audio": {"input": {"turn_detection": _AUTO_RESPONSE_OFF, "transcription": {"language": "fr"}}}},
        ),
        ("litellm_guardrail_2", {"audio": {"input": {"turn_detection": {"create_response": True}}}}),
        ("litellm_guardrail_2", {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}}),
        ("client_1", {"audio": {"input": {"turn_detection": _AUTO_RESPONSE_OFF}}}),
    ],
)
@pytest.mark.asyncio
async def test_an_update_that_does_more_than_litellms_guardrail_update_goes_to_zoom_as_the_clients_own(
    event_id: str, session: dict[str, object]
) -> None:
    zoom: Final = _FakeZoomSocket(_GATED_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(backend, _GUARDRAIL_UPDATE, {"type": "session.update", "event_id": event_id, "session": session})
    await backend.recv()

    assert [(sent.get("event_id"), sent["session"]["listen"].get("turn_detection")) for sent in zoom.sent_events()] == [
        (event_id, _GATED_TURNS)
    ]


@pytest.mark.asyncio
async def test_a_guardrail_update_after_zoom_accepted_a_session_goes_to_zoom() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED, _GATED_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_each_and_read_zoom_answer(
        backend,
        {"type": "session.update", "event_id": "client_1", "session": {"instructions": "Be brief."}},
        _GUARDRAIL_UPDATE,
    )

    assert [(sent.get("event_id"), sent["session"]["listen"].get("turn_detection")) for sent in zoom.sent_events()] == [
        ("client_1", None),
        (_GUARDRAIL_UPDATE["event_id"], _GATED_TURNS),
    ]


@pytest.mark.asyncio
async def test_a_client_that_skips_session_update_still_opens_a_zoom_session_first() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_all(backend, _ITEM, {"type": "response.create"})
    await backend.recv()

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}},
        _ITEM,
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_a_session_zoom_refused_the_first_update_of_opens_with_defaults_before_the_next_event() -> None:
    zoom: Final = _FakeZoomSocket(_REFUSED_VOICE, _SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    await _send_each_and_read_zoom_answer(
        backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}}
    )
    await _send_all(backend, _ITEM, {"type": "response.create"})
    await backend.recv()

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {"voice": "bob"}}},
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {}}},
        _ITEM,
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_events_sent_before_zoom_answers_the_first_update_wait_for_an_accepted_session_in_order() -> None:
    zoom: Final = _FakeZoomSocket(_REFUSED_VOICE, _SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    refused_update: Final = {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}}
    default_update: Final = {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {}}}
    later_item: Final = {**_ITEM, "event_id": "evt_later"}

    await _send_all(backend, refused_update, _ITEM, {"type": "response.create"})
    sent_before_zoom_answered: Final = zoom.sent_events()
    await backend.recv()
    await _send_all(backend, later_item)
    sent_before_zoom_accepted: Final = zoom.sent_events()
    await backend.recv()

    assert sent_before_zoom_answered == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": {}, "speak": {"voice": "bob"}}}
    ]
    assert sent_before_zoom_accepted == [*sent_before_zoom_answered, default_update]
    assert zoom.sent_events() == [*sent_before_zoom_accepted, _ITEM, {"type": "response.create"}, later_item]


@pytest.mark.asyncio
async def test_input_past_10_mb_waiting_for_zoom_is_refused_and_what_waited_still_reaches_zoom_in_order() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    chunk: Final = {"type": "input_audio_buffer.append", "audio": "A" * (4 * 1024 * 1024)}

    await _send_all(backend, chunk, chunk)
    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, {**chunk, "event_id": "evt_refused"})
    await backend.recv()

    assert zoom.sent_events()[1:] == [chunk, chunk]


@pytest.mark.asyncio
async def test_a_session_update_waiting_for_zoom_counts_toward_the_10_mb_limit() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket())
    long_instructions: Final = {"type": "session.update", "session": {"instructions": "A" * (6 * 1024 * 1024)}}

    await _send_all(backend, {"type": "session.update", "session": {}}, long_instructions)

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, {"type": "input_audio_buffer.append", "audio": "A" * (5 * 1024 * 1024)})


@pytest.mark.asyncio
async def test_input_waiting_for_zoom_may_fill_exactly_10_mb_and_the_next_event_is_refused() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket())

    await _send_all(backend, _append_of_size(10 * 1024 * 1024))

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, {"type": "input_audio_buffer.commit"})


@pytest.mark.asyncio
async def test_input_waiting_for_zoom_is_measured_in_bytes_so_6_mb_of_two_byte_text_passes_10_mb() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket())
    item: Final = {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "é" * (6 * 1024 * 1024)}],
        },
    }

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await backend.send(json.dumps(item, ensure_ascii=False))


@pytest.mark.asyncio
async def test_input_zoom_has_taken_no_longer_counts_toward_the_10_mb_limit() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    eight_mb: Final = _append_of_size(8 * 1024 * 1024)

    await _send_all(backend, eight_mb)
    await backend.recv()
    await _send_all(backend, eight_mb)

    assert zoom.sent_events()[1:] == [eight_mb, eight_mb]


@pytest.mark.asyncio
async def test_the_10_mb_limit_still_holds_after_the_guardrail_update_goes_to_zoom_ahead_of_waiting_input() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket(_SESSION_UPDATED))
    await _send_all(backend, _APPEND, _GUARDRAIL_UPDATE)
    await backend.recv()
    room_left: Final = 10 * 1024 * 1024 - len(json.dumps(_APPEND))

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, _append_of_size(room_left + 1))


@pytest.mark.asyncio
async def test_input_waiting_for_zoom_may_hold_10_000_events_and_the_next_event_is_refused() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket())
    commit: Final = {"type": "input_audio_buffer.commit"}

    await _send_all(backend, *(commit,) * 10_000)

    with pytest.raises(RealtimeTranscriptionProtocolError, match="10,000 events"):
        await _send_all(backend, commit)


@pytest.mark.asyncio
async def test_input_waiting_for_zoom_to_confirm_a_later_guardrail_update_stops_at_10_mb() -> None:
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket(_SESSION_UPDATED))
    await _send_all(backend, _APPEND)
    await backend.recv()
    await _send_all(backend, _GUARDRAIL_UPDATE)

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, _append_of_size(10 * 1024 * 1024 + 1))


@pytest.mark.asyncio
async def test_input_queued_behind_a_session_update_zoom_has_not_answered_stops_at_10_mb() -> None:
    update: Final = {"type": "session.update", "session": {"instructions": "Answer in one word"}}
    backend: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket(_SESSION_UPDATED))
    await _send_all(backend, _APPEND)
    await backend.recv()
    await _send_all(backend, update, update)

    with pytest.raises(RealtimeTranscriptionProtocolError, match="passed 10 MB"):
        await _send_all(backend, _append_of_size(10 * 1024 * 1024))


@pytest.mark.asyncio
async def test_one_event_over_10_mb_goes_to_zoom_when_nothing_waits_for_zoom() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    over_10_mb: Final = _append_of_size(10 * 1024 * 1024 + 1)

    await _send_all(backend, _APPEND)
    await backend.recv()
    await _send_all(backend, over_10_mb)

    assert zoom.sent_events()[1:] == [_APPEND, over_10_mb]


@pytest.mark.asyncio
async def test_when_zoom_refuses_the_default_session_too_waiting_events_reach_zoom_without_another_retry() -> None:
    zoom: Final = _FakeZoomSocket(_REFUSED_VOICE, json.dumps({"type": "error", "error": {"message": "bad BYOL key"}}))
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    await _send_all(backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}}, _ITEM)
    await backend.recv()
    await backend.recv()
    await _send_all(backend, {"type": "response.create"})

    assert zoom.sent_events() == [
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {"voice": "bob"}}},
        {"type": "session.update", "session": {"listen": _LISTEN_24K, "think": _BYOL_THINK, "speak": {}}},
        _ITEM,
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_a_session_zoom_never_accepts_still_passes_later_updates_and_events_to_zoom() -> None:
    bad_byol_key: Final = json.dumps({"type": "error", "error": {"message": "bad BYOL key"}})
    zoom: Final = _FakeZoomSocket(
        _REFUSED_VOICE,
        bad_byol_key,
        json.dumps({"type": "error", "error": {"message": "first event must be a session.update"}}),
        bad_byol_key,
    )
    backend: Final = ZoomAIVoiceAgentBackend(zoom, think_provider=_BYOL)

    await _send_all(backend, {"type": "session.update", "session": {"audio": {"output": {"voice": "bob"}}}}, _ITEM)
    await backend.recv()
    await backend.recv()
    await _send_all(
        backend, {"type": "session.update", "session": {"instructions": "Be brief."}}, {"type": "response.create"}
    )
    await backend.recv()
    await backend.recv()

    assert [event["type"] for event in zoom.sent_events()] == [
        "session.update",
        "session.update",
        "conversation.item.create",
        "session.update",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_an_update_zoom_refuses_leaves_the_audio_rate_and_output_as_zoom_last_accepted_them() -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED, _REFUSED_VOICE, _SESSION_UPDATED)

    await _send_each_and_read_zoom_answer(
        ZoomAIVoiceAgentBackend(zoom),
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}},
        {
            "type": "session.update",
            "session": {
                "output_modalities": ["text"],
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}, "output": {"voice": "bob"}},
            },
        },
        {"type": "session.update", "session": {"instructions": "Be brief."}},
    )

    assert [(event["session"]["listen"], event["session"]["speak"]) for event in zoom.sent_events()] == [
        ({"format": {"type": "pcm16", "rate": 16000}}, {}),
        ({"format": {"type": "pcm16", "rate": 8000}}, None),
        ({"format": {"type": "pcm16", "rate": 16000}}, {}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer_to_the_text_only_update", "speak_of_the_next_update", "errors_the_client_hears"),
    (
        (_SESSION_UPDATED, None, ["No active response to cancel"]),
        (_REFUSED_VOICE, {}, ["No active response to cancel", "unsupported voice 'bob'"]),
    ),
)
async def test_an_error_for_an_event_sent_before_an_update_never_decides_what_the_next_update_builds_on(
    answer_to_the_text_only_update: str, speak_of_the_next_update: object, errors_the_client_hears: list[str]
) -> None:
    zoom: Final = _FakeZoomSocket(
        _SESSION_UPDATED,
        _NO_ACTIVE_RESPONSE,
        answer_to_the_text_only_update,
        _zoom_error_for_the_unknown_item_deleted_last,
        _SESSION_UPDATED,
    )
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_each_and_read_zoom_answer(backend, {"type": "session.update", "session": {"instructions": "Be brief."}})
    await _send_all(
        backend,
        {"type": "response.cancel"},
        {"type": "session.update", "session": {"output_modalities": ["text"], "audio": {"output": {"voice": "bob"}}}},
        {"type": "session.update", "session": {"instructions": "One word."}},
    )
    heard: Final = [_JSON.validate_json(await backend.recv()) for _ in range(3)]

    assert [event["error"]["message"] for event in heard if event["type"] == "error"] == errors_the_client_hears
    assert heard[-1]["type"] == "session.updated"
    assert zoom.sent_events()[-1] == {
        "type": "session.update",
        "session": {"listen": _LISTEN_24K, "think": {"instructions": "One word."}, "speak": speak_of_the_next_update},
    }


@pytest.mark.asyncio
async def test_updates_queued_behind_an_unsettled_error_each_build_on_the_one_before() -> None:
    zoom: Final = _FakeZoomSocket(
        _SESSION_UPDATED,
        _NO_ACTIVE_RESPONSE,
        _SESSION_UPDATED,
        _zoom_error_for_the_unknown_item_deleted_last,
        _SESSION_UPDATED,
        _SESSION_UPDATED,
    )
    backend: Final = ZoomAIVoiceAgentBackend(zoom)

    await _send_each_and_read_zoom_answer(backend, {"type": "session.update", "session": {"instructions": "Be brief."}})
    await _send_all(
        backend,
        {"type": "response.cancel"},
        {"type": "session.update", "session": {"output_modalities": ["text"]}},
        {"type": "session.update", "session": {"output_modalities": ["audio"]}},
        {"type": "session.update", "session": {"instructions": "One word."}},
    )
    for _ in range(4):
        await backend.recv()

    assert [event["session"]["speak"] for event in zoom.sent_events() if event["type"] == "session.update"] == [
        {},
        None,
        {},
        {},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("zoom_answer", "next_update"),
    (
        (_REFUSED_VOICE, ({"format": {"type": "pcm16", "rate": 16000}}, {})),
        (_SESSION_UPDATED, ({"format": {"type": "pcm16", "rate": 8000}}, None)),
    ),
)
async def test_an_update_sent_before_zoom_answers_the_last_one_waits_and_builds_on_that_answer(
    zoom_answer: str, next_update: tuple[Mapping[str, object], object]
) -> None:
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED, zoom_answer, _SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom)
    instructions_only: Final = {"type": "session.update", "session": {"instructions": "One word."}}

    await _send_each_and_read_zoom_answer(
        backend,
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}},
    )
    await _send_all(
        backend,
        {
            "type": "session.update",
            "session": {
                "output_modalities": ["text"],
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}, "output": {"voice": "bob"}},
            },
        },
        instructions_only,
        _ITEM,
    )
    sent_before_zoom_answered: Final = len(zoom.sent)
    await backend.recv()

    assert sent_before_zoom_answered == 2
    assert zoom.sent_events()[2:] == [
        {
            "type": "session.update",
            "session": {"listen": next_update[0], "think": {"instructions": "One word."}, "speak": next_update[1]},
        },
        _ITEM,
    ]


def _pcm16(samples: tuple[int, ...]) -> str:
    return base64.b64encode(struct.pack(f"<{len(samples)}h", *samples)).decode()


def _samples(delta: object) -> tuple[int, ...]:
    assert isinstance(delta, str)
    pcm: Final = base64.b64decode(delta)
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


@pytest.mark.asyncio
@pytest.mark.parametrize("split_at_byte", (3300, 3301))
async def test_zoom_speech_reaches_the_client_at_the_ga_24_khz_rate_without_a_seam_between_deltas(
    split_at_byte: int,
) -> None:
    tone: Final = tuple(round(10000 * math.sin(2 * math.pi * 500 * index / 16000)) for index in range(3200))
    pcm: Final = base64.b64decode(_pcm16(tone))
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(
            *(
                json.dumps(
                    {
                        "type": "response.output_audio.delta",
                        "item_id": "item_1",
                        "delta": base64.b64encode(chunk).decode(),
                    }
                )
                for chunk in (pcm[:split_at_byte], pcm[split_at_byte:])
            )
        )
    )

    first: Final = _JSON.validate_json(await backend.recv())
    second: Final = _JSON.validate_json(await backend.recv())
    assert isinstance(first, dict) and isinstance(second, dict)
    heard: Final = _samples(first["delta"]) + _samples(second["delta"])
    upward_zero_crossings: Final = sum(1 for before, after in zip(heard, heard[1:]) if before < 0 <= after)

    assert first["item_id"] == "item_1"
    assert abs(len(heard) - 4800) <= 2
    assert upward_zero_crossings / (len(heard) / 24000) == pytest.approx(500, rel=0.03)
    assert max(abs(after - before) for before, after in zip(heard, heard[1:])) < 1500


@pytest.mark.asyncio
async def test_speech_from_an_answer_cut_off_mid_sample_never_bleeds_into_the_next_answer() -> None:
    tone: Final = tuple(round(10000 * math.sin(2 * math.pi * 500 * index / 16000)) for index in range(1600))
    cut_off_speech: Final = base64.b64encode(base64.b64decode(_pcm16(tone))[:3199]).decode()
    next_answer: Final = json.dumps({"type": "response.output_audio.delta", "item_id": "item_2", "delta": _pcm16(tone)})
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(
            json.dumps({"type": "response.output_audio.delta", "item_id": "item_1", "delta": cut_off_speech}),
            json.dumps({"type": "response.created", "response": {"id": "resp_2"}}),
            next_answer,
        )
    )
    alone: Final = ZoomAIVoiceAgentBackend(_FakeZoomSocket(next_answer))

    await backend.recv()
    await backend.recv()

    assert await backend.recv() == await alone.recv()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ("response.created", "response.done"))
async def test_response_events_name_the_24_khz_rate_the_client_hears(event_type: str) -> None:
    zoom_response: Final = {
        "id": "resp_1",
        "audio": {"output": {"format": {"rate": 16000, "type": "audio/pcm"}, "voice": "jenna"}},
        "output_modalities": ["audio"],
    }
    backend: Final = ZoomAIVoiceAgentBackend(
        _FakeZoomSocket(json.dumps({"type": event_type, "response": zoom_response}))
    )

    assert _JSON.validate_json(await backend.recv()) == {
        "type": event_type,
        "response": {
            **zoom_response,
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "jenna"}},
        },
    }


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
        {
            "type": "session.update",
            "session": {"listen": _LISTEN_24K, "think": {"instructions": "Be brief."}, "speak": {}},
        },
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
    zoom: Final = _FakeZoomSocket(_SESSION_UPDATED)
    backend: Final = ZoomAIVoiceAgentBackend(zoom, drop_params=drop_params)

    await _send_each_and_read_zoom_answer(backend, {"type": "session.update", "session": {}})
    await _send_all(backend, {"type": "response.create", "event_id": "evt_2", "response": {"instructions": "Shout."}})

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
@pytest.mark.parametrize(("think_provider", "model"), ((None, "voice-agent"), (_BYOL, "voice-agent-byol")))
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
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"language": "en"},
                    "turn_detection": {"type": "semantic_vad", "create_response": True, "interrupt_response": True},
                },
                "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "jenna"},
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
    with pytest.raises(
        ValueError, match=r"voice-agent-byol needs a valid byol_provider, byol_model, byol_api_key\."
    ) as rejection:
        zoom_ai_think_provider("voice-agent-byol", {"model": "zoom_ai/voice-agent-byol", "api_key": "<ZOOM_KEY>"})

    assert "pydantic" not in str(rejection.value)


def test_a_rejected_byol_config_never_echoes_the_key() -> None:
    with pytest.raises(ValueError, match="needs a valid byol_provider, byol_model") as rejection:
        zoom_ai_think_provider(
            "voice-agent-byol", {"api_key": "<ZOOM_KEY>", "byol_provider": "gemini", "byol_api_key": "<BYOL_KEY>"}
        )

    assert "<BYOL_KEY>" not in str(rejection.value)
    assert "<ZOOM_KEY>" not in str(rejection.value)
    assert "<BYOL_KEY>" not in repr(
        zoom_ai_think_provider(
            "voice-agent-byol", {"byol_provider": "openai", "byol_model": "gpt-5.5", "byol_api_key": "<BYOL_KEY>"}
        )
    )
