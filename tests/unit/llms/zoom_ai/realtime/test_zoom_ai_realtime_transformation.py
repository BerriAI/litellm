import json
from collections.abc import Mapping
from types import TracebackType
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.llms.zoom_ai.realtime.transformation import (
    ZoomAIVoiceAgentBackend,
    ga_server_event,
    zoom_client_event,
)

_JSON: Final = TypeAdapter(object)
_TOOL: Final[Mapping[str, object]] = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {}},
}


def _plain(value: object) -> object:
    """Round-trips through JSON, which is what the backend actually sends."""
    return _JSON.validate_json(json.dumps(value, default=dict))


def test_first_session_update_becomes_listen_think_and_speak() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.update",
        "event_id": "evt_1",
        "session": {
            "type": "realtime",
            "model": "gpt-realtime",
            "instructions": "Be brief.",
            "tools": [_TOOL],
            "tool_choice": "auto",
            "max_output_tokens": 200,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                    "turn_detection": {"type": "semantic_vad", "eagerness": "low", "interrupt_response": False},
                },
                "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "ava"},
            },
        },
    }

    assert _plain(zoom_client_event(event, first_update=True)) == {
        "type": "session.update",
        "event_id": "evt_1",
        "session": {
            "listen": {
                "format": {"type": "pcm16", "rate": 24000},
                "transcription": {"language": "en"},
                "turn_detection": {"interrupt_response": False},
            },
            "think": {
                "instructions": "Be brief.",
                "tools": [_TOOL],
                "tool_choice": "auto",
                "response_token_limit": 200,
            },
            "speak": {"voice": "ava", "format": {"type": "pcm16", "rate": 24000}},
        },
    }


def test_text_only_session_turns_speech_off() -> None:
    event: Final[Mapping[str, object]] = {"type": "session.update", "session": {"output_modalities": ["text"]}}

    zoom_session: Final = _plain(zoom_client_event(event, first_update=True))

    assert zoom_session == {
        "type": "session.update",
        "session": {"listen": {}, "think": {}, "speak": None},
    }


def test_later_session_update_keeps_only_the_settings_zoom_lets_change() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.update",
        "session": {
            "instructions": "Now answer in French.",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 16000}, "turn_detection": {"create_response": False}}
            },
        },
    }

    assert _plain(zoom_client_event(event, first_update=False)) == {
        "type": "session.update",
        "session": {
            "listen": {"turn_detection": {"create_response": False}},
            "think": {"instructions": "Now answer in French."},
        },
    }


def test_turning_vad_off_stops_zoom_answering_on_its_own() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.update",
        "session": {"audio": {"input": {"turn_detection": None}}},
    }

    zoom_session: Final = _plain(zoom_client_event(event, first_update=False))

    assert zoom_session == {
        "type": "session.update",
        "session": {"listen": {"turn_detection": {"create_response": False}}, "think": {}},
    }


def test_g711_input_is_sent_without_a_rate() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.update",
        "session": {"audio": {"input": {"format": {"type": "audio/pcmu"}}}},
    }

    zoom_session: Final = _plain(zoom_client_event(event, first_update=True))

    assert zoom_session == {
        "type": "session.update",
        "session": {
            "listen": {"format": {"type": "g711_ulaw"}},
            "think": {},
        },
    }


def test_response_create_drops_the_response_object_zoom_refuses() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "response.create",
        "event_id": "evt_2",
        "response": {"instructions": "Say hi"},
    }

    assert zoom_client_event(event, first_update=False) == {"type": "response.create", "event_id": "evt_2"}


def test_other_client_events_pass_through() -> None:
    event: Final[Mapping[str, object]] = {"type": "input_audio_buffer.append", "audio": "AAAA"}

    assert zoom_client_event(event, first_update=False) is event


def test_session_updated_is_reported_in_the_ga_shape() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.updated",
        "event_id": "event_1",
        "session": {
            "id": "sess_1",
            "listen": {
                "format": {"type": "pcm16", "rate": 16000},
                "noise_reduction": {"type": "auto"},
                "transcription": {"language": "en"},
                "turn_detection": {"create_response": True, "interrupt_response": True},
            },
            "think": {
                "provider": {"type": "zoom", "model": "gemma-4"},
                "instructions": "Be brief.",
                "response_token_limit": "inf",
                "tool_choice": "auto",
            },
            "speak": {"format": {"type": "pcm16", "rate": 16000}, "voice": "jenna"},
        },
    }

    assert _plain(ga_server_event(event, "voice-agent")) == {
        "type": "session.updated",
        "event_id": "event_1",
        "session": {
            "type": "realtime",
            "object": "realtime.session",
            "id": "sess_1",
            "model": "voice-agent",
            "output_modalities": ["audio"],
            "instructions": "Be brief.",
            "tool_choice": "auto",
            "max_output_tokens": "inf",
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


def test_a_session_without_speech_reports_text_output() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "session.created",
        "session": {"id": "sess_1", "listen": {}, "think": {}, "speak": None},
    }

    assert _plain(ga_server_event(event, "voice-agent")) == {
        "type": "session.created",
        "session": {
            "type": "realtime",
            "object": "realtime.session",
            "id": "sess_1",
            "model": "voice-agent",
            "output_modalities": ["text"],
        },
    }


def test_the_documented_envelope_is_unwrapped() -> None:
    inner: Final[Mapping[str, object]] = {
        "type": "response.output_audio.delta",
        "delta": "AAAA",
        "response_id": "resp_1",
    }

    assert ga_server_event({"type": "response.output_audio.delta", "payload": inner}, "voice-agent") == inner


def test_an_acknowledged_client_item_is_reported_as_added() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "conversation.item.created",
        "item": {"id": "item_1", "type": "message"},
    }

    assert ga_server_event(event, "voice-agent") == {
        "type": "conversation.item.added",
        "item": {"id": "item_1", "type": "message"},
    }


def test_transcript_usage_is_dropped_so_the_session_minutes_are_not_billed_twice() -> None:
    event: Final[Mapping[str, object]] = {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_1",
        "transcript": "Hi",
        "usage": {"type": "duration", "seconds": 3.0},
    }

    assert ga_server_event(event, "voice-agent") == {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_1",
        "transcript": "Hi",
    }


class _FakeVoiceAgentSocket:
    def __init__(self, incoming: tuple[str, ...]) -> None:
        self._incoming: Final = list(incoming)
        self.sent: Final[list[str | bytes]] = []  # mutable-ok: records what the wrapper sent

    async def __aenter__(self) -> object:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        return None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def recv(self, decode: bool | None = None) -> str | bytes:
        return self._incoming.pop(0)

    async def close(self) -> None:
        return None


def _sent_sessions(socket: _FakeVoiceAgentSocket) -> tuple[Mapping[str, object], ...]:
    return tuple(json.loads(message)["session"] for message in socket.sent)


@pytest.mark.asyncio
async def test_backend_sends_the_model_and_listen_settings_in_the_first_update_only() -> None:
    socket: Final = _FakeVoiceAgentSocket(())
    backend: Final = ZoomAIVoiceAgentBackend(socket, "voice-agent")
    update: Final = json.dumps(
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}}}}
    )

    await backend.send(update)
    await backend.send(update)

    assert _sent_sessions(socket) == (
        {
            "listen": {"format": {"type": "pcm16", "rate": 8000}},
            "think": {},
        },
        {"think": {}},
    )


@pytest.mark.asyncio
async def test_backend_sends_a_bring_your_own_llm_in_the_first_update_only() -> None:
    socket: Final = _FakeVoiceAgentSocket(())
    think_provider: Final = {"type": "openai", "model": "gpt-4.1-mini", "headers": {"X-Api-Key": "<OPENAI_API_KEY>"}}
    backend: Final = ZoomAIVoiceAgentBackend(socket, "voice-agent-byol", think_provider=think_provider)
    update: Final = json.dumps({"type": "session.update", "session": {"instructions": "Be brief."}})

    await backend.send(update)
    await backend.send(update)

    assert _sent_sessions(socket) == (
        {"listen": {}, "think": {"provider": think_provider, "instructions": "Be brief."}},
        {"think": {"instructions": "Be brief."}},
    )


@pytest.mark.asyncio
async def test_backend_reports_zoom_events_in_the_ga_shape() -> None:
    socket: Final = _FakeVoiceAgentSocket(
        (json.dumps({"type": "conversation.item.created", "payload": {"type": "conversation.item.created"}}), "pong")
    )
    backend: Final = ZoomAIVoiceAgentBackend(socket, "voice-agent")

    assert json.loads(await backend.recv(decode=False)) == {"type": "conversation.item.added"}
    assert await backend.recv(decode=False) == "pong"
