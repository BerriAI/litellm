"""Speaks the OpenAI Realtime GA protocol to clients and the Zoom Voice Agent protocol to Zoom.

The Voice Agent uses OpenAI Realtime event names, but its session groups settings into
`listen`, `think`, and `speak`, and it refuses a `session.update` that mixes in GA keys.
https://developers.zoom.us/docs/ai-services/voice-agent/live-mode/
"""

import json
from collections.abc import Iterable, Mapping
from types import MappingProxyType, TracebackType
from typing import Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object, without
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend

ZOOM_AI_VOICE_AGENT_SUBPROTOCOL: Final = "voice-agent.zoom.v2"

_GA_TO_ZOOM_AUDIO_TYPES: Final = MappingProxyType(
    {"audio/pcm": "pcm16", "audio/pcmu": "g711_ulaw", "audio/pcma": "g711_alaw"}
)
_ZOOM_TO_GA_AUDIO_TYPES: Final = MappingProxyType({zoom: ga for ga, zoom in _GA_TO_ZOOM_AUDIO_TYPES.items()})
# GA session field -> Voice Agent `think` field
_THINK_FIELDS: Final = MappingProxyType(
    {
        "instructions": "instructions",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "max_output_tokens": "response_token_limit",
        "reasoning": "reasoning",
    }
)
# The Voice Agent tunes VAD itself and only lets a client switch these two on or off
_TURN_DETECTION_SWITCHES: Final = ("create_response", "interrupt_response")


def _present(fields: Iterable[tuple[str, object]]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in fields if value is not None})


def _child(parent: Mapping[str, object] | None, key: str) -> Mapping[str, object] | None:
    return None if parent is None else as_str_mapping(parent.get(key))


def _audio_format(audio_format: Mapping[str, object] | None, types: Mapping[str, str]) -> Mapping[str, object] | None:
    if audio_format is None:
        return None
    audio_type: Final = audio_format.get("type")
    mapped_type: Final = types.get(audio_type, audio_type) if isinstance(audio_type, str) else None
    # G.711 is always 8 kHz, so only PCM carries a rate
    rate: Final = audio_format.get("rate") if mapped_type in ("pcm16", "audio/pcm") else None
    return _present((("type", mapped_type), ("rate", rate)))


def _zoom_turn_detection(audio_input: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if audio_input is None or "turn_detection" not in audio_input:
        return None
    turn_detection: Final = as_str_mapping(audio_input["turn_detection"])
    if turn_detection is None:
        # GA `null` turns VAD off. The Voice Agent always runs VAD, so the closest match is to stop it
        # answering on its own and let the client send response.create
        return MappingProxyType({"create_response": False})
    switches: Final = _present((key, turn_detection.get(key)) for key in _TURN_DETECTION_SWITCHES)
    return switches or None


def _zoom_listen(audio_input: Mapping[str, object] | None, *, first_update: bool) -> Mapping[str, object] | None:
    turn_detection: Final = _zoom_turn_detection(audio_input)
    if not first_update:
        # The input format and language are fixed once the session starts, the VAD switches are not
        return None if turn_detection is None else MappingProxyType({"turn_detection": turn_detection})
    language: Final = (_child(audio_input, "transcription") or {}).get("language")
    return _present(
        (
            ("format", _audio_format(_child(audio_input, "format"), _GA_TO_ZOOM_AUDIO_TYPES)),
            ("transcription", MappingProxyType({"language": language}) if isinstance(language, str) else None),
            ("turn_detection", turn_detection),
        )
    )


def _zoom_think(session: Mapping[str, object], think_provider: Mapping[str, object] | None) -> Mapping[str, object]:
    # Without `think.provider` the Voice Agent runs its own default LLM
    return _present((("provider", think_provider), *((zoom, session.get(ga)) for ga, zoom in _THINK_FIELDS.items())))


def _zoom_speak_part(session: Mapping[str, object]) -> Mapping[str, object]:
    if session.get("output_modalities") == ["text"]:
        return MappingProxyType({"speak": None})
    audio_output: Final = _child(_child(session, "audio"), "output")
    speak: Final = _present(
        (
            ("voice", None if audio_output is None else audio_output.get("voice")),
            ("format", _audio_format(_child(audio_output, "format"), _GA_TO_ZOOM_AUDIO_TYPES)),
        )
    )
    return MappingProxyType({"speak": speak}) if speak or session.get("output_modalities") == ["audio"] else {}


def zoom_session(
    session: Mapping[str, object], *, first_update: bool, think_provider: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    """A GA `session.update` session as a Voice Agent session.

    `think_provider` selects a bring-your-own LLM. Like the input format, it can only be set in the first update.
    """
    listen: Final = _zoom_listen(_child(_child(session, "audio"), "input"), first_update=first_update)
    return MappingProxyType(
        {
            **({} if listen is None else {"listen": listen}),
            "think": _zoom_think(session, think_provider if first_update else None),
            **_zoom_speak_part(session),
        }
    )


def _ga_audio_input(listen: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if listen is None:
        return None
    turn_detection: Final = _child(listen, "turn_detection")
    return _present(
        (
            ("format", _audio_format(_child(listen, "format"), _ZOOM_TO_GA_AUDIO_TYPES)),
            ("transcription", _child(listen, "transcription")),
            ("turn_detection", None if turn_detection is None else {"type": "server_vad", **turn_detection}),
        )
    )


def _ga_audio_output(speak: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if speak is None:
        return None
    return _present(
        (("format", _audio_format(_child(speak, "format"), _ZOOM_TO_GA_AUDIO_TYPES)), ("voice", speak.get("voice")))
    )


def ga_session(session: Mapping[str, object], model: str) -> Mapping[str, object]:
    """A Voice Agent session, as reported in session.created and session.updated, in the GA shape.

    `model` is the LiteLLM model the client asked for. The LLM the Voice Agent runs behind it is left out,
    so spend is looked up under the Voice Agent's own price.
    """
    think: Final = _child(session, "think")
    speak: Final = _child(session, "speak")
    audio: Final = _present(
        (("input", _ga_audio_input(_child(session, "listen")) or None), ("output", _ga_audio_output(speak) or None))
    )
    return _present(
        (
            ("type", "realtime"),
            ("object", "realtime.session"),
            ("id", session.get("id")),
            ("model", model),
            ("output_modalities", ("audio",) if speak is not None else ("text",)),
            *((ga, None if think is None else think.get(zoom)) for ga, zoom in _THINK_FIELDS.items()),
            ("audio", audio or None),
        )
    )


def ga_server_event(event: Mapping[str, object], model: str) -> Mapping[str, object]:
    """A Voice Agent server event as the GA event a client expects."""
    # The docs describe a `{"type", "payload"}` envelope around every event
    inner: Final = as_str_mapping(event.get("payload")) or event
    match inner.get("type"):
        case "session.created" | "session.updated":
            session: Final = as_str_mapping(inner.get("session"))
            return inner if session is None else {**inner, "session": ga_session(session, model)}
        case "conversation.item.created":
            # GA acknowledges a client-created item with conversation.item.added
            return {**inner, "type": "conversation.item.added"}
        case "conversation.item.input_audio_transcription.completed":
            # The per-minute Voice Agent price includes transcription, so the transcript's own duration
            # usage would bill the same seconds twice
            return without(inner, "usage")
        case _:
            return inner


def zoom_client_event(
    event: Mapping[str, object], *, first_update: bool, think_provider: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    """A GA client event as the Voice Agent expects it."""
    match event.get("type"):
        case "session.update":
            session: Final = as_str_mapping(event.get("session")) or {}
            return {
                **event,
                "session": zoom_session(session, first_update=first_update, think_provider=think_provider),
            }
        case "response.create" if "response" in event:
            # The Voice Agent takes response settings from the session only and refuses a `response` object
            verbose_logger.debug("Zoom AI Voice Agent: dropping per-response settings from response.create")
            return without(event, "response")
        case _:
            return event


def _json(event: Mapping[str, object]) -> str:
    return json.dumps(event, default=dict)


class ZoomAIVoiceAgentBackend:
    """Wraps the Voice Agent websocket so the rest of LiteLLM sees OpenAI Realtime GA events."""

    def __init__(
        self, backend: RealtimeBackend, model: str, think_provider: Mapping[str, object] | None = None
    ) -> None:
        self._backend: Final = backend
        self._model: Final = model
        # Added only on the way to Zoom, after LiteLLM has logged the client's event, so a provider key isn't logged
        self._think_provider: Final = think_provider
        self.close: Final = backend.close
        self._session_configured: bool = False

    async def __aenter__(self) -> "ZoomAIVoiceAgentBackend":
        await self._backend.__aenter__()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self._backend.__aexit__(exc_type, exc_value, traceback)

    async def send(self, message: str | bytes) -> None:
        event: Final = loads_json_object(message)
        if event is None:
            await self._backend.send(message)
            return
        first_update: Final = event.get("type") == "session.update" and not self._session_configured
        self._session_configured = self._session_configured or first_update
        await self._backend.send(
            _json(zoom_client_event(event, first_update=first_update, think_provider=self._think_provider))
        )

    async def recv(self, decode: bool | None = None) -> str | bytes:
        message: Final = await self._backend.recv(decode=decode)
        event: Final = loads_json_object(message)
        return message if event is None else _json(ga_server_event(event, self._model))
