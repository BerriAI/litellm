"""Speaks the OpenAI Realtime GA protocol to clients and the Zoom Voice Agent v2 protocol to Zoom.

Zoom uses the GA event names, but its session groups settings into `listen`, `think`, and `speak`.
https://developers.zoom.us/docs/ai-services/voice-agent/live-mode/
"""

import json
from collections.abc import Iterable, Mapping
from types import MappingProxyType, TracebackType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, SecretStr

from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object, without
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend

ZOOM_AI_VOICE_AGENT_SUBPROTOCOL: Final = "voice-agent.zoom.v2"
ZOOM_AI_VOICE_AGENT_MODEL: Final = "voice-agent"
ZOOM_AI_VOICE_AGENT_BYOL_MODEL: Final = "voice-agent-byol"

_GA_TO_ZOOM_THINK_FIELDS: Final = MappingProxyType(
    {
        "instructions": "instructions",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "max_output_tokens": "response_token_limit",
    }
)
_TURN_DETECTION_SWITCHES: Final = ("create_response", "interrupt_response")
_GA_PCM: Final = "audio/pcm"
_ZOOM_PCM: Final = "pcm16"


class ZoomAIThinkProvider(BaseModel):
    """Bring your own LLM, so Zoom runs the conversation on the deployment's OpenAI or Anthropic key."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    type: Literal["openai", "anthropic"]
    model: str
    api_key: SecretStr

    def session_field(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "type": self.type,
                "model": self.model,
                "headers": MappingProxyType({"X-Api-Key": self.api_key.get_secret_value()}),
            }
        )


_THINK_PROVIDER_PARAMS: Final = MappingProxyType(
    {"type": "byol_provider", "model": "byol_model", "api_key": "byol_api_key"}
)


def zoom_ai_think_provider(model: str, litellm_params: Mapping[str, object]) -> ZoomAIThinkProvider | None:
    """The deployment's own LLM on voice-agent-byol, or None to let voice-agent run its built-in one"""
    byol_params: Final = {field: litellm_params.get(param) for field, param in _THINK_PROVIDER_PARAMS.items()}
    if model == ZOOM_AI_VOICE_AGENT_BYOL_MODEL:
        return ZoomAIThinkProvider.model_validate(byol_params)
    if any(value is not None for value in byol_params.values()):
        raise ValueError(
            f"{', '.join(_THINK_PROVIDER_PARAMS.values())} need model zoom_ai/{ZOOM_AI_VOICE_AGENT_BYOL_MODEL},"
            f" which Zoom bills at its bring-your-own-LLM rate, not zoom_ai/{model}"
        )
    return None


def _present(fields: Iterable[tuple[str, object]]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in fields if value is not None})


def _child(parent: Mapping[str, object] | None, key: str) -> Mapping[str, object] | None:
    return None if parent is None else as_str_mapping(parent.get(key))


def _audio_format(
    audio_format: Mapping[str, object] | None, *, from_type: str, to_type: str
) -> Mapping[str, object] | None:
    if audio_format is None or audio_format.get("type") != from_type:
        return audio_format
    return MappingProxyType({**audio_format, "type": to_type})


def _zoom_turn_detection(audio_input: Mapping[str, object]) -> Mapping[str, object] | None:
    if "turn_detection" not in audio_input:
        return None
    turn_detection: Final = as_str_mapping(audio_input["turn_detection"])
    if turn_detection is None:
        # GA `null` turns server VAD off. Zoom always runs its own, so the closest match is to stop it
        # answering and interrupting on its own
        return MappingProxyType(dict.fromkeys(_TURN_DETECTION_SWITCHES, False))
    return _present((switch, turn_detection.get(switch)) for switch in _TURN_DETECTION_SWITCHES) or None


def _zoom_listen(audio_input: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if audio_input is None:
        return None
    language: Final = (_child(audio_input, "transcription") or {}).get("language")
    return (
        _present(
            (
                ("format", _audio_format(_child(audio_input, "format"), from_type=_GA_PCM, to_type=_ZOOM_PCM)),
                ("transcription", MappingProxyType({"language": language}) if isinstance(language, str) else None),
                ("turn_detection", _zoom_turn_detection(audio_input)),
            )
        )
        or None
    )


def _zoom_speak(audio_output: Mapping[str, object] | None) -> Mapping[str, object]:
    return _present(
        (
            ("voice", None if audio_output is None else audio_output.get("voice")),
            ("format", _audio_format(_child(audio_output, "format"), from_type=_GA_PCM, to_type=_ZOOM_PCM)),
        )
    )


def zoom_session(
    session: Mapping[str, object], *, text_only: bool, think_provider: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    """A GA session as a Zoom session. Zoom turns speech back on for any update without `speak: null`"""
    audio: Final = _child(session, "audio")
    listen: Final = _zoom_listen(_child(audio, "input"))
    think: Final = _present(
        (*((zoom, session.get(ga)) for ga, zoom in _GA_TO_ZOOM_THINK_FIELDS.items()), ("provider", think_provider))
    )
    return MappingProxyType(
        {
            **({} if listen is None else {"listen": listen}),
            "think": think,
            "speak": None if text_only else _zoom_speak(_child(audio, "output")),
        }
    )


def _ga_audio_input(listen: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if listen is None:
        return None
    turn_detection: Final = _child(listen, "turn_detection")
    return _present(
        (
            ("format", _audio_format(_child(listen, "format"), from_type=_ZOOM_PCM, to_type=_GA_PCM)),
            ("transcription", _child(listen, "transcription")),
            ("turn_detection", None if turn_detection is None else {"type": "server_vad", **turn_detection}),
        )
    )


def _ga_audio_output(speak: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if speak is None:
        return None
    return _present(
        (
            ("format", _audio_format(_child(speak, "format"), from_type=_ZOOM_PCM, to_type=_GA_PCM)),
            ("voice", speak.get("voice")),
        )
    )


def ga_session(session: Mapping[str, object], model: str) -> Mapping[str, object]:
    think: Final = _child(session, "think") or {}
    speak: Final = _child(session, "speak")
    return _present(
        (
            ("type", "realtime"),
            ("object", "realtime.session"),
            ("id", session.get("id")),
            ("model", model),
            ("output_modalities", ("text",) if speak is None else ("audio",)),
            *((ga, think.get(zoom)) for ga, zoom in _GA_TO_ZOOM_THINK_FIELDS.items()),
            (
                "audio",
                _present((("input", _ga_audio_input(_child(session, "listen"))), ("output", _ga_audio_output(speak)))),
            ),
        )
    )


def ga_server_event(event: Mapping[str, object], model: str) -> Mapping[str, object]:
    # Zoom documents a `{"type", "payload"}` envelope around server events
    inner: Final = as_str_mapping(event.get("payload")) or event
    match inner.get("type"):
        case "session.created" | "session.updated":
            session: Final = as_str_mapping(inner.get("session"))
            return inner if session is None else {**inner, "session": ga_session(session, model)}
        case "conversation.item.created":
            return {**inner, "type": "conversation.item.added"}
        case _:
            return inner


def _json(event: Mapping[str, object]) -> str:
    return json.dumps(event, default=dict)


class ZoomAIVoiceAgentBackend:
    """The Zoom websocket, seen by the rest of LiteLLM as an OpenAI Realtime GA backend"""

    def __init__(
        self,
        backend: RealtimeBackend,
        *,
        think_provider: ZoomAIThinkProvider | None = None,
        drop_params: bool = False,
    ) -> None:
        self._backend: Final = backend
        self._think_provider: Final = think_provider
        self._drop_params: Final = drop_params
        self._model: Final = ZOOM_AI_VOICE_AGENT_MODEL if think_provider is None else ZOOM_AI_VOICE_AGENT_BYOL_MODEL
        self._session_started = False
        self._text_only = False

    async def __aenter__(self) -> "ZoomAIVoiceAgentBackend":
        await self._backend.__aenter__()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self._backend.__aexit__(exc_type, exc_value, traceback)

    async def close(self) -> None:
        await self._backend.close()

    async def send(self, message: str | bytes) -> None:
        event: Final = loads_json_object(message)
        if event is None:
            await self._backend.send(message)
            return
        if event.get("type") == "session.update":
            await self._send_session_update(event)
            return
        if not self._session_started:
            await self._send_session_update({"type": "session.update"})
        if self._drop_params and event.get("type") == "response.create" and "response" in event:
            await self._backend.send(_json(without(event, "response")))
            return
        await self._backend.send(message)

    async def _send_session_update(self, event: Mapping[str, object]) -> None:
        session: Final = as_str_mapping(event.get("session")) or {}
        if "output_modalities" in session:
            self._text_only = session["output_modalities"] == ["text"]
        think_provider: Final = (
            None if self._session_started or self._think_provider is None else self._think_provider.session_field()
        )
        self._session_started = True
        zoom_event: Final = {
            **event,
            "session": zoom_session(session, text_only=self._text_only, think_provider=think_provider),
        }
        await self._backend.send(_json(zoom_event))

    async def recv(self, decode: bool | None = None) -> str | bytes:
        message: Final = await self._backend.recv(decode=decode)
        event: Final = loads_json_object(message)
        if event is None:
            return message
        ga_event: Final = ga_server_event(event, self._model)
        return message if ga_event is event else _json(ga_event)
