"""Speaks the OpenAI Realtime GA protocol to clients and the Zoom Voice Agent v2 protocol to Zoom.

Zoom uses the GA event names, but its session groups settings into `listen`, `think`, and `speak`.
https://developers.zoom.us/docs/ai-services/voice-agent/live-mode/
"""

import asyncio
import base64
import json
import sys
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from types import MappingProxyType, TracebackType
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from litellm._logging import verbose_logger
from litellm.constants import OPENAI_STOCK_REALTIME_VOICES, REALTIME_GUARDRAIL_EVENT_ID_PREFIX
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object, without
from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeTranscriptionProtocolError
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend

ZOOM_AI_VOICE_AGENT_SUBPROTOCOL: Final = "voice-agent.zoom.v2"
ZOOM_AI_VOICE_AGENT_MODEL: Final = "voice-agent"
ZOOM_AI_VOICE_AGENT_BYOL_MODEL: Final = "voice-agent-byol"
ZOOM_AI_REALTIME_MODELS: Final = frozenset({ZOOM_AI_VOICE_AGENT_MODEL, ZOOM_AI_VOICE_AGENT_BYOL_MODEL})
ZOOM_AI_GA_ONLY_MESSAGE: Final = (
    "Zoom AI Voice Agent supports only the GA realtime protocol. Connect without the OpenAI-Beta header"
)
ZOOM_AI_NO_TRANSCRIPTION_INTENT_MESSAGE: Final = (
    "Zoom AI Voice Agent does not support intent=transcription. Connect without the intent query parameter"
)
ZOOM_AI_AUTO_RESPONSE_KEPT_MESSAGE: Final = (
    "Zoom AI Voice Agent kept answering speech on its own, so the realtime_input_transcription guardrail cannot run"
)
ZOOM_AI_HELD_INPUT_FULL_MESSAGE: Final = (
    "Zoom AI Voice Agent has not answered the session settings yet and the input waiting for it passed "
    "10 MB or 10,000 events, so this message was not sent"
)
_MAX_HELD_BYTES: Final = 10 * 1024 * 1024
_MAX_HELD_EVENTS: Final = 10_000

_GA_TO_ZOOM_THINK_FIELDS: Final = MappingProxyType(
    {
        "instructions": "instructions",
        "tools": "tools",
        "tool_choice": "tool_choice",
        "max_output_tokens": "response_token_limit",
        "reasoning": "reasoning",
    }
)
_TURN_DETECTION_SWITCHES: Final = ("create_response", "interrupt_response")
_GA_PCM: Final = "audio/pcm"
_GA_PCM_RATE: Final = 24000
_ZOOM_PCM: Final = "pcm16"
_ZOOM_OUTPUT_RATE: Final = 16000
_GA_PCM_FORMAT: Final = MappingProxyType({"type": _GA_PCM, "rate": _GA_PCM_RATE})
_ZOOM_OPENING_LISTEN_FORMAT: Final = MappingProxyType({"type": _ZOOM_PCM, "rate": _GA_PCM_RATE})
_UNSET: Final = object()
_RatecvState: TypeAlias = tuple[int, tuple[tuple[int, int], ...]]


class ZoomAIThinkProvider(BaseModel):
    """Bring your own LLM, so Zoom runs the conversation on the deployment's OpenAI or Anthropic key."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    type: Literal["openai", "anthropic"] = Field(validation_alias="byol_provider")
    model: str = Field(validation_alias="byol_model")
    api_key: SecretStr = Field(validation_alias="byol_api_key")

    def cost_map_name(self) -> str:
        return f"{self.type}/{self.model}"

    def session_field(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "type": self.type,
                "model": self.model,
                "headers": MappingProxyType({"X-Api-Key": self.api_key.get_secret_value()}),
            }
        )


_BYOL_PARAMS: Final = ("byol_provider", "byol_model", "byol_api_key")


def zoom_ai_unsupported_realtime_model_message(model: str) -> str:
    return (
        f"zoom_ai/{model} does not support /v1/realtime."
        f" Use zoom_ai/{ZOOM_AI_VOICE_AGENT_MODEL} or zoom_ai/{ZOOM_AI_VOICE_AGENT_BYOL_MODEL}"
    )


def zoom_ai_think_provider(model: str, litellm_params: Mapping[str, object]) -> ZoomAIThinkProvider | None:
    """The deployment's own LLM on voice-agent-byol, or None to let voice-agent run its built-in one"""
    if model == ZOOM_AI_VOICE_AGENT_BYOL_MODEL:
        try:
            return ZoomAIThinkProvider.model_validate(litellm_params)
        except ValidationError as invalid:
            params: Final = ", ".join(".".join(map(str, error["loc"])) for error in invalid.errors())
            raise ValueError(
                f"zoom_ai/{ZOOM_AI_VOICE_AGENT_BYOL_MODEL} needs a valid {params}."
                " byol_provider takes openai or anthropic"
            ) from None
    if any(litellm_params.get(param) is not None for param in _BYOL_PARAMS):
        raise ValueError(
            f"{', '.join(_BYOL_PARAMS)} need model zoom_ai/{ZOOM_AI_VOICE_AGENT_BYOL_MODEL},"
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


def _setting(session: Mapping[str, object], path: tuple[str, ...]) -> object:
    return reduce(lambda node, key: (as_str_mapping(node) or {}).get(key, _UNSET), path, session)


def _with_setting(session: Mapping[str, object], path: tuple[str, ...], value: object) -> Mapping[str, object]:
    key: Final = path[0]
    if len(path) == 1:
        return without(session, key) if value is _UNSET else MappingProxyType({**session, key: value})
    child: Final = as_str_mapping(session.get(key))
    return session if child is None else MappingProxyType({**session, key: _with_setting(child, path[1:], value)})


def _unset_or(*honored: object) -> Callable[[object], bool]:
    return lambda value: value is _UNSET or value in honored


def _zoom_can_listen(audio_format: object) -> bool:
    return audio_format in (_UNSET, None) or (as_str_mapping(audio_format) or {}).get("type") == _GA_PCM


def _zoom_speaks_pcm(audio_format: object) -> bool:
    return audio_format in (_UNSET, None) or (as_str_mapping(audio_format) or {}).get("type") == _GA_PCM


def _speaks_at_the_ga_rate(audio_format: object) -> bool:
    ga_format: Final = as_str_mapping(audio_format) or {}
    return ga_format.get("type") != _GA_PCM or ga_format.get("rate", _GA_PCM_RATE) == _GA_PCM_RATE


def _zoom_can_reason(reasoning: object) -> bool:
    if reasoning in (_UNSET, None):
        return True
    ga_reasoning: Final = as_str_mapping(reasoning)
    return ga_reasoning is not None and ga_reasoning.keys() <= {"effort"}


def _not_an_openai_voice(voice: object) -> bool:
    return not (isinstance(voice, str) and voice.lower() in OPENAI_STOCK_REALTIME_VOICES)


@dataclass(frozen=True, slots=True)
class _ZoomSetting:
    path: tuple[str, ...]
    honored: Callable[[object], bool]
    under_drop_params: object = _UNSET
    droppable: bool = True


_TURN_DETECTION: Final = ("audio", "input", "turn_detection")
_OPENAI_TURN_DETECTION_DEFAULTS: Final = MappingProxyType(
    {
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": 500,
        "idle_timeout_ms": None,
        "eagerness": "auto",
    }
)
_ZOOM_SETTINGS: Final = (
    _ZoomSetting(("audio", "input", "format"), _zoom_can_listen, droppable=False),
    _ZoomSetting(("audio", "input", "noise_reduction"), _unset_or(None)),
    _ZoomSetting(("audio", "input", "transcription", "model"), _unset_or(None)),
    _ZoomSetting(("audio", "input", "transcription", "prompt"), _unset_or(None, "")),
    _ZoomSetting(
        _TURN_DETECTION,
        lambda turn_detection: turn_detection is not None,
        under_drop_params=MappingProxyType(dict.fromkeys(_TURN_DETECTION_SWITCHES, False)),
    ),
    _ZoomSetting((*_TURN_DETECTION, "type"), _unset_or(None, "server_vad", "semantic_vad")),
    *(
        _ZoomSetting((*_TURN_DETECTION, knob), _unset_or(None, default))
        for knob, default in _OPENAI_TURN_DETECTION_DEFAULTS.items()
    ),
    _ZoomSetting(("audio", "output", "format"), _zoom_speaks_pcm, droppable=False),
    _ZoomSetting(("audio", "output", "format"), _speaks_at_the_ga_rate),
    _ZoomSetting(("audio", "output", "voice"), _not_an_openai_voice),
    _ZoomSetting(("audio", "output", "speed"), _unset_or(None, 1.0)),
    _ZoomSetting(("truncation",), _unset_or(None, "auto")),
    _ZoomSetting(("prompt",), _unset_or(None)),
    _ZoomSetting(("tracing",), _unset_or(None)),
    _ZoomSetting(("include",), _unset_or(None, [])),
    _ZoomSetting(("reasoning",), _zoom_can_reason),
    _ZoomSetting(("parallel_tool_calls",), _unset_or(None)),
)


def _setting_names(settings: Iterable[_ZoomSetting]) -> str:
    return ", ".join(f"session.{'.'.join(setting.path)}" for setting in settings)


def _unhonored_settings(session: Mapping[str, object]) -> tuple[_ZoomSetting, ...]:
    return tuple(setting for setting in _ZOOM_SETTINGS if not setting.honored(_setting(session, setting.path)))


def _refused_settings(unhonored: tuple[_ZoomSetting, ...], *, drop_params: bool) -> tuple[_ZoomSetting, ...]:
    return unhonored if not drop_params else tuple(setting for setting in unhonored if not setting.droppable)


def zoom_refuses_session(session: Mapping[str, object], *, drop_params: bool) -> bool:
    return bool(_refused_settings(_unhonored_settings(session), drop_params=drop_params))


def zoom_honored_session(session: Mapping[str, object], *, drop_params: bool) -> Mapping[str, object]:
    """The session with every setting Zoom cannot honor refused, or with drop_params, dropped"""
    unhonored: Final = _unhonored_settings(session)
    if not unhonored:
        return session
    refused: Final = _refused_settings(unhonored, drop_params=drop_params)
    if refused:
        hint: Final = (
            ". Set drop_params to drop unsupported settings instead"
            if all(setting.droppable for setting in refused)
            else ""
        )
        raise RealtimeTranscriptionProtocolError(f"Zoom AI Voice Agent cannot honor {_setting_names(refused)}{hint}")
    verbose_logger.debug("Zoom AI Voice Agent: drop_params dropped %s", _setting_names(unhonored))
    return reduce(
        lambda honored, setting: _with_setting(honored, setting.path, setting.under_drop_params), unhonored, session
    )


def _zoom_turn_detection(audio_input: Mapping[str, object] | None) -> Mapping[str, object] | None:
    turn_detection: Final = _child(audio_input, "turn_detection")
    if turn_detection is None:
        return None
    return MappingProxyType({switch: turn_detection.get(switch) is not False for switch in _TURN_DETECTION_SWITCHES})


def _zoom_listen(audio_input: Mapping[str, object] | None, input_format: Mapping[str, object]) -> Mapping[str, object]:
    language: Final = (_child(audio_input, "transcription") or {}).get("language")
    return _present(
        (
            (
                "format",
                MappingProxyType({**input_format, "type": _ZOOM_PCM, "rate": input_format.get("rate") or _GA_PCM_RATE}),
            ),
            ("transcription", MappingProxyType({"language": language}) if isinstance(language, str) else None),
            ("turn_detection", _zoom_turn_detection(audio_input)),
        )
    )


def _zoom_speak(audio_output: Mapping[str, object] | None) -> Mapping[str, object]:
    return _present((("voice", None if audio_output is None else audio_output.get("voice")),))


def zoom_session(
    session: Mapping[str, object],
    *,
    input_format: Mapping[str, object],
    text_only: bool,
    think_provider: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """A GA session Zoom can honor as a Zoom session. Zoom turns speech back on for any update without `speak: null`"""
    audio: Final = _child(session, "audio")
    think: Final = _present(
        (*((zoom, session.get(ga)) for ga, zoom in _GA_TO_ZOOM_THINK_FIELDS.items()), ("provider", think_provider))
    )
    return MappingProxyType(
        {
            "listen": _zoom_listen(_child(audio, "input"), input_format),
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
            ("turn_detection", None if turn_detection is None else {"type": "semantic_vad", **turn_detection}),
        )
    )


def _ga_audio_output(speak: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if speak is None:
        return None
    return _present((("format", _GA_PCM_FORMAT), ("voice", speak.get("voice"))))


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
    session: Final = as_str_mapping(inner.get("session"))
    match inner.get("type"):
        case "session.created" if session is not None:
            # The proxy sets listen.format before Zoom reads any client audio
            opened: Final = _with_setting(session, ("listen", "format"), _ZOOM_OPENING_LISTEN_FORMAT)
            return {**inner, "session": ga_session(opened, model)}
        case "session.updated" if session is not None:
            return {**inner, "session": ga_session(session, model)}
        case "response.created" | "response.done":
            return _with_setting(inner, ("response", "audio", "output", "format"), _GA_PCM_FORMAT)
        case "conversation.item.created":
            return {**inner, "type": "conversation.item.added"}
        case _:
            return inner


def _json(event: Mapping[str, object]) -> str:
    return json.dumps(event, default=dict)


def _merged(base: Mapping[str, object], update: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({**base, **{key: _merged_value(base.get(key), value) for key, value in update.items()}})


def _merged_value(base: object, update: object) -> object:
    base_fields: Final = as_str_mapping(base)
    update_fields: Final = as_str_mapping(update)
    return update if base_fields is None or update_fields is None else _merged(base_fields, update_fields)


def _only_turns_auto_response_off(session: Mapping[str, object]) -> bool:
    audio: Final = _child(session, "audio")
    audio_input: Final = _child(audio, "input")
    turn_detection: Final = _child(audio_input, "turn_detection")
    if audio is None or audio_input is None or turn_detection is None:
        return False
    return (
        turn_detection.get("create_response") is False
        and session.keys() <= {"type", "audio"}
        and audio.keys() <= {"input"}
        and audio_input.keys() <= {"turn_detection"}
    )


def _is_litellm_guardrail_gate(event: Mapping[str, object], session: Mapping[str, object]) -> bool:
    event_id: Final = event.get("event_id")
    return (
        isinstance(event_id, str)
        and event_id.startswith(REALTIME_GUARDRAIL_EVENT_ID_PREFIX)
        and _only_turns_auto_response_off(session)
    )


@dataclass(frozen=True, slots=True)
class _ZoomSessionSettings:
    input_format: Mapping[str, object]
    text_only: bool


_DEFAULT_SESSION_SETTINGS: Final = _ZoomSessionSettings(input_format=_GA_PCM_FORMAT, text_only=False)
_BARE_SESSION_UPDATE: Final = MappingProxyType({"type": "session.update"})


@dataclass(frozen=True, slots=True)
class _ClientMessage:
    raw: str | bytes
    event: Mapping[str, object] | None


@dataclass(frozen=True, slots=True)
class _HonoredSessionUpdate:
    event: Mapping[str, object]
    session: Mapping[str, object]


_HeldMessage: TypeAlias = _ClientMessage | _HonoredSessionUpdate


def _held_size(message: _HeldMessage) -> int:
    if not isinstance(message, _ClientMessage):
        return len(_json(message.event).encode())
    if isinstance(message.raw, bytes):
        return len(message.raw)
    return len(message.raw.encode())


class ZoomAIVoiceAgentBackend:
    """The Zoom websocket, seen by the rest of LiteLLM as an OpenAI Realtime GA backend

    Zoom refuses every event until it accepts a session.update, so client events wait here until it has.
    Zoom answers an update without naming it, so a later update waits for that answer to know what it builds on.
    Zoom's errors name no event either, so when other events went before an update, an error is settled by
    deleting an item that cannot exist: Zoom answers in order, so that delete's error comes after the update's answer.
    Until Zoom accepts a session its errors name no item, so an error then is read as the update's answer.
    Zoom takes listen and reasoning settings only in the first update it accepts, so LiteLLM's guardrail update
    rides in every update until then rather than taking that place itself, and follows on its own when Zoom
    accepts an update sent before it arrived. Once the guardrail asks, client events reach Zoom only after Zoom's
    session.updated shows create_response false, and the session ends when Zoom keeps answering on its own.
    Client events waiting on Zoom stop at 10 MB or 10,000 events, and each event past that is refused.
    """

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
        self._forward_lock: Final = asyncio.Lock()
        self._held: Final[deque[_HeldMessage]] = deque()  # mutable-ok: FIFO of waiting events, O(1) at both ends
        self._held_bytes = 0
        self._guardrail_gate: _HonoredSessionUpdate | None = None
        self._guardrail_requested = False
        self._auto_response_off_confirmed = False
        self._sent_update_carries_gate = False
        self._sent_update_turns_auto_response_off = False
        self._session_accepted = False
        self._accepted_settings = _DEFAULT_SESSION_SETTINGS
        self._sent_settings = _DEFAULT_SESSION_SETTINGS
        self._awaiting_answer = False
        self._awaiting_default_answer = False
        self._answer_may_follow_other_errors = False
        self._forwarded_since_last_update = False
        self._fence: str | None = None
        self._zoom_refused_default_session = False
        self._speech_resample_state: _RatecvState | None = None
        self._speech_odd_byte = b""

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
        if event is None or event.get("type") != "session.update":
            await self._hold(_ClientMessage(message, event))
            return
        session: Final = zoom_honored_session(as_str_mapping(event.get("session")) or {}, drop_params=self._drop_params)
        is_guardrail_gate: Final = _is_litellm_guardrail_gate(event, session)
        self._guardrail_requested = self._guardrail_requested or is_guardrail_gate
        if is_guardrail_gate and not self._session_accepted:
            self._guardrail_gate = _HonoredSessionUpdate(_BARE_SESSION_UPDATE, session)
            return
        await self._hold(_HonoredSessionUpdate(event, session))

    async def _hold(self, message: _HeldMessage) -> None:
        size: Final = _held_size(message)
        if self._will_wait(message) and (
            len(self._held) >= _MAX_HELD_EVENTS or self._held_bytes + size > _MAX_HELD_BYTES
        ):
            raise RealtimeTranscriptionProtocolError(ZOOM_AI_HELD_INPUT_FULL_MESSAGE)
        self._held.append(message)
        self._held_bytes += size
        await self._forward_held()

    async def _forward_held(self) -> None:
        async with self._forward_lock:
            while self._held and not self._must_wait(self._held[0]):
                if self._needs_default_session(self._held[0]):
                    await self._send_session_update(_BARE_SESSION_UPDATE, {}, default=True)
                    continue
                await self._forward(self._take_held())

    def _take_held(self) -> _HeldMessage:
        message: Final = self._held.popleft()
        self._held_bytes -= _held_size(message)
        return message

    def _will_wait(self, message: _HeldMessage) -> bool:
        return bool(self._held) or self._must_wait(message) or self._needs_default_session(message)

    def _must_wait(self, message: _HeldMessage) -> bool:
        update_unsettled: Final = self._awaiting_answer or self._fence is not None
        if isinstance(message, _HonoredSessionUpdate):
            return update_unsettled
        return (update_unsettled and not self._session_accepted) or self._guardrail_unconfirmed()

    def _guardrail_unconfirmed(self) -> bool:
        return self._session_accepted and self._guardrail_requested and not self._auto_response_off_confirmed

    def _needs_default_session(self, message: _HeldMessage) -> bool:
        return (
            isinstance(message, _ClientMessage)
            and message.event is not None
            and not self._session_accepted
            and not self._zoom_refused_default_session
        )

    async def _forward(self, message: _HeldMessage) -> None:
        match message:
            case _HonoredSessionUpdate(event=event, session=session):
                await self._send_session_update(event, session, default=False)
            case _ClientMessage(event={"type": "response.create", "response": _} as event) if self._drop_params:
                self._forwarded_since_last_update = True
                await self._backend.send(_json(without(event, "response")))
            case _ClientMessage(raw=raw):
                self._forwarded_since_last_update = True
                await self._backend.send(raw)

    async def _send_session_update(
        self, event: Mapping[str, object], session: Mapping[str, object], *, default: bool
    ) -> None:
        current: Final = self._accepted_settings
        gate: Final = None if self._session_accepted else self._guardrail_gate
        gated: Final = session if gate is None else _merged(session, gate.session)
        settings: Final = _ZoomSessionSettings(
            input_format=as_str_mapping(_setting(gated, ("audio", "input", "format"))) or current.input_format,
            text_only=gated["output_modalities"] == ["text"] if "output_modalities" in gated else current.text_only,
        )
        think_provider: Final = (
            None if self._session_accepted or self._think_provider is None else self._think_provider.session_field()
        )
        zoom_update: Final = zoom_session(
            gated, input_format=settings.input_format, text_only=settings.text_only, think_provider=think_provider
        )
        self._sent_settings = settings
        self._sent_update_carries_gate = gate is not None
        self._sent_update_turns_auto_response_off = (
            _setting(zoom_update, ("listen", "turn_detection", "create_response")) is False
        )
        self._awaiting_answer = True
        self._awaiting_default_answer = default
        self._answer_may_follow_other_errors = self._forwarded_since_last_update
        self._forwarded_since_last_update = False
        await self._backend.send(_json({**event, "session": zoom_update}))

    async def _send_fence(self) -> None:
        async with self._forward_lock:
            fence: Final = f"litellm_fence_{uuid.uuid4().hex}"
            self._fence = fence
            self._forwarded_since_last_update = False
            await self._backend.send(_json({"type": "conversation.item.delete", "item_id": fence}))

    def _hold_gate_zoom_has_not_seen(self) -> None:
        gate: Final = self._guardrail_gate
        self._guardrail_gate = None
        if gate is not None and not self._sent_update_carries_gate:
            self._held.appendleft(gate)
            self._held_bytes += _held_size(gate)

    def _zoom_refused_the_update(self) -> None:
        self._zoom_refused_default_session = self._zoom_refused_default_session or self._awaiting_default_answer
        self._awaiting_answer = False
        if self._guardrail_unconfirmed() and self._sent_update_turns_auto_response_off:
            raise RealtimeTranscriptionProtocolError(ZOOM_AI_AUTO_RESPONSE_KEPT_MESSAGE)

    def _settle_auto_response(self, accepted_session: Mapping[str, object]) -> None:
        if _setting(accepted_session, (*_TURN_DETECTION, "create_response")) is False:
            self._auto_response_off_confirmed = True
            return
        if self._guardrail_requested and (
            self._sent_update_turns_auto_response_off or self._auto_response_off_confirmed
        ):
            raise RealtimeTranscriptionProtocolError(ZOOM_AI_AUTO_RESPONSE_KEPT_MESSAGE)

    def _speech_at_ga_rate(self, zoom_delta: str) -> str:
        import audioop

        received: Final = self._speech_odd_byte + base64.b64decode(zoom_delta)
        whole_samples: Final = len(received) - len(received) % 2
        pcm: Final = received[:whole_samples]
        self._speech_odd_byte = received[whole_samples:]
        native: Final = pcm if sys.byteorder == "little" else audioop.byteswap(pcm, 2)
        resampled, self._speech_resample_state = audioop.ratecv(
            native, 2, 1, _ZOOM_OUTPUT_RATE, _GA_PCM_RATE, self._speech_resample_state
        )
        wire: Final = resampled if sys.byteorder == "little" else audioop.byteswap(resampled, 2)
        return base64.b64encode(wire).decode("ascii")

    async def recv(self, decode: bool | None = None) -> str | bytes:
        while (message := await self._client_message(await self._backend.recv(decode=decode))) is None:
            continue
        return message

    async def _client_message(self, message: str | bytes) -> str | bytes | None:
        event: Final = loads_json_object(message)
        if event is None:
            return message
        ga_event: Final = ga_server_event(event, self._model)
        match ga_event:
            case {"type": "session.updated"}:
                self._session_accepted = True
                self._accepted_settings = self._sent_settings
                self._awaiting_answer = False
                self._settle_auto_response(as_str_mapping(ga_event.get("session")) or {})
                self._hold_gate_zoom_has_not_seen()
                await self._forward_held()
            case {"type": "error", "error": {"message": str(text)}} if self._fence is not None and self._fence in text:
                self._fence = None
                if self._awaiting_answer:
                    self._zoom_refused_the_update()
                await self._forward_held()
                return None
            case {"type": "error"} if self._awaiting_answer and self._fence is None:
                if self._session_accepted and self._answer_may_follow_other_errors:
                    await self._send_fence()
                else:
                    self._zoom_refused_the_update()
                    await self._forward_held()
            case {"type": "response.created"}:
                self._speech_resample_state = None
                self._speech_odd_byte = b""
            case {"type": "response.output_audio.delta", "delta": str(zoom_delta)}:
                return _json({**ga_event, "delta": self._speech_at_ga_rate(zoom_delta)})
            case _:
                pass
        return message if ga_event is event else _json(ga_event)
