"""
This file contains the transformation logic for the Gemini realtime API.
"""

import json
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

import litellm
from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.constants import OPENAI_STOCK_REALTIME_VOICES
from litellm.cost.row_configs import with_row_configs
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry, published
from litellm.litellm_core_utils.reasoning_effort_capability import declared_reasoning_efforts_for_map_key
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeClientEventRefusedError, new_event_id
from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig, RealtimeSessionUpdateRejection
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    OPENAI_TO_GEMINI_TTS_VOICES,
    VertexGeminiConfig,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.llms.gemini import (
    AutomaticActivityDetection,
    BidiGenerateContentRealtimeInput,
    BidiGenerateContentRealtimeInputConfig,
    BidiGenerateContentServerContent,
    BidiGenerateContentServerMessage,
    BidiGenerateContentSetup,
)
from litellm.types.llms.openai import (
    LiteLLMRealtimeFunctionCallCancelled,
    LiteLLMRealtimeSessionGoAway,
    OpenAIRealtimeContentPartDone,
    OpenAIRealtimeDoneEvent,
    OpenAIRealtimeEvents,
    OpenAIRealtimeEventTypes,
    OpenAIRealtimeFunctionCallArgumentsDone,
    OpenAIRealtimeOutputItemDone,
    OpenAIRealtimeOutputVideoDelta,
    OpenAIRealtimeResponseAudioDone,
    OpenAIRealtimeResponseContentPartAdded,
    OpenAIRealtimeResponseDelta,
    OpenAIRealtimeResponseDoneObject,
    OpenAIRealtimeResponseTextDone,
    OpenAIRealtimeStreamResponseBaseObject,
    OpenAIRealtimeStreamResponseOutputItem,
    OpenAIRealtimeStreamResponseOutputItemAdded,
    OpenAIRealtimeStreamSession,
    OpenAIRealtimeStreamSessionEvents,
    OpenAIRealtimeTurnDetection,
    ResponsesAPIStreamEvents,
)
from litellm.types.llms.vertex_ai import (
    GeminiResponseModalities,
    HttpxBlobType,
    HttpxContentType,
    HttpxPartType,
    TranslationConfig,
)
from litellm.types.realtime import (
    ALL_DELTA_TYPES,
    RealtimeInputAudioTranscriptionUsage,
    RealtimeModalityResponseTransformOutput,
    RealtimeResponseTransformInput,
    RealtimeResponseTypedDict,
)
from litellm.types.utils import Usage
from litellm.utils import get_empty_usage

from ..common_utils import encode_unserializable_types, get_api_key_from_env

MAP_GEMINI_FIELD_TO_OPENAI_EVENT: Final[dict[str, OpenAIRealtimeEventTypes | ResponsesAPIStreamEvents]] = {
    "setupComplete": OpenAIRealtimeEventTypes.SESSION_CREATED,
    "serverContent.turnComplete": OpenAIRealtimeEventTypes.RESPONSE_DONE,
    "serverContent.interrupted": OpenAIRealtimeEventTypes.RESPONSE_DONE,
    "serverContent.generationComplete": OpenAIRealtimeEventTypes.RESPONSE_TEXT_DONE,
    "toolCall": ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
}

# Keys the main transform loop handles; siblings like ``usageMetadata`` are skipped.
_KNOWN_GEMINI_TOP_LEVEL_KEYS: Final[set[str]] = {
    map_key.split(".", 1)[0] for map_key in MAP_GEMINI_FIELD_TO_OPENAI_EVENT
}
_CANCELLED_TURN_OUTPUT_KEYS: Final = frozenset(
    {"modelTurn", "outputTranscription", "generationComplete", "interrupted", "turnComplete", "interactionStatus"}
)
_NO_COST_MAP_ROW: Final[Mapping[str, object]] = MappingProxyType({})
_GEMINI_LIVE_RESPONSE_MODALITIES: Final = frozenset({"TEXT", "AUDIO"})
_GEMINI_LIVE_AVATAR_RESPONSE_MODALITIES: Final = _GEMINI_LIVE_RESPONSE_MODALITIES | {"VIDEO"}


# Per https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/configure-language-voice (2026-10-28)
GEMINI_LIVE_DOCUMENTED_VOICES: Final[frozenset[str]] = frozenset(
    {
        "achernar",
        "achird",
        "algenib",
        "algieba",
        "alnilam",
        "aoede",
        "autonoe",
        "callirrhoe",
        "charon",
        "despina",
        "enceladus",
        "erinome",
        "fenrir",
        "gacrux",
        "iapetus",
        "kore",
        "laomedeia",
        "leda",
        "orus",
        "puck",
        "pulcherrima",
        "rasalgethi",
        "sadachbia",
        "sadaltager",
        "schedar",
        "sulafat",
        "umbriel",
        "vindemiatrix",
        "zephyr",
        "zubenelgenubi",
    }
)

_AVATAR_CONFIG_KEYS: Final[Mapping[str, str]] = {
    "avatar": "avatarName",
    "avatar_video_bitrate_bps": "videoBitrateBps",
}


def _is_undocumented_live_voice(voice: object) -> bool:
    return (
        isinstance(voice, str)
        and voice.lower() not in OPENAI_STOCK_REALTIME_VOICES
        and OPENAI_TO_GEMINI_TTS_VOICES.get(voice.lower(), voice).lower() not in GEMINI_LIVE_DOCUMENTED_VOICES
    )


def _gemini_live_speech_config(voice: object, drop_undocumented: bool) -> Mapping[str, object] | None:
    """Build the Gemini Live speechConfig for a client-requested voice.

    OpenAI stock voice names have no Gemini equivalent, so they are always
    dropped, and so is any name outside Google's documented Live voices when
    ``drop_undocumented`` is set, keeping the model's default voice. Every
    other name is forwarded verbatim.
    """
    if not isinstance(voice, str):
        return VertexGeminiConfig().map_audio_params({"voice": voice})
    if voice.lower() in OPENAI_STOCK_REALTIME_VOICES:
        verbose_logger.warning(
            "Gemini Realtime: voice %s is an OpenAI voice with no Gemini equivalent; "
            "dropping it so the session keeps the model's default voice.",
            voice,
        )
        return None
    if drop_undocumented and _is_undocumented_live_voice(voice):
        verbose_logger.warning(
            "Gemini Realtime: voice %s is not a documented Gemini Live voice; "
            "drop_params is set, so it is dropped and the session keeps the model's default voice.",
            voice,
        )
        return None
    return VertexGeminiConfig().map_audio_params({"voice": voice})


class _TranslationGenerationConfig(TypedDict, total=False):
    translationConfig: ReadOnly[TranslationConfig]


_TRANSLATION_CONFIG_KEYS: Final = frozenset(
    ("target_language_code", "targetLanguageCode", "echo_target_language", "echoTargetLanguage")
)


def _translation_target(settings: Mapping[str, object]) -> object:
    return settings.get("target_language_code", settings.get("targetLanguageCode"))


def _translation_echo(settings: Mapping[str, object]) -> object:
    return settings.get("echo_target_language", settings.get("echoTargetLanguage"))


def _translation_config(settings: Mapping[str, object]) -> TranslationConfig:
    target: Final = _translation_target(settings)
    echo: Final = _translation_echo(settings)
    target_part: Final[TranslationConfig] = {"targetLanguageCode": target} if isinstance(target, str) and target else {}
    echo_part: Final[TranslationConfig] = {"echoTargetLanguage": echo} if isinstance(echo, bool) else {}
    return {**target_part, **echo_part}


def _malformed_translation_param(value: object) -> tuple[str, str] | None:
    settings: Final = as_str_mapping(value)
    if settings is None:
        return "session.translation_config", "an object"
    unknown_key: Final = next((key for key in settings if key not in _TRANSLATION_CONFIG_KEYS), None)
    if unknown_key is not None:
        return "session.translation_config", f"only target_language_code and echo_target_language, not '{unknown_key}'"
    target: Final = _translation_target(settings)
    if target is not None and (not isinstance(target, str) or not target):
        return "session.translation_config.target_language_code", "a non-empty language code"
    echo: Final = _translation_echo(settings)
    if echo is not None and not isinstance(echo, bool):
        return "session.translation_config.echo_target_language", "true or false"
    return None


def _translation_generation_config(value: object) -> _TranslationGenerationConfig:
    settings: Final = as_str_mapping(value)
    empty: Final[_TranslationGenerationConfig] = {}
    if settings is None:
        return empty
    translation: Final[_TranslationGenerationConfig] = {"translationConfig": _translation_config(settings)}
    return translation


_COMPRESSION_SESSION_KEYS: Final = ("context_window_compression", "contextWindowCompression")
_TRIGGER_TOKENS_KEYS: Final = ("trigger_tokens", "triggerTokens")
_SLIDING_WINDOW_KEYS: Final = ("sliding_window", "slidingWindow")
_TARGET_TOKENS_KEYS: Final = ("target_tokens", "targetTokens")
_COMPRESSION_KEYS: Final = frozenset((*_TRIGGER_TOKENS_KEYS, *_SLIDING_WINDOW_KEYS))
_TOKEN_COUNT: Final = re.compile(r"-?[0-9]+")
_INT64_MIN: Final = -(2**63)
_INT64_MAX: Final = 2**63 - 1
_INT64_DIGITS: Final = len(str(_INT64_MAX))
_DURATION_SECONDS: Final = re.compile(r"([0-9]+(?:\.[0-9]+)?)s")
_LITELLM_EVENTS_KEY: Final = "litellm_events"
_GO_AWAY_EVENT: Final = "litellm.session.go_away"
_FUNCTION_CALL_CANCELLED_EVENT: Final = "litellm.function_call.cancelled"
_LITELLM_EVENTS: Final = frozenset((_GO_AWAY_EVENT, _FUNCTION_CALL_CANCELLED_EVENT))


class _SlidingWindow(TypedDict, total=False):
    targetTokens: ReadOnly[int | float | str]


class _ContextWindowCompression(TypedDict, total=False):
    triggerTokens: ReadOnly[int | float | str]
    slidingWindow: ReadOnly[_SlidingWindow]


class _ContextWindowCompressionSetup(TypedDict, total=False):
    contextWindowCompression: ReadOnly[_ContextWindowCompression]


@dataclass(frozen=True, slots=True)
class _CompressionLimits:
    min_trigger: int
    min_target: int
    target_capped_at_trigger: bool
    max_trigger: int = _INT64_MAX
    default_trigger: int | None = None


_AI_STUDIO_COMPRESSION_LIMITS: Final = _CompressionLimits(min_trigger=1, min_target=0, target_capped_at_trigger=True)
_UNCHECKED_COMPRESSION_LIMITS: Final = _CompressionLimits(
    min_trigger=_INT64_MIN, min_target=_INT64_MIN, target_capped_at_trigger=False
)


def _present_key(settings: Mapping[str, object], keys: tuple[str, str]) -> str | None:
    return next((key for key in reversed(tuple(settings)) if key in keys), None)


def _present_value(settings: Mapping[str, object], keys: tuple[str, str]) -> object:
    key: Final = _present_key(settings, keys)
    return None if key is None else settings[key]


def _token_count(value: object, minimum: int, maximum: int) -> int | float | str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        whole: Final = isinstance(value, int) or value.is_integer()
        return value if whole and minimum <= value <= maximum else None
    if not isinstance(value, str) or not _TOKEN_COUNT.fullmatch(value):
        return None
    in_range: Final = len(_significant_digits(value)) <= _INT64_DIGITS and minimum <= _token_number(value) <= maximum
    return value if in_range else None


def _significant_digits(count: str) -> str:
    return count.lstrip("-").lstrip("0") or "0"


def _cost_map_count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _requested_trigger(settings: Mapping[str, object], limits: _CompressionLimits) -> int | float | str | None:
    return _token_count(_present_value(settings, _TRIGGER_TOKENS_KEYS), limits.min_trigger, limits.max_trigger)


def _count_expectation(minimum: int, maximum: int) -> str:
    if maximum < _INT64_MAX:
        return f"a whole token count from {minimum} to {maximum}"
    if minimum > _INT64_MIN:
        return f"a whole token count of at least {minimum} that fits in 64 bits"
    return "a whole token count that fits in 64 bits"


def _token_number(count: float | str) -> int:
    if not isinstance(count, str):
        return int(count)
    magnitude: Final = int(_significant_digits(count))
    return -magnitude if count.startswith("-") else magnitude


def _malformed_token_count(
    path: str, settings: Mapping[str, object], keys: tuple[str, str], minimum: int, maximum: int
) -> tuple[str, str] | None:
    key: Final = _present_key(settings, keys)
    if key is None or settings[key] is None or _token_count(settings[key], minimum, maximum) is not None:
        return None
    return f"{path}.{key}", _count_expectation(minimum, maximum)


def _malformed_sliding_window(path: str, value: object, limits: _CompressionLimits) -> tuple[str, str] | None:
    window: Final = as_str_mapping(value)
    if window is None:
        return path, "an object"
    unknown_key: Final = next((key for key in window if key not in _TARGET_TOKENS_KEYS), None)
    if unknown_key is not None:
        return path, f"only target_tokens, not '{unknown_key}'"
    return _malformed_token_count(path, window, _TARGET_TOKENS_KEYS, limits.min_target, _INT64_MAX)


def _requested_target(settings: Mapping[str, object], limits: _CompressionLimits) -> int | float | str | None:
    window: Final = as_str_mapping(_present_value(settings, _SLIDING_WINDOW_KEYS)) or {}
    return _token_count(_present_value(window, _TARGET_TOKENS_KEYS), limits.min_target, _INT64_MAX)


def _target_cap(trigger: float | str | None, limits: _CompressionLimits) -> int | None:
    if not limits.target_capped_at_trigger:
        return None
    return limits.default_trigger if trigger is None else _token_number(trigger)


def _kept_target(target: float | str | None, trigger: float | str | None, limits: _CompressionLimits) -> bool:
    cap: Final = _target_cap(trigger, limits)
    return target is not None and (cap is None or _token_number(target) <= cap)


def _malformed_target(path: str, settings: Mapping[str, object], limits: _CompressionLimits) -> tuple[str, str] | None:
    target: Final = _requested_target(settings, limits)
    trigger: Final = _requested_trigger(settings, limits)
    if target is None or _kept_target(target, trigger, limits):
        return None
    window_key: Final = _present_key(settings, _SLIDING_WINDOW_KEYS)
    target_key: Final = _present_key(
        as_str_mapping(_present_value(settings, _SLIDING_WINDOW_KEYS)) or {}, _TARGET_TOKENS_KEYS
    )
    expected: Final = (
        "a count no larger than trigger_tokens"
        if trigger is not None
        else f"trigger_tokens beside it, or a count no larger than {limits.default_trigger}, this model's default"
    )
    return f"{path}.{window_key}.{target_key}", expected


def _malformed_compression_param(path: str, value: object, limits: _CompressionLimits) -> tuple[str, str] | None:
    settings: Final = as_str_mapping(value)
    if settings is None:
        return path, "an object"
    unknown_key: Final = next((key for key in settings if key not in _COMPRESSION_KEYS), None)
    if unknown_key is not None:
        return path, f"only trigger_tokens and sliding_window, not '{unknown_key}'"
    window_key: Final = _present_key(settings, _SLIDING_WINDOW_KEYS)
    window_value: Final = None if window_key is None else settings[window_key]
    return (
        _malformed_token_count(path, settings, _TRIGGER_TOKENS_KEYS, limits.min_trigger, limits.max_trigger)
        or (None if window_value is None else _malformed_sliding_window(f"{path}.{window_key}", window_value, limits))
        or _malformed_target(path, settings, limits)
    )


def _context_window_compression_setup(
    session: Mapping[str, object], limits: _CompressionLimits
) -> _ContextWindowCompressionSetup:
    settings: Final = as_str_mapping(_present_value(session, _COMPRESSION_SESSION_KEYS))
    if settings is None:
        empty: Final[_ContextWindowCompressionSetup] = {}
        return empty
    trigger: Final = _requested_trigger(settings, limits)
    target: Final = _requested_target(settings, limits)
    trigger_part: Final[_ContextWindowCompression] = {"triggerTokens": trigger} if trigger is not None else {}
    window: Final[_SlidingWindow] = (
        {"targetTokens": target} if target is not None and _kept_target(target, trigger, limits) else {}
    )
    setup: Final[_ContextWindowCompressionSetup] = {
        "contextWindowCompression": {**trigger_part, "slidingWindow": window}
    }
    return setup


def _requested_litellm_events(value: object) -> frozenset[str]:
    return frozenset(
        name for name in (as_object_list(value) or ()) if isinstance(name, str) and name in _LITELLM_EVENTS
    )


def _accepted_litellm_events(value: object, drop_params: bool) -> frozenset[str] | None:
    if value is None:
        return frozenset()
    if as_object_list(value) is None or (not drop_params and _malformed_litellm_events(value) is not None):
        return None
    return _requested_litellm_events(value)


def _malformed_litellm_events(value: object) -> str | None:
    names: Final = as_object_list(value)
    if names is None:
        return "a list of event types"
    unknown: Final = tuple(name for name in names if not isinstance(name, str) or name not in _LITELLM_EVENTS)
    return f"only {' and '.join(sorted(_LITELLM_EVENTS))}, not {unknown[0]!r}" if unknown else None


def _duration_ms(value: object) -> int | None:
    match: Final = _DURATION_SECONDS.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    milliseconds: Final = float(match.group(1)) * 1000
    return round(milliseconds) if math.isfinite(milliseconds) else None


def _session_notices(
    frame: Mapping[str, object], requested: frozenset[str]
) -> tuple[LiteLLMRealtimeSessionGoAway | LiteLLMRealtimeFunctionCallCancelled, ...]:
    go_away: Final = as_str_mapping(frame.get("goAway")) if _GO_AWAY_EVENT in requested else None
    cancellation: Final = (
        as_str_mapping(frame.get("toolCallCancellation")) if _FUNCTION_CALL_CANCELLED_EVENT in requested else None
    ) or {}
    go_away_events: Final = (
        ()
        if go_away is None
        else (
            LiteLLMRealtimeSessionGoAway(
                type=_GO_AWAY_EVENT,
                event_id=new_event_id(),
                time_left_ms=_duration_ms(go_away.get("timeLeft")),
            ),
        )
    )
    cancelled_ids: Final = (
        call_id for call_id in (as_object_list(cancellation.get("ids")) or ()) if isinstance(call_id, str)
    )
    return (
        *go_away_events,
        *(
            LiteLLMRealtimeFunctionCallCancelled(
                type=_FUNCTION_CALL_CANCELLED_EVENT, event_id=new_event_id(), call_id=call_id
            )
            for call_id in cancelled_ids
        ),
    )


class _GeminiLiveSetupEnvelope(TypedDict, total=False):
    setup: ReadOnly[BidiGenerateContentSetup]


class _OpenAIRealtimeClientEvent(TypedDict, total=False):
    type: ReadOnly[str]
    audio: ReadOnly[Required[str]]
    session: ReadOnly[dict[str, object]]
    item: ReadOnly[dict[str, object]]


def _parse_setup(session_configuration_request: str) -> BidiGenerateContentSetup:
    envelope: Final[_GeminiLiveSetupEnvelope] = json.loads(session_configuration_request)
    empty_setup: Final[BidiGenerateContentSetup] = {}
    return envelope.get("setup", empty_setup)


def _grounding_metadata_from_frame(frame: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    """Read ``serverContent.groundingMetadata`` off the frame that carries the turn's usage.

    Live reports grounding in the server frames rather than in ``usageMetadata``, and it emits both
    on the same frame, so the per-query charge is countable at the point usage is built.
    """
    server_content: Final = frame.get("serverContent")
    if not isinstance(server_content, Mapping):
        return ()
    metadata: Final = server_content.get("groundingMetadata")
    return (metadata,) if isinstance(metadata, Mapping) else ()


# Google bills Live transcription at an estimated 25 audio tokens/sec of input and
# 175 text tokens/min of output (ai.google.dev/gemini-api/docs/pricing).
GEMINI_LIVE_TRANSCRIBE_AUDIO_TOKENS_PER_SECOND: Final = 25
GEMINI_LIVE_TRANSCRIBE_OUTPUT_TEXT_TOKENS_PER_MINUTE: Final = 175
PCM16_BYTES_PER_SAMPLE: Final = 2
DEFAULT_INPUT_AUDIO_SAMPLE_RATE_HZ: Final = 24000
MIN_INPUT_AUDIO_SAMPLE_RATE_HZ: Final = 8000
MAX_INPUT_AUDIO_SAMPLE_RATE_HZ: Final = 48000


def _declared_input_audio_sample_rate(session: Mapping[str, object]) -> int | None:
    match session.get("audio"):
        case {"input": {"format": {"rate": int(rate)}}} if (
            not isinstance(rate, bool) and MIN_INPUT_AUDIO_SAMPLE_RATE_HZ <= rate <= MAX_INPUT_AUDIO_SAMPLE_RATE_HZ
        ):
            return rate
        case _:
            return None


def _base64_decoded_byte_count(data: str) -> int:
    padding: Final = 2 if data.endswith("==") else 1 if data.endswith("=") else 0
    return max(len(data) * 3 // 4 - padding, 0)


_JSON_ARRAY: Final = TypeAdapter(tuple[object, ...])
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


class _ModalityTokenCount(TypedDict):
    modality: ReadOnly[str]
    tokenCount: NotRequired[ReadOnly[int]]


_MODALITY_TOKEN_COUNTS: Final = TypeAdapter(tuple[_ModalityTokenCount, ...])


def _modality_token_counts(value: object) -> Mapping[str, int] | None:
    try:
        details: Final = _MODALITY_TOKEN_COUNTS.validate_python(value)
    except ValidationError:
        return None
    modalities: Final = tuple(dict.fromkeys(detail["modality"] for detail in details))
    return {
        modality: sum(detail.get("tokenCount", 0) for detail in details if detail["modality"] == modality)
        for modality in modalities
    }


def _summed_usage_value(first: object, second: object) -> object:
    if isinstance(first, int) and isinstance(second, int):
        return first + second
    first_counts: Final = _modality_token_counts(first)
    second_counts: Final = _modality_token_counts(second)
    if first_counts is None or second_counts is None:
        return first if second is None else second
    return [
        {"modality": modality, "tokenCount": first_counts.get(modality, 0) + second_counts.get(modality, 0)}
        for modality in {**first_counts, **second_counts}
    ]


def _starts_user_speech(frame: Mapping[str, object]) -> bool:
    voice_activity: Final = as_str_mapping(frame.get("voiceActivity"))
    return voice_activity is not None and voice_activity.get("type") == "ACTIVITY_START"


def _carries_model_output(frame: Mapping[str, object]) -> bool:
    server_content: Final = as_str_mapping(frame.get("serverContent")) or {}
    return "toolCall" in frame or "modelTurn" in server_content or "outputTranscription" in server_content


def _summed_usage_metadata(first: Mapping[str, object], second: Mapping[str, object]) -> Mapping[str, object]:
    return {key: _summed_usage_value(first.get(key), second.get(key)) for key in {**first, **second}}


def _chat_completion_tool(tool: object) -> dict[str, object]:
    fields: Final = as_str_mapping(tool) or {}
    if fields.get("type") != "function" or "function" in fields:
        return {**fields}
    return {"type": "function", "function": {key: value for key, value in fields.items() if key != "type"}}


def _system_instruction_text(system_instruction: HttpxContentType | None) -> str | None:
    parts: Final = system_instruction.get("parts", []) if system_instruction else []
    texts: Final = tuple(text for part in parts if isinstance(text := part.get("text"), str))
    return "\n".join(texts) if texts else None


class GeminiRealtimeConfig(BaseRealtimeConfig):
    _TOOL_CALL_ID_TO_NAME_MAX = 256  # LRU cap for call_id→name mapping

    def __init__(self, drop_params: bool = False) -> None:
        super().__init__()
        self.drop_params = drop_params
        self._tool_call_id_to_name: OrderedDict[str, str] = OrderedDict()
        self._litellm_events: frozenset[str] = frozenset()
        # Gemini Live sometimes emits usageMetadata in a standalone frame between
        # turns; buffer it here so the next response.done carries the token counts.
        self._pending_usage_metadata: Mapping[str, object] | None = None
        self._carried_usage_metadata: Mapping[str, object] | None = None
        self._in_progress_response_id: str | None = None
        self._held_answer_started: bool = False
        self._user_turn_in_thinking_pause: bool = False
        self._hold_suspended_until_idle: bool = False
        self._cancelled_response_id: str | None = None
        self._discarding_cancelled_turn: bool = False
        self._awaiting_response: bool = False
        self._carried_grounding_metadata: tuple[Mapping[str, object], ...] = ()
        self._closed_output_item_id: str | None = None
        self._output_index: int = 0
        self._response_output_count: int = 0
        self._unbilled_input_audio_seconds: float = 0.0
        self._input_audio_sample_rate_hz: int = DEFAULT_INPUT_AUDIO_SAMPLE_RATE_HZ
        self._input_audio_sample_rate_fixed: bool = False
        self._manual_activity_open: bool = False

    def is_setup_message(self, msg_obj: Mapping[str, object]) -> bool:
        return "setup" in msg_obj

    def is_content_message(self, msg_obj: Mapping[str, object]) -> bool:
        return any(k in msg_obj for k in ("realtimeInput", "clientContent", "toolResponse"))

    def _include_function_response_id(self) -> bool:
        """Google AI Studio Gemini 3.5+ accepts ``id`` on functionResponses; Vertex AI rejects it."""
        return True

    def _rejects_vad_tuning_with_detection_off(self) -> bool:
        """Google AI Studio closes the socket (1007) on padding or silence tuning next to ``disabled: true``."""
        return True

    def _supports_avatars(self) -> bool:
        return False

    def setup_must_complete_before_content(self, setup_message: Mapping[str, object]) -> bool:
        """An avatar setup takes seconds, and Vertex answers content sent before
        setupComplete with "Session is not set up yet" instead of queueing it."""
        return "avatarConfig" in (as_str_mapping(setup_message.get("setup")) or {})

    def _rejects_undocumented_voices(self, model: str) -> bool:
        """Google AI Studio closes the socket (1007) on an unknown voice only for its native-audio Live models."""
        return bool(self._model_cost_entry(model).get("gemini_native_audio"))

    @staticmethod
    def _usage_detail_alias(details: object, defaults: dict[str, int]) -> dict[str, object]:
        detail_mapping: Final = as_str_mapping(details)
        if detail_mapping is None or not isinstance(details, dict):
            return dict(defaults)
        return {
            **defaults,
            **{key: value for key, value in detail_mapping.items() if value is not None},
        }

    @staticmethod
    def _add_pipecat_usage_detail_aliases(usage_dict: dict[str, object]) -> dict[str, object]:
        usage_dict.setdefault(
            "input_token_details",
            GeminiRealtimeConfig._usage_detail_alias(
                usage_dict.get("input_tokens_details"),
                {"cached_tokens": 0, "text_tokens": 0, "audio_tokens": 0},
            ),
        )
        usage_dict.setdefault(
            "output_token_details",
            GeminiRealtimeConfig._usage_detail_alias(
                usage_dict.get("output_tokens_details"),
                {"text_tokens": 0, "audio_tokens": 0},
            ),
        )
        return usage_dict

    def validate_environment(self, headers: dict[str, str], model: str, api_key: str | None = None) -> dict[str, str]:
        return headers

    def get_complete_url(self, api_base: str | None, model: str, api_key: str | None = None) -> str:
        """
        Example output:
        "BACKEND_WS_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"";
        """
        if api_base is None:
            api_base = "wss://generativelanguage.googleapis.com"
        if api_key is None:
            api_key = get_api_key_from_env()
        if api_key is None:
            raise ValueError("api_key is required for Gemini API calls")
        api_base = api_base.replace("https://", "wss://")
        api_base = api_base.replace("http://", "ws://")
        # WebSocket connections do not support custom HTTP headers in all clients,
        # so the API key must remain as a query parameter here. This is an accepted
        # limitation; httpx is not used for WebSocket so MaskedHTTPStatusError
        # already covers the main leak vector.
        live_url: Final = join_api_base(
            api_base, "ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        )
        return f"{live_url}?key={api_key}"

    def map_model_turn_event(self, model_turn: HttpxContentType) -> OpenAIRealtimeEventTypes:
        """
        Map the model turn event to the OpenAI realtime events.

        Returns either:
        - response.text.delta - model_turn: {"parts": [{"text": "..."}]}
        - response.audio.delta - model_turn: {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "..."}}]}

        Assumes parts is a single element list.
        """
        if "parts" in model_turn:
            parts: Final = model_turn["parts"]
            if len(parts) != 1:
                verbose_logger.debug("Realtime: Expected 1 part, got %s for Gemini model turn event.", len(parts))
            part: Final = parts[0]
            if "text" in part:
                return OpenAIRealtimeEventTypes.RESPONSE_TEXT_DELTA
            elif "inlineData" in part:
                return OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DELTA
            else:
                raise ValueError(f"Unexpected part type: {part}")
        raise ValueError(f"Unexpected model turn event, no 'parts' key: {model_turn}")

    def map_generation_complete_event(self, delta_type: ALL_DELTA_TYPES | None) -> OpenAIRealtimeEventTypes:
        if delta_type == "text":
            return OpenAIRealtimeEventTypes.RESPONSE_TEXT_DONE
        elif delta_type == "audio":
            return OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DONE
        else:
            raise ValueError(f"Unexpected delta type: {delta_type}")

    def get_audio_mime_type(self, input_audio_format: str = "pcm16"):
        mime_types: Final = {
            "pcm16": f"audio/pcm;rate={self._input_audio_sample_rate_hz}",
            "g711_ulaw": "audio/pcmu",
            "g711_alaw": "audio/pcma",
        }

        return mime_types.get(input_audio_format, "application/octet-stream")

    def _manual_turn_detection_enabled(self, session_configuration_request: str | None) -> bool:
        if not session_configuration_request:
            return False
        try:
            setup: Final = _parse_setup(session_configuration_request)
            automatic_detection: Final[object] = setup.get("realtimeInputConfig", {}).get(
                "automaticActivityDetection", {}
            )
            return isinstance(automatic_detection, dict) and automatic_detection.get("disabled") is True
        except (json.JSONDecodeError, TypeError, AttributeError):
            return False

    def _start_manual_activity(self, session_configuration_request: str | None) -> tuple[str, ...]:
        if self._manual_activity_open or not self._manual_turn_detection_enabled(session_configuration_request):
            return ()
        self._manual_activity_open = True
        activity_start: Final[BidiGenerateContentRealtimeInput] = {"activityStart": {}}
        return (json.dumps({"realtimeInput": activity_start}),)

    def _end_manual_activity(self) -> tuple[str, ...]:
        if not self._manual_activity_open:
            return ()
        self._manual_activity_open = False
        self._awaiting_response = True
        self._note_user_turn()
        activity_end: Final[BidiGenerateContentRealtimeInput] = {"activityEnd": {}}
        return (json.dumps({"realtimeInput": activity_end}),)

    def client_event_starts_response(self, client_event: Mapping[str, object]) -> bool:
        match client_event.get("type"):
            case "conversation.item.create":
                item: Final = as_str_mapping(client_event.get("item"))
                return item is not None and item.get("type") != "function_call_output"
            case "response.create" | "input_audio_buffer.commit" | "input_audio_buffer.end":
                return self._manual_activity_open
            case _:
                return False

    def _handle_input_audio_buffer_commit_or_end(self, session_configuration_request: str | None) -> list[str]:
        """Map OpenAI buffer commit/end to Gemini Live turn-boundary signals."""
        if self._manual_turn_detection_enabled(session_configuration_request):
            return list(self._end_manual_activity())
        audio_stream_end: Final[BidiGenerateContentRealtimeInput] = {"audioStreamEnd": True}
        return [json.dumps({"realtimeInput": audio_stream_end})]

    def map_automatic_turn_detection(self, value: OpenAIRealtimeTurnDetection) -> AutomaticActivityDetection:
        """Map OpenAI ``server_vad`` to Gemini ``automaticActivityDetection``.

        OpenAI ``semantic_vad`` has no Gemini Live equivalent — return an empty
        dict so callers omit ``realtimeInputConfig`` (mapping it with
        ``disabled: true`` breaks native-audio sessions). An explicit
        ``create_response: false`` maps to detection off alone where the backend
        rejects tuning next to ``disabled: true``.
        """
        if isinstance(value, dict) and value.get("type") == "semantic_vad" and "create_response" not in value:
            return AutomaticActivityDetection()
        auto_response_off: Final = "create_response" in value and value["create_response"] is False
        if auto_response_off and self._rejects_vad_tuning_with_detection_off():
            return AutomaticActivityDetection(disabled=True)

        automatic_activity_dection: Final = AutomaticActivityDetection()
        if "create_response" in value and isinstance(value["create_response"], bool):
            automatic_activity_dection["disabled"] = not value["create_response"]
        elif isinstance(value, dict) and value.get("type") == "server_vad":
            # OpenAI server VAD enables activity detection by default.
            automatic_activity_dection["disabled"] = False
        else:
            automatic_activity_dection["disabled"] = True
        if "prefix_padding_ms" in value and isinstance(value["prefix_padding_ms"], int):
            automatic_activity_dection["prefixPaddingMs"] = value["prefix_padding_ms"]
        if "silence_duration_ms" in value and isinstance(value["silence_duration_ms"], int):
            automatic_activity_dection["silenceDurationMs"] = value["silence_duration_ms"]
        return automatic_activity_dection

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "instructions",
            "temperature",
            "max_response_output_tokens",
            "modalities",
            "tools",
            "input_audio_transcription",
            "turn_detection",
            "voice",
            "avatar",
            "avatar_video_bitrate_bps",
            "translation_config",
            "context_window_compression",
            _LITELLM_EVENTS_KEY,
        ]

    def map_openai_params(self, optional_params: dict, non_default_params: dict, *, model: str) -> dict:
        if "generationConfig" not in optional_params:
            optional_params["generationConfig"] = {}
        for key, value in non_default_params.items():
            if key == "instructions":
                optional_params["systemInstruction"] = HttpxContentType(role="user", parts=[{"text": value}])
            elif key == "temperature":
                optional_params["generationConfig"]["temperature"] = value
            elif key == "max_response_output_tokens" and isinstance(value, int):
                optional_params["generationConfig"]["maxOutputTokens"] = value
            elif key == "modalities":
                optional_params["generationConfig"]["responseModalities"] = list(
                    GeminiRealtimeConfig._requested_response_modalities(cast(object, value))
                )
            elif key == "tools":
                from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
                    VertexGeminiConfig,
                )

                vertex_gemini_config = VertexGeminiConfig()
                # Tools should be at the top level of setup, not inside generationConfig
                optional_params["tools"] = vertex_gemini_config.map_function(
                    value=[_chat_completion_tool(tool) for tool in _JSON_ARRAY.validate_python(value)],
                    optional_params=optional_params,
                )
            elif key == "input_audio_transcription" and value is not None:
                optional_params["inputAudioTranscription"] = {}
            elif key == "turn_detection":
                realtime_input_config = self._realtime_input_config(cast(object, value))
                if realtime_input_config is not None:
                    optional_params["realtimeInputConfig"] = realtime_input_config
            elif key == "voice":
                speech_config = _gemini_live_speech_config(
                    value, self.drop_params and self._rejects_undocumented_voices(model)
                )
                if speech_config:
                    optional_params["generationConfig"]["speechConfig"] = speech_config
        session: Final = cast(object, non_default_params)  # cast-ok: the inherited signature takes an untyped dict
        session_params: Final = as_str_mapping(session) or {}
        thinking_level: Final = self._thinking_level(model, session_params.get("reasoning"))
        generation_config: Final = {
            **_JSON_OBJECT.validate_python(optional_params["generationConfig"]),
            **({"thinkingConfig": {"thinkingLevel": thinking_level}} if thinking_level else {}),
            **_translation_generation_config(session_params.get("translation_config")),
        }
        avatar_config: Final = self._avatar_config(session_params)
        return {
            **{
                key: value
                for key, value in _JSON_OBJECT.validate_python(optional_params).items()
                if key != "generationConfig"
            },
            **({"generationConfig": generation_config} if generation_config else {}),
            **({"avatarConfig": dict(avatar_config)} if avatar_config else {}),
            **_context_window_compression_setup(session_params, self._compression_limits(model)),
        }

    @staticmethod
    def _requested_reasoning_effort(reasoning: object) -> object:
        return (as_str_mapping(reasoning) or {}).get("effort")

    @classmethod
    def _thinking_level(cls, model: str, reasoning: object) -> str | None:
        effort: Final = cls._requested_reasoning_effort(reasoning)
        levels: Final = cls._declared_reasoning_levels(model)
        if not isinstance(effort, str) or levels is None or effort not in levels:
            return None
        return effort.upper()

    @classmethod
    def _declared_reasoning_levels(cls, model: str) -> tuple[str, ...] | None:
        own_provider: Final = cls._cost_map_provider_prefixes()[0]
        return declared_reasoning_efforts_for_map_key(f"{own_provider}/{model.split('/', 1)[-1]}")

    def _avatar_config(self, session: Mapping[str, object]) -> Mapping[str, object]:
        if not self._supports_avatars():
            return {}
        return {_AVATAR_CONFIG_KEYS[key]: session[key] for key in _AVATAR_CONFIG_KEYS if session.get(key)}

    def _realtime_input_config(self, turn_detection: object) -> BidiGenerateContentRealtimeInputConfig | None:
        if turn_detection is None:
            return BidiGenerateContentRealtimeInputConfig(automaticActivityDetection={"disabled": True})
        value_typed: Final = cast(OpenAIRealtimeTurnDetection, turn_detection)
        if (
            isinstance(value_typed, dict)
            and value_typed.get("type") == "semantic_vad"
            and "create_response" not in value_typed
        ):
            # Pipecat/OpenAI GA semantic VAD — skip; Gemini uses its own VAD.
            # Only skip when there is no create_response override so that
            # a guardrail-injected create_response:false is not dropped.
            return None
        transformed_audio_activity_config: Final = self.map_automatic_turn_detection(value_typed)
        if not transformed_audio_activity_config:
            return None
        return BidiGenerateContentRealtimeInputConfig(automaticActivityDetection=transformed_audio_activity_config)

    @staticmethod
    def _extract_turn_detection(session: dict[str, object]) -> dict[str, object] | None:
        """Extract turn_detection from a session.update payload.

        Handles both the flat beta shape (``session.turn_detection``) and the
        GA shape (``session.audio.input.turn_detection``).
        """
        if not isinstance(session, dict):
            return None
        td = session.get("turn_detection")
        if isinstance(td, dict):
            return td
        audio: Final = session.get("audio")
        if isinstance(audio, dict):
            input_cfg: Final = audio.get("input")
            if isinstance(input_cfg, dict):
                td = input_cfg.get("turn_detection")
                if isinstance(td, dict):
                    return td
        return None

    @staticmethod
    def _normalize_session_payload_for_mapping(session: dict[str, object]) -> dict[str, object]:
        """Normalize GA-remapped session fields back to their beta keys.

        ``map_openai_params`` only recognises the flat OpenAI-beta key names
        (``modalities``, ``input_audio_transcription``, ``turn_detection``).
        For GA clients the upstream shim renames these into the nested GA
        schema (``output_modalities``, ``audio.input.transcription``,
        ``audio.input.turn_detection``), which would otherwise be silently
        dropped here. Surface them back at the top level so the existing
        mapping logic picks them up without duplicating provider-specific
        knowledge of the GA schema in ``map_openai_params``.
        """
        if not isinstance(session, dict):
            return session

        normalized: Final = dict(session)

        if "modalities" not in normalized and "output_modalities" in normalized:
            normalized["modalities"] = normalized["output_modalities"]

        audio: Final = normalized.get("audio")
        if isinstance(audio, dict):
            input_cfg: Final = audio.get("input")
            if isinstance(input_cfg, dict):
                if "input_audio_transcription" not in normalized and "transcription" in input_cfg:
                    normalized["input_audio_transcription"] = input_cfg["transcription"]
                if "turn_detection" not in normalized and "turn_detection" in input_cfg:
                    normalized["turn_detection"] = input_cfg["turn_detection"]
            output_cfg: Final = audio.get("output")
            if isinstance(output_cfg, dict) and output_cfg.get("voice"):
                normalized["voice"] = output_cfg["voice"]

        extracted_turn_detection: Final = GeminiRealtimeConfig._extract_turn_detection(normalized)
        if extracted_turn_detection is not None and not isinstance(normalized.get("turn_detection"), dict):
            normalized["turn_detection"] = extracted_turn_detection

        return normalized

    @classmethod
    def _cost_map_provider_prefixes(cls) -> tuple[str, ...]:
        return ("gemini",)

    @classmethod
    def _model_cost_entry(cls, model: str) -> Mapping[str, object]:
        stripped: Final = model.split("/", 1)[-1]
        prefixed: Final = tuple(f"{prefix}/{stripped}" for prefix in cls._cost_map_provider_prefixes())
        model_cost: Final = published()
        written_rows: Final = (
            as_str_mapping(model_cost.get(key)) or _NO_COST_MAP_ROW for key in reversed((model, stripped, *prefixed))
        )
        rows: Final = (
            with_row_configs(
                row, registered=row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset()
            )
            for row in written_rows
        )
        fields: Final = chain.from_iterable(row.items() for row in rows)
        return MappingProxyType({name: value for name, value in fields if value is not None})

    @classmethod
    def _checks_compression_token_counts(cls) -> bool:
        return True

    @classmethod
    def _compression_limits(cls, model: str) -> _CompressionLimits:
        entry: Final = cls._model_cost_entry(model)
        provider: Final = (
            _AI_STUDIO_COMPRESSION_LIMITS if cls._checks_compression_token_counts() else _UNCHECKED_COMPRESSION_LIMITS
        )
        min_trigger: Final = _cost_map_count(entry.get("gemini_compression_min_trigger_tokens"))
        max_trigger: Final = _cost_map_count(entry.get("gemini_compression_max_trigger_tokens"))
        capped: Final = entry.get("gemini_compression_caps_target_at_trigger")
        return _CompressionLimits(
            min_trigger=provider.min_trigger if min_trigger is None else min_trigger,
            min_target=provider.min_target,
            target_capped_at_trigger=capped if isinstance(capped, bool) else provider.target_capped_at_trigger,
            max_trigger=provider.max_trigger if max_trigger is None else max_trigger,
            default_trigger=_cost_map_count(entry.get("gemini_compression_default_trigger_tokens")),
        )

    @classmethod
    def _is_audio_only_live_model(cls, model: str) -> bool:
        entry: Final = cls._model_cost_entry(model)
        return bool(entry.get("gemini_native_audio") or entry.get("gemini_audio_only_live"))

    @staticmethod
    def _is_realtime_text_output_entry(entry: Mapping[str, object]) -> bool:
        endpoints: Final = entry.get("supported_endpoints")
        output_modalities: Final = entry.get("supported_output_modalities")
        return (
            isinstance(endpoints, list)
            and "/v1/realtime" in endpoints
            and isinstance(output_modalities, list)
            and "audio" not in output_modalities
        )

    @classmethod
    def _is_text_only_live_model(cls, model: str) -> bool:
        entry: Final = cls._model_cost_entry(model)
        return entry.get("mode") == "audio_transcription" or cls._is_realtime_text_output_entry(entry)

    @classmethod
    def _is_translation_live_model(cls, model: str) -> bool:
        entry: Final = cls._model_cost_entry(model)
        output_modalities: Final = entry.get("supported_output_modalities")
        return (
            entry.get("supported_modalities") == ["audio"]
            and isinstance(output_modalities, list)
            and "audio" in output_modalities
        )

    @classmethod
    def _is_transcription_live_model(cls, model: str) -> bool:
        entry: Final = cls._model_cost_entry(model)
        return entry.get("mode") == "audio_transcription" or (
            cls._is_realtime_text_output_entry(entry) and entry.get("supported_modalities") == ["audio"]
        )

    @classmethod
    def _default_response_modality(cls, model: str) -> GeminiResponseModalities:
        return "TEXT" if cls._is_text_only_live_model(model) else "AUDIO"

    @staticmethod
    def _requested_response_modalities(value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            return (value.upper(),)
        if not isinstance(value, (list, tuple)):
            return ()
        return tuple(str(modality).upper() for modality in _JSON_ARRAY.validate_python(value))

    @classmethod
    def _unsupported_response_modalities(
        cls, model: str, requested: tuple[str, ...], *, avatar_video: bool = False
    ) -> tuple[str, ...]:
        producible: Final = (
            _GEMINI_LIVE_AVATAR_RESPONSE_MODALITIES if avatar_video else _GEMINI_LIVE_RESPONSE_MODALITIES
        )
        unknown: Final = tuple(modality for modality in requested if modality not in producible)
        if unknown:
            return unknown
        if cls._is_audio_only_live_model(model) and frozenset(requested) == frozenset(("TEXT",)):
            return ("TEXT",)
        if cls._is_text_only_live_model(model) and frozenset(requested) == frozenset(("AUDIO",)):
            return ("AUDIO",)
        return ()

    def setup_session_update_rejection(
        self, model: str, session: Mapping[str, object], *, setup_sent: bool
    ) -> RealtimeSessionUpdateRejection | None:
        if self.drop_params:
            return None
        if setup_sent:
            return RealtimeSessionUpdateRejection(
                code="session_update_not_applied",
                message=(
                    "Gemini Live accepts one session configuration per connection, and this session already sent "
                    "its configuration, so this session.update was not applied. Put every setting in session.update "
                    "before the first conversation content, or set drop_params to drop it instead"
                ),
                param="session",
            )
        return (
            self._avatar_rejection(session)
            or self._translation_rejection(session)
            or self._litellm_events_rejection(session)
            or self._modality_rejection(model, session)
            or self._voice_rejection(model, session)
            or self._reasoning_rejection(model, session)
        )

    def held_session_update_rejection(
        self, model: str, held_session: Mapping[str, object]
    ) -> RealtimeSessionUpdateRejection | None:
        return None if self.drop_params else self._compression_rejection(model, held_session)

    @staticmethod
    def _translation_rejection(session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        value: Final = session.get("translation_config")
        malformed: Final = None if value is None else _malformed_translation_param(value)
        if malformed is None:
            return None
        param, expected = malformed
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=f"Invalid value for '{param}': expected {expected}. Set drop_params to drop it instead",
            param=param,
        )

    @classmethod
    def _compression_rejection(cls, model: str, session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        key: Final = _present_key(session, _COMPRESSION_SESSION_KEYS)
        value: Final = None if key is None else session[key]
        malformed: Final = (
            None
            if value is None
            else _malformed_compression_param(f"session.{key}", value, cls._compression_limits(model))
        )
        if malformed is None:
            return None
        param, expected = malformed
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=f"Invalid value for '{param}': expected {expected}. Set drop_params to drop it instead",
            param=param,
        )

    def session_update_rejection_after_setup(
        self, session: Mapping[str, object]
    ) -> RealtimeSessionUpdateRejection | None:
        return None if self.drop_params else self._litellm_events_rejection(session)

    @staticmethod
    def _litellm_events_rejection(session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        value: Final = session.get(_LITELLM_EVENTS_KEY)
        expected: Final = None if value is None else _malformed_litellm_events(value)
        if expected is None:
            return None
        param: Final = f"session.{_LITELLM_EVENTS_KEY}"
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=f"Invalid value for '{param}': expected {expected}. Set drop_params to drop it instead",
            param=param,
        )

    def _avatar_rejection(self, session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        param: Final = next((key for key in _AVATAR_CONFIG_KEYS if session.get(key)), None)
        if param is None or self._supports_avatars():
            return None
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=(
                f"Invalid value for 'session.{param}': Gemini Live avatars are only served through Vertex AI, "
                "so use a vertex_ai/ model. Set drop_params to drop it instead"
            ),
            param=f"session.{param}",
        )

    def _modality_rejection(self, model: str, session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        param: Final = "output_modalities" if "output_modalities" in session else "modalities"
        unsupported: Final = self._unsupported_response_modalities(
            model,
            GeminiRealtimeConfig._requested_response_modalities(session.get(param)),
            avatar_video=self._supports_avatars() and bool(session.get("avatar")),
        )
        if not unsupported:
            return None
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=(
                f"Invalid value for 'session.{param}': {model} cannot produce "
                f"{', '.join(modality.lower() for modality in unsupported)} output. Set drop_params to drop it instead"
            ),
            param=f"session.{param}",
        )

    def _reasoning_rejection(self, model: str, session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        effort: Final = self._requested_reasoning_effort(session.get("reasoning"))
        levels: Final = self._declared_reasoning_levels(model) or ()
        if effort is None or effort in levels:
            return None
        reason: Final = (
            f"{model} accepts {', '.join(levels)}, not {effort}"
            if levels
            else f"LiteLLM lists no reasoning effort levels for {model}"
        )
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=f"Invalid value for 'session.reasoning.effort': {reason}. Set drop_params to drop it instead",
            param="session.reasoning.effort",
        )

    def _voice_rejection(self, model: str, session: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        audio_output: Final = as_str_mapping((as_str_mapping(session.get("audio")) or {}).get("output")) or {}
        output_voice: Final = audio_output.get("voice")
        voice: Final = output_voice or session.get("voice")
        if not (self._rejects_undocumented_voices(model) and _is_undocumented_live_voice(voice)):
            return None
        param: Final = "session.audio.output.voice" if output_voice else "session.voice"
        return RealtimeSessionUpdateRejection(
            code="invalid_value",
            message=(
                f"Invalid value for '{param}': {voice} is not a Gemini Live voice {model} offers. "
                "Set drop_params to drop it instead"
            ),
            param=param,
        )

    @classmethod
    def _coerce_response_modalities(
        cls, model: str, modalities: Sequence[object], *, avatar_video: bool = False
    ) -> tuple[str, ...]:
        """Drop modalities Gemini Live cannot produce at all, swap the ones this
        model cannot (TEXT to AUDIO for audio-only models, AUDIO to TEXT for
        text-only ones such as transcribe-live), then keep a single modality
        because Gemini Live rejects a setup naming two."""
        return GeminiRealtimeConfig._single_response_modality(
            cls._swap_unsupported_response_modalities(
                model, cls._known_response_modalities(model, modalities, avatar_video=avatar_video)
            )
        )

    @classmethod
    def _known_response_modalities(
        cls, model: str, modalities: Sequence[object], *, avatar_video: bool = False
    ) -> tuple[str, ...]:
        normalized: Final = tuple(str(modality).upper() for modality in modalities)
        producible: Final = (
            _GEMINI_LIVE_AVATAR_RESPONSE_MODALITIES if avatar_video else _GEMINI_LIVE_RESPONSE_MODALITIES
        )
        known: Final = tuple(modality for modality in normalized if modality in producible)
        if len(known) < len(normalized):
            verbose_logger.warning(
                "Gemini Live: %s only produces TEXT or AUDIO; ignoring the requested %s",
                model,
                ", ".join(modality for modality in normalized if modality not in producible),
            )
        return known or (cls._default_response_modality(model),)

    @classmethod
    def _swap_unsupported_response_modalities(cls, model: str, normalized: tuple[str, ...]) -> tuple[str, ...]:
        if cls._is_audio_only_live_model(model) and "TEXT" in normalized:
            verbose_logger.warning(
                "Gemini Live: %s only produces audio; downgrading the requested TEXT response modality to AUDIO",
                model,
            )
            return tuple(modality for modality in normalized if modality != "TEXT") or ("AUDIO",)
        if cls._is_text_only_live_model(model) and "AUDIO" in normalized:
            return tuple(modality for modality in normalized if modality != "AUDIO") or ("TEXT",)
        return normalized

    @staticmethod
    def _single_response_modality(modalities: tuple[str, ...]) -> tuple[str, ...]:
        if len(modalities) <= 1:
            return modalities
        chosen: Final = "AUDIO" if "AUDIO" in modalities else modalities[0]
        verbose_logger.warning(
            "Gemini Live: at most one response modality is allowed per session; using %s for the requested %s",
            chosen,
            ", ".join(modalities),
        )
        return (chosen,)

    @classmethod
    def _finalize_gemini_live_setup(cls, model: str, setup: dict[str, object]) -> dict[str, object]:
        generation_config: Final = setup.get("generationConfig")
        if isinstance(generation_config, dict):
            modalities: Final = generation_config.get("responseModalities")
            if isinstance(modalities, list):
                avatar_config: Final = as_str_mapping(setup.get("avatarConfig")) or {}
                generation_config["responseModalities"] = cls._coerce_response_modalities(
                    model, modalities, avatar_video="avatarName" in avatar_config
                )
        return setup

    def record_accepted_session_update(self, session: Mapping[str, object]) -> None:
        accepted_events: Final = (
            _accepted_litellm_events(session[_LITELLM_EVENTS_KEY], self.drop_params)
            if _LITELLM_EVENTS_KEY in session
            else None
        )
        if accepted_events is not None:
            self._litellm_events = accepted_events
        # Gemini Live closes the socket (1007) when the rate changes after the first audio input.
        if self._input_audio_sample_rate_fixed:
            if _declared_input_audio_sample_rate(session) not in (None, self._input_audio_sample_rate_hz):
                verbose_logger.warning(
                    "Realtime: session.audio.input.format.rate ignored, Gemini Live keeps the %s Hz sent before "
                    "the first input_audio_buffer.append",
                    self._input_audio_sample_rate_hz,
                )
            return
        self._input_audio_sample_rate_hz = (
            _declared_input_audio_sample_rate(session) or self._input_audio_sample_rate_hz
        )

    def _handle_session_update(
        self,
        json_message: _OpenAIRealtimeClientEvent,
        model: str,
        session_configuration_request: str | None,
    ) -> list[str]:
        """
        Handle session.update by sending setup to Gemini.

        On the FIRST session.update (when session_configuration_request is None),
        the full setup with all configuration is sent. Gemini Live accepts setup
        as the first-and-only client message, so every later session.update is
        dropped rather than forwarded as a second setup (which Gemini rejects
        with a 1007, tearing the session down). To carry tools/instructions, send
        them on the first session.update before any conversation content.
        """
        empty_session: Final[dict[str, object]] = {}
        session_payload = json_message.get("session") or empty_session
        # Normalize GA-remapped fields (``output_modalities``,
        # nested ``audio.input.transcription``,
        # ``audio.input.turn_detection``) back to their flat beta keys so
        # ``map_openai_params`` picks them up. Without this, GA clients'
        # explicit modality / transcription / turn-detection settings
        # would be silently dropped because ``map_openai_params`` only
        # recognises the flat OpenAI-beta key names.
        session_payload = self._normalize_session_payload_for_mapping(session_payload)
        new_overrides: Final = self.map_openai_params(
            optional_params={}, non_default_params=session_payload, model=model
        )

        if session_configuration_request is None:
            generation_config: Final = new_overrides.setdefault("generationConfig", {})
            generation_config.setdefault("responseModalities", [self._default_response_modality(model)])
            new_overrides.setdefault("inputAudioTranscription", {})
            new_overrides["model"] = f"models/{model}"
            verbose_logger.debug("Gemini Realtime: Sending initial setup with tools to backend")
            return [json.dumps({"setup": self._finalize_gemini_live_setup(model, new_overrides)})]

        # Gemini Live accepts exactly one ``setup`` message: the first and only
        # client message. A second ``setup`` closes the socket with
        # ``1007 Request contains an invalid argument``, so a session.update
        # after the initial setup must not be forwarded as a follow-up setup.
        # Every GA client (pipecat included) sends several session.updates while
        # configuring the session; forwarding a second one tears the session down
        # before the first turn, which surfaces to callers as silence after the
        # first response, reconnect/retry latency churn, and 1011 errors. Drop
        # it. The Vertex subclass already drops subsequent setups for this exact
        # reason; the constraint is identical on AI Studio.
        client_turn_detection: Final = self._extract_turn_detection(session_payload)
        if isinstance(client_turn_detection, dict) and client_turn_detection.get("create_response") is False:
            verbose_logger.warning(
                "Gemini Realtime: Dropping subsequent session.update "
                "(turn_detection.create_response=False) — Gemini Live rejects a "
                "second setup message, so audio-transcription guardrails cannot "
                "suppress the model's auto-response mid-session."
            )
        else:
            verbose_logger.debug("Gemini Realtime: Ignoring session.update (setup already sent)")
        return []

    def _handle_conversation_item(self, json_message: _OpenAIRealtimeClientEvent, model: str) -> list[str]:
        """
        Handle conversation.item.create for user text or function call output.

        Converts OpenAI format to Gemini's clientContent (for user text) or
        toolResponse (for function outputs).
        """
        empty_item: Final[dict[str, object]] = {}
        item: Final = json_message.get("item", empty_item)
        item_type: Final = item.get("type")

        if item_type == "function_call_output":
            return self._handle_function_call_output(item)
        return self._handle_user_text_content(item, model)

    def _handle_function_call_output(self, item: dict) -> list[str]:
        """Transform function_call_output to Gemini toolResponse format."""
        call_id: Final = item.get("call_id", "")
        output: Final = item.get("output", "{}")

        verbose_logger.debug("Gemini Realtime: Transforming function_call_output for call_id=%s", call_id)

        # Gemini functionResponses[].response must be a dict; wrap non-dicts.
        try:
            parsed_output = json.loads(output) if isinstance(output, str) else output
        except json.JSONDecodeError:
            parsed_output = output
        output_dict: Final = parsed_output if isinstance(parsed_output, dict) else {"result": parsed_output}

        # Keep the entry (don't delete) so retried tool responses still find the name.
        function_name: Final = self._tool_call_id_to_name.get(call_id)
        if function_name:
            self._tool_call_id_to_name.move_to_end(call_id)
        else:
            verbose_logger.warning(
                "Gemini Realtime: Function name not found for call_id=%s. This may cause Gemini to reject the response.",
                call_id,
            )

        function_response: Final[dict[str, object]] = {"response": output_dict}
        if self._include_function_response_id() and call_id:
            function_response["id"] = call_id
        if function_name:
            function_response["name"] = function_name

        tool_response_message: Final = {"toolResponse": {"functionResponses": [function_response]}}
        self._awaiting_response = True

        return [json.dumps(tool_response_message)]

    def _handle_user_text_content(self, item: dict, model: str) -> list[str]:
        """Transform user text content to Gemini clientContent format."""
        content_list: Final = item.get("content", [])
        text_parts = [c.get("text", "") for c in content_list if isinstance(c, dict) and c.get("type") == "input_text"]
        text: Final = " ".join(filter(None, text_parts))
        if not text:
            return []
        if self._is_translation_live_model(model):
            raise RealtimeClientEventRefusedError(
                f"{model} translates speech and takes audio input only, so text conversation items are not supported"
            )

        self._awaiting_response = True
        self._note_user_turn()
        client_content_message: Final = {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turnComplete": True,
            }
        }

        return [json.dumps(client_content_message)]

    def transform_realtime_request(
        self,
        message: str,
        model: str,
        session_configuration_request: str | None = None,
    ) -> list[str]:
        realtime_input_dict: BidiGenerateContentRealtimeInput = {}
        try:
            json_message: Final[_OpenAIRealtimeClientEvent] = json.loads(message)
        except json.JSONDecodeError:
            if isinstance(message, bytes):
                message_str = message.decode("utf-8", errors="replace")
            else:
                message_str = str(message)
            raise ValueError(f"Invalid JSON message: {message_str}")

        msg_type: Final = json_message.get("type")

        if msg_type == "session.update":
            return self._handle_session_update(json_message, model, session_configuration_request)

        if msg_type == "response.create":
            return list(self._end_manual_activity())

        if msg_type == "conversation.item.create":
            return self._handle_conversation_item(json_message, model)

        if msg_type == "input_audio_buffer.append":
            audio_b64: Final = json_message["audio"]
            self._input_audio_sample_rate_fixed = True
            if isinstance(audio_b64, str):
                self._unbilled_input_audio_seconds += _base64_decoded_byte_count(audio_b64) / (
                    self._input_audio_sample_rate_hz * PCM16_BYTES_PER_SAMPLE
                )
            realtime_input_dict["audio"] = HttpxBlobType(mimeType=self.get_audio_mime_type(), data=audio_b64)

            realtime_input_dict = cast(
                BidiGenerateContentRealtimeInput,
                encode_unserializable_types(cast(dict[str, object], realtime_input_dict)),
            )

            gemini_msg: Final = json.dumps({"realtimeInput": realtime_input_dict})
            verbose_logger.debug("Gemini Realtime: Sending audio realtimeInput to backend")
            return [*self._start_manual_activity(session_configuration_request), gemini_msg]

        if msg_type in ("input_audio_buffer.commit", "input_audio_buffer.end"):
            return self._handle_input_audio_buffer_commit_or_end(session_configuration_request)

        if msg_type == "input_audio_buffer.clear":
            return []  # local buffer op, nothing to forward

        return []  # unknown/unsupported event type

    def transform_session_created_event(
        self,
        model: str,
        logging_session_id: str,
        session_configuration_request: str | None = None,
    ) -> OpenAIRealtimeStreamSessionEvents:
        session_configuration_request_dict: Final = _parse_setup(
            session_configuration_request or self.session_configuration_request(model)
        )

        _model: Final = session_configuration_request_dict.get("model") or model
        generation_config: Final = session_configuration_request_dict.get("generationConfig", {}) or {}
        gemini_modalities: Final = generation_config.get("responseModalities", ["AUDIO"])
        _modalities: Final = [modality.lower() for modality in cast(list[str], gemini_modalities)]
        instructions: Final = _system_instruction_text(session_configuration_request_dict.get("systemInstruction"))
        session: Final = OpenAIRealtimeStreamSession(
            id=logging_session_id,
            modalities=_modalities,
        )
        if instructions is not None:
            session["instructions"] = instructions
        if _model is not None and isinstance(_model, str):
            # Strip Vertex/AI Studio path prefixes to expose the bare model name.
            if "/models/" in _model:
                session["model"] = _model.split("/models/")[-1]
            elif _model.startswith("models/"):
                session["model"] = _model[len("models/") :]
            else:
                session["model"] = _model

        return OpenAIRealtimeStreamSessionEvents(
            type="session.created",
            session=session,
            event_id=str(uuid.uuid4()),
        )

    def return_new_content_delta_events(
        self,
        response_id: str,
        output_item_id: str,
        conversation_id: str,
        delta_type: ALL_DELTA_TYPES,
        session_configuration_request: str | None = None,
        create_response: bool = True,
    ) -> list[OpenAIRealtimeEvents]:
        output_index: Final = self._response_output_count
        self._output_index = output_index
        self._response_output_count = output_index + 1
        session_configuration_request_dict: BidiGenerateContentSetup = {}
        if session_configuration_request is not None:
            try:
                session_configuration_request_dict = _parse_setup(session_configuration_request)
            except json.JSONDecodeError:
                session_configuration_request_dict = {}
        generation_config: Final = session_configuration_request_dict.get("generationConfig", {})
        gemini_modalities: Final = generation_config.get("responseModalities", ["AUDIO"])
        _modalities: Final = [modality.lower() for modality in cast(list[str], gemini_modalities)]

        _temperature: Final = generation_config.get("temperature")
        _max_output_tokens: Final = generation_config.get("maxOutputTokens")

        response_items: Final[list[OpenAIRealtimeEvents]] = []
        response_created: Final = OpenAIRealtimeStreamResponseBaseObject(
            type="response.created",
            event_id=f"event_{uuid.uuid4()}",
            response={
                "object": "realtime.response",
                "id": response_id,
                "status": "in_progress",
                "status_details": None,
                "output": [],
                "conversation_id": conversation_id,
                "modalities": _modalities,
                "temperature": _temperature,
                "max_output_tokens": _max_output_tokens,
            },
        )
        if create_response:
            self._awaiting_response = False
            response_items.append(response_created)

        ## - return response.output_item.added
        response_output_item_added: Final = OpenAIRealtimeStreamResponseOutputItemAdded(
            type="response.output_item.added",
            event_id=f"event_{uuid.uuid4()}",
            response_id=response_id,
            output_index=output_index,
            item={
                "id": output_item_id,
                "object": "realtime.item",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        )
        response_items.append(response_output_item_added)
        ## - return conversation.item.added
        # Pipecat 1.3.x handles "conversation.item.added" (not ".created").
        # Sending ".created" raises "Unimplemented server event type" which
        # kills the receive task handler.
        response_items.append(
            cast(
                OpenAIRealtimeEvents,
                {
                    "type": "conversation.item.added",
                    "event_id": f"event_{uuid.uuid4()}",
                    "previous_item_id": None,
                    "item": {
                        "id": output_item_id,
                        "object": "realtime.item",
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
        )
        ## - return response.content_part.added
        response_content_part_added: Final = OpenAIRealtimeResponseContentPartAdded(
            type="response.content_part.added",
            content_index=0,
            output_index=output_index,
            event_id=f"event_{uuid.uuid4()}",
            item_id=output_item_id,
            part=(
                {
                    "type": "text",
                    "text": "",
                }
                if delta_type == "text"
                else {
                    "type": "audio",
                    "transcript": "",
                }
            ),
            response_id=response_id,
        )
        response_items.append(response_content_part_added)
        return response_items

    def transform_content_delta_events(
        self,
        message: BidiGenerateContentServerContent,
        output_item_id: str,
        response_id: str,
        delta_type: ALL_DELTA_TYPES,
    ) -> OpenAIRealtimeResponseDelta:
        delta = ""
        try:
            if "modelTurn" in message and "parts" in message["modelTurn"]:
                for part in message["modelTurn"]["parts"]:
                    if "text" in part:
                        delta += part["text"]
                    elif "inlineData" in part and self._video_mime_type(part) is None:
                        delta += part["inlineData"].get("data", "")
        except Exception as e:
            raise ValueError(f"Error transforming content delta events: {e}, got message: {message}")

        return OpenAIRealtimeResponseDelta(
            type=("response.output_text.delta" if delta_type == "text" else "response.output_audio.delta"),
            content_index=0,
            event_id=f"event_{uuid.uuid4()}",
            item_id=output_item_id,
            output_index=self._output_index,
            response_id=response_id,
            delta=delta,
        )

    @staticmethod
    def _video_mime_type(part: HttpxPartType) -> str | None:
        inline_data: Final = part.get("inlineData")
        mime_type: Final = inline_data.get("mimeType") if inline_data else None
        return mime_type if mime_type is not None and mime_type.startswith("video/") else None

    @staticmethod
    def _model_turn_parts(server_content: BidiGenerateContentServerContent) -> Sequence[HttpxPartType]:
        return server_content["modelTurn"].get("parts", []) if "modelTurn" in server_content else []

    def _video_delta(
        self, part: HttpxPartType, output_item_id: str | None, response_id: str | None
    ) -> OpenAIRealtimeOutputVideoDelta | None:
        mime_type: Final = self._video_mime_type(part)
        if mime_type is None:
            return None
        inline_data: Final = part.get("inlineData")
        return {
            "type": "response.output_video.delta",
            "event_id": new_event_id(),
            "response_id": response_id,
            "item_id": output_item_id,
            "output_index": self._output_index,
            "content_index": 0,
            "mime_type": mime_type,
            "delta": inline_data.get("data", "") if inline_data else "",
        }

    def transform_video_delta_events(
        self,
        parts: Sequence[HttpxPartType],
        output_item_id: str | None,
        response_id: str | None,
    ) -> Sequence[OpenAIRealtimeOutputVideoDelta]:
        """Each video/* inlineData part (a fragmented MP4 chunk) becomes one
        response.output_video.delta; the audio and item done events close the item."""
        deltas: Final = (self._video_delta(part, output_item_id, response_id) for part in parts)
        return [delta for delta in deltas if delta is not None]

    def transform_content_done_event(
        self,
        delta_chunks: Sequence[OpenAIRealtimeResponseDelta] | None,
        current_output_item_id: str | None,
        current_response_id: str | None,
        delta_type: ALL_DELTA_TYPES,
    ) -> OpenAIRealtimeResponseTextDone | OpenAIRealtimeResponseAudioDone:
        if delta_chunks:
            delta = "".join([delta_chunk["delta"] for delta_chunk in delta_chunks])
        else:
            delta = ""
        if current_output_item_id is None:
            current_output_item_id = f"item_{uuid.uuid4()}"
        if current_response_id is None:
            current_response_id = f"resp_{uuid.uuid4()}"
        if delta_type == "text":
            return OpenAIRealtimeResponseTextDone(
                type="response.output_text.done",
                content_index=0,
                event_id=f"event_{uuid.uuid4()}",
                item_id=current_output_item_id,
                output_index=self._output_index,
                response_id=current_response_id,
                text=delta,
            )
        elif delta_type == "audio":
            return OpenAIRealtimeResponseAudioDone(
                type="response.output_audio.done",
                content_index=0,
                event_id=f"event_{uuid.uuid4()}",
                item_id=current_output_item_id,
                output_index=self._output_index,
                response_id=current_response_id,
            )

    def return_additional_content_done_events(
        self,
        current_output_item_id: str | None,
        current_response_id: str | None,
        delta_done_event: OpenAIRealtimeResponseTextDone | OpenAIRealtimeResponseAudioDone,
        delta_type: ALL_DELTA_TYPES,
        item_status: Literal["completed", "incomplete"] = "completed",
    ) -> list[OpenAIRealtimeEvents]:
        """
        - return response.content_part.done
        - return response.output_item.done
        """
        if current_output_item_id is None:
            current_output_item_id = f"item_{uuid.uuid4()}"
        if current_response_id is None:
            current_response_id = f"resp_{uuid.uuid4()}"
        returned_items: Final[list[OpenAIRealtimeEvents]] = []

        delta_done_event_text: Final = cast(str | None, delta_done_event.get("text"))
        # response.content_part.done
        response_content_part_done: Final = OpenAIRealtimeContentPartDone(
            type="response.content_part.done",
            content_index=0,
            event_id=f"event_{uuid.uuid4()}",
            item_id=current_output_item_id,
            output_index=self._output_index,
            part=(
                {"type": "text", "text": delta_done_event_text}
                if delta_done_event_text and delta_type == "text"
                else {
                    "type": "audio",
                    "transcript": "",  # gemini doesn't return transcript for audio
                }
            ),
            response_id=current_response_id,
        )
        returned_items.append(response_content_part_done)
        # response.output_item.done
        response_output_item_done: Final = OpenAIRealtimeOutputItemDone(
            type="response.output_item.done",
            event_id=f"event_{uuid.uuid4()}",
            output_index=self._output_index,
            response_id=current_response_id,
            item={
                "id": current_output_item_id,
                "object": "realtime.item",
                "type": "message",
                "status": item_status,
                "role": "assistant",
                "content": [
                    (
                        {"type": "text", "text": delta_done_event_text}
                        if delta_done_event_text and delta_type == "text"
                        else {
                            "type": "audio",
                            "transcript": "",
                        }
                    )
                ],
            },
        )
        returned_items.append(response_output_item_done)
        return returned_items

    def _consume_usage_metadata_for_response_done(self, frame: dict[str, object]) -> Mapping[str, object] | None:
        """Pop usageMetadata from the frame (authoritative) or drain the pending buffer, plus
        the usage of earlier turns of the same response that Gemini ended as IN_PROGRESS.

        Uses pop so a frame with both ``toolCall`` and ``turnComplete`` can't
        attribute the same counts to two response.done events.
        """
        in_frame: Final = as_str_mapping(frame.pop("usageMetadata", None))
        latest: Final = self._pending_usage_metadata if in_frame is None else in_frame
        carried: Final = self._carried_usage_metadata
        self._pending_usage_metadata = None
        self._carried_usage_metadata = None
        if carried is None:
            return latest
        return carried if latest is None else _summed_usage_metadata(carried, latest)

    def _next_pending_usage_metadata(self, model: str, frame_usage: Mapping[str, object]) -> Mapping[str, object]:
        pending: Final = self._pending_usage_metadata
        if pending is None or not self._is_translation_live_model(model):
            return frame_usage
        return _summed_usage_metadata(pending, frame_usage)

    def _bill_grounding(self, usage: Usage, frame_grounding_metadata: Sequence[Mapping[str, object]]) -> None:
        grounding_metadata: Final = (*self._carried_grounding_metadata, *frame_grounding_metadata)
        self._carried_grounding_metadata = ()
        if grounding_metadata:
            VertexGeminiConfig.set_grounding_usage_counters(usage, grounding_metadata)

    def _end_response(self) -> None:
        self._in_progress_response_id = None
        self._held_answer_started = False
        self._user_turn_in_thinking_pause = False
        self._output_index = 0
        self._response_output_count = 0

    def _holds_turn(self, turn_in_progress: bool, turn_cancelled: bool) -> bool:
        return turn_in_progress and not turn_cancelled and not self._hold_suspended_until_idle

    def cancels_responses_locally(self) -> bool:
        return True

    def cancel_response_locally(
        self,
        realtime_response_transform_input: RealtimeResponseTransformInput,
        requested_response_id: str | None = None,
    ) -> RealtimeResponseTypedDict | None:
        response_id: Final = realtime_response_transform_input["current_response_id"]
        if requested_response_id not in (None, response_id):
            return {**realtime_response_transform_input, "response": []}
        if response_id is None:
            self._discarding_cancelled_turn = self._discarding_cancelled_turn or self._awaiting_response
            self._awaiting_response = False
            return {**realtime_response_transform_input, "response": []}
        output_item_id: Final = realtime_response_transform_input["current_output_item_id"]
        delta_type: Final = realtime_response_transform_input["current_delta_type"]
        closed_item_events: Final = (
            self._close_output_item_events(
                realtime_response_transform_input["current_delta_chunks"],
                output_item_id,
                response_id,
                delta_type,
                "incomplete",
            )
            if output_item_id not in (None, self._closed_output_item_id) and delta_type is not None
            else ()
        )
        response_done: Final = self.transform_response_done_event(
            message=BidiGenerateContentServerMessage(),
            current_response_id=response_id,
            current_conversation_id=realtime_response_transform_input["current_conversation_id"],
            output_items=None,
            session_configuration_request=realtime_response_transform_input["session_configuration_request"],
            cancel_reason="client_cancelled",
        )
        self._cancelled_response_id = None
        self._end_response()
        self._discarding_cancelled_turn = True
        return {
            **realtime_response_transform_input,
            "response": [*closed_item_events, response_done],
            "current_output_item_id": None,
            "current_response_id": None,
            "current_delta_chunks": None,
            "current_item_chunks": None,
        }

    def _without_cancelled_turn_output(self, message: str | bytes) -> str | bytes:
        try:
            frame: Final = as_str_mapping(json.loads(message))
        except json.JSONDecodeError:
            return message
        if frame is None:
            return message
        if "toolCall" in frame:
            self._discarding_cancelled_turn = False
            return message
        server_content: Final = as_str_mapping(frame.get("serverContent"))
        if server_content is None:
            return message
        remaining_frame: Final = dict(frame)
        self._carried_grounding_metadata = (
            *self._carried_grounding_metadata,
            *_grounding_metadata_from_frame(frame),
        )
        if "turnComplete" in server_content:
            self._discarding_cancelled_turn = server_content.get("interactionStatus") == "IN_PROGRESS"
            self._carried_usage_metadata = self._consume_usage_metadata_for_response_done(remaining_frame)
        avatar_parts: Final = self._model_turn_parts(
            cast(BidiGenerateContentServerContent, server_content)  # cast-ok: a serverContent frame
        )
        is_avatar_video: Final = bool(avatar_parts) and all(
            self._video_mime_type(part) is not None for part in avatar_parts
        )
        return json.dumps(
            {
                **remaining_frame,
                "serverContent": {
                    key: value
                    for key, value in server_content.items()
                    if (is_avatar_video and key == "modelTurn") or key not in _CANCELLED_TURN_OUTPUT_KEYS
                },
            }
        )

    @staticmethod
    def _ends_turn_without_answer(server_content: Mapping[str, object]) -> bool:
        return (
            "turnComplete" in server_content
            and "modelTurn" not in server_content
            and server_content.get("interactionStatus") != "IN_PROGRESS"
        )

    def _note_user_turn(self) -> None:
        if self._in_progress_response_id is not None and not self._held_answer_started:
            self._user_turn_in_thinking_pause = True

    def _held_response_done_for_new_user_turn(
        self,
        frame: Mapping[str, object],
        current_conversation_id: str | None,
        session_configuration_request: str | None,
    ) -> OpenAIRealtimeDoneEvent | None:
        if _starts_user_speech(frame):
            self._note_user_turn()
        if not self._user_turn_in_thinking_pause:
            self._held_answer_started = self._held_answer_started or _carries_model_output(frame)
            return None
        held_response_id: Final = self._in_progress_response_id
        self._end_response()
        self._hold_suspended_until_idle = True
        return self.transform_response_done_event(
            message=BidiGenerateContentServerMessage(),
            current_response_id=held_response_id,
            current_conversation_id=current_conversation_id,
            output_items=None,
            session_configuration_request=session_configuration_request,
        )

    def _close_output_item_events(
        self,
        delta_chunks: Sequence[OpenAIRealtimeResponseDelta] | None,
        output_item_id: str | None,
        response_id: str | None,
        delta_type: ALL_DELTA_TYPES,
        item_status: Literal["completed", "incomplete"],
    ) -> tuple[OpenAIRealtimeEvents, ...]:
        content_done_event: Final = self.transform_content_done_event(
            delta_chunks=delta_chunks,
            current_output_item_id=output_item_id,
            current_response_id=response_id,
            delta_type=delta_type,
        )
        self._closed_output_item_id = output_item_id
        return (
            content_done_event,
            *self.return_additional_content_done_events(
                current_output_item_id=output_item_id,
                current_response_id=response_id,
                delta_done_event=content_done_event,
                delta_type=delta_type,
                item_status=item_status,
            ),
        )

    def transform_tool_call_events(
        self,
        tool_call_message: dict,
        response_id: str | None = None,
        output_item_id: str | None = None,
        first_output_index: int = 0,
    ) -> list[OpenAIRealtimeFunctionCallArgumentsDone]:
        function_calls: Final = tool_call_message.get("functionCalls", [])
        resolved_response_id: Final = response_id or f"resp_{uuid.uuid4()}"
        resolved_output_item_id: Final = output_item_id or f"item_{uuid.uuid4()}"

        verbose_logger.debug("Gemini Realtime: Transforming %s tool call(s) to OpenAI format", len(function_calls))

        events: Final[list[OpenAIRealtimeFunctionCallArgumentsDone]] = []
        for idx, fc in enumerate(function_calls):
            call_id = fc.get("id", "") or f"call_{uuid.uuid4().hex[:16]}"
            name = fc.get("name", "")

            if call_id and name:
                self._tool_call_id_to_name[call_id] = name
                self._tool_call_id_to_name.move_to_end(call_id)
                while len(self._tool_call_id_to_name) > self._TOOL_CALL_ID_TO_NAME_MAX:
                    self._tool_call_id_to_name.popitem(last=False)

            events.append(
                OpenAIRealtimeFunctionCallArgumentsDone(
                    type="response.function_call_arguments.done",
                    event_id=f"event_{uuid.uuid4()}",
                    response_id=resolved_response_id,
                    item_id=f"{resolved_output_item_id}_tool_{idx}",
                    output_index=first_output_index + idx,
                    call_id=call_id,
                    name=name,
                    arguments=json.dumps(fc.get("args", {})),
                )
            )

        return events

    @staticmethod
    def get_nested_value(obj: Mapping[str, object], path: str) -> object | None:
        keys: Final = path.split(".")
        current: object = obj
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return None
        return current

    def update_current_delta_chunks(
        self,
        transformed_message: OpenAIRealtimeEvents | list[OpenAIRealtimeEvents],
        current_delta_chunks: list[OpenAIRealtimeResponseDelta] | None,
    ) -> list[OpenAIRealtimeResponseDelta] | None:
        try:
            if isinstance(transformed_message, list):
                current_delta_chunks = []
                any_delta_chunk = False
                for event in transformed_message:
                    if event["type"] == "response.output_text.delta":
                        current_delta_chunks.append(cast(OpenAIRealtimeResponseDelta, event))
                        any_delta_chunk = True
                if not any_delta_chunk:
                    current_delta_chunks = None
            else:
                if (
                    transformed_message["type"] == "response.output_text.delta"
                ):  # audio deltas are not accumulated (memory)
                    if current_delta_chunks is None:
                        current_delta_chunks = []
                    current_delta_chunks.append(cast(OpenAIRealtimeResponseDelta, transformed_message))
                else:
                    current_delta_chunks = None
            return current_delta_chunks
        except Exception as e:
            raise ValueError(
                f"Error updating current delta chunks: {e}, got transformed_message: {transformed_message}"
            )

    def update_current_item_chunks(
        self,
        transformed_message: OpenAIRealtimeEvents | list[OpenAIRealtimeEvents],
        current_item_chunks: list[OpenAIRealtimeOutputItemDone] | None,
    ) -> list[OpenAIRealtimeOutputItemDone] | None:
        try:
            if isinstance(transformed_message, list):
                current_item_chunks = []
                any_item_chunk = False
                for event in transformed_message:
                    if event["type"] == "response.output_item.done":
                        current_item_chunks.append(cast(OpenAIRealtimeOutputItemDone, event))
                        any_item_chunk = True
                if not any_item_chunk:
                    current_item_chunks = None
            else:
                if transformed_message["type"] == "response.output_item.done":
                    if current_item_chunks is None:
                        current_item_chunks = []
                    current_item_chunks.append(cast(OpenAIRealtimeOutputItemDone, transformed_message))
                else:
                    current_item_chunks = None
            return current_item_chunks
        except Exception as e:
            raise ValueError(f"Error updating current item chunks: {e}, got transformed_message: {transformed_message}")

    def transform_response_done_event(
        self,
        message: BidiGenerateContentServerMessage,
        current_response_id: str | None,
        current_conversation_id: str | None,
        output_items: list[OpenAIRealtimeOutputItemDone] | None,
        session_configuration_request: str | None = None,
        cancel_reason: Literal["turn_detected", "client_cancelled"] | None = None,
    ) -> OpenAIRealtimeDoneEvent:
        if current_conversation_id is None:
            current_conversation_id = f"conv_{uuid.uuid4()}"
        if current_response_id is None:
            current_response_id = f"resp_{uuid.uuid4()}"

        if session_configuration_request:
            session_configuration_request_dict: BidiGenerateContentSetup = _parse_setup(session_configuration_request)
        else:
            session_configuration_request_dict = {}

        generation_config: Final = session_configuration_request_dict.get("generationConfig", {})
        temperature: Final = generation_config.get("temperature")
        max_output_tokens: Final = generation_config.get("maxOutputTokens")
        gemini_modalities: Final = generation_config.get("responseModalities", ["AUDIO"])
        _modalities: Final = [modality.lower() for modality in cast(list[str], gemini_modalities)]
        resolved_usage_metadata: Final = self._consume_usage_metadata_for_response_done(
            cast(dict[str, object], message)
        )
        if resolved_usage_metadata is not None:
            _chat_completion_usage = VertexGeminiConfig.calculate_usage(
                completion_response=cast(
                    BidiGenerateContentServerMessage,
                    {**cast(dict, message), "usageMetadata": resolved_usage_metadata},
                ),
            )
            self._bill_grounding(_chat_completion_usage, _grounding_metadata_from_frame(message))
        else:
            _chat_completion_usage = get_empty_usage()

        responses_api_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            _chat_completion_usage,
        )
        _usage_dict: Final = responses_api_usage.model_dump()
        # the responses usage conversion drops video output tokens
        _video_tokens: Final = getattr(
            getattr(_chat_completion_usage, "completion_tokens_details", None), "video_tokens", None
        )
        if _video_tokens:
            _usage_dict.setdefault("output_tokens_details", {})["video_tokens"] = _video_tokens
        self._add_pipecat_usage_detail_aliases(_usage_dict)
        response_done_event: Final = OpenAIRealtimeDoneEvent(
            type="response.done",
            event_id=f"event_{uuid.uuid4()}",
            response=OpenAIRealtimeResponseDoneObject(
                object="realtime.response",
                id=current_response_id,
                status="completed" if cancel_reason is None else "cancelled",
                status_details=None if cancel_reason is None else {"type": "cancelled", "reason": cancel_reason},
                output=([output_item["item"] for output_item in output_items] if output_items else []),
                conversation_id=current_conversation_id,
                modalities=_modalities,
                usage=_usage_dict,
            ),
        )
        if temperature is not None:
            response_done_event["response"]["temperature"] = temperature
        if max_output_tokens is not None:
            response_done_event["response"]["max_output_tokens"] = cast(int, max_output_tokens)

        return response_done_event

    def handle_openai_modality_event(
        self,
        openai_event: OpenAIRealtimeEventTypes,
        json_message: dict,
        realtime_response_transform_input: RealtimeResponseTransformInput,
        delta_type: ALL_DELTA_TYPES,
    ) -> RealtimeModalityResponseTransformOutput:
        current_output_item_id = realtime_response_transform_input["current_output_item_id"]
        current_response_id = realtime_response_transform_input["current_response_id"]
        current_conversation_id = realtime_response_transform_input["current_conversation_id"]
        current_delta_chunks: Final = realtime_response_transform_input["current_delta_chunks"]
        session_configuration_request: Final = realtime_response_transform_input["session_configuration_request"]

        returned_message: list[OpenAIRealtimeEvents] = []
        if (
            openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DELTA
            or openai_event == OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DELTA
        ):
            response_created: Final = current_response_id is not None
            current_response_id = current_response_id or f"resp_{uuid.uuid4()}"
            if not current_output_item_id:
                # send the list of standard 'new' content.delta events
                current_output_item_id = f"item_{uuid.uuid4()}"
                current_conversation_id = current_conversation_id or f"conv_{uuid.uuid4()}"
                returned_message = self.return_new_content_delta_events(
                    session_configuration_request=session_configuration_request,
                    response_id=current_response_id,
                    output_item_id=current_output_item_id,
                    conversation_id=current_conversation_id,
                    delta_type=delta_type,
                    create_response=not response_created,
                )

            # send the list of standard 'new' content.delta events
            server_content: Final = BidiGenerateContentServerContent(**json_message["serverContent"])
            transformed_message: Final = self.transform_content_delta_events(
                server_content,
                current_output_item_id,
                current_response_id,
                delta_type=delta_type,
            )
            video_events: Final = self.transform_video_delta_events(
                server_content["modelTurn"].get("parts", []) if "modelTurn" in server_content else [],
                current_output_item_id,
                current_response_id,
            )
            if transformed_message["delta"] or not video_events:
                returned_message.append(transformed_message)
            returned_message.extend(video_events)
        elif (
            openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DONE
            or openai_event == OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DONE
        ):
            transformed_content_done_event: Final = self.transform_content_done_event(
                current_output_item_id=current_output_item_id,
                current_response_id=current_response_id,
                delta_chunks=current_delta_chunks,
                delta_type=delta_type,
            )
            returned_message = [transformed_content_done_event]

            # Use IDs from the done event — transform_content_done_event may have
            # generated UUID fallbacks when the originals were None.
            resolved_item_id: Final = transformed_content_done_event.get("item_id") or current_output_item_id
            resolved_response_id: Final = transformed_content_done_event.get("response_id") or current_response_id

            additional_items: Final = self.return_additional_content_done_events(
                current_output_item_id=resolved_item_id,
                current_response_id=resolved_response_id,
                delta_done_event=transformed_content_done_event,
                delta_type=delta_type,
            )
            returned_message.extend(additional_items)
            self._closed_output_item_id = resolved_item_id

        return {
            "returned_message": returned_message,
            "current_output_item_id": current_output_item_id,
            "current_response_id": current_response_id,
            "current_conversation_id": current_conversation_id,
            "current_delta_chunks": current_delta_chunks,
            "current_delta_type": delta_type,
        }

    def map_openai_event(
        self,
        key: str,
        value: object,
        current_delta_type: ALL_DELTA_TYPES | None,
    ) -> OpenAIRealtimeEventTypes | ResponsesAPIStreamEvents:
        if isinstance(value, dict):
            model_turn_event = value.get("modelTurn")
            generation_complete_event = value.get("generationComplete") if "turnComplete" not in value else None
        else:
            model_turn_event = None
            generation_complete_event = None
        openai_event: OpenAIRealtimeEventTypes | ResponsesAPIStreamEvents | None = None
        if model_turn_event:  # check if model turn event
            openai_event = self.map_model_turn_event(model_turn_event)
        elif generation_complete_event:
            openai_event = self.map_generation_complete_event(delta_type=current_delta_type)
        else:
            # Check if this key or any nested key matches our mapping. Use a
            # distinct loop variable so we don't shadow ``openai_event`` and
            # leak the last dict value when no entry matches. Scope dotted-key
            # lookups to the current ``key``/``value`` pair — checking the
            # whole ``json_message`` would let a sibling key (e.g.
            # ``serverContent.turnComplete``) misclassify the event currently
            # being processed (e.g. ``toolCall``).
            for map_key, candidate_event in MAP_GEMINI_FIELD_TO_OPENAI_EVENT.items():
                if map_key == key:
                    openai_event = candidate_event
                    break
                if "." in map_key:
                    prefix, _, nested_path = map_key.partition(".")
                    if (
                        prefix == key
                        and isinstance(value, dict)
                        and GeminiRealtimeConfig.get_nested_value(value, nested_path) is not None
                    ):
                        openai_event = candidate_event
                        break
        if openai_event is None:
            raise ValueError(f"Unknown openai event: {key}, value: {value}")
        return openai_event

    def _consume_input_transcription_usage_estimate(self, model: str) -> RealtimeInputAudioTranscriptionUsage | None:
        if self._unbilled_input_audio_seconds <= 0 or not self._is_transcription_live_model(model):
            return None
        audio_seconds: Final = self._unbilled_input_audio_seconds
        self._unbilled_input_audio_seconds = 0.0
        audio_tokens: Final = round(audio_seconds * GEMINI_LIVE_TRANSCRIBE_AUDIO_TOKENS_PER_SECOND)
        output_tokens: Final = round(audio_seconds * GEMINI_LIVE_TRANSCRIBE_OUTPUT_TEXT_TOKENS_PER_MINUTE / 60)
        usage: Final[RealtimeInputAudioTranscriptionUsage] = {
            "type": "tokens",
            "input_tokens": audio_tokens,
            "output_tokens": output_tokens,
            "total_tokens": audio_tokens + output_tokens,
            "input_token_details": {"text_tokens": 0, "audio_tokens": audio_tokens},
        }
        return usage

    def _consume_input_transcription_usage(
        self, model: str, usage_metadata: object
    ) -> RealtimeInputAudioTranscriptionUsage | None:
        reported: Final = as_str_mapping(usage_metadata)
        prompt_tokens: Final = None if reported is None else reported.get("promptTokenCount")
        if not isinstance(prompt_tokens, int) or reported is None or not self._is_transcription_live_model(model):
            return self._consume_input_transcription_usage_estimate(model)
        self._unbilled_input_audio_seconds = 0.0
        candidate_tokens: Final = reported.get("candidatesTokenCount")
        output_tokens: Final = candidate_tokens if isinstance(candidate_tokens, int) else 0
        prompt_counts: Final = _modality_token_counts(reported.get("promptTokensDetails"))
        audio_tokens: Final = prompt_tokens if prompt_counts is None else prompt_counts.get("AUDIO", 0)
        usage: Final[RealtimeInputAudioTranscriptionUsage] = {
            "type": "tokens",
            "input_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
            "input_token_details": {"text_tokens": prompt_tokens - audio_tokens, "audio_tokens": audio_tokens},
        }
        return usage

    def unbilled_usage_on_session_close(self, model: str) -> RealtimeInputAudioTranscriptionUsage | None:
        return self._consume_input_transcription_usage_estimate(model)

    def unbilled_response_on_session_close(self, model: str) -> OpenAIRealtimeDoneEvent | None:
        cancelled_response_id: Final = self._cancelled_response_id
        unbilled_cancellation: Final = self._pending_usage_metadata is not None and (
            cancelled_response_id is not None or self._discarding_cancelled_turn
        )
        unbilled_translation: Final = self._pending_usage_metadata is not None and self._is_translation_live_model(
            model
        )
        if not unbilled_cancellation and not unbilled_translation and self._carried_usage_metadata is None:
            return None
        response_id: Final = cancelled_response_id or self._in_progress_response_id
        self._cancelled_response_id = None
        self._end_response()
        return self.transform_response_done_event(
            message=BidiGenerateContentServerMessage(),
            current_response_id=response_id,
            current_conversation_id=None,
            output_items=None,
            cancel_reason=self._session_close_cancel_reason(
                cancelled_response_id, finished_translation=unbilled_translation and not unbilled_cancellation
            ),
        )

    @staticmethod
    def _session_close_cancel_reason(
        cancelled_response_id: str | None, *, finished_translation: bool
    ) -> Literal["turn_detected", "client_cancelled"] | None:
        if finished_translation:
            return None
        return "client_cancelled" if cancelled_response_id is None else "turn_detected"

    def transform_realtime_response(
        self,
        message: str | bytes,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        realtime_response_transform_input: RealtimeResponseTransformInput,
    ) -> RealtimeResponseTypedDict:
        """
        Keep this state less - leave the state management (e.g. tracking current_output_item_id, current_response_id, current_conversation_id, current_delta_chunks) to the caller.
        """
        self._discarding_cancelled_turn = self._discarding_cancelled_turn and not self._is_translation_live_model(model)
        try:
            json_message: Final = json.loads(
                self._without_cancelled_turn_output(message) if self._discarding_cancelled_turn else message
            )
        except json.JSONDecodeError:
            if isinstance(message, bytes):
                message_str = message.decode("utf-8", errors="replace")
            else:
                message_str = str(message)
            raise ValueError(f"Invalid JSON message: {message_str}")

        verbose_logger.debug(
            "Realtime Response Transform: Gemini frame keys=%s",
            (
                sorted(json_message.keys())
                if isinstance(json_message, dict)
                else type(_DECODED_JSON.validate_python(json_message)).__name__
            ),
        )

        logging_session_id: Final = logging_obj.litellm_trace_id

        current_conversation_id = realtime_response_transform_input["current_conversation_id"]
        session_configuration_request: Final = realtime_response_transform_input["session_configuration_request"]
        server_frame: Final = as_str_mapping(json_message) or {}
        session_notices: Final = _session_notices(server_frame, self._litellm_events)
        held_response_done: Final = (
            self._held_response_done_for_new_user_turn(
                server_frame, current_conversation_id, session_configuration_request
            )
            if self._in_progress_response_id is not None
            and realtime_response_transform_input["current_response_id"] == self._in_progress_response_id
            else None
        )
        current_output_item_id = (
            None if held_response_done is not None else realtime_response_transform_input["current_output_item_id"]
        )
        current_response_id = (
            None if held_response_done is not None else realtime_response_transform_input["current_response_id"]
        )
        current_delta_chunks = realtime_response_transform_input["current_delta_chunks"]
        current_item_chunks = realtime_response_transform_input["current_item_chunks"]
        current_delta_type: ALL_DELTA_TYPES | None = realtime_response_transform_input["current_delta_type"]
        returned_message: Final[list[OpenAIRealtimeEvents]] = [] if held_response_done is None else [held_response_done]

        if current_response_id is None and self._ends_turn_without_answer(
            as_str_mapping(server_frame.get("serverContent")) or {}
        ):
            self._awaiting_response = False
        server_content: Final = json_message.get("serverContent")
        if isinstance(server_content, dict):
            # Live Avatar video flows continuously, outside any turn: a video-only model
            # turn must not open a response; the spoken turn is opened by its transcript
            _avatar_parts: Final = self._model_turn_parts(
                cast(BidiGenerateContentServerContent, server_content)  # cast-ok: a serverContent frame
            )
            if _avatar_parts and all(self._video_mime_type(part) is not None for part in _avatar_parts):
                returned_message.extend(
                    self.transform_video_delta_events(_avatar_parts, current_output_item_id, current_response_id)
                )
                del server_content["modelTurn"]
            input_tx: Final = server_content.get("inputTranscription")
            if isinstance(input_tx, dict) and input_tx.get("text"):
                transcription_usage: Final = self._consume_input_transcription_usage(
                    model, server_frame.get("usageMetadata")
                )
                returned_message.append(
                    cast(
                        OpenAIRealtimeEvents,
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "event_id": new_event_id(),
                            "transcript": input_tx["text"],
                            "item_id": f"item_{uuid.uuid4()}",
                            "content_index": 0,
                            **({} if transcription_usage is None else {"usage": transcription_usage}),
                        },
                    )
                )

            output_tx: Final = server_content.get("outputTranscription")
            if isinstance(output_tx, dict) and output_tx.get("text"):
                transcript_response_created: Final = current_response_id is not None
                if current_response_id is None:
                    current_response_id = f"resp_{uuid.uuid4()}"
                if current_output_item_id is None:
                    current_output_item_id = f"item_{uuid.uuid4()}"
                    current_conversation_id = current_conversation_id or f"conv_{uuid.uuid4()}"
                    current_delta_type = "audio"  # rebind-ok: a transcript-first response opens the audio item
                    returned_message.extend(
                        self.return_new_content_delta_events(
                            session_configuration_request=session_configuration_request,
                            response_id=current_response_id,
                            output_item_id=current_output_item_id,
                            conversation_id=current_conversation_id,
                            delta_type="audio",
                            create_response=not transcript_response_created,
                        )
                    )
                returned_message.append(
                    cast(
                        OpenAIRealtimeEvents,
                        {
                            "type": "response.output_audio_transcript.delta",
                            "event_id": f"event_{uuid.uuid4()}",
                            "transcript": output_tx["text"],
                            "item_id": current_output_item_id,
                            "content_index": 0,
                            "output_index": self._output_index,
                            "response_id": current_response_id,
                            "delta": output_tx["text"],
                        },
                    )
                )

            # Transcription-only models emit generationComplete with no prior
            # modelTurn delta; there is no started OpenAI response to close, so
            # drop it and let siblings (turnComplete, usageMetadata) process.
            if (
                current_delta_type is None or current_output_item_id in (None, self._closed_output_item_id)
            ) and "modelTurn" not in server_content:
                server_content.pop("generationComplete", None)

            # Mark transcription-only serverContent as handled so the main loop
            # skips it; sibling keys like toolCall are still processed below.
            _model_content_keys: Final = {
                "modelTurn",
                "turnComplete",
                "interrupted",
                "generationComplete",
            }
            server_content_handled = not any(k in server_content for k in _model_content_keys)
        else:
            server_content_handled = False

        tool_call_handled = False
        for key, value in list(json_message.items()):  # snapshot: handlers may mutate json_message
            # Skip sibling metadata keys (e.g. ``usageMetadata``) that can
            # accompany a primary payload like ``toolCall`` or ``serverContent``.
            # ``map_openai_event`` raises ValueError on unknown keys, which
            # would otherwise terminate the WebSocket session.
            if key not in _KNOWN_GEMINI_TOP_LEVEL_KEYS:
                continue
            # serverContent was a transcription-only payload already emitted
            # above; skip it here so map_openai_event doesn't raise on the
            # missing model-content subkeys.
            if key == "serverContent" and server_content_handled:
                continue
            # Check if this key or any nested key matches our mapping
            openai_event = self.map_openai_event(
                key=key,
                value=value,
                current_delta_type=current_delta_type,
            )

            if openai_event == OpenAIRealtimeEventTypes.SESSION_CREATED:
                transformed_message = self.transform_session_created_event(
                    model,
                    logging_session_id,
                    realtime_response_transform_input["session_configuration_request"],
                )
                returned_message.append(transformed_message)
            elif openai_event == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE:
                if not value.get("functionCalls"):
                    # Empty toolCall — mark consumed so the post-loop guard doesn't raise.
                    tool_call_handled = True
                    continue

                if current_conversation_id is None:
                    current_conversation_id = f"conv_{uuid.uuid4()}"

                session_setup: BidiGenerateContentSetup = {}
                if session_configuration_request is not None:
                    try:
                        session_setup = _parse_setup(session_configuration_request)
                    except (json.JSONDecodeError, TypeError):
                        session_setup = {}
                tool_call_generation_config = session_setup.get("generationConfig", {}) or {}
                tool_call_modalities = [
                    modality.lower()
                    for modality in cast(
                        list[str],
                        tool_call_generation_config.get("responseModalities", ["AUDIO"]),
                    )
                ]

                open_message_item_id = (
                    current_output_item_id
                    if current_output_item_id not in (None, self._closed_output_item_id)
                    and current_delta_type is not None
                    else None
                )
                if current_response_id is None:
                    self._awaiting_response = False
                    current_response_id = f"resp_{uuid.uuid4()}"
                    current_output_item_id = f"item_{uuid.uuid4()}"
                    returned_message.append(
                        {
                            "type": "response.created",
                            "event_id": f"event_{uuid.uuid4()}",
                            "response": {
                                "object": "realtime.response",
                                "id": current_response_id,
                                "status": "in_progress",
                                "status_details": None,
                                "output": [],
                                "conversation_id": current_conversation_id,
                                "modalities": tool_call_modalities,
                                "temperature": tool_call_generation_config.get("temperature"),
                                "max_output_tokens": tool_call_generation_config.get("maxOutputTokens"),
                            },
                        }
                    )

                if open_message_item_id is not None and current_delta_type is not None:
                    returned_message.extend(
                        self._close_output_item_events(
                            current_delta_chunks,
                            open_message_item_id,
                            current_response_id,
                            current_delta_type,
                            "completed",
                        )
                    )
                first_tool_output_index = self._response_output_count
                tool_call_events = self.transform_tool_call_events(
                    value,
                    response_id=current_response_id,
                    output_item_id=current_output_item_id,
                    first_output_index=first_tool_output_index,
                )
                for idx, tool_call in enumerate(tool_call_events):
                    item_id = tool_call["item_id"]
                    function_call_item: OpenAIRealtimeStreamResponseOutputItem = {
                        "id": item_id,
                        "object": "realtime.item",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tool_call["call_id"],
                        "name": tool_call["name"],
                        "arguments": tool_call["arguments"],
                    }
                    returned_message.append(
                        OpenAIRealtimeStreamResponseOutputItemAdded(
                            type="response.output_item.added",
                            event_id=f"event_{uuid.uuid4()}",
                            response_id=current_response_id,
                            output_index=first_tool_output_index + idx,
                            item={
                                **function_call_item,
                                "status": "in_progress",
                                "arguments": "",
                            },
                        )
                    )
                    # conversation.item.added is required for Pipecat 1.3.x to
                    # register the call_id into _pending_function_calls before
                    # response.function_call_arguments.done fires.
                    returned_message.append(
                        cast(
                            OpenAIRealtimeEvents,
                            {
                                "type": "conversation.item.added",
                                "event_id": f"event_{uuid.uuid4()}",
                                "previous_item_id": None,
                                "item": {
                                    **function_call_item,
                                    "status": "in_progress",
                                    "arguments": "",
                                },
                            },
                        )
                    )
                    # Gemini delivers args in one shot; emit a single delta before .done
                    # so clients that accumulate deltas get the full payload.
                    returned_message.append(
                        cast(
                            OpenAIRealtimeEvents,
                            {
                                "type": "response.function_call_arguments.delta",
                                "event_id": f"event_{uuid.uuid4()}",
                                "response_id": current_response_id,
                                "item_id": item_id,
                                "output_index": first_tool_output_index + idx,
                                "call_id": tool_call["call_id"],
                                "delta": tool_call["arguments"],
                            },
                        )
                    )
                    returned_message.append(tool_call)
                    # Fresh copy — downstream handlers may mutate the item dict.
                    returned_message.append(
                        OpenAIRealtimeOutputItemDone(
                            type="response.output_item.done",
                            event_id=f"event_{uuid.uuid4()}",
                            response_id=current_response_id,
                            output_index=first_tool_output_index + idx,
                            item={**function_call_item},
                        )
                    )

                resolved_tool_call_usage_metadata = self._consume_usage_metadata_for_response_done(json_message)
                if resolved_tool_call_usage_metadata is not None:
                    _tool_call_chat_completion_usage = VertexGeminiConfig.calculate_usage(
                        completion_response=cast(
                            BidiGenerateContentServerMessage,
                            {
                                **json_message,
                                "usageMetadata": resolved_tool_call_usage_metadata,
                            },
                        ),
                    )
                    self._bill_grounding(_tool_call_chat_completion_usage, ())
                else:
                    _tool_call_chat_completion_usage = get_empty_usage()
                tool_call_responses_api_usage = (
                    LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
                        _tool_call_chat_completion_usage,
                    )
                )
                _tool_usage_dict = tool_call_responses_api_usage.model_dump()
                self._add_pipecat_usage_detail_aliases(_tool_usage_dict)
                tool_call_done_event = OpenAIRealtimeDoneEvent(
                    type="response.done",
                    event_id=f"event_{uuid.uuid4()}",
                    response=OpenAIRealtimeResponseDoneObject(
                        id=current_response_id,
                        object="realtime.response",
                        status="completed",
                        status_details=None,
                        output=[
                            {
                                "id": te["item_id"],
                                "object": "realtime.item",
                                "type": "function_call",
                                "status": "completed",
                                "call_id": te["call_id"],
                                "name": te["name"],
                                "arguments": te["arguments"],
                            }
                            for te in tool_call_events
                        ],
                        conversation_id=current_conversation_id,
                        modalities=tool_call_modalities,
                        usage=_tool_usage_dict,
                    ),
                )
                tool_call_temperature = tool_call_generation_config.get("temperature")
                if tool_call_temperature is not None:
                    tool_call_done_event["response"]["temperature"] = tool_call_temperature
                tool_call_max_output_tokens = tool_call_generation_config.get("maxOutputTokens")
                if tool_call_max_output_tokens is not None:
                    tool_call_done_event["response"]["max_output_tokens"] = cast(int, tool_call_max_output_tokens)
                returned_message.append(tool_call_done_event)
                current_output_item_id = None
                current_response_id = None
                self._end_response()
            elif openai_event == OpenAIRealtimeEventTypes.RESPONSE_DONE:
                turn_server_content = as_str_mapping(server_frame["serverContent"]) or {}
                interrupted = "interrupted" in turn_server_content
                turn_in_progress = not interrupted and turn_server_content.get("interactionStatus") == "IN_PROGRESS"
                turn_ends_output_item = turn_in_progress or interrupted or "generationComplete" in turn_server_content
                if "turnComplete" in turn_server_content and not turn_in_progress:
                    self._hold_suspended_until_idle = False
                if interrupted:
                    self._cancelled_response_id = current_response_id
                if (
                    current_output_item_id not in (None, self._closed_output_item_id)
                    and current_delta_type is not None
                    and turn_ends_output_item
                ):
                    returned_message.extend(
                        self._close_output_item_events(
                            current_delta_chunks,
                            current_output_item_id,
                            current_response_id,
                            current_delta_type,
                            "incomplete" if interrupted else "completed",
                        )
                    )
                if interrupted and "turnComplete" not in turn_server_content:
                    if "usageMetadata" in json_message:
                        self._pending_usage_metadata = json_message["usageMetadata"]
                    server_content_handled = True
                    continue
                _has_pending_function_call = current_item_chunks and any(
                    chunk.get("item", {}).get("type") == "function_call" for chunk in current_item_chunks
                )
                # A trailing bare turnComplete after a toolCall gets no empty response.done, so
                # collect_until("response.done") clients don't stop prematurely. Like an IN_PROGRESS
                # turn, its usage is billed on the next response.done.
                turn_cancelled = current_response_id is not None and current_response_id == self._cancelled_response_id
                if self._holds_turn(turn_in_progress, turn_cancelled) or (
                    current_response_id is None and _has_pending_function_call
                ):
                    self._carried_usage_metadata = self._consume_usage_metadata_for_response_done(json_message)
                    self._in_progress_response_id = current_response_id
                    self._held_answer_started = False
                    current_output_item_id = None
                    server_content_handled = True
                    continue
                transformed_response_done_event = self.transform_response_done_event(
                    message=BidiGenerateContentServerMessage(**json_message),
                    current_response_id=current_response_id,
                    current_conversation_id=current_conversation_id,
                    session_configuration_request=session_configuration_request,
                    output_items=None,
                    cancel_reason="turn_detected" if turn_cancelled else None,
                )
                self._cancelled_response_id = None
                returned_message.append(transformed_response_done_event)
                current_output_item_id = None
                current_response_id = None
                self._end_response()
            elif (
                openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DELTA
                or openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DONE
                or openai_event == OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DELTA
                or openai_event == OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DONE
            ):
                # Use locally-updated state so prior loop iterations' ID resets are visible.
                _modality_input: RealtimeResponseTransformInput = {
                    **realtime_response_transform_input,
                    "current_output_item_id": current_output_item_id,
                    "current_response_id": current_response_id,
                    "current_conversation_id": current_conversation_id,
                    "current_delta_chunks": current_delta_chunks,
                    "current_item_chunks": current_item_chunks,
                    "current_delta_type": current_delta_type,
                    "session_configuration_request": session_configuration_request,
                }
                _returned_message = self.handle_openai_modality_event(
                    openai_event,
                    json_message,
                    _modality_input,
                    delta_type="text" if "text" in openai_event.value else "audio",
                )
                returned_message.extend(_returned_message["returned_message"])
                current_output_item_id = _returned_message["current_output_item_id"]
                current_response_id = _returned_message["current_response_id"]
                current_conversation_id = _returned_message["current_conversation_id"]
                current_delta_chunks = _returned_message["current_delta_chunks"]
                current_delta_type = _returned_message["current_delta_type"]
            else:
                raise ValueError(f"Unknown openai event: {openai_event}")
        if len(returned_message) == 0:
            unhandled_known_keys: Final = [
                key
                for key in json_message
                if key in _KNOWN_GEMINI_TOP_LEVEL_KEYS
                and not (key == "serverContent" and server_content_handled)
                and not (key == "toolCall" and tool_call_handled)
            ]
            standalone_usage_metadata: Final = as_str_mapping(server_frame.get("usageMetadata"))
            if standalone_usage_metadata is not None:
                self._pending_usage_metadata = self._next_pending_usage_metadata(model, standalone_usage_metadata)
            if not unhandled_known_keys:
                return {
                    "response": [*returned_message, *session_notices],
                    "current_output_item_id": current_output_item_id,
                    "current_response_id": current_response_id,
                    "current_delta_chunks": current_delta_chunks,
                    "current_conversation_id": current_conversation_id,
                    "current_item_chunks": current_item_chunks,
                    "current_delta_type": current_delta_type,
                    "session_configuration_request": session_configuration_request,
                }
            if isinstance(message, bytes):
                message_str = message.decode("utf-8", errors="replace")
            else:
                message_str = str(message)
            raise ValueError(f"Unknown message type: {message_str}")

        current_delta_chunks = self.update_current_delta_chunks(
            transformed_message=returned_message,
            current_delta_chunks=current_delta_chunks,
        )
        current_item_chunks = self.update_current_item_chunks(
            transformed_message=returned_message,
            current_item_chunks=current_item_chunks,
        )

        for msg in returned_message:
            event_type = msg.get("type") if isinstance(msg, dict) else "unknown"
            verbose_logger.debug("Realtime Response Transform: OpenAI event=%s", event_type)

        return {
            "response": [*returned_message, *session_notices],
            "current_output_item_id": current_output_item_id,
            "current_response_id": current_response_id,
            "current_delta_chunks": current_delta_chunks,
            "current_conversation_id": current_conversation_id,
            "current_item_chunks": current_item_chunks,
            "current_delta_type": current_delta_type,
            "session_configuration_request": session_configuration_request,
        }

    def requires_session_configuration(self) -> bool:
        # Deferred setup opt-in: litellm.gemini_live_defer_setup = True
        return not litellm.gemini_live_defer_setup

    def builds_setup_from_session_update(self) -> bool:
        return True

    def forwards_response_instructions(self) -> bool:
        return False

    def session_configuration_request(self, model: str) -> str:
        """

        ```
        {
            "model": string,
            "generationConfig": {
                "candidateCount": integer,
                "maxOutputTokens": integer,
                "temperature": number,
                "topP": number,
                "topK": integer,
                "presencePenalty": number,
                "frequencyPenalty": number,
                "responseModalities": [string],
                "speechConfig": object,
                "mediaResolution": object
            },
            "systemInstruction": string,
            "tools": [object]
        }
        ```
        """

        response_modalities: Final[list[GeminiResponseModalities]] = [self._default_response_modality(model)]
        output_audio_transcription: Final = False
        # if "audio" in model: ## UNCOMMENT THIS WHEN AUDIO IS SUPPORTED
        #     output_audio_transcription = True

        setup_config: Final[BidiGenerateContentSetup] = {
            "model": f"models/{model}",
            "generationConfig": {"responseModalities": response_modalities},
            # Return input transcript so guardrails can inspect user speech.
            "inputAudioTranscription": {},
        }
        if output_audio_transcription:
            setup_config["outputAudioTranscription"] = {}
        return json.dumps(
            {
                "setup": setup_config,
            }
        )
