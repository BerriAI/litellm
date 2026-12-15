import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionUsage
from litellm.types.utils import LlmProviders
from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

GRADIUM_TTS_ENDPOINT_PATH: Final = "/api/speech/tts"
GRADIUM_TTS_DEFAULT_MODEL: Final = "default"
GRADIUM_TTS_BINARY_FRAME_REFUSAL: Final = "Gradium TTS frames are JSON text, so the proxy refuses binary frames"
GRADIUM_TTS_MODEL_REFUSAL: Final = (
    "This connection is authorized for the Gradium model '{model}': name another one with ?model= when connecting"
)
_WEBSOCKET_SCHEMES: Final = MappingProxyType({"https": "wss", "http": "ws"})
_DECODED_JSON: Final = TypeAdapter(object)


class GradiumException(BaseLLMException):
    pass


def gradium_tts_url(api_base: str) -> str:
    return f"{api_base.rstrip('/').removesuffix('/api')}{GRADIUM_TTS_ENDPOINT_PATH}"


def gradium_tts_websocket_target(api_base: str) -> str:
    url: Final = httpx.URL(gradium_tts_url(api_base))
    return str(url.copy_with(scheme=_WEBSOCKET_SCHEMES.get(url.scheme, url.scheme)))


def gradium_tts_requested_model(query_string: str) -> str:
    return httpx.QueryParams(query_string).get("model") or GRADIUM_TTS_DEFAULT_MODEL


def gradium_tts_registry_key(model: str) -> str:
    return f"{LlmProviders.GRADIUM.value}/{model}"


def gradium_tts_character_rate(model: str) -> float | None:
    """Only an exact registry hit counts, so a model is never billed at a neighbouring row's rate"""
    registry_key: Final = gradium_tts_registry_key(model)
    model_info: Final = lookup_model_info_for_registration(registry_key, LlmProviders.GRADIUM.value)
    if isinstance(model_info, ModelInfoLookupMiss) or model_info["key"] != registry_key:
        return None
    return model_info.get("input_cost_per_character")


def gradium_tts_logs_upstream_frame(frame: Mapping[str, object]) -> bool:
    """Gradium sends audio as base64 inside JSON frames, which would otherwise pile up in memory and in the logging
    payload for as long as the socket stays open"""
    return frame.get("type") != "audio"


@dataclass(frozen=True, slots=True)
class _FrameFields:
    """Every top-level key of a client frame, repeats included, so a repeated key cannot show the proxy one value and
    Gradium another"""

    pairs: tuple[tuple[str, object], ...]

    def values(self, key: str) -> tuple[object, ...]:
        return tuple(value for name, value in self.pairs if name == key)


def _frame_fields_of(pairs: Sequence[tuple[str, object]]) -> _FrameFields:
    return _FrameFields(pairs=tuple(pairs))


def _frame_fields(client_text: str) -> _FrameFields | None:
    try:
        decoded: Final = _DECODED_JSON.validate_python(json.loads(client_text, object_pairs_hook=_frame_fields_of))
    except (ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, _FrameFields) else None


@dataclass(frozen=True, slots=True)
class GradiumTTSSession:
    """Holds the model and the rate checked when the socket opened, so neither a setup frame nor a cost-map reload
    mid-session can change what the key was authorized for and is billed at"""

    model: str
    character_rate: float

    def refusal(self, client_frame: str | bytes) -> str | None:
        if isinstance(client_frame, bytes):
            return GRADIUM_TTS_BINARY_FRAME_REFUSAL
        fields: Final = _frame_fields(client_frame)
        if fields is None or "setup" not in fields.values("type"):
            return None
        named: Final = fields.values("model_name") or (GRADIUM_TTS_DEFAULT_MODEL,)
        if all(name == self.model for name in named):
            return None
        return GRADIUM_TTS_MODEL_REFUSAL.format(model=self.model)

    def measure(self, client_text: str) -> int:
        """Counts a text message as it is sent, since Gradium starts speaking before the stream ends. Never raises,
        so a malformed frame can't end the session"""
        fields: Final = _frame_fields(client_text)
        if fields is None or "text" not in fields.values("type"):
            return 0
        return sum(len(text) for text in fields.values("text") if isinstance(text, str))

    def price(self, total: int) -> WebSocketSessionUsage:
        return WebSocketSessionUsage(
            model=self.model,
            custom_llm_provider=LlmProviders.GRADIUM.value,
            response_cost=total * self.character_rate,
        )
