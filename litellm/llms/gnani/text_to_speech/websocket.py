import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from websockets.exceptions import InvalidStatus

from litellm.litellm_core_utils.audio_utils.transcription_streaming import litellm_exception_mapper
from litellm.litellm_core_utils.core_helpers import loads_json_object
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.gnani.common_utils import gnani_api_base
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    WebSocketClientFrameAnswer,
    WebSocketSessionUsage,
)
from litellm.types.utils import LlmProviders

_WEBSOCKET_SCHEMES: Final = MappingProxyType({"https": "wss", "http": "ws"})
_TTS_STREAM_PATH: Final = "api/v1/tts"
_UNREACHABLE_UPSTREAM_STATUS: Final = 500
_NOT_A_JSON_OBJECT_ANSWER: Final = WebSocketClientFrameAnswer(
    json.dumps({"type": "error", "message": "Invalid JSON format: send each message as a JSON object"})
)
GNANI_TTS_BINARY_FRAME_ANSWER: Final = WebSocketClientFrameAnswer(
    json.dumps({"type": "error", "message": "Binary messages are not supported: send each message as JSON text"})
)
_MAX_TEXT_CHARACTERS: Final = 2048
_TEXT_TOO_LONG_ANSWER: Final = WebSocketClientFrameAnswer(
    json.dumps(
        {"type": "error", "message": f"Text is too long: send at most {_MAX_TEXT_CHARACTERS} characters per message"}
    )
)


def gnani_tts_websocket_target(api_base: str | None) -> str:
    stream_url: Final = urlsplit(join_api_base(gnani_api_base(api_base), _TTS_STREAM_PATH))
    return urlunsplit(stream_url._replace(scheme=_WEBSOCKET_SCHEMES.get(stream_url.scheme, stream_url.scheme)))


def gnani_tts_connect_failure(provider_model: str, error: Exception) -> Exception:
    return litellm_exception_mapper({"model": provider_model, "custom_llm_provider": LlmProviders.GNANI.value})(
        BaseLLMException(
            status_code=error.response.status_code
            if isinstance(error, InvalidStatus)
            else _UNREACHABLE_UPSTREAM_STATUS,
            message=f"Gnani TTS WebSocket did not connect: {error}",
        )
    )


def logs_gnani_tts_frame(frame: Mapping[str, object]) -> bool:
    return frame.get("type") != "audio"


def pin_tts_frame_model(model: str, client_text: str) -> str | WebSocketClientFrameAnswer:
    match loads_json_object(client_text):
        case None:
            return _NOT_A_JSON_OBJECT_ANSWER
        case {"text": str() as text} if len(text) > _MAX_TEXT_CHARACTERS:
            return _TEXT_TOO_LONG_ANSWER
        case message:
            return json.dumps({**message, "model": model})


@dataclass(frozen=True, slots=True)
class GnaniSpeechMeter:
    model: str
    character_rate: float

    def measure(self, client_text: str) -> int:
        match loads_json_object(client_text):
            case {"text": str() as text}:
                return len(text)
            case _:
                return 0

    def price(self, total: int) -> WebSocketSessionUsage:
        return WebSocketSessionUsage(
            model=self.model, custom_llm_provider=LlmProviders.GNANI.value, response_cost=total * self.character_rate
        )
