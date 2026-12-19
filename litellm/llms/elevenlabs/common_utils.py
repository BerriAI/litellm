from typing import Final, Literal

from litellm.llms.base_llm.chat.transformation import BaseLLMException

_REALTIME_ENDPOINT: Final = "/v1/realtime"
_DIALOGUE_MODELS: Final = frozenset({"eleven_v4_turbo"})


class ElevenLabsException(BaseLLMException):
    pass


def normalize_model(model: str) -> str:
    return model.strip().removeprefix("elevenlabs/")


def realtime_kind(model: str) -> Literal["transcription", "dialogue"] | None:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    normalized: Final = normalize_model(model)
    if normalized in _DIALOGUE_MODELS:
        return "dialogue"
    model_info: Final = lookup_model_info_for_registration(normalized, "elevenlabs")
    if isinstance(model_info, ModelInfoLookupMiss):
        return None
    return "transcription" if _REALTIME_ENDPOINT in (model_info.get("supported_endpoints") or ()) else None


def supports_realtime(model: str) -> bool:
    return realtime_kind(model) is not None


def elevenlabs_health_check_mode(model: str) -> Literal["realtime"] | None:
    return "realtime" if realtime_kind(model) == "transcription" else None
