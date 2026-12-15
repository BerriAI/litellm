from typing import Final, Literal

from litellm.llms.base_llm.chat.transformation import BaseLLMException

_REALTIME_ENDPOINT: Final = "/v1/realtime"


class ElevenLabsException(BaseLLMException):
    pass


def normalize_model(model: str) -> str:
    return model.strip().removeprefix("elevenlabs/")


def realtime_kind(model: str) -> Literal["transcription", "dialogue"] | None:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    model_info: Final = lookup_model_info_for_registration(normalize_model(model), "elevenlabs")
    if isinstance(model_info, ModelInfoLookupMiss):
        return None
    endpoints: Final = model_info.get("supported_endpoints") or ()
    if _REALTIME_ENDPOINT not in endpoints:
        return None
    return "dialogue" if "audio" in (model_info.get("supported_output_modalities") or ()) else "transcription"


def supports_realtime(model: str) -> bool:
    return realtime_kind(model) is not None


def elevenlabs_health_check_mode(model: str) -> Literal["realtime"] | None:
    return "realtime" if realtime_kind(model) == "transcription" else None
