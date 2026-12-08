from collections.abc import Mapping
from typing import Final, Literal

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.chat.transformation import BaseLLMException

_REALTIME_ENDPOINT: Final = "/v1/realtime"


class ElevenLabsException(BaseLLMException):
    pass


def enable_logging_query(value: object, extra_body: object) -> Mapping[str, str]:
    extras: Final = as_str_mapping(extra_body) or {}
    enabled: Final = extras.get("enable_logging") if value is None else value
    if enabled is None:
        return {}
    if not isinstance(enabled, bool):
        raise ElevenLabsException(status_code=400, message="ElevenLabs enable_logging must be a boolean")
    return {"enable_logging": "true" if enabled else "false"}


def normalize_model(model: str) -> str:
    return model.strip().removeprefix("elevenlabs/")


def supports_realtime(model: str) -> bool:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    model_info: Final = lookup_model_info_for_registration(normalize_model(model), "elevenlabs")
    if isinstance(model_info, ModelInfoLookupMiss):
        return False
    return _REALTIME_ENDPOINT in (model_info.get("supported_endpoints") or ())


def elevenlabs_health_check_mode(model: str) -> Literal["realtime"] | None:
    return "realtime" if supports_realtime(model) else None
