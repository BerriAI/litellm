from typing import Final, Literal

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.chat.transformation import BaseLLMException

_REALTIME_ENDPOINT: Final = "/v1/realtime"


class ElevenLabsException(BaseLLMException):
    pass


def normalize_model(model: str) -> str:
    return model.strip().removeprefix("elevenlabs/")


def realtime_kind(model: str) -> Literal["transcription", "dialogue"] | None:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    normalized: Final = normalize_model(model)
    if _cost_map_flag(normalized, "elevenlabs_supports_realtime_dialogue"):
        return "dialogue"
    model_info: Final = lookup_model_info_for_registration(normalized, "elevenlabs")
    if isinstance(model_info, ModelInfoLookupMiss):
        return None
    return "transcription" if _REALTIME_ENDPOINT in (model_info.get("supported_endpoints") or ()) else None


def supports_sound_generation(model: str) -> bool:
    return _cost_map_flag(normalize_model(model), "elevenlabs_supports_sound_generation")


def _cost_map_flag(
    normalized: str,
    flag: Literal["elevenlabs_supports_realtime_dialogue", "elevenlabs_supports_sound_generation"],
) -> bool:
    from litellm.litellm_core_utils import model_cost_table

    catalog: Final = model_cost_table.published()
    rows: Final = (as_str_mapping(catalog.get(key)) or {} for key in (f"elevenlabs/{normalized}", normalized))
    return any(row.get("litellm_provider") == "elevenlabs" and row.get(flag) is True for row in rows)


def elevenlabs_health_check_mode(model: str) -> Literal["realtime"] | None:
    return "realtime" if realtime_kind(model) == "transcription" else None
