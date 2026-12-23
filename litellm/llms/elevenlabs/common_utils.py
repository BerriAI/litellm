from typing import Final, Literal

from litellm.llms.base_llm.chat.transformation import BaseLLMException

_REALTIME_ENDPOINT: Final = "/v1/realtime"


class ElevenLabsException(BaseLLMException):
    pass


def normalize_model(model: str) -> str:
    return model.strip().removeprefix("elevenlabs/")


def realtime_kind(model: str) -> Literal["transcription", "dialogue"] | None:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    normalized: Final = normalize_model(model)
    if _supports_realtime_dialogue(normalized):
        return "dialogue"
    model_info: Final = lookup_model_info_for_registration(normalized, "elevenlabs")
    if isinstance(model_info, ModelInfoLookupMiss):
        return None
    return "transcription" if _REALTIME_ENDPOINT in (model_info.get("supported_endpoints") or ()) else None


def _supports_realtime_dialogue(normalized: str) -> bool:
    from litellm.litellm_core_utils import model_cost_table

    catalog: Final = model_cost_table.published()
    return any(_row_supports_realtime_dialogue(catalog.get(key)) for key in (f"elevenlabs/{normalized}", normalized))


def _row_supports_realtime_dialogue(row: object) -> bool:
    match row:
        case {"litellm_provider": "elevenlabs", "elevenlabs_supports_realtime_dialogue": True}:
            return True
        case _:
            return False


def elevenlabs_health_check_mode(model: str) -> Literal["realtime"] | None:
    return "realtime" if realtime_kind(model) == "transcription" else None
