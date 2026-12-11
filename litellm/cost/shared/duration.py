from typing import Final

from litellm import verbose_logger
from litellm.types.utils import ModelInfoBase
from litellm.utils import cached_model_info_for_call

_WALL_CLOCK_PRICED_MODES: Final = frozenset({"audio_transcription", "chat", "completion", "embedding", "responses"})


def has_token_or_tiered_pricing(model_info: ModelInfoBase) -> bool:
    return (
        (model_info.get("input_cost_per_token") or 0.0) > 0
        or (model_info.get("output_cost_per_token") or 0.0) > 0
        or model_info.get("tiered_pricing") is not None
    )


def _bills_wall_clock_seconds(model_info: ModelInfoBase) -> bool:
    mode: Final = model_info.get("mode")
    return mode is None or mode in _WALL_CLOCK_PRICED_MODES


def per_second_pricing_cost(
    model: str,
    custom_llm_provider: str | None,
    response_time_ms: float | None,
    audio_seconds: float = 0.0,
    api_base: str | None = None,
    api_key: str | None = None,
) -> tuple[float, float] | None:
    try:
        model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
    except Exception:  # noqa: BLE001  # the lookup raises plain Exception for an unmapped model
        return None
    return per_second_pricing_cost_from_info(model_info, response_time_ms, audio_seconds)


def per_second_pricing_cost_from_info(
    model_info: ModelInfoBase,
    response_time_ms: float | None,
    audio_seconds: float = 0.0,
    bills_audio_seconds: bool = False,
) -> tuple[float, float] | None:
    if has_token_or_tiered_pricing(model_info) or not _bills_wall_clock_seconds(model_info):
        return None
    cost_per_second: Final = model_info.get("cost_per_second")
    input_cost_per_second: Final = model_info.get("input_cost_per_second")
    output_cost_per_second: Final = model_info.get("output_cost_per_second")
    resolved_cost_per_second: Final = (
        cost_per_second
        if cost_per_second is not None
        else input_cost_per_second
        if input_cost_per_second is not None
        else output_cost_per_second
    )
    if resolved_cost_per_second is None:
        return None

    seconds: Final = (
        audio_seconds
        if bills_audio_seconds or (audio_seconds > 0 and model_info.get("mode") == "audio_transcription")
        else (response_time_ms or 0.0) / 1000
    )
    verbose_logger.debug(
        "For model=%s - cost_per_second: %s; response time: %s",
        model_info.get("key"),
        resolved_cost_per_second,
        response_time_ms,
    )
    return resolved_cost_per_second * seconds, 0.0
