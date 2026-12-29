from typing import Final

from litellm.rust_bridge._rust import per_second_pricing_cost_from_info
from litellm.types.utils import ModelInfoBase
from litellm.utils import cached_model_info_for_call


def has_token_or_tiered_pricing(model_info: ModelInfoBase) -> bool:
    return (
        (model_info.get("input_cost_per_token") or 0.0) > 0
        or (model_info.get("output_cost_per_token") or 0.0) > 0
        or model_info.get("tiered_pricing") is not None
    )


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


__all__ = ["has_token_or_tiered_pricing", "per_second_pricing_cost", "per_second_pricing_cost_from_info"]
