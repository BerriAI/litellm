from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info

_VIDEO_CLIP_PRICES: Final = TypeAdapter(Mapping[str, Mapping[str, float]])


def video_clip_cost(model_info: Mapping[str, object], duration: object, resolution: object) -> float | None:
    if not isinstance(resolution, str):
        return None
    try:
        prices: Final = _VIDEO_CLIP_PRICES.validate_python(model_info.get("output_cost_per_video_clip"))
    except ValidationError:
        return None
    if isinstance(duration, bool) or not isinstance(duration, (str, int, float)):
        return None
    try:
        duration_seconds: Final = float(duration)
        if duration_seconds <= 0:
            return None
        requested_key: Final = f"{round(duration_seconds)}s"
    except (ValueError, OverflowError):
        return None
    return prices.get(requested_key, {}).get(resolution.strip().lower())


def video_generation_cost(
    model: str,
    duration_seconds: float,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    video_resolution: str | None = None,
) -> float:
    """
    Calculates the cost for video generation based on duration in seconds.

    Input:
        - model: str, the model name without provider prefix
        - duration_seconds: float, the duration of the generated video in seconds
        - custom_llm_provider: str, the custom llm provider
        - model_info: Optional[dict], deployment-level model info containing
            custom video pricing. When provided, skips the global
            get_model_info() lookup so that deployment-specific pricing is used.
        - video_resolution: Optional resolution label from usage (e.g. ``720p``, ``1080p``).

    Returns:
        float - total_cost_in_usd
    """
    from litellm.cost.video.calculator import row_video_cost

    return row_video_cost(
        model,
        custom_llm_provider or "openai",
        model_info
        if model_info is not None
        else get_model_info(model=model, custom_llm_provider=custom_llm_provider or "openai"),
        duration_seconds,
        video_resolution,
    )
