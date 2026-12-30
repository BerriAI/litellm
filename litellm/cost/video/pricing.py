from collections.abc import Mapping
from typing import Final, SupportsFloat, SupportsIndex

from pydantic import TypeAdapter, ValidationError
from typing_extensions import Buffer

from litellm._logging import verbose_logger
from litellm.types.utils import ModelInfo
from litellm.utils import get_model_info


def _video_resolution_to_cost_field_suffix(resolution: str) -> str | None:
    """Map usage resolution to a safe suffix for ``output_cost_per_second_<suffix>`` keys."""
    r: Final = resolution.strip().lower()
    if not r:
        return None
    safe: Final = "".join(c for c in r if c.isalnum() or c == "_")
    if not safe or len(safe) > 24:
        return None
    return safe


def _native_float(value: object) -> float:
    if isinstance(value, (str, Buffer, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


_FIELDS: Final = TypeAdapter(Mapping[str, object])
_VIDEO_RATES: Final = TypeAdapter(Mapping[str, float])

_VIDEO_INPUT_RATES_FIELD: Final = "video_input_rates"
_VIDEO_OUTPUT_TOKEN_RATES_FIELD: Final = "video_output_cost_per_million_tokens"
_VIDEO_INPUT_TOKEN_RATES_FIELD: Final = "video_input_cost_per_million_tokens"


def _tier_rates(model_info: Mapping[str, object], field: str) -> Mapping[str, float]:
    """A provider's per-tier rates, keyed by the same resolution suffix as ``output_cost_per_second_<suffix>``."""
    try:
        provider_specific: Final = _FIELDS.validate_python(model_info.get("provider_specific_entry"))
        rates: Final = provider_specific.get(field)
        return _VIDEO_RATES.validate_python(rates) if rates is not None else {}
    except ValidationError:
        return {}


def _video_input_rates(model_info: Mapping[str, object]) -> Mapping[str, float]:
    """The per-second rates a provider charges when the task carries a video input, which Ark bills at a lower
    per-token price than the same output without one."""
    return _tier_rates(model_info, _VIDEO_INPUT_RATES_FIELD)


def video_cost_per_million_tokens(
    model_info: Mapping[str, object], video_resolution: str | None, has_video_input: bool = False
) -> float | None:
    """
    The tier's token price in USD per million tokens, which is what a provider that bills a video by its tokens
    charges, rather than the per-second rate derived from it.

    A task that carries a video input bills at the provider's lower per-token price, which the model lists as
    ``provider_specific_entry.video_input_cost_per_million_tokens``. None means the model does not price its
    video by tokens at all, which is every provider that bills per second or per clip.
    """
    suffix: Final = _video_resolution_to_cost_field_suffix((video_resolution or "").strip().lower())
    if suffix is None:
        return None
    field: Final = _VIDEO_INPUT_TOKEN_RATES_FIELD if has_video_input else _VIDEO_OUTPUT_TOKEN_RATES_FIELD
    return _tier_rates(model_info, field).get(suffix)


def video_output_cost_per_second(
    model_info: Mapping[str, object],
    video_resolution: str | None,
    has_video_input: bool = False,
) -> float | None:
    """
    Per-second video output rate from model_info.

    If ``video_resolution`` is set (e.g. ``1080p``, ``720p``, ``4k``), looks up
    ``output_cost_per_second_<resolution>`` first (e.g. ``output_cost_per_second_1080p``),
    then falls back to ``output_cost_per_second``.

    A task that carries a video input is billed at the provider's lower per-token rate, which a model lists as
    ``provider_specific_entry.video_input_rates`` keyed by the same resolution suffix.
    """
    r: Final = (video_resolution or "").strip().lower()
    if r:
        suffix: Final = _video_resolution_to_cost_field_suffix(r)
        if suffix is not None:
            if has_video_input:
                video_input_rate: Final = _video_input_rates(model_info).get(suffix)
                if video_input_rate is not None:
                    return video_input_rate
            tier_key: Final = f"output_cost_per_second_{suffix}"
            tier_rate: Final = model_info.get(tier_key)
            if tier_rate is not None:
                return _native_float(tier_rate)
    out: Final = model_info.get("output_cost_per_second")
    if out is not None:
        return _native_float(out)
    return None


_video_output_cost_per_second = video_output_cost_per_second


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
    has_video_input: bool = False,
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
        - has_video_input: Whether the task carried a video input, which some providers bill at a lower per-token rate.

    Returns:
        float - total_cost_in_usd
    """
    ## GET MODEL INFO
    if model_info is None:
        model_info = get_model_info(model=model, custom_llm_provider=custom_llm_provider or "openai")

    clip_cost: Final = video_clip_cost(model_info, duration_seconds, video_resolution)
    if clip_cost is not None:
        return clip_cost

    video_cost: Final = model_info.get("output_cost_per_video")
    if video_cost is not None:
        return video_cost

    # Check for video-specific cost per second
    video_cost_per_second: Final = model_info.get("output_cost_per_video_per_second")
    if video_cost_per_second is not None:
        verbose_logger.debug(
            "For model=%s - output_cost_per_video_per_second: %s; duration: %s",
            model,
            video_cost_per_second,
            duration_seconds,
        )
        return video_cost_per_second * duration_seconds

    output_cost_per_second: Final = video_output_cost_per_second(
        model_info, video_resolution, has_video_input=has_video_input
    )
    if output_cost_per_second is not None:
        verbose_logger.debug(
            "For model=%s - output_cost_per_second: %s; duration: %s", model, output_cost_per_second, duration_seconds
        )
        return output_cost_per_second * duration_seconds

    # If no cost information found, return 0
    verbose_logger.warning(
        "No cost information found for video model %s. Please add pricing to model_prices_and_context_window.json",
        model,
    )
    return 0.0
