from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

import litellm
from litellm import verbose_logger
from litellm.cost.shared.rate_keys import (
    get_batch_cost_rates,
    get_cost_per_unit,
    get_modality_token_cost_key,
    get_service_tier_cost_key,
    uses_inclusive_token_thresholds,
)
from litellm.cost.shared.token_cost import calculate_cache_writing_cost
from litellm.cost.shared.token_details import get_billable_input_tokens, parse_prompt_tokens_details
from litellm.cost.shared.uplifts import (
    get_fedramp_uplift_multiplier,
    get_regional_uplift_multiplier,
    get_vertex_regional_endpoint_uplift,
)
from litellm.types.utils import ModelInfo, Usage


def _optional_batch_rate(
    model_info: ModelInfo,
    key: Literal[
        "input_cost_per_audio_token_batches",
        "cache_read_input_audio_token_cost_batches",
        "input_cost_per_image_token_batches",
        "input_cost_per_video_token_batches",
    ],
    prompt_tokens: int,
    *,
    threshold_is_inclusive: bool = False,
) -> float | None:
    context_key: Final = get_modality_token_cost_key(
        model_info, key, prompt_tokens, threshold_is_inclusive=threshold_is_inclusive
    )
    context_rate: Final = get_cost_per_unit(model_info, context_key, None)
    return model_info.get(key) if context_rate is None else context_rate


def _batch_rate(
    model_info: ModelInfo,
    key: Literal[
        "input_cost_per_audio_token_batches",
        "cache_read_input_audio_token_cost_batches",
        "input_cost_per_image_token_batches",
        "input_cost_per_video_token_batches",
    ],
    fallback: float,
    *,
    prompt_tokens: int = 0,
) -> float:
    rate: Final = _optional_batch_rate(model_info, key, prompt_tokens)
    return fallback if rate is None else rate


def _batch_or_half(batch_rate: float | None, standard_rate: float | None, default: float = 0.0) -> float:
    if batch_rate is not None:
        return batch_rate
    if standard_rate is not None:
        return standard_rate / 2
    return default


def _completion_image_tokens(usage: Usage) -> int:
    details: Final = usage.completion_tokens_details
    image_tokens: Final = (details.image_tokens or 0) if details is not None else 0
    return min(image_tokens, usage.completion_tokens)


def batch_cost_calculator(
    usage: Usage,
    model: str,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    data_residency: str | None = None,
    *,
    vertex_location: str | None = None,
) -> tuple[float, float]:
    """
    Calculate the cost of a batch job.

    Args:
        model_info: Optional deployment-level model info containing custom
            batch pricing (e.g. input_cost_per_token_batches). When provided,
            skips the global litellm.get_model_info() lookup so that
            deployment-specific pricing is used.
    """

    _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)

    verbose_logger.debug(
        "Calculating batch cost per token. model=%s, custom_llm_provider=%s",
        model,
        custom_llm_provider,
    )

    if model_info is None:
        try:
            model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        except Exception:
            model_info = None
    elif not any(
        model_info.get(k) is not None
        for k in (
            "input_cost_per_token_batches",
            "input_cost_per_token",
            "output_cost_per_token_batches",
            "output_cost_per_token",
        )
    ):
        deployment_info: Final = model_info
        try:
            global_info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
            if global_info:
                model_info = {
                    **global_info,
                    **{key: value for key, value in deployment_info.items() if value is not None},
                }
        except Exception:
            pass

    if not model_info:
        return 0.0, 0.0

    batch_rates: Final = get_batch_cost_rates(model_info, usage, custom_llm_provider)
    threshold_is_inclusive: Final = uses_inclusive_token_thresholds(custom_llm_provider)
    input_cost_per_token: Final = model_info.get("input_cost_per_token")
    output_cost_per_token: Final = model_info.get("output_cost_per_token")
    total_prompt_cost = 0.0
    total_completion_cost = 0.0
    if batch_rates.input is not None:
        total_prompt_cost = _batch_prompt_cost(
            usage,
            model_info,
            batch_rates.input,
            batch_rates.cache_read,
            batch_rates.cache_read_image,
            batch_rates.cache_creation,
            _with_half_standard_one_hour_rate(
                model_info, usage, batch_rates.cache_creation_rates_by_ttl, threshold_is_inclusive
            ),
            threshold_is_inclusive=threshold_is_inclusive,
        )
    elif input_cost_per_token is not None:
        total_prompt_cost = _half_price_prompt_cost(
            usage,
            model_info,
            input_cost_per_token,
            batch_rates.cache_read_image,
            _with_half_standard_one_hour_rate(model_info, usage, MappingProxyType({}), threshold_is_inclusive),
        )
    text_rate: Final = _batch_or_half(batch_rates.output, output_cost_per_token)
    image_rate: Final = _batch_or_half(
        model_info.get("output_cost_per_image_token_batches"),
        model_info.get("output_cost_per_image_token"),
        default=text_rate,
    )
    image_tokens: Final = _completion_image_tokens(usage)
    text_tokens: Final = usage.completion_tokens - image_tokens
    total_completion_cost = text_tokens * text_rate + image_tokens * image_rate

    uplift: Final = get_regional_uplift_multiplier(model_info, data_residency) * get_fedramp_uplift_multiplier(
        model_info, data_residency
    )
    if uplift != 1.0:
        total_prompt_cost *= uplift
        total_completion_cost *= uplift

    vertex_uplift: Final = get_vertex_regional_endpoint_uplift(model_info, vertex_location)
    return total_prompt_cost * vertex_uplift, total_completion_cost * vertex_uplift


def _standard_rate(
    model_info: ModelInfo, key: str, prompt_tokens: int, *, threshold_is_inclusive: bool = False
) -> float | None:
    cost_key: Final = get_modality_token_cost_key(
        model_info, key, prompt_tokens, threshold_is_inclusive=threshold_is_inclusive
    )
    return get_cost_per_unit(model_info, cost_key, None)


def _cached_modality_rate(
    model_info: ModelInfo,
    standard_key: Literal["cache_read_input_audio_token_cost", "cache_read_input_image_token_cost"],
    batch_modality_rate: float | None,
    batch_cache_read_rate: float | None,
    cache_read_rate: float | None,
    prompt_tokens: int,
) -> float | None:
    if batch_modality_rate is not None:
        return batch_modality_rate
    if batch_cache_read_rate is not None:
        return batch_cache_read_rate
    standard_modality_rate: Final = _standard_rate(model_info, standard_key, prompt_tokens)
    return cache_read_rate if standard_modality_rate is None else standard_modality_rate


def _with_half_standard_one_hour_rate(
    model_info: ModelInfo, usage: Usage, batch_rates_by_ttl: Mapping[str, float], threshold_is_inclusive: bool
) -> Mapping[str, float]:
    """Without a batch 1h write price, 1h batch writes bill at half the standard 1h price, as other batch rates do.

    A model that publishes no standard 1h price keeps its batch write rate for those tokens.
    """
    if "1hr" in batch_rates_by_ttl:
        return batch_rates_by_ttl
    one_hour_rate: Final = _standard_rate(
        model_info,
        "cache_creation_input_token_cost_above_1hr",
        usage.prompt_tokens,
        threshold_is_inclusive=threshold_is_inclusive,
    )
    if one_hour_rate is None:
        return batch_rates_by_ttl
    return MappingProxyType({**batch_rates_by_ttl, "1hr": one_hour_rate / 2})


def _half_price_prompt_cost(
    usage: Usage,
    model_info: ModelInfo,
    input_cost_per_token: float,
    batch_cache_read_image_rate: float | None,
    cache_creation_rates_by_ttl: Mapping[str, float],
) -> float:
    details: Final = parse_prompt_tokens_details(usage)
    cache_creation_tokens: Final = details["cache_creation_tokens"]
    base_input_tokens: Final = get_billable_input_tokens(usage) - cache_creation_tokens
    cache_read_cost_key: Final = get_service_tier_cost_key("cache_read_input_token_cost", None)
    half_cache_read_rate: Final = (get_cost_per_unit(model_info, cache_read_cost_key, 0.0) or 0.0) / 2
    cached_audio_rate: Final = _batch_or_half(
        _optional_batch_rate(model_info, "cache_read_input_audio_token_cost_batches", usage.prompt_tokens),
        _standard_rate(model_info, "cache_read_input_audio_token_cost", usage.prompt_tokens),
        default=half_cache_read_rate,
    )
    cached_image_rate: Final = _batch_or_half(
        batch_cache_read_image_rate,
        _standard_rate(model_info, "cache_read_input_image_token_cost", usage.prompt_tokens),
        default=half_cache_read_rate,
    )
    cached_audio_tokens: Final = details["cache_hit_audio_tokens"]
    cached_image_tokens: Final = details["cached_image_tokens"]
    cached_text_tokens: Final = max(details["cache_hit_tokens"] - cached_audio_tokens - cached_image_tokens, 0)
    configured_cache_creation_cost: Final = model_info.get("cache_creation_input_token_cost")
    cache_creation_cost: Final = (
        input_cost_per_token if configured_cache_creation_cost is None else configured_cache_creation_cost
    )
    return (
        base_input_tokens * input_cost_per_token / 2
        + cached_text_tokens * half_cache_read_rate
        + cached_audio_tokens * cached_audio_rate
        + cached_image_tokens * cached_image_rate
        + calculate_cache_writing_cost(
            cache_creation_tokens,
            details["cache_creation_token_details"],
            cache_creation_cost / 2,
            cache_creation_rates_by_ttl,
        )
    )


def _batch_prompt_cost(
    usage: Usage,
    model_info: ModelInfo,
    input_rate: float,
    batch_cache_read_rate: float | None,
    batch_cache_read_image_rate: float | None,
    cache_creation_rate: float | None,
    cache_creation_rates_by_ttl: Mapping[str, float],
    *,
    threshold_is_inclusive: bool = False,
) -> float:
    details: Final = parse_prompt_tokens_details(usage)
    cache_read_rate: Final = (
        _standard_rate(model_info, "cache_read_input_token_cost", usage.prompt_tokens)
        if batch_cache_read_rate is None
        else batch_cache_read_rate
    )
    cached_audio_rate: Final = _cached_modality_rate(
        model_info,
        "cache_read_input_audio_token_cost",
        _optional_batch_rate(model_info, "cache_read_input_audio_token_cost_batches", usage.prompt_tokens),
        batch_cache_read_rate,
        cache_read_rate,
        usage.prompt_tokens,
    )
    cached_image_rate: Final = _cached_modality_rate(
        model_info,
        "cache_read_input_image_token_cost",
        batch_cache_read_image_rate,
        batch_cache_read_rate,
        cache_read_rate,
        usage.prompt_tokens,
    )
    cached_audio_tokens: Final = details["cache_hit_audio_tokens"] if cached_audio_rate is not None else 0
    cached_image_tokens: Final = details["cached_image_tokens"] if cached_image_rate is not None else 0
    cached_text_tokens: Final = (
        max(details["cache_hit_tokens"] - details["cache_hit_audio_tokens"] - details["cached_image_tokens"], 0)
        if cache_read_rate is not None
        else 0
    )
    cached_tokens: Final = cached_text_tokens + cached_audio_tokens + cached_image_tokens
    bills_cache_writes: Final = cache_creation_rate is not None or bool(cache_creation_rates_by_ttl)
    written_tokens: Final = details["cache_creation_tokens"] if bills_cache_writes else 0
    audio_tokens, image_tokens, video_tokens = (
        details["audio_tokens"],
        details["image_tokens"],
        details["video_tokens"],
    )
    text_tokens: Final = max(
        (usage.prompt_tokens or 0) - audio_tokens - image_tokens - video_tokens - cached_tokens - written_tokens, 0
    )
    audio_batch_rate: Final = _optional_batch_rate(
        model_info, "input_cost_per_audio_token_batches", usage.prompt_tokens
    )
    return (
        text_tokens * input_rate
        + audio_tokens
        * _batch_or_half(
            _optional_batch_rate(
                model_info,
                "input_cost_per_audio_token_batches",
                usage.prompt_tokens,
                threshold_is_inclusive=threshold_is_inclusive,
            )
            if audio_batch_rate is None and threshold_is_inclusive
            else audio_batch_rate,
            _standard_rate(
                model_info,
                "input_cost_per_audio_token",
                usage.prompt_tokens,
                threshold_is_inclusive=threshold_is_inclusive,
            ),
            default=input_rate,
        )
        + image_tokens * _batch_rate(model_info, "input_cost_per_image_token_batches", input_rate)
        + video_tokens * _batch_rate(model_info, "input_cost_per_video_token_batches", input_rate)
        + cached_text_tokens * (cache_read_rate or 0.0)
        + cached_audio_tokens * (cached_audio_rate or 0.0)
        + cached_image_tokens * (cached_image_rate or 0.0)
        + (
            calculate_cache_writing_cost(
                written_tokens,
                details["cache_creation_token_details"],
                input_rate if cache_creation_rate is None else cache_creation_rate,
                cache_creation_rates_by_ttl,
            )
            if bills_cache_writes
            else 0.0
        )
    )
