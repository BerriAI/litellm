from collections.abc import Mapping
from typing import Final, Literal

import litellm
from litellm import verbose_logger
from litellm.cost.shared.batch_rates import own_batch_rates, with_batch_rates
from litellm.cost.shared.rate_keys import (
    get_batch_cost_rates,
    get_cost_per_unit,
    get_modality_token_cost_key,
    uses_inclusive_token_thresholds,
)
from litellm.cost.shared.rust_routes import rust_token_kind_cost
from litellm.cost.shared.token_cost import calculate_cache_writing_cost
from litellm.cost.shared.token_details import parse_prompt_tokens_details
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

    rust_cost: Final = (
        rust_token_kind_cost("batch_line", model, custom_llm_provider, usage)
        if model_info is None and data_residency is None and vertex_location is None and custom_llm_provider
        else None
    )
    if rust_cost is not None:
        return rust_cost

    if model_info is None:
        try:
            model_info = litellm.utils.get_model_info_for_call(model, custom_llm_provider, None, None)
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
            global_info: Final = litellm.utils.get_model_info_for_call(model, custom_llm_provider, None, None)
            if global_info:
                model_info = {
                    **global_info,
                    **{field: rate.rate for field, rate in own_batch_rates(deployment_info, global_info).items()},
                    **{key: value for key, value in deployment_info.items() if value is not None},
                }
        except Exception:
            pass

    if not model_info:
        return 0.0, 0.0

    priced: Final = with_batch_rates(
        model_info,
        input_rate_is_set=get_batch_cost_rates(model_info, usage, custom_llm_provider).input is not None,
    )
    batch_rates: Final = get_batch_cost_rates(priced, usage, custom_llm_provider)
    total_prompt_cost: Final = (
        _batch_prompt_cost(
            usage,
            model_info,
            priced,
            batch_rates.input,
            batch_rates.cache_read,
            batch_rates.cache_read_image,
            batch_rates.cache_creation,
            batch_rates.cache_creation_rates_by_ttl,
            threshold_is_inclusive=uses_inclusive_token_thresholds(custom_llm_provider),
        )
        if batch_rates.input is not None
        else 0.0
    )
    text_rate: Final = batch_rates.output or 0.0
    image_rate: Final = priced.get("output_cost_per_image_token_batches")
    image_tokens: Final = _completion_image_tokens(usage)
    text_tokens: Final = usage.completion_tokens - image_tokens
    total_completion_cost: Final = text_tokens * text_rate + image_tokens * (
        text_rate if image_rate is None else image_rate
    )

    uplift: Final = get_regional_uplift_multiplier(model_info, data_residency) * get_fedramp_uplift_multiplier(
        model_info, data_residency
    )
    vertex_uplift: Final = get_vertex_regional_endpoint_uplift(model_info, vertex_location)
    return total_prompt_cost * uplift * vertex_uplift, total_completion_cost * uplift * vertex_uplift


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


def _batch_prompt_cost(
    usage: Usage,
    row: ModelInfo,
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
    set_audio_rate: Final = _optional_batch_rate(row, "input_cost_per_audio_token_batches", usage.prompt_tokens)
    audio_rate: Final = (
        _optional_batch_rate(
            model_info,
            "input_cost_per_audio_token_batches",
            usage.prompt_tokens,
            threshold_is_inclusive=threshold_is_inclusive,
        )
        if set_audio_rate is None
        else set_audio_rate
    )
    return (
        text_tokens * input_rate
        + audio_tokens * (input_rate if audio_rate is None else audio_rate)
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
