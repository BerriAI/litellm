from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final

import litellm
from litellm._logging import verbose_logger
from litellm.cost.shared.billed_usage import billed_cache_read_rate, billed_quantities, call_context, prices_for
from litellm.cost.shared.token_details import (
    cache_token_counts,
    parse_prompt_tokens_details,
    reasoning_token_count,
    whole_token_count,
)
from litellm.cost.shared.uplifts import get_provider_specific_geo_multiplier, get_provider_specific_speed_multiplier
from litellm.rust_bridge._rust import RustQuote
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CostPerToken,
    ModelInfo,
    Usage,
)
from litellm.utils import get_model_info, get_model_info_for_call


def generic_cost_per_character(
    model: str,
    custom_llm_provider: str,
    prompt_characters: float,
    completion_characters: float,
    custom_prompt_cost: float | None,
    custom_completion_cost: float | None,
) -> tuple[float | None, float | None]:
    """
    Calculates cost per character for aspeech/speech calls.

    Calculates the cost per character for a given model, input messages, and response object.

    Input:
        - model: str, the model name without provider prefix
        - custom_llm_provider: str, "vertex_ai-*"
        - prompt_characters: float, the number of input characters
        - completion_characters: float, the number of output characters

    Returns:
        Tuple[Optional[float], Optional[float]] - prompt_cost_in_usd, completion_cost_in_usd.
        - returns None if not able to calculate cost.

    Raises:
        Exception if 'input_cost_per_character' or 'output_cost_per_character' is missing from model_info
    """
    ## GET MODEL INFO
    model_info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)

    ## CALCULATE INPUT COST
    try:
        if custom_prompt_cost is None:
            if not ("input_cost_per_character" in model_info and model_info["input_cost_per_character"] is not None):
                raise ValueError(
                    f"model info for model={model} does not have 'input_cost_per_character'-pricing\nmodel_info={model_info}"
                )
            custom_prompt_cost = model_info["input_cost_per_character"]

        prompt_cost = prompt_characters * custom_prompt_cost
    except Exception as e:
        verbose_logger.exception(
            "litellm.cost.shared.utils.py::cost_per_character(): Exception occured - %s\nDefaulting to None",
            e,
        )

        prompt_cost = None

    ## CALCULATE OUTPUT COST
    try:
        if custom_completion_cost is None:
            if not ("output_cost_per_character" in model_info and model_info["output_cost_per_character"] is not None):
                raise ValueError(
                    f"model info for model={model} does not have 'output_cost_per_character'-pricing\nmodel_info={model_info}"
                )
            custom_completion_cost = model_info["output_cost_per_character"]
        completion_cost = completion_characters * custom_completion_cost
    except Exception as e:
        verbose_logger.exception(
            "litellm.cost.shared.utils.py::cost_per_character(): Exception occured - %s\nDefaulting to None",
            e,
        )

        completion_cost = None

    return prompt_cost, completion_cost


_generic_cost_per_character = generic_cost_per_character


def calculate_cache_writing_cost(
    cache_creation_tokens: int,
    cache_creation_token_details: CacheCreationTokenDetails | None,
    cache_creation_cost: float,
    cache_creation_cost_by_ttl: Mapping[str, float],
) -> float:
    """
    Bill cache writes per lifetime: Anthropic reports 5m and 1h counts, OpenAI reports 30m and 12h counts.
    Writes no lifetime count covers, such as a lifetime a provider adds later, bill at the base write rate.
    """
    if cache_creation_token_details is None:
        return cache_creation_tokens * cache_creation_cost
    tokens_by_ttl: Final[Mapping[str, int | None]] = MappingProxyType(
        {
            "5m": cache_creation_token_details.ephemeral_5m_input_tokens,
            "30m": cache_creation_token_details.ephemeral_30m_input_tokens,
            "1hr": cache_creation_token_details.ephemeral_1h_input_tokens,
            "12hr": cache_creation_token_details.ephemeral_12h_input_tokens,
        }
    )
    unattributed_tokens: Final = max(cache_creation_tokens - sum(t or 0 for t in tokens_by_ttl.values()), 0)
    return unattributed_tokens * cache_creation_cost + sum(
        (tokens or 0) * cache_creation_cost_by_ttl.get(ttl, cache_creation_cost)
        for ttl, tokens in tokens_by_ttl.items()
    )


def generic_cost_per_token(
    model: str,
    usage: Usage,
    custom_llm_provider: str,
    service_tier: str | None = None,
    data_residency: str | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
    current_time: datetime | None = None,
    completion_window: str | None = None,
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens.

    Handles context caching as well.

    Input:
        - model: str, the model name without provider prefix
        - usage: LiteLLM Usage block, containing anthropic caching information
        - data_residency: optional OpenAI data-residency region (e.g. "eu", "us") or
          "fedramp", used to apply the per-model regional-processing or FedRAMP uplift multiplier.
        - model_info: the deployment's effective rates, for a caller that already resolved them.
          A name cannot express a per-deployment override: those are registered under the
          deployment id and kept off the shared model-name key
        - vertex_location: optional Vertex AI location the request was served from
          (e.g. "us-east5", "global"), used to apply the per-model
          regional-endpoint uplift multiplier when non-global.
        - current_time: the moment the request is billed at, for off_peak_pricing; defaults to now, UTC
        - completion_window: optional OpenAI background `completion_window` ("2h", "8h"), used to apply
          the per-model completion window discount multiplier on Standard processing.

    Returns:
        Tuple[float, float] - prompt_cost_in_usd, completion_cost_in_usd
    """
    row: Final = (
        get_model_info(model=model, custom_llm_provider=custom_llm_provider) if model_info is None else model_info
    )
    priced: Final = prices_for(row, custom_llm_provider).calculate(
        billed_quantities(usage),
        call_context(service_tier, data_residency, vertex_location, current_time, completion_window),
    )
    return priced.prompt_cost, priced.completion_cost


@dataclass(frozen=True, slots=True)
class TokenRates:
    input_rate: float
    output_rate: float
    cache_read_rate: float
    cache_creation_rate: float
    billed_reasoning_rate: float


def _highest_token_rates(quotes: tuple[RustQuote, ...]) -> TokenRates:
    return TokenRates(
        input_rate=max(quote.input * quote.uplift for quote in quotes),
        output_rate=max(quote.output * quote.uplift for quote in quotes),
        cache_read_rate=max(quote.cache_read * quote.uplift for quote in quotes),
        cache_creation_rate=max(quote.cache_write * quote.uplift for quote in quotes),
        billed_reasoning_rate=max(quote.reasoning * quote.uplift for quote in quotes),
    )


def resolve_token_rates(
    model_info: ModelInfo,
    usage: Usage,
    custom_llm_provider: str | None,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    current_time: datetime | None = None,
) -> TokenRates:
    """The highest per-token rates a request with this usage can be billed at.

    Reads the same native quote generic_cost_per_token bills from (tiered_pricing tables,
    *_above_Nk_tokens thresholds, service-tier rates, the uplift of the regional or FedRAMP OpenAI
    host or non-global Vertex location the request is sent to, and the provider's threshold inclusivity),
    so a caller that only knows the token counts ahead of the request, such as budget reservation,
    prices them the way the finished request will be. One of those can still move between the
    estimate and the bill: an off-peak window open right now can close before the response lands,
    so each rate is the highest of the off-peak and standard-hours candidates rather than the one
    in force right now.
    """
    standard_hours_info: Final[ModelInfo] = {**model_info, "off_peak_pricing": None}
    off_peak_variants: Final = (
        (model_info,) if model_info.get("off_peak_pricing") is None else (model_info, standard_hours_info)
    )
    call: Final = call_context(service_tier, data_residency, vertex_location, current_time)
    return _highest_token_rates(
        tuple(
            prices_for(info, custom_llm_provider).quote(whole_token_count(usage.prompt_tokens), call)
            for info in off_peak_variants
        )
    )


@dataclass(frozen=True, slots=True)
class BilledTokenRates:
    """Per-token rates one request's usage bills at, after token tiers, off-peak windows and the
    regional multipliers the totals apply, so each cost line equals its token count times its rate."""

    input_cost_per_token: float
    output_cost_per_token: float
    cache_read_input_token_cost: float
    cache_read_input_audio_token_cost: float
    cache_creation_input_token_cost: float
    cache_creation_input_token_cost_by_ttl: Mapping[str, float]
    output_cost_per_reasoning_token: float
    cache_read_input_image_token_cost: float | None = None

    def scaled(self, multiplier: float) -> "BilledTokenRates":
        if multiplier == 1.0:
            return self
        return BilledTokenRates(
            input_cost_per_token=self.input_cost_per_token * multiplier,
            output_cost_per_token=self.output_cost_per_token * multiplier,
            cache_read_input_token_cost=self.cache_read_input_token_cost * multiplier,
            cache_read_input_audio_token_cost=self.cache_read_input_audio_token_cost * multiplier,
            cache_creation_input_token_cost=self.cache_creation_input_token_cost * multiplier,
            cache_creation_input_token_cost_by_ttl=MappingProxyType(
                {ttl: rate * multiplier for ttl, rate in self.cache_creation_input_token_cost_by_ttl.items()}
            ),
            output_cost_per_reasoning_token=self.output_cost_per_reasoning_token * multiplier,
            cache_read_input_image_token_cost=(
                self.cache_read_input_image_token_cost * multiplier
                if self.cache_read_input_image_token_cost is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class TokenTypeCostBreakdown:
    reasoning_cost: float
    cache_read_cost: float
    cache_creation_cost: float
    rates: BilledTokenRates | None = None
    """Rates these lines were billed at, so a caller reporting both cannot resolve them a second,
    differently-argued way. None when the model's pricing could not be resolved."""


def _custom_pricing_rates(custom_cost_per_token: CostPerToken) -> BilledTokenRates:
    """Flat custom pricing has no tiers, uplifts or reasoning rate: cache tokens bill at the configured
    cache rates (else the input rate) and reasoning at the output rate, as _cost_per_token_custom_pricing_helper does."""
    input_rate: Final = custom_cost_per_token["input_cost_per_token"]
    output_rate: Final = custom_cost_per_token["output_cost_per_token"]
    cache_read_rate: Final = custom_cost_per_token.get("cache_read_input_token_cost", input_rate)
    cache_creation_rate: Final = custom_cost_per_token.get("cache_creation_input_token_cost", input_rate)
    return BilledTokenRates(
        input_cost_per_token=input_rate,
        output_cost_per_token=output_rate,
        cache_read_input_token_cost=cache_read_rate,
        cache_read_input_audio_token_cost=cache_read_rate,
        cache_creation_input_token_cost=cache_creation_rate,
        cache_creation_input_token_cost_by_ttl=MappingProxyType({}),
        output_cost_per_reasoning_token=output_rate,
    )


def _cost_map_billed_rates(
    model_info: ModelInfo,
    usage: Usage,
    custom_llm_provider: str | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    current_time: datetime | None,
    completion_window: str | None = None,
) -> BilledTokenRates:
    quote: Final = prices_for(model_info, custom_llm_provider).quote(
        whole_token_count(usage.prompt_tokens),
        call_context(service_tier, data_residency, vertex_location, current_time, completion_window),
    )
    cache_read_rate: Final = billed_cache_read_rate(quote, usage)
    multiplier: Final = (
        quote.uplift
        * get_provider_specific_geo_multiplier(model_info=model_info, usage=usage)
        * get_provider_specific_speed_multiplier(model_info=model_info, usage=usage)
    )
    return BilledTokenRates(
        input_cost_per_token=quote.input,
        output_cost_per_token=quote.output,
        cache_read_input_token_cost=cache_read_rate,
        cache_read_input_audio_token_cost=(
            cache_read_rate if quote.cache_read_audio is None else quote.cache_read_audio
        ),
        cache_creation_input_token_cost=quote.cache_write,
        cache_creation_input_token_cost_by_ttl=MappingProxyType(
            {"1hr": quote.cache_write_1h, "12hr": quote.cache_write_12h}
        ),
        output_cost_per_reasoning_token=quote.reasoning,
        cache_read_input_image_token_cost=quote.cache_read_image,
    ).scaled(multiplier)


def get_billed_token_rates(
    model: str,
    custom_llm_provider: str | None,
    usage: Usage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    current_time: datetime | None = None,
    custom_cost_per_token: CostPerToken | None = None,
    model_info: ModelInfo | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    completion_window: str | None = None,
) -> BilledTokenRates | None:
    """Rates the cost calculator bills ``usage`` at, resolved exactly as the totals and the token-type
    breakdown resolve them. None when the model's pricing cannot be resolved."""
    if custom_cost_per_token is not None:
        return _custom_pricing_rates(custom_cost_per_token)
    try:
        resolved_model_info: Final = (
            model_info
            if model_info is not None
            else get_model_info_for_call(
                model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key
            )
        )
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model: no rates
        return None
    return _cost_map_billed_rates(
        model_info=resolved_model_info,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        current_time=current_time,
        completion_window=completion_window,
    )


def get_token_type_cost_breakdown(
    model: str,
    custom_llm_provider: str | None,
    usage: Usage,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    current_time: datetime | None = None,
    custom_cost_per_token: CostPerToken | None = None,
    model_info: ModelInfo | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    completion_window: str | None = None,
) -> TokenTypeCostBreakdown:
    """
    Provider-agnostic cost of reasoning and cache tokens, derived from the usage
    object and model pricing alone.

    This works for every provider, including Perplexity/Cerebras/Dashscope whose
    cost calculators bypass ``generic_cost_per_token``, because cache tokens always
    land on ``prompt_tokens_details`` (via the Usage constructor and provider
    transformations) and reasoning tokens on ``completion_tokens_details``. It reuses
    the same rate resolution as the total-cost path (``get_billed_token_rates``) so the
    breakdown can never drift from the totals. A deployment billed by
    ``custom_cost_per_token`` is priced from those flat rates instead of the cost map and,
    like its totals, bills cache writes flat rather than by their 5m/1h split.
    Returns zeros (never raises) when the model or its pricing cannot be resolved.
    """
    rates: Final = get_billed_token_rates(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        current_time=current_time,
        custom_cost_per_token=custom_cost_per_token,
        model_info=model_info,
        api_base=api_base,
        api_key=api_key,
        completion_window=completion_window,
    )
    if rates is None:
        return TokenTypeCostBreakdown(0.0, 0.0, 0.0)

    cache_read_tokens, cached_audio_tokens, cache_creation_tokens, cache_creation_token_details = cache_token_counts(
        usage
    )
    cached_image_tokens: Final = parse_prompt_tokens_details(usage)["cached_image_tokens"]
    image_cache_read_rate: Final = (
        rates.cache_read_input_image_token_cost
        if rates.cache_read_input_image_token_cost is not None
        else rates.cache_read_input_token_cost
    )
    cache_creation_cost: Final = (
        float(cache_creation_tokens) * rates.cache_creation_input_token_cost
        if custom_cost_per_token is not None
        else calculate_cache_writing_cost(
            cache_creation_tokens=cache_creation_tokens,
            cache_creation_token_details=cache_creation_token_details,
            cache_creation_cost=rates.cache_creation_input_token_cost,
            cache_creation_cost_by_ttl=rates.cache_creation_input_token_cost_by_ttl,
        )
    )
    return TokenTypeCostBreakdown(
        reasoning_cost=float(reasoning_token_count(usage)) * rates.output_cost_per_reasoning_token,
        cache_read_cost=(
            float(cache_read_tokens - cached_audio_tokens - cached_image_tokens) * rates.cache_read_input_token_cost
            + float(cached_audio_tokens) * rates.cache_read_input_audio_token_cost
            + float(cached_image_tokens) * image_cache_read_rate
        ),
        cache_creation_cost=cache_creation_cost,
        rates=rates,
    )


def calculate_prompt_caching_savings(
    model_info: ModelInfo,
    usage: Usage,
    custom_llm_provider: str | None,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    billed_at: datetime | None = None,
) -> float:
    """Read discount minus write premium, using the biller's rate and TTL resolution.

    Missing reads and unpublished (missing/zero) 5m writes claim no saving or premium;
    explicit zero reads remain free. A 1h write with no price of its own claims the premium
    it bills at, the larger of twice the input rate and 1.6 times the 5m write rate.
    ``billed_at`` is the request's completion time, so off-peak windows resolve as the
    biller saw them rather than at the later spend write.
    """
    quote: Final = prices_for(model_info, custom_llm_provider).quote(
        whole_token_count(usage.prompt_tokens),
        call_context(service_tier, data_residency, vertex_location, billed_at),
    )
    prompt_base_cost: Final = quote.input
    effective_cache_read_cost: Final = billed_cache_read_rate(quote, usage)
    write_rate: Final = quote.cache_write or prompt_base_cost
    prompt_tokens_details: Final = parse_prompt_tokens_details(usage)
    cache_read_tokens: Final = max(prompt_tokens_details["cache_hit_tokens"], 0)
    cache_creation_tokens: Final = max(prompt_tokens_details["cache_creation_tokens"], 0)
    details: Final = prompt_tokens_details["cache_creation_token_details"]
    cache_creation_details: Final = (
        CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=max(details.ephemeral_5m_input_tokens or 0, 0),
            ephemeral_30m_input_tokens=max(details.ephemeral_30m_input_tokens or 0, 0),
            ephemeral_1h_input_tokens=max(details.ephemeral_1h_input_tokens or 0, 0),
            ephemeral_12h_input_tokens=max(details.ephemeral_12h_input_tokens or 0, 0),
        )
        if details is not None
        else None
    )
    read_discount: Final = cache_read_tokens * max(prompt_base_cost - effective_cache_read_cost, 0.0)
    write_premium: Final = calculate_cache_writing_cost(
        cache_creation_tokens=cache_creation_tokens,
        cache_creation_token_details=cache_creation_details,
        cache_creation_cost=write_rate - prompt_base_cost,
        cache_creation_cost_by_ttl=MappingProxyType(
            {"1hr": quote.cache_write_1h - prompt_base_cost, "12hr": quote.cache_write_12h - prompt_base_cost}
        ),
    )
    return (read_discount - write_premium) * quote.uplift
