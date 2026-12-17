"""
Cost calculator for OpenAI image generation models (gpt-image family)

These models use token-based pricing instead of pixel-based pricing like DALL-E.
"""

from typing import Final

from litellm import verbose_logger
from litellm.cost.shared.image_token_cost import (
    ImageTokenCostReporter,
    calculate_image_response_cost_from_usage,
    calculate_image_token_cost,
    flat_image_cost,
)
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.shared.uplifts import get_fedramp_uplift_multiplier, get_regional_uplift_multiplier
from litellm.types.utils import ImageResponse, ModelInfo, Usage
from litellm.utils import get_model_info


def cost_calculator(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
    data_residency: str | None = None,
) -> float:
    """Calculate cost for OpenAI gpt-image models (token-based pricing)."""
    rendering_cost: Final = _rendering_cost(
        model, image_response, custom_llm_provider, model_info, report_token_cost, data_residency
    )
    svg_usage: Final = image_response.svg_usage
    if svg_usage is None:
        return rendering_cost
    try:
        prompt_cost, completion_cost = generic_cost_per_token(
            model=svg_usage.model,
            usage=Usage(
                prompt_tokens=svg_usage.input_tokens,
                completion_tokens=svg_usage.output_tokens,
                total_tokens=svg_usage.total_tokens,
            ),
            custom_llm_provider=custom_llm_provider or "openai",
            data_residency=data_residency,
        )
    except Exception as exc:  # noqa: BLE001  # get_model_info can raise a bare Exception for missing pricing
        verbose_logger.debug("Unable to price SVG authoring usage for model=%s: %s", svg_usage.model, exc)
        return rendering_cost
    if report_token_cost is not None:
        report_token_cost(prompt_cost, completion_cost, None)
    return rendering_cost + prompt_cost + completion_cost


def _deployment_price_table(model: str, provider: str, model_info: ModelInfo, data_residency: str | None) -> ModelInfo:
    """Deployment prices over the published row. Deployment prices are final, so the regional uplift
    is folded into only the published token rates the deployment leaves in place."""
    try:
        published: Final = get_model_info(model=model, custom_llm_provider=provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return model_info
    uplift: Final = get_regional_uplift_multiplier(published, data_residency) * get_fedramp_uplift_multiplier(
        published, data_residency
    )
    uplifted_rates: Final = {
        key: rate * uplift
        for key, rate in published.items()
        if "token" in key and "cost" in key and isinstance(rate, float)
    }
    price_table: Final[ModelInfo] = {**published, **uplifted_rates, **model_info}  # pyright: ignore[reportAssignmentType]  # published rate keys rescaled, same value types
    return price_table


def _rendering_cost(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str | None,
    model_info: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    data_residency: str | None,
) -> float:
    provider: Final = custom_llm_provider or "openai"
    price_table: Final = (
        None if model_info is None else _deployment_price_table(model, provider, model_info, data_residency)
    )
    uplift_residency: Final = data_residency if model_info is None else None

    usage: Final = getattr(image_response, "usage", None)
    if usage is None:
        verbose_logger.debug("No usage data available for %s, cannot calculate token-based cost", model)
        return flat_image_cost(price_table, image_response)

    # A chat Usage with an explicit output breakdown: cost via generic_cost_per_token.
    if isinstance(usage, Usage) and usage.completion_tokens_details is not None:
        return calculate_image_token_cost(
            model=model,
            usage=usage,
            custom_llm_provider=provider,
            model_info=price_table,
            report_token_cost=report_token_cost,
            data_residency=uplift_residency,
        )

    # ImageUsage / ResponseAPIUsage: reuse the shared helper (same path as
    # azure_ai/gemini/vertex_ai). It prices generated output tokens at
    # output_cost_per_image_token, classifying them as image tokens when the provider
    # does not itemize output and splitting text/image when it does.
    if getattr(usage, "input_tokens", None) is not None:
        token_based_cost: Final = calculate_image_response_cost_from_usage(
            model=model,
            image_response=image_response,
            custom_llm_provider=provider,
            model_info=price_table,
            report_token_cost=report_token_cost,
            data_residency=uplift_residency,
        )
        if token_based_cost is not None:
            return token_based_cost

    # Fallback: a Usage with no output breakdown that the image helper can't read —
    # cost via generic_cost_per_token (text rate) instead of returning 0.0.
    if isinstance(usage, Usage):
        return calculate_image_token_cost(
            model=model,
            usage=usage,
            custom_llm_provider=provider,
            model_info=price_table,
            report_token_cost=report_token_cost,
            data_residency=uplift_residency,
        )

    return flat_image_cost(price_table, image_response)
