"""
For calculating cost of fireworks ai serverless inference models.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import Final

from litellm.constants import (
    FIREWORKS_AI_4_B,
    FIREWORKS_AI_16_B,
    FIREWORKS_AI_56_B_MOE,
    FIREWORKS_AI_176_B_MOE,
)
from litellm.cost.shared.rate_keys import get_service_tier_cost_key
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.types.utils import ModelInfo, Usage
from litellm.utils import get_model_info


# Extract the number of billion parameters from the model name
# only used for together_computer LLMs
def get_base_model_for_pricing(model_name: str) -> str:
    """
    Helper function for calculating together ai pricing.

    Returns:
    - str: model pricing category if mapped else received model name
    """
    import re

    model_name = model_name.lower()

    # Check for MoE models in the form <number>x<number>b
    moe_match: Final = re.search(r"(\d+)x(\d+)b", model_name)
    if moe_match:
        total_billion: Final = int(moe_match.group(1)) * int(moe_match.group(2))
        if total_billion <= FIREWORKS_AI_56_B_MOE:
            return "fireworks-ai-moe-up-to-56b"
        elif total_billion <= FIREWORKS_AI_176_B_MOE:
            return "fireworks-ai-56b-to-176b"

    # Check for standard models in the form <number>b, where Fireworks writes 1.5b as 1p5b
    re_params_match: Final = re.search(r"(\d+(?:p\d+)?)b", model_name)
    if re_params_match is not None:
        params_billion: Final = float(re_params_match.group(1).replace("p", "."))

        # Determine the category based on the number of parameters
        if params_billion <= FIREWORKS_AI_4_B:
            return "fireworks-ai-up-to-4b"
        elif params_billion <= FIREWORKS_AI_16_B:
            return "fireworks-ai-4.1b-to-16b"
        elif params_billion > FIREWORKS_AI_16_B:
            return "fireworks-ai-above-16b"

    # If no matches, return the original model_name
    return "fireworks-ai-default"


def _resolve_model_info(model: str) -> ModelInfo:
    try:
        return get_model_info(model=model, custom_llm_provider="fireworks_ai")
    except Exception:
        return _resolve_routed_model_info(model)


def _resolve_routed_model_info(model: str) -> ModelInfo:
    try:
        return get_model_info(model=model.removeprefix("fireworks_ai/"))
    except Exception:
        base_model: Final = get_base_model_for_pricing(model_name=model)
        return get_model_info(model=base_model, custom_llm_provider="fireworks_ai")


_FLAT_TOKEN_RATES: Final = ("input_cost_per_token", "output_cost_per_token")


def service_tier_billed_on_a_custom_priced_deployment(
    service_tier: str | None, configured_prices: Mapping[str, object]
) -> str | None:
    """The tier a deployment with prices of its own is billed on: a flat rate it sets covers every tier,
    unless it also sets a rate for the tier the call was served on."""
    if service_tier is None or all(configured_prices.get(rate) is None for rate in _FLAT_TOKEN_RATES):
        return service_tier
    tier_rates: Final = tuple(get_service_tier_cost_key(rate, service_tier) for rate in _FLAT_TOKEN_RATES)
    return service_tier if any(configured_prices.get(rate) is not None for rate in tier_rates) else None


def cost_per_token(
    model: str, usage: Usage, current_time: datetime | None = None, service_tier: str | None = None
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens,
    swapping in the model's off_peak_pricing rates while one of its windows is open.

    Input:
        - model: str, the model name without provider prefix
        - usage: LiteLLM Usage block, containing anthropic caching information
        - current_time: the moment the request is billed at; defaults to now, UTC
        - service_tier: the tier the call was served on, billed at the row's rates for that tier when it has them

    Returns:
        Tuple[float, float] - prompt_cost_in_usd, completion_cost_in_usd
    """
    model_info: Final = _resolve_model_info(model)
    return generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=model_info["litellm_provider"],
        service_tier=service_tier,
        model_info=model_info,
        current_time=current_time,
    )
