"""
Helper util for handling azure openai-specific cost calculation
- e.g.: prompt caching, audio tokens
"""

from collections.abc import Mapping
from typing import Final

from litellm.cost.shared.model_resolution import is_azure_model_router
from litellm.cost.shared.provider_costs import get_additional_costs
from litellm.cost.shared.utils import generic_cost_per_token
from litellm.types.utils import Usage


def routing_fees(
    *,
    model: str,
    custom_llm_provider: str | None,
    request_model: str | None,
    completion_response: object,
    prompt_tokens: int,
    completion_tokens: int,
) -> Mapping[str, float] | None:
    """The extra fees an Azure deployment bills on top of tokens, keyed by fee name, priced for the model the
    request named unless the response says a model router served it"""
    if custom_llm_provider not in ("azure_ai", "azure") or is_azure_model_router(model):
        return None
    hidden_params: Final[Mapping[str, str | None]] = getattr(completion_response, "_hidden_params", None) or {}
    hidden_model: Final = (
        None if completion_response is None else hidden_params.get("model") or hidden_params.get("litellm_model_name")
    )
    fee_model: Final = (
        hidden_model
        if completion_response is not None
        and (
            (hidden_model and ("model_router" in hidden_model.lower() or "model-router" in hidden_model.lower()))
            or request_model is None
        )
        else request_model
    )
    return get_additional_costs(
        model=model if fee_model is None else fee_model,
        custom_llm_provider=custom_llm_provider,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def cost_per_token(
    model: str,
    usage: Usage,
    response_time_ms: float | None = 0.0,
    service_tier: str | None = None,
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens.

    Input:
        - model: str, the model name without provider prefix
        - usage: LiteLLM Usage block, containing caching and audio token information

    Returns:
        Tuple[float, float] - prompt_cost_in_usd, completion_cost_in_usd
    """
    ## Use generic cost calculator for all other cases
    ## This properly handles: text tokens, audio tokens, cached tokens, reasoning tokens, etc.
    return generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="azure",
        service_tier=service_tier,
    )
