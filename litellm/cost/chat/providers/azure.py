"""
Helper util for handling azure openai-specific cost calculation
- e.g.: prompt caching, audio tokens
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.cost.shared.model_resolution import is_azure_model_router
from litellm.cost.shared.provider_costs import get_additional_costs
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.types.utils import Usage

_NO_HIDDEN_PARAMS: Final[Mapping[str, str]] = MappingProxyType({})


def azure_billed_usage(usage: Usage) -> Usage:
    """``usage`` without the reasoning tokens Azure leaves out of ``completion_tokens``, as it does for Grok.

    Azure's output meter counts ``completion_tokens`` only. Reasoning that is part of them can never outnumber them,
    and a streamed call's rebuilt ``total_tokens`` no longer shows the difference, so the two counts decide.
    """
    details: Final = usage.completion_tokens_details
    if details is None or (details.reasoning_tokens or 0) <= usage.completion_tokens:
        return usage
    return usage.model_copy(
        update=MappingProxyType(
            {"completion_tokens_details": details.model_copy(update=MappingProxyType({"reasoning_tokens": 0}))}
        )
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
        usage=azure_billed_usage(usage),
        custom_llm_provider="azure",
        service_tier=service_tier,
    )


def _is_model_router_name(model: str) -> bool:
    return "model_router" in model.lower() or "model-router" in model.lower()


def azure_routing_fees(
    *,
    model: str,
    custom_llm_provider: str | None,
    completion_response: object | None,
    request_model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> Mapping[str, float] | None:
    """Fees Azure adds on top of token prices, such as the Model Router fee, keyed by fee name.

    The fee is looked up under the model the caller asked for, or under the model the response names when that
    one is a Model Router deployment or the request names none.
    """
    if custom_llm_provider not in ("azure_ai", "azure") or is_azure_model_router(model):
        return None
    hidden_params: Final = (
        (getattr(completion_response, "_hidden_params", None) or _NO_HIDDEN_PARAMS)
        if completion_response is not None
        else _NO_HIDDEN_PARAMS
    )
    hidden_model: Final = hidden_params.get("model") or hidden_params.get("litellm_model_name")
    fee_model: Final = (
        hidden_model
        if completion_response is not None
        and ((hidden_model and _is_model_router_name(hidden_model or "")) or request_model is None)
        else request_model
    )
    return get_additional_costs(
        model=model if fee_model is None else fee_model,
        custom_llm_provider=custom_llm_provider,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
