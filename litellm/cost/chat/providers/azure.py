"""
Helper util for handling azure openai-specific cost calculation
- e.g.: prompt caching, audio tokens
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.cost.shared.model_resolution import is_azure_model_router
from litellm.cost.shared.provider_costs import get_additional_costs

_NO_HIDDEN_PARAMS: Final[Mapping[str, str]] = MappingProxyType({})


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
