"""
Azure AI cost calculation helper.
Handles Azure AI Foundry Model Router flat cost and other Azure AI specific pricing.
"""

from typing import Final

from litellm.cost.shared.model_resolution import is_azure_model_router
from litellm.utils import get_model_info

ROUTER_FEE_ENTRY_NAMES: Final = frozenset({"model-router", "model_router"})


def is_router_fee_entry(model: str) -> bool:
    return model.lower().removeprefix("azure_ai/") in ROUTER_FEE_ENTRY_NAMES


def _router_fee_entry_name(model: str) -> str:
    entry_name: Final = model.lower().removeprefix("azure_ai/")
    return entry_name if entry_name in ROUTER_FEE_ENTRY_NAMES else "model_router"


def calculate_azure_model_router_flat_cost(model: str, prompt_tokens: int) -> float:
    """
    Calculate the flat cost for Azure AI Foundry Model Router.

    Args:
        model: The model name (should be a model router model)
        prompt_tokens: Number of prompt tokens

    Returns:
        float: The flat cost in USD, or 0.0 if not applicable
    """
    if not is_azure_model_router(model):
        return 0.0
    model_info: Final = get_model_info(model=_router_fee_entry_name(model), custom_llm_provider="azure_ai")
    router_flat_cost_per_token: Final = model_info.get("input_cost_per_token", 0)
    if router_flat_cost_per_token and router_flat_cost_per_token > 0:
        return prompt_tokens * router_flat_cost_per_token
    return 0.0
