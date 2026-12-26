"""
Helper util for handling perplexity-specific cost calculation
- e.g.: citation tokens, search queries
"""

from typing import Final

from litellm.litellm_core_utils.core_helpers import finite_reported_cost
from litellm.types.utils import Usage


def reported_cost(usage: Usage) -> float | None:
    """The cost Perplexity states in ``usage.cost``, request fees included. ``ResponseAPIUsage.parse_cost`` may have
    flattened the dict to a float already, so both shapes are read. A negative cost is no cost, so the rates bill."""
    cost_info: Final = getattr(usage, "cost", None)
    total_cost: float | None = None
    if isinstance(cost_info, dict):
        total_cost = cost_info.get("total_cost")
    elif isinstance(cost_info, (int, float)) and not isinstance(cost_info, bool):
        total_cost = float(cost_info)
    stated: Final = None if total_cost is None else finite_reported_cost(float(total_cost))
    return None if stated is None or stated < 0 else stated
