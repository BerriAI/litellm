"""
Helper util for handling XAI-specific cost calculation
- Prefers the cost xAI reports on the response over recomputing it locally
- Uses the generic cost calculator which already handles tiered pricing correctly
- Handles XAI-specific reasoning token billing (billed as part of completion tokens)
"""

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.rust_bridge._rust import provider_tool_fee
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo


def apply_server_side_tool_usage_details_to_usage(usage: Usage, details: Mapping[str, object] | None) -> None:
    """
    Attach server_side_tool_usage_details and mirror web_search_calls onto
    prompt_tokens_details.web_search_requests for built-in tool cost gating.
    """
    if details is None:
        return
    usage.server_side_tool_usage_details = details  # pyright: ignore[reportAttributeAccessIssue]  # extra  # rebind-ok: extras
    try:
        web_search_calls: Final = int(details.get("web_search_calls") or 0)
    except (TypeError, ValueError):
        return
    if web_search_calls <= 0:
        return
    prompt_tokens_details: Final = usage.prompt_tokens_details or PromptTokensDetailsWrapper()
    prompt_tokens_details.web_search_requests = web_search_calls
    usage.prompt_tokens_details = prompt_tokens_details  # rebind-ok: write details onto caller usage


def reported_cost(usage: "Usage") -> float | None:
    reported_cost: Final[object] = getattr(usage, "cost", None)
    if not isinstance(reported_cost, (int, float)) or isinstance(reported_cost, bool):
        return None
    if not math.isfinite(reported_cost):
        return None
    if reported_cost < 0:
        return None
    return float(reported_cost)


def _listed_price(search_costs: Mapping[str, object], size: str) -> float | None:
    value: Final = search_costs.get(size)
    if value is None:
        return None
    try:
        return float(value)  # pyright: ignore[reportArgumentType]  # a row may hold the price as text
    except (TypeError, ValueError):
        return None


def cost_per_web_search_request(usage: "Usage", model_info: "ModelInfo") -> float:
    """
    Calculate the cost of web search requests for X.AI models.

    Counts invocations from usage.server_side_tool_usage_details.web_search_calls.
    Per-call rate comes from model_info.search_context_cost_per_query when set,
    otherwise the default xAI tools rate ($5 / 1k calls).
    """
    if reported_cost(usage) is not None:
        return 0.0

    details: Final = getattr(usage, "server_side_tool_usage_details", None)
    if not isinstance(details, Mapping):
        return 0.0
    try:
        web_search_calls: Final = int(details.get("web_search_calls") or 0)
    except (TypeError, ValueError):
        return 0.0
    if web_search_calls <= 0:
        return 0.0
    listed: Final[object] = model_info.get("search_context_cost_per_query")
    search_costs: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(listed) if isinstance(listed, Mapping) else {}
    )
    return provider_tool_fee(
        {
            "fee": "xai_web_search",
            "calls": web_search_calls,
            "listed": [
                _listed_price(search_costs, "search_context_size_medium"),
                _listed_price(search_costs, "search_context_size_low"),
                _listed_price(search_costs, "search_context_size_high"),
            ],
        }
    )
