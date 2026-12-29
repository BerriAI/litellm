"""
Groq-specific cost helpers.

Groq bills the built-in browser tool per executed action
(https://groq.com/pricing): `browser.search` at $5 per 1k and
`browser.open` at $1 per 1k. The Groq chat transformation counts both
action kinds off `executed_tools` into `usage.server_tool_use`.
"""

from typing import TYPE_CHECKING, Final

from litellm.constants import GROQ_BROWSER_VISIT_WEBSITE_COST_PER_CALL
from litellm.rust_bridge._rust import provider_tool_fee
from litellm.types.utils import Usage

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo


def cost_per_web_search_request(usage: Usage, model_info: "ModelInfo") -> float:
    search_costs: Final = model_info.get("search_context_cost_per_query")
    cost_per_search: Final = search_costs.get("search_context_size_medium", 0.0) if search_costs else 0.0
    try:
        server_tool_use: Final = usage.server_tool_use
    except AttributeError:
        return 0.0
    if server_tool_use is None:
        return 0.0
    return provider_tool_fee(
        {
            "fee": "groq_browser",
            "searches": server_tool_use.web_search_requests or 0,
            "search_rate": cost_per_search,
            "opens": server_tool_use.browser_open_requests or 0,
            "open_rate": GROQ_BROWSER_VISIT_WEBSITE_COST_PER_CALL,
        }
    )
