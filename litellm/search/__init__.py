"""
LiteLLM Search API module.
"""

from litellm.cost.search.calculator import search_provider_cost_per_query
from litellm.search.main import asearch, search

__all__ = ["asearch", "search", "search_provider_cost_per_query"]
