"""
LiteLLM Search API module.
"""

from litellm.cost.search.calculator import search_provider_cost_per_query
from litellm.search.main import afetch, asearch, fetch, search

__all__ = ["afetch", "asearch", "fetch", "search", "search_provider_cost_per_query"]
