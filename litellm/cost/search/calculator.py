"""
Cost calculation for search providers.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.utils import get_model_info

PROVIDER_USAGE_ADAPTER: Final[TypeAdapter[tuple[Mapping[str, object], ...]]] = TypeAdapter(
    tuple[Mapping[str, object], ...]
)
EMPTY_OPTIONAL_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
SEARCH_MODE_PARAM_BY_PROVIDER: Final[Mapping[str, str]] = MappingProxyType(
    {"tavily": "search_depth", "linkup": "depth", "seltz": "tier"}
)


def _provider_usage(
    optional_params: Mapping[str, object] | None,
    usage_param: str,
) -> tuple[Mapping[str, object], ...] | None:
    params: Final = optional_params if optional_params is not None else EMPTY_OPTIONAL_PARAMS
    raw_usage: Final[object] = params.get(usage_param)
    try:
        return PROVIDER_USAGE_ADAPTER.validate_python(raw_usage)
    except ValidationError:
        return None


def _registered_at_runtime(entry: str) -> bool:
    """Whether `entry`'s live price differs from the catalog as loaded, i.e. `register_model` changed it."""
    live: Final[object] = litellm.model_cost.get(entry)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # registry is dynamically typed
    return live != GetModelCostMap.loaded_model_cost_map().get(entry)  # pyright: ignore[reportUnknownVariableType]  # `live` comes from the untyped registry


def _tavily_auto_depth(response: SearchResponse | None) -> str | None:
    metadata: Final = as_str_mapping(attribute_or_none(response, "provider_metadata"))
    auto_parameters: Final = as_str_mapping(metadata.get("auto_parameters")) if metadata is not None else None
    depth: Final = auto_parameters.get("search_depth") if auto_parameters is not None else None
    return depth if isinstance(depth, str) else None


def _priced_search_mode(provider: str | None, mode: object) -> object:
    """Seltz matches a tier name without case or surrounding whitespace, and that name selects the price."""
    if provider == "seltz" and isinstance(mode, str):
        return mode.strip().lower()
    return mode


def _pricing_model(
    model: str,
    custom_llm_provider: str | None,
    optional_params: Mapping[str, object] | None,
    search_response: SearchResponse | None,
) -> str:
    """Use the priced mode entry for a generic search model. For Tavily, fall back to the reported depth when
    no depth was requested. A price registered at runtime on the generic entry keeps applying until the mode
    entry is registered too."""
    mode_param: Final = SEARCH_MODE_PARAM_BY_PROVIDER.get(custom_llm_provider or "")
    generic_model: Final = f"{custom_llm_provider}/search"
    if mode_param is None or model not in (generic_model, f"{custom_llm_provider}/{generic_model}"):
        return model
    requested_mode: Final = _priced_search_mode(
        custom_llm_provider,
        (optional_params if optional_params is not None else EMPTY_OPTIONAL_PARAMS).get(mode_param),
    )
    mode: Final = (
        _tavily_auto_depth(search_response)
        if requested_mode is None and custom_llm_provider == "tavily"
        else requested_mode
    )
    mode_model: Final = f"{custom_llm_provider}/search-{mode}"
    priced: Final = mode_model in litellm.model_cost  # pyright: ignore[reportUnknownMemberType]  # registry is dynamically typed
    if not priced or (_registered_at_runtime(generic_model) and not _registered_at_runtime(mode_model)):
        return model
    return mode_model


def search_provider_cost_per_query(
    model: str,
    custom_llm_provider: str | None = None,
    number_of_queries: int = 1,
    optional_params: Mapping[str, object] | None = None,
    *,
    search_response: SearchResponse | None = None,
) -> tuple[float, float]:
    """
    Calculate cost for search-only providers.

    Returns (input_cost, output_cost) where input_cost = queries * cost_per_query
    Supports tiered pricing based on max_results parameter, and per-mode price entries selected by the
    provider's mode parameter (Tavily `search_depth`, Linkup `depth`).

    Args:
        model: Model name (e.g., "exa_ai/search", "tavily/search")
        custom_llm_provider: Provider name (e.g., "exa_ai", "tavily")
        number_of_queries: Number of search queries performed (default: 1)
        optional_params: Optional parameters including max_results for tiered pricing
        search_response: Provider response for pricing automatically selected search depth

    Returns:
        Tuple of (input_cost, output_cost) where output_cost is always 0.0
    """
    if custom_llm_provider == "parallel_ai":
        from litellm.cost.search.providers.parallel_ai import (
            PARALLEL_AI_USAGE_PARAM,
            parallel_ai_search_cost,
        )

        input_cost: Final = parallel_ai_search_cost(
            optional_params=optional_params if optional_params is not None else EMPTY_OPTIONAL_PARAMS,
            usage=_provider_usage(optional_params, PARALLEL_AI_USAGE_PARAM),
        )
        return (input_cost, 0.0)

    if custom_llm_provider == "litellm_proxy":
        from litellm.llms.litellm_proxy.search.cost_calculator import litellm_proxy_search_cost

        return (litellm_proxy_search_cost(optional_params), 0.0)

    model_info: Final = get_model_info(
        model=_pricing_model(model, custom_llm_provider, optional_params, search_response),
        custom_llm_provider=custom_llm_provider,
    )

    # Check for tiered pricing (e.g., Exa AI based on max_results)
    tiered_pricing: Final = model_info.get("tiered_pricing")
    if tiered_pricing and isinstance(tiered_pricing, list):
        max_results: Final = (optional_params or {}).get("max_results", 10)  # default 10 results
        cost_per_query = 0.0

        for tier in tiered_pricing:
            range_min, range_max = tier["max_results_range"]
            if range_min <= max_results <= range_max:
                cost_per_query = tier["input_cost_per_query"]
                break
        else:
            # Fallback to highest tier if out of range
            cost_per_query = tiered_pricing[-1]["input_cost_per_query"]
    else:
        # Simple flat rate
        cost_per_query = float(model_info.get("input_cost_per_query") or 0.0)

    if custom_llm_provider == "cloro":
        from litellm.llms.cloro.search.transformation import (
            CLORO_CREDITS_CHARGED_PARAM,
            cloro_search_cost,
        )

        params: Final = optional_params if optional_params is not None else EMPTY_OPTIONAL_PARAMS
        reported_cost: Final = cloro_search_cost(cost_per_query, params.get(CLORO_CREDITS_CHARGED_PARAM))
        if reported_cost is not None:
            return (reported_cost, 0.0)

    total_cost: Final = number_of_queries * cost_per_query
    return (total_cost, 0.0)  # (input_cost, output_cost)
