"""
Cost calculation for search providers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import verbose_logger
from litellm.constants import DEFAULT_MODEL_COST_MAP_URL
from litellm.cost.search.providers.exa_ai import (
    EXA_AI_PRICING_CONTEXT,
    exa_ai_list_price,
    exa_ai_metadata,
    exa_ai_reported_cost,
    exa_ai_requested_results,
    exa_ai_returned_results,
)
from litellm.cost.shared.constants import ATTRIBUTE_VALUE, NO_HIDDEN_VALUE, SupportsGetWithDefault
from litellm.cost.shared.model_resolution import configured_search_cost_per_query, raw_cost_map_entry
from litellm.cost.shared.response_costs import adjusted_stored_cost, model_is_none_error
from litellm.cost.shared.rust_routes import rust_configured_search_cost, rust_search_cost
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    require_attributes,
)
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, get_model_cost_map_source_info
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.utils import get_bundled_model_cost_map, get_model_info

if TYPE_CHECKING:
    from litellm.cost.shared.cost_request import CostRequest
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject

PROVIDER_USAGE_ADAPTER: Final[TypeAdapter[tuple[Mapping[str, object], ...]]] = TypeAdapter(
    tuple[Mapping[str, object], ...]
)
EMPTY_OPTIONAL_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
SEARCH_MODE_PARAM_BY_PROVIDER: Final[Mapping[str, str]] = MappingProxyType(
    {"exa_ai": "type", "tavily": "search_depth", "linkup": "depth", "seltz": "tier"}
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


class _QueryTier(TypedDict):
    max_results_range: ReadOnly[tuple[int, int]]
    input_cost_per_query: ReadOnly[float]


class _QueryPrice(TypedDict, total=False):
    input_cost_per_query: ReadOnly[float | None]
    tiered_pricing: ReadOnly[Sequence[_QueryTier] | None]


_QUERY_PRICE: Final = TypeAdapter(_QueryPrice)
_PRICE_FIELDS: Final = frozenset({"input_cost_per_query", "tiered_pricing"})
_EXA_SURCHARGE_FIELDS: Final = frozenset({"cost_per_additional_result", "output_cost_per_billable_unit"})


def _operator_price_fields(model: str, fields: frozenset[str] = _PRICE_FIELDS) -> frozenset[str]:
    live: Final = raw_cost_map_entry(model)
    if not live:
        return frozenset()
    if isinstance(live, AliasedCostEntry) and (registered := live.registered_fields & fields):
        return registered
    source: Final = get_model_cost_map_source_info()
    baseline: Final = (
        get_bundled_model_cost_map()
        if model.startswith("exa_ai/") and source["source"] == "remote" and source["url"] != DEFAULT_MODEL_COST_MAP_URL
        else GetModelCostMap.loaded_model_cost_map()
    )
    reference: Final = baseline.get(model, {})
    return frozenset(name for name in fields if live.get(name) is not None and live[name] != reference.get(name))


def _tavily_auto_depth(response: object) -> str | None:
    metadata: Final = as_str_mapping(attribute_or_none(response, "provider_metadata"))
    auto_parameters: Final = as_str_mapping(metadata.get("auto_parameters")) if metadata is not None else None
    depth: Final = auto_parameters.get("search_depth") if auto_parameters is not None else None
    return depth if isinstance(depth, str) else None


def _priced_search_mode(provider: str | None, mode: object) -> object:
    if provider == "exa_ai" and mode is None:
        return "auto"
    if provider == "seltz" and isinstance(mode, str):
        return mode.strip().lower()
    return mode


def search_pricing_model(
    model: str,
    custom_llm_provider: str | None,
    optional_params: Mapping[str, object] | None,
    search_response: object,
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
    priced: Final = raw_cost_map_entry(mode_model) is not None or (
        custom_llm_provider == "exa_ai" and mode != "auto" and mode_model in get_bundled_model_cost_map()
    )
    if not priced or (_operator_price_fields(generic_model) and not _operator_price_fields(mode_model)):
        return generic_model if custom_llm_provider == "exa_ai" else model
    return mode_model


def search_provider_cost_per_query(
    model: str,
    custom_llm_provider: str | None = None,
    number_of_queries: int = 1,
    optional_params: Mapping[str, object] | None = None,
    *,
    search_response: object = None,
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

    is_exa: Final = custom_llm_provider == "exa_ai"
    metadata: Final = exa_ai_metadata(search_response) if is_exa else EMPTY_OPTIONAL_PARAMS
    context: Final = as_str_mapping(metadata.get(EXA_AI_PRICING_CONTEXT))
    params: Final = {**context, **(optional_params or {})} if context else optional_params or EMPTY_OPTIONAL_PARAMS
    pricing_model: Final = search_pricing_model(model, custom_llm_provider, params, search_response)
    price_fields: Final = _operator_price_fields(pricing_model)
    if is_exa and not price_fields:
        reported: Final = exa_ai_reported_cost(metadata)
        if reported is not None:
            return (reported, 0.0)
        row: Final = raw_cost_map_entry(pricing_model) or EMPTY_OPTIONAL_PARAMS
        # An older remote catalog can have only the legacy tiers.
        bundled: Final = get_bundled_model_cost_map()
        base_price: Final = row.get(
            "input_cost_per_query", bundled.get(pricing_model, bundled["exa_ai/search"])["input_cost_per_query"]
        )
        if not isinstance(base_price, (int, float)):
            raise ValueError("Exa search requires a numeric base price")
        return (
            exa_ai_list_price(base_price, params, _exa_rates(pricing_model), exa_ai_returned_results(search_response)),
            0.0,
        )
    rust_priced: Final = (
        rust_search_cost(pricing_model, custom_llm_provider, number_of_queries, params.get("max_results", 10))
        if custom_llm_provider and not is_exa and not price_fields
        else None
    )
    if rust_priced is not None:
        return rust_priced

    live_price: Final = raw_cost_map_entry(pricing_model) if price_fields else None
    model_info: Final = (
        _QUERY_PRICE.validate_python(live_price)
        if live_price is not None
        else get_model_info(model=pricing_model, custom_llm_provider=custom_llm_provider)
    )
    flat_price: Final = model_info.get("input_cost_per_query")
    if is_exa and flat_price is not None and _adds_operator_exa_surcharges(pricing_model, price_fields):
        return (
            exa_ai_list_price(flat_price, params, _exa_rates(pricing_model), exa_ai_returned_results(search_response)),
            0.0,
        )
    # Check for tiered pricing (e.g., Exa AI based on max_results)
    tiered_pricing: Final = model_info.get("tiered_pricing")
    if tiered_pricing and price_fields != frozenset({"input_cost_per_query"}):
        max_results: Final = exa_ai_requested_results(params) if is_exa else params.get("max_results", 10)
        if not isinstance(max_results, (int, float)):
            raise TypeError("max_results must be numeric for tiered search pricing")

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

    total_cost: Final = (1 if is_exa else number_of_queries) * cost_per_query
    return (total_cost, 0.0)  # (input_cost, output_cost)


def _adds_operator_exa_surcharges(pricing_model: str, price_fields: frozenset[str]) -> bool:
    return price_fields == frozenset({"input_cost_per_query"}) and bool(
        _operator_price_fields(pricing_model, _EXA_SURCHARGE_FIELDS)
    )


def _exa_rates(pricing_model: str) -> Mapping[str, object]:
    return {
        **get_bundled_model_cost_map()["exa_ai/search"],
        **(raw_cost_map_entry("exa_ai/search") or {}),
        **(raw_cost_map_entry(pricing_model) or {}),
    }


def _number_of_queries(optional_params: Mapping[str, object] | None) -> int:
    queries: Final = as_object_list(optional_params.get("query")) if optional_params is not None else None
    return len(queries) if queries is not None else 1


def _hidden_region_name(hidden_params: object, region_name: str | None) -> str | None:
    hidden_region_name: Final = require_attributes(
        ATTRIBUTE_VALUE.validate_python(hidden_params), SupportsGetWithDefault, "get"
    ).get("region_name", NO_HIDDEN_VALUE)
    return hidden_region_name if hidden_region_name is None or isinstance(hidden_region_name, str) else region_name


def _inferred_model_and_provider(model: str) -> tuple[str, str | None]:
    try:
        stripped_model, provider, _, _ = litellm.get_llm_provider(model=model)
    except Exception as e:  # noqa: BLE001  # a model name with no known provider is still priced by its name
        verbose_logger.debug("search_cost() - Error inferring custom_llm_provider - %s", e)
        return model, None
    return stripped_model, provider


def _priced_search_cost(
    *,
    model: str,
    custom_llm_provider: str | None,
    region_name: str | None,
    completion_response: object | None,
    optional_params: Mapping[str, object] | None,
    configured_cost_per_query: float | None,
    service_tier: str | None,
    data_residency: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> float:
    number_of_queries: Final = 1 if custom_llm_provider == "exa_ai" else _number_of_queries(optional_params)
    search_model: Final = f"{custom_llm_provider}/search" if custom_llm_provider and "/" not in model else model
    query_cost, output_cost = (
        (
            rust_configured_search_cost(search_model, custom_llm_provider, number_of_queries, configured_cost_per_query)
            or (number_of_queries * configured_cost_per_query, 0.0)
        )
        if configured_cost_per_query is not None
        else search_provider_cost_per_query(
            model=search_model,
            custom_llm_provider=custom_llm_provider,
            number_of_queries=number_of_queries,
            optional_params=(
                {**completion_response.hidden_params, **(optional_params or {})}
                if custom_llm_provider == "exa_ai" and isinstance(completion_response, SearchResponse)
                else optional_params
            ),
            search_response=completion_response,
        )
    )
    return adjusted_stored_cost(
        original_cost=query_cost + output_cost,
        prompt_cost=query_cost,
        completion_cost=output_cost,
        tool_cost=0.0,
        additional_costs=None,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=custom_llm_provider,
        model=model,
        discount_model=model,
        region_name=region_name,
        litellm_logging_obj=litellm_logging_obj,
        usage=None,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=None,
        custom_cost_per_token=None,
        bedrock_model_info=None,
        api_base=None,
        api_key=None,
    )


def search_cost(request: CostRequest) -> float:
    """Price a search call per query, trying each model name candidate in order and returning the first that prices.

    A deployment's `input_cost_per_query` wins over the cost map when the call has custom pricing. A provider
    inferred from one candidate's model name carries over to the candidates after it.
    """
    configured_cost_per_query: Final = (
        configured_search_cost_per_query(request.litellm_logging_obj) if request.custom_pricing else None
    )
    completion_response: Final = request.completion_response
    hidden_params: Final = (
        attribute_or_none(completion_response, "_hidden_params") if request.response_carries_usage else None
    )
    provider = request.custom_llm_provider  # rebind-ok: a provider found for one candidate carries over to the next
    for candidate in request.candidates:
        try:
            if hidden_params is not None:
                provider = request.pricing_provider or require_attributes(
                    hidden_params, SupportsGetWithDefault, "get"
                ).get("custom_llm_provider", provider or None)
            if candidate.model is None:
                raise model_is_none_error(completion_response, request.litellm_logging_obj)
            model, provider = (
                _inferred_model_and_provider(candidate.model) if provider is None else (candidate.model, provider)
            )
            return _priced_search_cost(
                model=model,
                custom_llm_provider=provider,  # pyright: ignore[reportArgumentType]  # hidden params are untyped
                region_name=(
                    _hidden_region_name(hidden_params, request.region_name)
                    if hidden_params is not None
                    else request.region_name
                ),
                completion_response=completion_response,
                optional_params=request.optional_params,
                configured_cost_per_query=configured_cost_per_query,
                service_tier=request.service_tier,
                data_residency=request.data_residency,
                litellm_logging_obj=request.litellm_logging_obj,
            )
        except Exception as e:
            verbose_logger.debug("search_cost() - Error calculating cost for model=%s - %s", candidate.model, e)
            if candidate.is_last or (candidate.is_last_primary and provider != "ai21_chat"):
                raise
    raise ValueError(
        f"Unable to calculate search cost for received potential model names - {tuple(candidate.model for candidate in request.candidates)}"
    )
