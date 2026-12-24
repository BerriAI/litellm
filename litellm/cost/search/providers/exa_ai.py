import sys
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.cost.shared.rust_routes import rust_resolved_search_cost
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.base_llm.search.transformation import SearchResponse


class _ExaSurcharges(TypedDict):
    cost_per_additional_result: ReadOnly[float]
    output_cost_per_billable_unit: ReadOnly[float]


_SURCHARGES: Final = TypeAdapter(_ExaSurcharges)
EXA_AI_INCLUDED_RESULTS: Final = 10
EXA_AI_PRICING_CONTEXT: Final = "litellm_search_pricing"


def exa_ai_metadata(response: object) -> Mapping[str, object]:
    payload: Final = response.model_extra if isinstance(response, SearchResponse) else as_str_mapping(response)
    return as_str_mapping((payload or {}).get("provider_metadata")) or {}


def exa_ai_reported_cost(metadata: Mapping[str, object]) -> float | None:
    receipt: Final = as_str_mapping(metadata.get("costDollars"))
    total: Final = (receipt or {}).get("total")
    if isinstance(total, (float, int)) and not isinstance(total, bool) and 0 <= total <= sys.float_info.max:
        return float(total)
    return None


def exa_ai_returned_results(response: object) -> int | None:
    results: Final = (
        response.results
        if isinstance(response, SearchResponse)
        else as_object_list((as_str_mapping(response) or {}).get("results"))
    )
    return None if results is None else len(results)


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def exa_ai_requested_results(optional_params: Mapping[str, object]) -> int:
    return next(
        (
            requested
            for key in ("max_results", "numResults")
            if (requested := _non_negative_int(optional_params.get(key))) is not None
        ),
        EXA_AI_INCLUDED_RESULTS,
    )


def _requests_summaries(optional_params: Mapping[str, object]) -> bool:
    if optional_params.get("type") == "lite":
        return False
    contents: Final = as_str_mapping(optional_params.get("contents"))
    return contents is not None and contents.get("summary") not in (None, False)


def exa_ai_pricing_context(params: Mapping[str, object]) -> Mapping[str, object]:
    """Keep the pricing inputs, without the query, summary prompt or output schema."""
    mode: Final = params.get("type")
    results: Final = exa_ai_requested_results(params)
    return {
        **({"type": mode} if isinstance(mode, str) and mode != "auto" else {}),
        **({"max_results": results} if results != EXA_AI_INCLUDED_RESULTS else {}),
        **({"contents": {"summary": True}} if _requests_summaries(params) else {}),
    }


def exa_ai_list_price(
    base_price: float,
    optional_params: Mapping[str, object],
    rates: Mapping[str, object],
    returned_results: int | None = None,
) -> float:
    """
    List price of one Exa /search request, for responses that carry no `costDollars.total`.

    Multi-query searches are joined into a single request, so this prices one request:
    the search type's base price, a per-result charge above the results that price includes,
    and a per-page charge for each result when summaries are requested on a type that offers them.
    Exa bills the results it returned, so the requested count stands in only when no response is at hand.
    """
    results: Final = exa_ai_requested_results(optional_params) if returned_results is None else returned_results
    additional_results: Final = max(results - EXA_AI_INCLUDED_RESULTS, 0)
    summarized_pages: Final = results if _requests_summaries(optional_params) else 0
    surcharges: Final = _SURCHARGES.validate_python(rates)
    priced: Final = rust_resolved_search_cost(
        "exa_ai/search",
        "exa_ai",
        1,
        base_price,
        surcharges=(
            (additional_results, surcharges["cost_per_additional_result"]),
            (summarized_pages, surcharges["output_cost_per_billable_unit"]),
        ),
    )
    if priced is None:
        raise ValueError("the Exa search prices could not be read")
    return priced[0]
