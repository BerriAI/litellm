import sys
from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.search.transformation import SearchResponse


def exa_ai_reported_cost(response: object) -> float | None:
    payload: Final = response.model_extra if isinstance(response, SearchResponse) else as_str_mapping(response)
    metadata: Final = as_str_mapping((payload or {}).get("provider_metadata"))
    receipt: Final = as_str_mapping((metadata or {}).get("costDollars"))
    total: Final = (receipt or {}).get("total")
    if isinstance(total, (float, int)) and not isinstance(total, bool) and 0 <= total <= sys.float_info.max:
        return float(total)
    return None


EXA_AI_INCLUDED_RESULTS: Final = 10
EXA_AI_ADDITIONAL_RESULT_COST: Final = 0.001
EXA_AI_SUMMARY_COST_PER_PAGE: Final = 0.001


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


def exa_ai_list_price(base_price: float, optional_params: Mapping[str, object]) -> float:
    """
    List price of one Exa /search request, for responses that carry no `costDollars.total`.

    Multi-query searches are joined into a single request, so this prices one request:
    the search type's base price, a per-result charge above the results that price includes,
    and a per-page charge for each requested result when summaries are requested on a type that offers them.
    """
    results: Final = exa_ai_requested_results(optional_params)
    additional_results: Final = max(results - EXA_AI_INCLUDED_RESULTS, 0)
    summarized_pages: Final = results if _requests_summaries(optional_params) else 0
    return (
        base_price
        + additional_results * EXA_AI_ADDITIONAL_RESULT_COST
        + summarized_pages * EXA_AI_SUMMARY_COST_PER_PAGE
    )
