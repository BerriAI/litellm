from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from litellm.cost.chat.calculator import BilledUnits, TokenBilling, token_billed_units, token_cost_billed_by
from litellm.cost.rerank.calculator import has_registered_rerank_price
from litellm.types.rerank import RerankBilledUnits, RerankResponse

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest
    from litellm.cost.shared.candidates import Candidate
    from litellm.cost.shared.response_usage import ResponseTokenCounts


def _rerank_billed_units(request: CostRequest, counts: ResponseTokenCounts, candidate: Candidate) -> BilledUnits:
    units: Final = token_billed_units(request, counts, candidate)
    if not isinstance(request.completion_response, RerankResponse):
        return units
    billed_units: Final[RerankBilledUnits] = (request.completion_response.meta or {}).get("billed_units") or {}
    return replace(
        units,
        completion_tokens=billed_units.get("search_units") or 1,
        rerank_billed_units=RerankBilledUnits(
            search_units=billed_units.get("search_units"), total_tokens=billed_units.get("total_tokens")
        ),
    )


def _reported_cost_applies(request: CostRequest, candidate: Candidate) -> bool:
    return not has_registered_rerank_price(request.call_type, candidate.model, candidate.custom_llm_provider)


_RERANK_BILLING: Final = TokenBilling(units=_rerank_billed_units, reported_cost_applies=_reported_cost_applies)


def rerank_call_cost(request: CostRequest) -> float:
    return token_cost_billed_by(request, _RERANK_BILLING)
