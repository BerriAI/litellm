from __future__ import annotations

from typing import Final

from litellm.cost.chat.token_route import token_cost
from litellm.cost.rerank.calculator import billed_search_units, response_billed_units
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate


def rerank_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    billed_units: Final = response_billed_units(request.completion_response)
    return token_cost(
        request,
        resolved,
        completion_tokens=billed_search_units(billed_units) if billed_units is not None else None,
        rerank_billed_units=billed_units,
    )
