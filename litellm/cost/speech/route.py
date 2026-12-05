from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from litellm.cost.chat.calculator import BilledUnits, TokenBilling, token_billed_units, token_cost_billed_by
from litellm.cost.speech.calculator import speech_billed_characters
from litellm.types.llms.openai import HttpxBinaryResponseContent

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest
    from litellm.cost.shared.candidates import Candidate
    from litellm.cost.shared.response_usage import ResponseTokenCounts


def _speech_billed_units(
    request: CostRequest,
    counts: ResponseTokenCounts,
    candidate: Candidate,
) -> BilledUnits:
    return replace(
        token_billed_units(request, counts, candidate),
        prompt_characters=speech_billed_characters(
            request.completion_response
            if isinstance(request.completion_response, HttpxBinaryResponseContent)
            else None,
            request.prompt,
            candidate.custom_llm_provider,
        ),
    )


_SPEECH_BILLING: Final = TokenBilling(
    units=_speech_billed_units,
    reported_cost_applies=lambda _request, _candidate: True,
)


def speech_call_cost(request: CostRequest) -> float:
    return token_cost_billed_by(request, _SPEECH_BILLING)
