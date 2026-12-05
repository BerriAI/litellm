from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from litellm.cost.chat.calculator import BilledUnits, TokenBilling, token_billed_units, token_cost_billed_by
from litellm.cost.transcription.calculator import transcription_duration_for_cost

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest
    from litellm.cost.shared.candidates import Candidate
    from litellm.cost.shared.response_usage import ResponseTokenCounts


def _transcription_billed_units(
    request: CostRequest,
    counts: ResponseTokenCounts,
    candidate: Candidate,
) -> BilledUnits:
    return replace(
        token_billed_units(request, counts, candidate),
        audio_transcription_file_duration=transcription_duration_for_cost(request.completion_response),
    )


_TRANSCRIPTION_BILLING: Final = TokenBilling(
    units=_transcription_billed_units,
    reported_cost_applies=lambda _request, _candidate: True,
)


def transcription_call_cost(request: CostRequest) -> float:
    return token_cost_billed_by(request, _TRANSCRIPTION_BILLING)
