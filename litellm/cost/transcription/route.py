from __future__ import annotations

from litellm.cost.chat.token_route import token_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.transcription.calculator import transcription_duration_for_cost


def transcription_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    return token_cost(
        request,
        resolved,
        audio_transcription_file_duration=transcription_duration_for_cost(request.completion_response),
    )
