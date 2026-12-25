from __future__ import annotations

from litellm.cost.chat.token_route import token_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.speech.calculator import speech_billed_characters
from litellm.types.llms.openai import HttpxBinaryResponseContent


def speech_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    return token_cost(
        request,
        resolved,
        prompt_characters=speech_billed_characters(
            request.completion_response
            if isinstance(request.completion_response, HttpxBinaryResponseContent)
            else None,
            request.prompt,
            resolved.custom_llm_provider,
        ),
    )
