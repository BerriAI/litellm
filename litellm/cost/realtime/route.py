from __future__ import annotations

from litellm.cost.chat.token_route import token_cost
from litellm.cost.realtime.calculator import realtime_stream_cost
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject


def realtime_cost(request: CostRequest, resolved: ResolvedCandidate) -> float:
    if not isinstance(request.completion_response, LiteLLMRealtimeStreamLoggingObject):
        return token_cost(request, resolved)
    if request.usage is None or resolved.custom_llm_provider is None:
        raise ValueError(
            f"usage object and custom_llm_provider must be provided for realtime stream cost calculation. Got cost_per_token_usage_object={request.usage}, custom_llm_provider={resolved.custom_llm_provider}"
        )
    return realtime_stream_cost(
        results=request.completion_response.results,
        combined_usage_object=request.usage,
        custom_llm_provider=resolved.custom_llm_provider,
        litellm_model_name=resolved.model,
        data_residency=request.data_residency,
        model_call_details=None if request.logged_call is None else request.logged_call.model_call_details,
        breakdown=request.breakdown,
        custom_pricing_model=request.selected_model if request.custom_pricing else None,
        base_pricing_model=(
            request.selected_model if request.priced_base_model is not None and not request.custom_pricing else None
        ),
        deployment_models=(request.priced_base_model, request.requested_model),
        token_model_info=request.model_info_override,
    )
