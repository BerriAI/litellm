from typing import Final

from litellm.cost.chat.calculator import (
    ChatCostCalculator,
    ChatCostRequest,
    GenericChatCostCalculator,
    ProviderChatCostCalculator,
)
from litellm.cost.shared.duration import per_second_pricing_cost as _per_second_pricing_cost
from litellm.cost.shared.model_resolution import bedrock_pricing_info as _bedrock_pricing_info
from litellm.cost.shared.request import PreparedCostRequest

_CHAT_COST_CALCULATOR: Final[ChatCostCalculator] = ProviderChatCostCalculator(GenericChatCostCalculator())


def chat_cost(prepared: PreparedCostRequest) -> tuple[float, float]:
    request: Final = prepared.request
    per_second: Final = _per_second_pricing_cost(
        model=prepared.model,
        custom_llm_provider=prepared.custom_llm_provider,
        response_time_ms=request.response_time_ms,
        audio_seconds=request.audio_transcription_file_duration,
        api_base=request.api_base,
        api_key=request.api_key,
    )
    if per_second is not None:
        return per_second
    return _CHAT_COST_CALCULATOR.calculate(
        ChatCostRequest(
            model=prepared.model,
            provider_model=prepared.provider_model,
            custom_llm_provider=prepared.custom_llm_provider,
            usage=prepared.usage,
            call_type=request.call_type,
            response_time_ms=request.response_time_ms,
            prompt_characters=request.prompt_characters,
            completion_characters=request.completion_characters,
            request_model=request.request_model,
            service_tier=request.service_tier,
            data_residency=request.data_residency,
            vertex_location=request.vertex_location,
            model_info=(
                request.bedrock_model_info or _bedrock_pricing_info(prepared.model, None, "bedrock", False)
                if prepared.custom_llm_provider == "bedrock"
                else None
            ),
            api_base=request.api_base,
            api_key=request.api_key,
        )
    )
