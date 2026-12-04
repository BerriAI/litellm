from typing import Final

from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.chat.request import chat_cost
from litellm.cost.decisions.calculator import decisions_cost
from litellm.cost.ocr.calculator import OCRPricing, ocr_cost
from litellm.cost.rerank.calculator import rerank_cost
from litellm.cost.search.calculator import search_provider_cost_per_query
from litellm.cost.shared.decisions_pricing import is_decisions_call_type
from litellm.cost.shared.request import CostRequest, prepare_cost_request
from litellm.cost.speech.calculator import speech_cost
from litellm.cost.transcription.calculator import calculate_transcription_cost
from litellm.cost.vector_store_search.calculator import vector_store_search_cost
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CallTypesLiteral, ModelInfo, Usage
from litellm.utils import CallTypes, CostPerToken


def cost_per_token(
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    response_time_ms: float | None = 0.0,
    custom_llm_provider: str | None = None,
    region_name: object = None,
    prompt_characters: int | None = None,
    completion_characters: int | None = None,
    cache_creation_input_tokens: int | None = 0,
    cache_read_input_tokens: int | None = 0,
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
    number_of_queries: int | None = None,
    usage_object: Usage | None = None,
    rerank_billed_units: RerankBilledUnits | None = None,
    call_type: CallTypesLiteral = "completion",
    audio_transcription_file_duration: float = 0.0,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    response: object | None = None,
    request_model: str | None = None,
    custom_model_info: OCRPricing | None = None,
    bedrock_model_info: ModelInfo | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> tuple[float, float]:
    prepared: Final = prepare_cost_request(
        CostRequest(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            response_time_ms=response_time_ms,
            custom_llm_provider=custom_llm_provider,
            region_name=region_name,
            prompt_characters=prompt_characters,
            completion_characters=completion_characters,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            custom_cost_per_token=custom_cost_per_token,
            custom_cost_per_second=custom_cost_per_second,
            requested_model_info_override=requested_model_info_override,
            number_of_queries=number_of_queries,
            usage_object=usage_object,
            rerank_billed_units=rerank_billed_units,
            call_type=call_type,
            audio_transcription_file_duration=audio_transcription_file_duration,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            response=response,
            request_model=request_model,
            custom_model_info=custom_model_info,
            bedrock_model_info=bedrock_model_info,
            api_base=api_base,
            api_key=api_key,
        )
    )
    if isinstance(prepared, tuple):
        return prepared
    if is_decisions_call_type(call_type):
        decision_cost: Final = decisions_cost(prepared)
        if decision_cost is not None:
            return decision_cost
    if call_type in ("speech", "aspeech"):
        return speech_cost(prepared)
    if call_type in ("rerank", "arerank"):
        return rerank_cost(prepared.model, prepared.custom_llm_provider, rerank_billed_units)
    if call_type in ("vector_store_search", "avector_store_search"):
        return vector_store_search_cost(prepared.model, prepared.custom_llm_provider, response)
    if call_type in ("ocr", "aocr"):
        return ocr_cost(prepared.model, prepared.custom_llm_provider, response, custom_model_info)
    if call_type in ("retrieve_batch", "aretrieve_batch", CallTypes.retrieve_batch, CallTypes.aretrieve_batch):
        return batch_cost_calculator(
            prepared.usage,
            prepared.model,
            prepared.custom_llm_provider,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
    if call_type in ("transcription", "atranscription"):
        return calculate_transcription_cost(prepared)
    if call_type in ("search", "asearch"):
        return search_provider_cost_per_query(
            model=prepared.model,
            custom_llm_provider=prepared.custom_llm_provider,
            number_of_queries=number_of_queries or 1,
            optional_params=getattr(response, "_hidden_params", None) if response else None,
            search_response=response if isinstance(response, SearchResponse) else None,
        )
    return chat_cost(prepared)
