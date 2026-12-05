from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from httpx import Response
from pydantic import BaseModel, TypeAdapter
from typing_extensions import assert_never

from litellm.cost.chat.calculator import token_cost
from litellm.cost.image.response import image_cost
from litellm.cost.realtime.calculator import realtime_cost
from litellm.cost.rerank.route import rerank_call_cost
from litellm.cost.routes import (
    A2ARoute,
    CostRequest,
    ImageRoute,
    McpRoute,
    RealtimeRoute,
    RerankRoute,
    SearchRoute,
    SpeechRoute,
    TokenRoute,
    TranscriptionRoute,
    VideoRoute,
    cost_route,
)
from litellm.cost.search.calculator import search_cost
from litellm.cost.shared.model_resolution import (
    select_model_name_for_cost_calc,
)
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj
from litellm.cost.shared.reported_cost import split_reported_cost_by_cost_map_ratio
from litellm.cost.shared.response_costs import (
    breakdown_total,
)
from litellm.cost.shared.response_usage import (
    get_usage_object,
    infer_call_type,
)
from litellm.cost.speech.route import speech_call_cost
from litellm.cost.transcription.route import transcription_call_cost
from litellm.cost.video.calculator import video_cost
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse
from litellm.types.extraction import ExtractionResponse
from litellm.types.llms.openai import HttpxBinaryResponseContent, OpenAIModerationResponse, ResponsesAPIResponse
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    CallTypesLiteral,
    LiteLLMRealtimeStreamLoggingObject,
    ModelInfo,
    StandardBuiltInToolsParams,
)
from litellm.utils import (
    CostPerToken,
    EmbeddingResponse,
    ImageResponse,
    ModelResponse,
    TextCompletionResponse,
    TranscriptionResponse,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def _header_stated_cost(
    *,
    completion_response: object,
    model: str | None,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    base_model: str | None,
    router_model_id: str | None,
    region_name: str | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> float | None:
    if not isinstance(completion_response, BaseModel) or not hasattr(completion_response, HIDDEN_PARAMS_ATTR):
        return None
    hidden_params: Final[dict[str, object] | BaseModel] = getattr(completion_response, HIDDEN_PARAMS_ATTR)
    stated_cost: Final = get_response_cost_from_hidden_params(hidden_params)
    if stated_cost is None or breakdown_total(litellm_logging_obj) == stated_cost:
        return stated_cost
    priced_model: Final = select_model_name_for_cost_calc(
        model=model,
        completion_response=completion_response,
        custom_llm_provider=custom_llm_provider,
        base_model=base_model,
        router_model_id=router_model_id,
        region_name=region_name,
    )
    input_cost, output_cost = split_reported_cost_by_cost_map_ratio(
        reported_total=stated_cost,
        model=priced_model or model,
        custom_llm_provider=pricing_provider or custom_llm_provider,
        usage=get_usage_object(completion_response),
        call_type=call_type,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=input_cost,
        completion_tokens_cost_usd_dollar=output_cost,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=stated_cost,
        original_cost=stated_cost,
    )
    return stated_cost


def completion_cost(
    completion_response: object | None = None,
    model: str | None = None,
    prompt: str = "",
    messages: Sequence[object] = [],
    completion: str | list[str] | None = "",
    total_time: float | None = 0.0,  # used for replicate, sagemaker
    call_type: CallTypesLiteral | None = None,
    ### REGION ###
    custom_llm_provider: str | None = None,
    region_name: str | None = None,  # used for bedrock pricing
    ### IMAGE GEN ###
    size: str | None = None,
    quality: str | None = None,
    n: int | None = None,  # number of images
    ### CUSTOM PRICING ###
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
    optional_params: dict[str, object] | None = None,
    custom_pricing: bool | None = None,
    base_model: str | None = None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
    litellm_model_name: str | None = None,
    router_model_id: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    pricing_provider: str | None = None,
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
    cache_hit: bool | None = None,
) -> float:
    """
    Return the USD cost of a LiteLLM call.

    Pass `completion_response` to price a response LiteLLM returned. Without one, pass `model` plus
    `messages` / `prompt` and `completion`, and token counts are computed from the text. Prices come from
    `litellm.model_cost` unless `custom_cost_per_token` or `custom_cost_per_second` is given, or the provider
    stated the cost in the `llm_provider-x-litellm-response-cost` header, which is used as is unless the caller
    set its own prices. A cache hit costs 0. `total_time`
    is in milliseconds and only matters for per-second pricing such as Replicate and SageMaker.

    Raises if no candidate model name resolves to pricing. Register the model via `litellm.register_model`
    or add it to model_prices_and_context_window.json.
    """
    if cache_hit is True:
        return 0.0

    caller_passed_prices: Final = (
        bool(custom_pricing)
        or custom_cost_per_token is not None
        or custom_cost_per_second is not None
        or requested_model_info_override is not None
    )
    if not caller_passed_prices:
        stated_cost: Final = _header_stated_cost(
            completion_response=completion_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            pricing_provider=pricing_provider,
            base_model=base_model,
            router_model_id=router_model_id,
            region_name=region_name,
            call_type=call_type,
            service_tier=service_tier,
            data_residency=data_residency,
            litellm_logging_obj=litellm_logging_obj,
        )
        if stated_cost is not None:
            return stated_cost

    request: Final = CostRequest(
        call_type=infer_call_type(call_type, completion_response) or "completion",
        litellm_logging_obj=litellm_logging_obj,
        completion_response=completion_response,
        model=model,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=pricing_provider,
        region_name=region_name,
        optional_params=optional_params,
        custom_pricing=custom_pricing,
        base_model=base_model,
        router_model_id=router_model_id,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        size=size,
        quality=quality,
        n=n,
        requested_model_info_override=requested_model_info_override,
        prompt=prompt,
        messages=messages,
        completion=completion,
        total_time=total_time,
        custom_cost_per_token=custom_cost_per_token,
        custom_cost_per_second=custom_cost_per_second,
        standard_built_in_tools_params=standard_built_in_tools_params,
    )
    match cost_route(request):
        case A2ARoute():
            from litellm.cost.tools.a2a import A2ACostCalculator

            return A2ACostCalculator.calculate_a2a_cost(litellm_logging_obj=request.litellm_logging_obj)
        case McpRoute():
            from litellm.cost.tools.mcp import MCPCostCalculator

            return MCPCostCalculator.calculate_mcp_tool_call_cost(litellm_logging_obj=request.litellm_logging_obj)
        case SearchRoute():
            return search_cost(request)
        case ImageRoute(response=image_response):
            return image_cost(request, image_response)
        case VideoRoute():
            return video_cost(request)
        case RealtimeRoute(response=realtime_response):
            return realtime_cost(request, realtime_response)
        case RerankRoute():
            return rerank_call_cost(request)
        case SpeechRoute():
            return speech_call_cost(request)
        case TranscriptionRoute():
            return transcription_call_cost(request)
        case TokenRoute():
            return token_cost(request)
        case _ as unreachable:
            assert_never(unreachable)


_ADDITIONAL_HEADERS: Final = TypeAdapter(Mapping[str, object])


def get_response_cost_from_hidden_params(
    hidden_params: Mapping[str, object] | BaseModel,
) -> float | None:
    """
    Return the USD cost the provider stated in the `llm_provider-x-litellm-response-cost` header of a
    response's `_hidden_params`, or None when the header is missing, not a number, negative, or not finite.
    """
    params: Final[Mapping[str, object]] = (
        hidden_params.model_dump() if isinstance(hidden_params, BaseModel) else hidden_params
    )
    additional_headers: Final = params.get("additional_headers")
    if not isinstance(additional_headers, Mapping):
        return None
    headers: Final = _ADDITIONAL_HEADERS.validate_python(additional_headers)
    return _billable_header_cost(headers.get("llm_provider-x-litellm-response-cost"))


def _billable_header_cost(value: object) -> float | None:
    if not isinstance(value, (str, int, float)):
        return None
    try:
        cost: Final = float(value)
    except ValueError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def response_cost_calculator(
    response_object: ModelResponse
    | EmbeddingResponse
    | ImageResponse
    | TranscriptionResponse
    | TextCompletionResponse
    | HttpxBinaryResponseContent
    | RerankResponse
    | ResponsesAPIResponse
    | LiteLLMRealtimeStreamLoggingObject
    | OpenAIModerationResponse
    | Response
    | SearchResponse
    | DecisionsResponse
    | OpenAIDecisionResponse
    | ExtractionResponse,
    model: str,
    custom_llm_provider: str | None,
    call_type: Literal[
        "embedding",
        "aembedding",
        "completion",
        "acompletion",
        "atext_completion",
        "text_completion",
        "image_generation",
        "aimage_generation",
        "moderation",
        "amoderation",
        "atranscription",
        "transcription",
        "aspeech",
        "speech",
        "rerank",
        "arerank",
        "search",
        "asearch",
        "decisions",
        "adecisions",
        "systemone",
        "asystemone",
        "extraction",
        "aextraction",
    ],
    optional_params: dict[str, object],
    cache_hit: bool | None = None,
    base_model: str | None = None,
    custom_pricing: bool | None = None,
    prompt: str = "",
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
    litellm_model_name: str | None = None,
    router_model_id: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    pricing_provider: str | None = None,
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
    region_name: str | None = None,
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
) -> float:
    """
    Return `completion_cost` for a finished call. Kept for its public signature, which takes `response_object`
    first and requires `optional_params`.
    """
    return completion_cost(
        completion_response=response_object,
        model=model,
        call_type=call_type,
        custom_llm_provider=custom_llm_provider,
        optional_params=optional_params,
        custom_pricing=custom_pricing,
        base_model=base_model,
        custom_cost_per_token=custom_cost_per_token,
        requested_model_info_override=requested_model_info_override,
        custom_cost_per_second=custom_cost_per_second,
        prompt=prompt,
        standard_built_in_tools_params=standard_built_in_tools_params,
        litellm_model_name=litellm_model_name,
        router_model_id=router_model_id,
        litellm_logging_obj=litellm_logging_obj,
        pricing_provider=pricing_provider,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        region_name=region_name,
        cache_hit=cache_hit,
    )
