from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final, Literal

from httpx import Response
from pydantic import BaseModel, TypeAdapter
from typing_extensions import assert_never

from litellm.cost.chat.providers.anthropic_refusal import (
    is_unbilled_anthropic_refusal,
)
from litellm.cost.chat.token_route import token_cost
from litellm.cost.image.route import image_cost
from litellm.cost.realtime.calculator import (
    responses_ws_cost_by_service_tier,
)
from litellm.cost.realtime.route import realtime_cost
from litellm.cost.rerank.route import rerank_cost
from litellm.cost.routes import (
    A2ARoute,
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
from litellm.cost.shared.candidates import (
    cost_candidates,
    first_priced_candidate_cost,
    raise_unless_a_candidate_counts_tokens,
)
from litellm.cost.shared.constants import (
    CALL_TYPES_WITH_DEDICATED_PRICING,
    SPEECH_CALL_TYPES,
)
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.logged_call import LoggedCall, logged_call, store_breakdown
from litellm.cost.shared.model_resolution import (
    LOGGED_LITELLM_PARAMS,
    base_model_for_pricing,
    base_model_pricing_provider,
    bedrock_pricing_info,
    foreign_deployment_model_info,
    get_provider_for_cost_calc,
    invoked_model_id_for_cost,
    priced_candidates_before_unpriced_rules,
    routed_model_pricing_provider,
    select_model_name_for_cost_calc,
    serving_provider,
    subscription_api_rate_model,
)
from litellm.cost.shared.model_resolution import response_api_base as _response_api_base
from litellm.cost.shared.ptu import logged_call_is_covered_by_ptu
from litellm.cost.shared.receipt import Breakdown, BreakdownRecorder, record_breakdown
from litellm.cost.shared.reported_cost import split_reported_cost_by_cost_map_ratio
from litellm.cost.shared.response_costs import (
    breakdown_total,
    provider_stated_cost_is_overridden,
    without_provider_stated_cost,
)
from litellm.cost.shared.response_usage import (
    get_response_model,
    get_usage_object,
    infer_call_type,
    normalize_service_tier,
    resolve_billable_service_tier,
    served_service_tier,
)
from litellm.cost.shared.rust_pricing import rust_priced_request_cost
from litellm.cost.speech.route import speech_cost
from litellm.cost.tools.a2a import A2ACostCalculator
from litellm.cost.tools.mcp import MCPCostCalculator
from litellm.cost.transcription.route import transcription_cost
from litellm.cost.video.route import video_cost
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    claude_subscription_covers_cost,
    claude_subscription_usage,
)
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
    Usage,
)
from litellm.utils import (
    CallTypes,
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
    call: LoggedCall | None,
    breakdown: BreakdownRecorder | None,
) -> float | None:
    if not isinstance(completion_response, BaseModel) or not hasattr(completion_response, HIDDEN_PARAMS_ATTR):
        return None
    hidden_params: Final[dict[str, object] | BaseModel] = getattr(completion_response, HIDDEN_PARAMS_ATTR)
    stated_cost: Final = get_response_cost_from_hidden_params(hidden_params)
    if stated_cost is None or breakdown_total(call, breakdown) == stated_cost:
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
    record_breakdown(
        breakdown,
        Breakdown(
            prompt_tokens_cost_usd_dollar=input_cost,
            completion_tokens_cost_usd_dollar=output_cost,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            total_cost_usd_dollar=stated_cost,
            original_cost=stated_cost,
        ),
    )
    return stated_cost


def _response_carries_usage(completion_response: object) -> bool:
    return completion_response is not None and (
        isinstance(completion_response, (BaseModel, dict))
        or isinstance(completion_response, HttpxBinaryResponseContent)
        and completion_response.usage is not None
    )


def _sets_a_speech_price(row: ModelInfo) -> bool:
    """Whether ``row`` sets a price speech is billed by. Speech is never billed per second."""
    return any(
        row.get(key) is not None
        for key in ("input_cost_per_character", "input_cost_per_token", "output_cost_per_token")
    )


def _cost_request(
    *,
    completion_response: object | None,
    provider_usage_object: Usage | None,
    response_api_base: str | None,
    model: str | None,
    prompt: str,
    messages: Sequence[object],
    completion: str | list[str] | None,  # mutable-ok: the type completion_cost accepts and token_counter reads
    total_time: float | None,
    call_type: CallTypesLiteral,
    custom_llm_provider: str | None,
    region_name: str | None,
    size: str | None,
    quality: str | None,
    n: int | None,
    custom_cost_per_token: CostPerToken | None,
    custom_cost_per_second: float | None,
    requested_model_info_override: ModelInfo | None,
    optional_params: dict[str, object] | None,  # mutable-ok: the type completion_cost accepts
    custom_pricing: bool | None,
    base_model: str | None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None,
    router_model_id: str | None,
    call: LoggedCall | None,
    breakdown: BreakdownRecorder | None,
    pricing_provider: str | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    provider_cost_is_overridden: bool,
) -> CostRequest:
    cost_per_token_usage_object: Final[Usage | None] = (
        without_provider_stated_cost(provider_usage_object)
        if custom_pricing and provider_cost_is_overridden
        else provider_usage_object
    )
    explicit_tier: Final = normalize_service_tier(service_tier)
    billable_service_tier: Final = (
        explicit_tier
        if explicit_tier is not None
        else resolve_billable_service_tier(
            requested=optional_params.get("service_tier") if optional_params is not None else None,
            served=served_service_tier(completion_response, cost_per_token_usage_object),
        )
    )

    priced_base_model: Final = base_model_for_pricing(base_model) or (
        subscription_api_rate_model(model, custom_llm_provider) if custom_pricing is not True else None
    )
    explicit_pricing: Final = custom_pricing is True or priced_base_model is not None
    caller_set_prices: Final = provider_cost_is_overridden
    custom_priced_request_model: Final = model if custom_pricing is True else None
    base_model_provider: Final = (
        base_model_pricing_provider(
            priced_base_model,
            get_provider_for_cost_calc(
                model=model,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
            ),
        )
        if priced_base_model is not None and custom_pricing is not True
        else None
    )
    pricing_provider_override: Final = base_model_provider or (
        routed_model_pricing_provider(model, get_response_model(completion_response), custom_llm_provider)
        if base_model is None and custom_pricing is not True
        else None
    )
    invoked_model_id: Final = invoked_model_id_for_cost(
        LOGGED_LITELLM_PARAMS.validate_python(optional_params) if optional_params is not None else None,
        call,
    )
    selected_model: Final = select_model_name_for_cost_calc(
        model=model,
        completion_response=completion_response,
        custom_llm_provider=pricing_provider_override or custom_llm_provider,
        custom_pricing=custom_pricing,
        base_model=priced_base_model,
        router_model_id=router_model_id,
        region_name=region_name,
        invoked_model_id=invoked_model_id,
    )

    bedrock_model_info: Final = bedrock_pricing_info(
        model or get_response_model(completion_response),
        invoked_model_id,
        get_provider_for_cost_calc(model, custom_llm_provider),
        explicit_pricing,
    )
    request_pricing_provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else None
    deployment_row: Final = (
        foreign_deployment_model_info(
            router_model_id,
            custom_pricing,
            request_pricing_provider or serving_provider(completion_response, model),
        )
        if requested_model_info_override is None and call_type not in CALL_TYPES_WITH_DEDICATED_PRICING
        else None
    )
    deployment_model_info: Final = (
        None
        if deployment_row is not None and call_type in SPEECH_CALL_TYPES and not _sets_a_speech_price(deployment_row)
        else deployment_row
    )
    model_info_override: Final = requested_model_info_override or deployment_model_info
    raw_candidates: Final = (
        (
            selected_model,
            pricing_provider_override or request_pricing_provider,
        ),
        (get_response_model(completion_response), request_pricing_provider),
        *(((model, request_pricing_provider),) if model is not None else ()),
    )
    potential_model_names: Final = (
        raw_candidates if custom_pricing is True else priced_candidates_before_unpriced_rules(raw_candidates)
    )

    return CostRequest(
        completion_response=completion_response,
        call_type=call_type,
        candidates=cost_candidates(potential_model_names, request_pricing_provider, completion_response),
        custom_llm_provider=custom_llm_provider,
        pricing_provider=pricing_provider,
        region_name=region_name,
        response_carries_usage=_response_carries_usage(completion_response),
        usage=cost_per_token_usage_object,
        messages=messages,
        prompt=prompt,
        completion=completion,
        total_time=total_time,
        size=size,
        quality=quality,
        n=n,
        optional_params=optional_params,
        custom_pricing=custom_pricing,
        custom_cost_per_token=custom_cost_per_token,
        custom_cost_per_second=custom_cost_per_second,
        caller_set_prices=caller_set_prices,
        explicit_pricing=explicit_pricing,
        custom_priced_request_model=custom_priced_request_model,
        requested_model=model,
        selected_model=selected_model,
        priced_base_model=priced_base_model,
        model_info_override=model_info_override,
        deployment_model_info=deployment_model_info,
        bedrock_model_info=bedrock_model_info,
        router_model_id=router_model_id,
        standard_built_in_tools_params=standard_built_in_tools_params,
        logged_call=call,
        breakdown=breakdown,
        service_tier=billable_service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        response_api_base=response_api_base,
        base_model=base_model,
        invoked_model_id=invoked_model_id,
        pricing_provider_override=pricing_provider_override,
    )


def _candidate_cost(request: CostRequest, price: Callable[[CostRequest, ResolvedCandidate], float]) -> float:
    rust_priced: Final = rust_priced_request_cost(request)
    if rust_priced is not None:
        return rust_priced
    return first_priced_candidate_cost(request, price)


@dataclass(frozen=True, slots=True)
class _CostCall:
    """One call to price: everything ``_price_call`` reads, with no logging object in it. ``logged_call`` is
    what the call's logging object recorded, and a breakdown is built only when it is given."""

    completion_response: object | None = None
    model: str | None = None
    prompt: str = ""
    messages: Sequence[object] = ()
    completion: str | list[str] | None = ""  # mutable-ok: the type completion_cost accepts and token_counter reads
    total_time: float | None = 0.0
    call_type: CallTypesLiteral | None = None
    custom_llm_provider: str | None = None
    region_name: str | None = None
    size: str | None = None
    quality: str | None = None
    n: int | None = None
    custom_cost_per_token: CostPerToken | None = None
    custom_cost_per_second: float | None = None
    requested_model_info_override: ModelInfo | None = None
    optional_params: dict[str, object] | None = None  # mutable-ok: the type completion_cost accepts
    custom_pricing: bool | None = None
    base_model: str | None = None
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None
    router_model_id: str | None = None
    pricing_provider: str | None = None
    service_tier: str | None = None
    data_residency: str | None = None
    vertex_location: str | None = None
    logged_call: LoggedCall | None = None
    cache_hit: bool | None = None


@dataclass(frozen=True, slots=True)
class _PricedCall:
    cost: float
    breakdown: Breakdown | None


@dataclass(frozen=True, slots=True)
class _UnpricedCall:
    """``breakdown`` is the one recorded before pricing raised ``error``, if any."""

    error: Exception
    breakdown: Breakdown | None


def _price_call(call: _CostCall) -> _PricedCall | _UnpricedCall:
    """The USD cost of a call and how it splits up. Private to cost code and takes no logging object:
    ``completion_cost``, the public entry, builds a ``_CostCall``, prices it here, and stores the breakdown on
    its logging object."""
    if call.cache_hit is True:
        return _PricedCall(cost=0.0, breakdown=None)
    if logged_call_is_covered_by_ptu(call.logged_call, call.completion_response):
        return _PricedCall(cost=0.0, breakdown=None)
    recorder: Final = None if call.logged_call is None else BreakdownRecorder()
    try:
        cost: Final = _priced_cost(
            completion_response=call.completion_response,
            model=call.model,
            prompt=call.prompt,
            messages=call.messages,
            completion=call.completion,
            total_time=call.total_time,
            call_type=call.call_type,
            custom_llm_provider=call.custom_llm_provider,
            region_name=call.region_name,
            size=call.size,
            quality=call.quality,
            n=call.n,
            custom_cost_per_token=call.custom_cost_per_token,
            custom_cost_per_second=call.custom_cost_per_second,
            requested_model_info_override=call.requested_model_info_override,
            optional_params=call.optional_params,
            custom_pricing=call.custom_pricing,
            base_model=call.base_model,
            standard_built_in_tools_params=call.standard_built_in_tools_params,
            router_model_id=call.router_model_id,
            pricing_provider=call.pricing_provider,
            service_tier=call.service_tier,
            data_residency=call.data_residency,
            vertex_location=call.vertex_location,
            call=call.logged_call,
            breakdown=recorder,
        )
    except Exception as error:  # noqa: BLE001  # returned with the breakdown recorded so far, for the caller to raise
        return _UnpricedCall(error=error, breakdown=None if recorder is None else recorder.latest)
    return _PricedCall(cost=cost, breakdown=None if recorder is None else recorder.latest)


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
    priced: Final = _price_call(
        _CostCall(
            completion_response=completion_response,
            model=model,
            prompt=prompt,
            messages=messages,
            completion=completion,
            total_time=total_time,
            call_type=call_type,
            custom_llm_provider=custom_llm_provider,
            region_name=region_name,
            size=size,
            quality=quality,
            n=n,
            custom_cost_per_token=custom_cost_per_token,
            custom_cost_per_second=custom_cost_per_second,
            requested_model_info_override=requested_model_info_override,
            optional_params=optional_params,
            custom_pricing=custom_pricing,
            base_model=base_model,
            standard_built_in_tools_params=standard_built_in_tools_params,
            router_model_id=router_model_id,
            pricing_provider=pricing_provider,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            logged_call=logged_call(litellm_logging_obj),
            cache_hit=cache_hit,
        )
    )
    store_breakdown(litellm_logging_obj, priced.breakdown)
    if isinstance(priced, _UnpricedCall):
        raise priced.error
    return priced.cost


def _priced_cost(
    completion_response: object | None,
    model: str | None,
    prompt: str,
    messages: Sequence[object],
    completion: str | list[str] | None,  # mutable-ok: the type completion_cost accepts and token_counter reads
    total_time: float | None,
    call_type: CallTypesLiteral | None,
    custom_llm_provider: str | None,
    region_name: str | None,
    size: str | None,
    quality: str | None,
    n: int | None,
    custom_cost_per_token: CostPerToken | None,
    custom_cost_per_second: float | None,
    requested_model_info_override: ModelInfo | None,
    optional_params: dict[str, object] | None,  # mutable-ok: the type completion_cost accepts
    custom_pricing: bool | None,
    base_model: str | None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None,
    router_model_id: str | None,
    pricing_provider: str | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    call: LoggedCall | None,
    breakdown: BreakdownRecorder | None,
) -> float:
    # A request price is a set of rates, so it still runs through the route below. It only stops the provider's total.
    provider_cost_is_overridden: Final = provider_stated_cost_is_overridden(
        custom_pricing=custom_pricing,
        custom_cost_per_token=custom_cost_per_token,
        custom_cost_per_second=custom_cost_per_second,
        requested_model_info_override=requested_model_info_override,
        request_set_prices=call is not None and call.prices_set_by_request,
        router_model_id=router_model_id,
        call_type=infer_call_type(call_type, completion_response),
    )
    if not provider_cost_is_overridden and not custom_pricing and custom_llm_provider in (None, "anthropic"):
        details: Final = as_str_mapping(None if call is None else call.model_call_details)
        if claude_subscription_covers_cost(
            claude_subscription_usage(details or {"custom_llm_provider": custom_llm_provider}, completion_response)
        ):
            return 0.0
    if not provider_cost_is_overridden:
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
            call=call,
            breakdown=breakdown,
        )
        if stated_cost is not None:
            return stated_cost

    response_api_base: Final = _response_api_base(completion_response)
    call_type = infer_call_type(call_type, completion_response) or "completion"
    if isinstance(completion_response, DecisionsResponse) and completion_response.usage is None:
        raise ValueError("Cannot calculate Decisions cost: provider did not report usage")
    routed_provider: Final = custom_llm_provider
    if pricing_provider is not None:
        custom_llm_provider = pricing_provider  # rebind-ok: model_info.pricing_provider overrides the routing provider for cost-map lookups

    if call_type == CallTypes.aresponses_websocket.value and isinstance(
        completion_response, LiteLLMRealtimeStreamLoggingObject
    ):
        ws_tier_cost: Final = responses_ws_cost_by_service_tier(
            completion_response,
            partial(
                _priced_cost,
                model=model,
                prompt=prompt,
                messages=messages,
                completion=completion,
                total_time=total_time,
                call_type=call_type,
                custom_llm_provider=custom_llm_provider,
                region_name=region_name,
                size=size,
                quality=quality,
                n=n,
                custom_cost_per_token=custom_cost_per_token,
                requested_model_info_override=requested_model_info_override,
                custom_cost_per_second=custom_cost_per_second,
                optional_params=optional_params,
                custom_pricing=custom_pricing,
                base_model=base_model,
                pricing_provider=pricing_provider,
                standard_built_in_tools_params=standard_built_in_tools_params,
                router_model_id=router_model_id,
                call=call,
                breakdown=breakdown,
                service_tier=service_tier,
                data_residency=data_residency,
                vertex_location=vertex_location,
            ),
        )
        if ws_tier_cost is not None:
            return ws_tier_cost

    provider_usage_object: Final = get_usage_object(completion_response=completion_response)
    if is_unbilled_anthropic_refusal(completion_response, model, routed_provider, provider_usage_object):
        return 0.0

    request: Final = _cost_request(
        completion_response=completion_response,
        provider_usage_object=provider_usage_object,
        response_api_base=response_api_base,
        model=model,
        prompt=prompt,
        messages=messages,
        completion=completion,
        total_time=total_time,
        call_type=call_type,
        custom_llm_provider=custom_llm_provider,
        region_name=region_name,
        size=size,
        quality=quality,
        n=n,
        custom_cost_per_token=custom_cost_per_token,
        custom_cost_per_second=custom_cost_per_second,
        requested_model_info_override=requested_model_info_override,
        optional_params=optional_params,
        custom_pricing=custom_pricing,
        base_model=base_model,
        standard_built_in_tools_params=standard_built_in_tools_params,
        router_model_id=router_model_id,
        call=call,
        breakdown=breakdown,
        pricing_provider=pricing_provider,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        provider_cost_is_overridden=provider_cost_is_overridden,
    )
    match cost_route(request.call_type):
        case A2ARoute():
            raise_unless_a_candidate_counts_tokens(request, requires_model=False)
            return A2ACostCalculator.calculate_a2a_cost(None if call is None else call.required_model_call_details())
        case McpRoute():
            raise_unless_a_candidate_counts_tokens(request, requires_model=True)
            return MCPCostCalculator.calculate_mcp_tool_call_cost(
                None if call is None else call.required_model_call_details()
            )
        case SearchRoute():
            return search_cost(request)
        case RerankRoute():
            return _candidate_cost(request, rerank_cost)
        case SpeechRoute():
            return _candidate_cost(request, speech_cost)
        case TranscriptionRoute():
            return _candidate_cost(request, transcription_cost)
        case ImageRoute():
            return _candidate_cost(request, image_cost)
        case VideoRoute():
            return _candidate_cost(request, video_cost)
        case RealtimeRoute():
            return _candidate_cost(request, realtime_cost)
        case TokenRoute():
            return _candidate_cost(request, token_cost)
        case unreachable:  # pyright: ignore[reportUnnecessaryComparison]  # exhaustiveness check, never matches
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
