from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from httpx import Response
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.cost.chat.providers.anthropic_refusal import (
    is_unbilled_anthropic_refusal as _is_unbilled_anthropic_refusal,
)
from litellm.cost.chat.providers.replicate import get_replicate_completion_pricing
from litellm.cost.dispatch import cost_per_token
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.image.response import image_response_cost as _image_response_cost
from litellm.cost.ocr.calculator import ocr_model_info as _ocr_model_info
from litellm.cost.realtime.calculator import handle_realtime_stream_cost_calculation
from litellm.cost.realtime.calculator import (
    split_responses_ws_logging_object_by_service_tier as _split_responses_ws_logging_object_by_service_tier,
)
from litellm.cost.shared.constants import A2A_CALL_TYPES as _A2A_CALL_TYPES
from litellm.cost.shared.constants import AREALTIME_CALL_TYPE as _AREALTIME_CALL_TYPE
from litellm.cost.shared.constants import ATTRIBUTE_VALUE as _ATTRIBUTE_VALUE
from litellm.cost.shared.constants import CALL_TYPES_WITH_DEDICATED_PRICING as _CALL_TYPES_WITH_DEDICATED_PRICING
from litellm.cost.shared.constants import MCP_CALL_TYPE as _MCP_CALL_TYPE
from litellm.cost.shared.constants import NO_HIDDEN_VALUE as _NO_HIDDEN_VALUE
from litellm.cost.shared.constants import RERANK_CALL_TYPES as _RERANK_CALL_TYPES
from litellm.cost.shared.constants import SEARCH_CALL_TYPES as _SEARCH_CALL_TYPES
from litellm.cost.shared.constants import SPEECH_CALL_TYPES as _SPEECH_CALL_TYPES
from litellm.cost.shared.constants import TRANSCRIPTION_CALL_TYPES as _TRANSCRIPTION_CALL_TYPES
from litellm.cost.shared.constants import VIDEO_CALL_TYPES as _VIDEO_CALL_TYPES
from litellm.cost.shared.constants import SupportsGetWithDefault as _SupportsGetWithDefault
from litellm.cost.shared.model_resolution import LOGGED_LITELLM_PARAMS as _LOGGED_LITELLM_PARAMS
from litellm.cost.shared.model_resolution import ai21_catalog_candidates as _ai21_catalog_candidates
from litellm.cost.shared.model_resolution import (
    base_model_for_pricing,
    cost_map_entry_prices_anything,
    is_azure_model_router,
    select_model_name_for_cost_calc,
)
from litellm.cost.shared.model_resolution import base_model_pricing_provider as _base_model_pricing_provider
from litellm.cost.shared.model_resolution import bedrock_pricing_info as _bedrock_pricing_info
from litellm.cost.shared.model_resolution import configured_search_cost_per_query as _configured_search_cost_per_query
from litellm.cost.shared.model_resolution import deployment_model_info as _deployment_model_info
from litellm.cost.shared.model_resolution import foreign_deployment_model_info as _foreign_deployment_model_info
from litellm.cost.shared.model_resolution import get_provider_for_cost_calc as _get_provider_for_cost_calc
from litellm.cost.shared.model_resolution import invoked_model_id_for_cost as _invoked_model_id_for_cost
from litellm.cost.shared.model_resolution import (
    priced_candidates_before_unpriced_rules as _priced_candidates_before_unpriced_rules,
)
from litellm.cost.shared.model_resolution import (
    pricing_provider_for_cost_candidate as _pricing_provider_for_cost_candidate,
)
from litellm.cost.shared.model_resolution import request_api_base as _request_api_base
from litellm.cost.shared.model_resolution import request_api_key as _request_api_key
from litellm.cost.shared.model_resolution import response_api_base as _response_api_base
from litellm.cost.shared.model_resolution import routed_model_pricing_provider as _routed_model_pricing_provider
from litellm.cost.shared.model_resolution import serving_provider as _serving_provider
from litellm.cost.shared.model_resolution import subscription_api_rate_model as _subscription_api_rate_model
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.provider_costs import get_additional_costs as _get_additional_costs
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.cost.shared.response_costs import adjusted_stored_cost as _adjusted_stored_cost
from litellm.cost.shared.response_costs import breakdown_total as _breakdown_total
from litellm.cost.shared.response_costs import model_is_none_error as _model_is_none_error
from litellm.cost.shared.response_costs import response_time_ms_for_cost as _response_time_ms_for_cost
from litellm.cost.shared.response_costs import without_provider_stated_cost as _without_provider_stated_cost
from litellm.cost.shared.response_usage import decisions_usage as _decisions_usage
from litellm.cost.shared.response_usage import extraction_usage as _extraction_usage
from litellm.cost.shared.response_usage import get_response_model as _get_response_model
from litellm.cost.shared.response_usage import get_usage_object, infer_call_type
from litellm.cost.shared.response_usage import is_known_usage_objects as _is_known_usage_objects
from litellm.cost.shared.response_usage import normalize_service_tier as _normalize_service_tier
from litellm.cost.shared.response_usage import resolve_billable_service_tier as _resolve_billable_service_tier
from litellm.cost.shared.response_usage import served_image_service_tier as _served_image_service_tier
from litellm.cost.shared.response_usage import served_service_tier as _served_service_tier
from litellm.cost.shared.response_usage import usage_from_model as _usage_from_model
from litellm.cost.shared.rust_pricing import rust_priced_cost
from litellm.cost.shared.tool_call_cost_tracking import StandardBuiltInToolCostTracking
from litellm.cost.shared.usage import InteractionsUsageObjectTransformation, TranscriptionUsageObjectTransformation
from litellm.cost.speech.calculator import speech_billed_characters as _speech_billed_characters
from litellm.cost.transcription.calculator import transcription_duration_for_cost as _transcription_duration_for_cost
from litellm.cost.video.calculator import (
    ProviderVideoGenerationCostCalculator,
    VideoGenerationCostCalculator,
    VideoGenerationCostRequest,
)
from litellm.litellm_core_utils.core_helpers import attribute_or_none, billed_usage_cost, require_attributes
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.token_counter import input_audio_tokens
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.decisions import DecisionsResponse, DecisionsUsage, OpenAIDecisionResponse, OpenAIDecisionUsage
from litellm.types.extraction import ExtractionResponse, ExtractionUsage
from litellm.types.llms.openai import HttpxBinaryResponseContent, OpenAIModerationResponse, ResponsesAPIResponse
from litellm.types.rerank import RerankBilledUnits, RerankResponse
from litellm.types.utils import (
    CallTypesLiteral,
    LiteLLMRealtimeStreamLoggingObject,
    ModelInfo,
    PromptTokensDetailsWrapper,
    StandardBuiltInToolsParams,
    TranscriptionUsageDurationObject,
    TranscriptionUsageTokensObject,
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
    provider_matched_runtime_model_cost_registrations,
    token_counter,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject

_VIDEO_COST_CALCULATOR: Final[VideoGenerationCostCalculator] = ProviderVideoGenerationCostCalculator()


def _cost_map_priced_input_output(
    model: str | None,
    custom_llm_provider: str | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float]:
    if not model or usage is None:
        return 0.0, 0.0
    try:
        return cost_per_token(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage_object=usage,
            call_type=call_type or "completion",
            service_tier=service_tier,
            data_residency=data_residency,
        )
    except Exception as pricing_error:  # noqa: BLE001  # cost_per_token raises plain Exception for an unmapped model
        verbose_logger.debug("No cost map price for reported-cost split of %s: %s", model, pricing_error)
        return 0.0, 0.0


def split_reported_cost_by_cost_map_ratio(
    reported_total: float,
    model: str | None,
    custom_llm_provider: str | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float]:
    """Apportions a provider-reported total between input and output in the ratio litellm's own cost map would
    price the same usage, so a per-input-token model books the whole total on input. Unmapped or zero-priced
    usage keeps the whole total on output."""
    priced_input, priced_output = _cost_map_priced_input_output(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        call_type=call_type,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    priced_total: Final = priced_input + priced_output
    if priced_total <= 0:
        return 0.0, reported_total
    input_cost: Final = reported_total * (priced_input / priced_total)
    return input_cost, reported_total - input_cost


def adjusted_provider_billed_cost(
    reported_cost: float,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    model: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> float:
    adjusted: Final = adjusted_cost(reported_cost, custom_llm_provider, model, region_name)
    input_cost, output_cost = split_reported_cost_by_cost_map_ratio(
        reported_total=adjusted.cost,
        model=model,
        custom_llm_provider=pricing_provider,
        usage=usage,
        call_type=call_type,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=input_cost,
        completion_tokens_cost_usd_dollar=output_cost,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=reported_cost,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    return adjusted.cost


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
    region_name=None,  # used for bedrock pricing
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
) -> float:
    """
    Return the USD cost of a LiteLLM call.

    Pass `completion_response` to price a response LiteLLM returned. Without one, pass `model` plus
    `messages` / `prompt` and `completion`, and token counts are computed from the text. Prices come from
    `litellm.model_cost` unless `custom_cost_per_token` or `custom_cost_per_second` is given. `total_time`
    is in milliseconds and only matters for per-second pricing such as Replicate and SageMaker.

    Raises if no candidate model name resolves to pricing. Register the model via `litellm.register_model`
    or add it to model_prices_and_context_window.json.
    """
    from litellm.cost.chat.providers.together_ai import get_model_params_and_category, has_together_registry_pricing

    try:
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
            ws_tier_parts: Final = _split_responses_ws_logging_object_by_service_tier(completion_response)
            if ws_tier_parts is not None:
                return sum(
                    completion_cost(
                        completion_response=part,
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
                        litellm_model_name=litellm_model_name,
                        router_model_id=router_model_id,
                        litellm_logging_obj=litellm_logging_obj,
                        service_tier=service_tier,
                        data_residency=data_residency,
                        vertex_location=vertex_location,
                    )
                    for part in ws_tier_parts
                )

        # Handle Inputs to completion_cost
        prompt_tokens = 0
        prompt_characters: int | None = None
        completion_tokens = 0
        completion_characters: int | None = None
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None
        audio_transcription_file_duration: float = 0.0
        provider_usage_object: Final = get_usage_object(completion_response=completion_response)
        cost_per_token_usage_object: Final[Usage | None] = (
            _without_provider_stated_cost(provider_usage_object) if custom_pricing else provider_usage_object
        )
        rerank_billed_units: RerankBilledUnits | None = None
        if _is_unbilled_anthropic_refusal(completion_response, model, routed_provider, provider_usage_object):
            return 0.0

        explicit_tier: Final = _normalize_service_tier(service_tier)
        if explicit_tier is not None:
            service_tier = explicit_tier
        else:
            service_tier = _resolve_billable_service_tier(  # rebind-ok: resolved from request then response
                requested=optional_params.get("service_tier") if optional_params is not None else None,
                served=_served_service_tier(completion_response, cost_per_token_usage_object),
            )

        priced_base_model: Final = base_model_for_pricing(base_model) or (
            _subscription_api_rate_model(model, custom_llm_provider) if custom_pricing is not True else None
        )
        explicit_pricing: Final = custom_pricing is True or priced_base_model is not None
        caller_set_prices: Final = (
            explicit_pricing or custom_cost_per_token is not None or custom_cost_per_second is not None
        )
        custom_priced_request_model: Final = model if custom_pricing is True else None
        configured_cost_per_query: Final = (
            _configured_search_cost_per_query(litellm_logging_obj) if custom_pricing else None
        )
        base_model_provider: Final = (
            _base_model_pricing_provider(
                priced_base_model,
                _get_provider_for_cost_calc(
                    model=model,
                    custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                ),
            )
            if priced_base_model is not None and custom_pricing is not True
            else None
        )
        pricing_provider_override: Final = base_model_provider or (
            _routed_model_pricing_provider(model, _get_response_model(completion_response), custom_llm_provider)
            if base_model is None and custom_pricing is not True
            else None
        )
        invoked_model_id: Final = _invoked_model_id_for_cost(
            _LOGGED_LITELLM_PARAMS.validate_python(optional_params) if optional_params is not None else None,
            litellm_logging_obj,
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

        bedrock_model_info: Final = _bedrock_pricing_info(
            model or _get_response_model(completion_response),
            invoked_model_id,
            _get_provider_for_cost_calc(model, custom_llm_provider),
            explicit_pricing,
        )
        requested_model: Final = model
        request_pricing_provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else None
        deployment_model_info: Final = (
            _foreign_deployment_model_info(
                router_model_id,
                custom_pricing,
                request_pricing_provider or _serving_provider(completion_response, model),
            )
            if requested_model_info_override is None and call_type not in _CALL_TYPES_WITH_DEDICATED_PRICING
            else None
        )
        model_info_override: Final = requested_model_info_override or deployment_model_info
        raw_candidates: Final = (
            (
                selected_model,
                pricing_provider_override or request_pricing_provider,
            ),
            (_get_response_model(completion_response), request_pricing_provider),
            *(((model, request_pricing_provider),) if model is not None else ()),
        )
        potential_model_names: Final = (
            raw_candidates if custom_pricing is True else _priced_candidates_before_unpriced_rules(raw_candidates)
        )

        rust_priced: Final = (
            rust_priced_cost(
                completion_response=completion_response,
                model=model,
                call_type=call_type,
                custom_llm_provider=custom_llm_provider,
                usage=cost_per_token_usage_object,
                region_name=region_name,
                base_model=base_model,
                custom_pricing=custom_pricing,
                router_model_id=router_model_id,
                invoked_model_id=invoked_model_id,
                service_tier=service_tier,
                data_residency=data_residency,
                vertex_location=vertex_location,
                standard_built_in_tools_params=standard_built_in_tools_params,
                litellm_logging_obj=litellm_logging_obj,
                reported_cost_applies=not caller_set_prices,
            )
            if pricing_provider_override is None
            and custom_cost_per_token is None
            and custom_cost_per_second is None
            and model_info_override is None
            else None
        )
        if rust_priced is not None:
            return rust_priced

        priced_response: Final[object] = completion_response
        cost_candidates: Final = (
            *((candidate, request_pricing_provider) for candidate in potential_model_names),
            *(
                (candidate, None)
                for candidate in _ai21_catalog_candidates(
                    potential_model_names, request_pricing_provider, completion_response
                )
            ),
        )
        for idx, ((candidate_model, candidate_pricing_provider), candidate_request_provider) in enumerate(
            cost_candidates
        ):
            model = candidate_model
            try:
                if verbose_logger.isEnabledFor(logging.DEBUG):
                    verbose_logger.debug("selected model name for cost calculation: %s", model)

                if completion_response is not None and (
                    isinstance(completion_response, (BaseModel, dict))
                    or isinstance(completion_response, HttpxBinaryResponseContent)
                    and completion_response.usage is not None
                ):
                    if isinstance(completion_response, dict):
                        usage_obj: dict | Usage | None = completion_response.get("usage", {})
                    else:
                        usage_obj = getattr(completion_response, "usage", {})
                    if isinstance(usage_obj, BaseModel) and not _is_known_usage_objects(usage_obj=usage_obj):
                        setattr(
                            completion_response,
                            "usage",
                            _usage_from_model(usage_obj),
                        )
                    if isinstance(usage_obj, (DecisionsUsage, OpenAIDecisionUsage)):
                        _usage = _decisions_usage(usage_obj).model_dump()
                    elif isinstance(usage_obj, ExtractionUsage):
                        _usage = _extraction_usage(usage_obj).model_dump()
                    elif usage_obj is None:
                        _usage = {}
                    elif isinstance(usage_obj, BaseModel):
                        _usage = usage_obj.model_dump()
                    else:
                        _usage = usage_obj

                    if litellm.AnthropicConfig.is_anthropic_usage_object(_usage):
                        _usage = (
                            litellm.AnthropicConfig()
                            .calculate_usage(usage_object=_usage, reasoning_content=None)
                            .model_dump()
                        )
                    elif ResponseAPILoggingUtils.is_response_api_usage(_usage):
                        _usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(_usage).model_dump()
                    elif isinstance(_usage, (TranscriptionUsageDurationObject, TranscriptionUsageTokensObject)):
                        tr_usage = TranscriptionUsageObjectTransformation.transform_transcription_usage_object(_usage)
                        _usage = tr_usage.model_dump() if tr_usage is not None else _usage.model_dump()
                    elif InteractionsUsageObjectTransformation.is_interactions_usage_object(_usage):
                        _usage = InteractionsUsageObjectTransformation.transform_interactions_usage_object(
                            _usage
                        ).model_dump()
                    else:
                        _usage = _usage

                    # get input/output tokens from completion_response
                    prompt_tokens = _usage.get("prompt_tokens", 0)
                    completion_tokens = _usage.get("completion_tokens", 0)
                    cache_creation_input_tokens = _usage.get("cache_creation_input_tokens", 0)
                    cache_read_input_tokens = _usage.get("cache_read_input_tokens", 0)
                    if (
                        "prompt_tokens_details" in _usage
                        and _usage["prompt_tokens_details"] != {}
                        and _usage["prompt_tokens_details"]
                    ):
                        prompt_tokens_details = _usage.get("prompt_tokens_details") or {}
                        cache_read_input_tokens = prompt_tokens_details.get("cached_tokens", 0)

                    hidden_params = getattr(completion_response, "_hidden_params", None)
                    if hidden_params is not None:
                        custom_llm_provider = pricing_provider or hidden_params.get(
                            "custom_llm_provider", custom_llm_provider or None
                        )
                        hidden_region_name = require_attributes(
                            _ATTRIBUTE_VALUE.validate_python(hidden_params), _SupportsGetWithDefault, "get"
                        ).get("region_name", _NO_HIDDEN_VALUE)
                        if hidden_region_name is not _NO_HIDDEN_VALUE:
                            region_name = hidden_region_name

                else:
                    if model is None:
                        raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)
                    if len(messages) > 0:
                        prompt_tokens = token_counter(model=model, messages=messages)
                    elif len(prompt) > 0:
                        prompt_tokens = token_counter(model=model, text=prompt)
                    completion_tokens = token_counter(model=model, text=completion)

                # Handle A2A calls before model check - A2A doesn't require a model
                if call_type in _A2A_CALL_TYPES:
                    from litellm.cost.tools.a2a import A2ACostCalculator

                    return A2ACostCalculator.calculate_a2a_cost(litellm_logging_obj=litellm_logging_obj)

                if model is None:
                    raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)
                if custom_llm_provider is None:
                    try:
                        model, custom_llm_provider, _, _ = litellm.get_llm_provider(
                            model=model
                        )  # strip the llm provider from the model name -> for image gen cost calculation
                    except Exception as e:
                        verbose_logger.debug(
                            "litellm.cost.dispatch.py::completion_cost() - Error inferring custom_llm_provider - %s",
                            e,
                        )
                if CostCalculatorUtils.call_type_has_image_response(call_type) and isinstance(
                    completion_response, ImageResponse
                ):
                    return _image_response_cost(
                        model=model,
                        custom_llm_provider=custom_llm_provider,
                        completion_response=completion_response,
                        quality=quality,
                        n=n,
                        size=size,
                        optional_params=optional_params,
                        call_type=call_type,
                        model_info=_deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id),
                        vertex_location=vertex_location,
                        service_tier=_served_image_service_tier(completion_response, cost_per_token_usage_object),
                        logging_obj=litellm_logging_obj,
                    )
                elif call_type in _VIDEO_CALL_TYPES:
                    return _VIDEO_COST_CALCULATOR.calculate(
                        VideoGenerationCostRequest(
                            model=model,
                            custom_llm_provider=custom_llm_provider,
                            usage=attribute_or_none(completion_response, "usage"),
                            model_info=_deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id),
                            requested_model=requested_model,
                        )
                    )
                elif call_type in _SPEECH_CALL_TYPES:
                    prompt_characters = _speech_billed_characters(
                        completion_response if isinstance(completion_response, HttpxBinaryResponseContent) else None,
                        prompt,
                        custom_llm_provider,
                    )
                elif call_type in _TRANSCRIPTION_CALL_TYPES:
                    audio_transcription_file_duration = _transcription_duration_for_cost(completion_response)
                elif call_type in _RERANK_CALL_TYPES:
                    if completion_response is not None and isinstance(completion_response, RerankResponse):
                        meta_obj = completion_response.meta
                        if meta_obj is not None:
                            billed_units: RerankBilledUnits = meta_obj.get("billed_units") or {}
                        else:
                            billed_units = {}

                        rerank_billed_units = RerankBilledUnits(
                            search_units=billed_units.get("search_units"),
                            total_tokens=billed_units.get("total_tokens"),
                        )

                        search_units = billed_units.get("search_units") or 1  # cohere charges per request by default.
                        completion_tokens = search_units
                elif call_type in _SEARCH_CALL_TYPES:
                    from litellm.search import search_provider_cost_per_query

                    # Extract number_of_queries from optional_params or default to 1
                    number_of_queries = 1
                    if optional_params is not None:
                        # Check if query is a list (multiple queries)
                        query = optional_params.get("query")
                        if isinstance(query, list):
                            number_of_queries = len(query)
                        elif query is not None:
                            number_of_queries = 1

                    search_model = model or ""
                    if custom_llm_provider and "/" not in search_model:
                        # If model is like "tavily-search", construct "tavily/search" for cost lookup
                        search_model = f"{custom_llm_provider}/search"

                    (
                        prompt_cost,
                        completion_cost_result,
                    ) = (
                        (number_of_queries * configured_cost_per_query, 0.0)
                        if configured_cost_per_query is not None
                        else search_provider_cost_per_query(
                            model=search_model,
                            custom_llm_provider=custom_llm_provider,
                            number_of_queries=number_of_queries,
                            optional_params=optional_params,
                            search_response=completion_response
                            if isinstance(completion_response, SearchResponse)
                            else None,
                        )
                    )

                    # Return the total cost (prompt_cost + completion_cost, but for search it's just prompt_cost)
                    _final_cost = prompt_cost + completion_cost_result

                    return _adjusted_stored_cost(
                        original_cost=_final_cost,
                        prompt_cost=prompt_cost,
                        completion_cost=completion_cost_result,
                        tool_cost=0.0,
                        additional_costs=None,
                        custom_llm_provider=custom_llm_provider,
                        pricing_provider=custom_llm_provider,
                        model=model,
                        discount_model=model,
                        region_name=region_name if isinstance(region_name, str) else None,
                        litellm_logging_obj=litellm_logging_obj,
                        usage=None,
                        service_tier=service_tier,
                        data_residency=data_residency,
                        vertex_location=None,
                        custom_cost_per_token=None,
                        bedrock_model_info=None,
                        api_base=None,
                        api_key=None,
                    )
                elif call_type == _AREALTIME_CALL_TYPE and isinstance(
                    completion_response, LiteLLMRealtimeStreamLoggingObject
                ):
                    if cost_per_token_usage_object is None or custom_llm_provider is None:
                        raise ValueError(
                            f"usage object and custom_llm_provider must be provided for realtime stream cost calculation. Got cost_per_token_usage_object={cost_per_token_usage_object}, custom_llm_provider={custom_llm_provider}"
                        )
                    return handle_realtime_stream_cost_calculation(
                        results=completion_response.results,
                        combined_usage_object=cost_per_token_usage_object,
                        custom_llm_provider=custom_llm_provider,
                        litellm_model_name=model,
                        data_residency=data_residency,
                        litellm_logging_obj=litellm_logging_obj,
                        custom_pricing_model=selected_model if custom_pricing else None,
                        base_pricing_model=(
                            selected_model if priced_base_model is not None and not custom_pricing else None
                        ),
                        deployment_models=(priced_base_model, requested_model),
                        token_model_info=model_info_override,
                    )
                elif call_type == _MCP_CALL_TYPE:
                    from litellm.cost.tools.mcp import (
                        MCPCostCalculator,
                    )

                    return MCPCostCalculator.calculate_mcp_tool_call_cost(litellm_logging_obj=litellm_logging_obj)
                response_time_ms = _response_time_ms_for_cost(
                    completion_response=completion_response,
                    litellm_logging_obj=litellm_logging_obj,
                    total_time=total_time,
                )
                model_for_discount = custom_priced_request_model or (
                    model.removeprefix("ai21/") if idx >= len(potential_model_names) else model
                )
                if (
                    not caller_set_prices
                    and (reported_cost := billed_usage_cost(priced_response, custom_llm_provider)) is not None
                    and not _has_registered_rerank_price(call_type, model, custom_llm_provider)
                ):
                    return adjusted_provider_billed_cost(
                        reported_cost=reported_cost,
                        custom_llm_provider=custom_llm_provider,
                        pricing_provider=_pricing_provider_for_cost_candidate(
                            candidate_provider=candidate_pricing_provider,
                            request_provider=candidate_request_provider,
                            current_provider=custom_llm_provider,
                        ),
                        model=model_for_discount,
                        region_name=region_name if isinstance(region_name, str) else None,
                        litellm_logging_obj=litellm_logging_obj,
                        usage=cost_per_token_usage_object,
                        call_type=call_type,
                        service_tier=service_tier,
                        data_residency=data_residency,
                    )
                # Calculate cost based on prompt_tokens, completion_tokens
                if (
                    "togethercomputer" in model or "together_ai" in model or custom_llm_provider == "together_ai"
                ) and not has_together_registry_pricing(model, litellm.model_cost):
                    model = get_model_params_and_category(model, call_type=CallTypes(call_type))

                # replicate llms are calculate based on time for request running
                # see https://replicate.com/pricing
                elif (model in litellm.replicate_models or "replicate" in model) and model not in litellm.model_cost:
                    # for unmapped replicate model, default to replicate's time tracking logic
                    return get_replicate_completion_pricing(completion_response, response_time_ms)

                if model is None:
                    raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)

                if custom_llm_provider is not None and custom_llm_provider == "vertex_ai":
                    # Calculate the prompt characters + response characters
                    if len(messages) > 0:
                        prompt_string = litellm.utils.get_formatted_prompt(
                            data={"messages": messages}, call_type="completion"
                        )

                        prompt_characters = litellm.utils.count_characters(text=prompt_string)
                    if completion_response is not None and isinstance(completion_response, ModelResponse):
                        completion_string = litellm.utils.get_response_string(response_obj=completion_response)
                        completion_characters = litellm.utils.count_characters(text=completion_string)

                # Get the original request model for router detection
                request_model_for_cost = None
                if litellm_logging_obj is not None:
                    request_model_for_cost = litellm_logging_obj.model

                (
                    prompt_tokens_cost_usd_dollar,
                    completion_tokens_cost_usd_dollar,
                ) = cost_per_token(
                    model=model,
                    prompt_tokens=prompt_tokens or 0,
                    completion_tokens=completion_tokens or 0,
                    custom_llm_provider=_pricing_provider_for_cost_candidate(
                        candidate_provider=candidate_pricing_provider,
                        request_provider=candidate_request_provider,
                        current_provider=custom_llm_provider,
                    ),
                    response_time_ms=response_time_ms,
                    region_name=None if explicit_pricing else region_name,
                    custom_cost_per_second=custom_cost_per_second,
                    custom_cost_per_token=custom_cost_per_token,
                    requested_model_info_override=model_info_override,
                    prompt_characters=prompt_characters,
                    completion_characters=completion_characters,
                    cache_creation_input_tokens=cache_creation_input_tokens,
                    cache_read_input_tokens=cache_read_input_tokens,
                    usage_object=cost_per_token_usage_object
                    if completion_response is not None
                    else _estimated_prompt_usage(candidate_model, messages, prompt_tokens or 0, completion_tokens or 0),
                    call_type=call_type,
                    audio_transcription_file_duration=audio_transcription_file_duration,
                    rerank_billed_units=rerank_billed_units,
                    service_tier=service_tier,
                    data_residency=data_residency,
                    vertex_location=vertex_location,
                    response=completion_response,
                    custom_model_info=_ocr_model_info(litellm_logging_obj, custom_pricing, router_model_id),
                    bedrock_model_info=bedrock_model_info,
                    api_base=_request_api_base(litellm_logging_obj, response_api_base),
                    api_key=_request_api_key(litellm_logging_obj),
                )

                # Get additional costs from provider (e.g., routing fees, infrastructure costs)
                if custom_llm_provider in ("azure_ai", "azure") and not is_azure_model_router(model):
                    model_for_additional_costs = request_model_for_cost
                    if completion_response is not None:
                        hidden_params = getattr(completion_response, "_hidden_params", None) or {}
                        hidden_model = hidden_params.get("model") or hidden_params.get("litellm_model_name")
                        if (
                            hidden_model
                            and (
                                "model_router" in (hidden_model or "").lower()
                                or "model-router" in (hidden_model or "").lower()
                            )
                            or model_for_additional_costs is None
                        ):
                            model_for_additional_costs = hidden_model
                    if model_for_additional_costs is None:
                        model_for_additional_costs = model
                    additional_costs = _get_additional_costs(
                        model=model_for_additional_costs,
                        custom_llm_provider=custom_llm_provider,
                        prompt_tokens=prompt_tokens or 0,
                        completion_tokens=completion_tokens or 0,
                    )
                else:
                    additional_costs = None

                _final_cost = prompt_tokens_cost_usd_dollar + completion_tokens_cost_usd_dollar
                cost_for_built_in_tools = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
                    model=model,
                    response_object=completion_response,
                    usage=cost_per_token_usage_object,
                    standard_built_in_tools_params=standard_built_in_tools_params,
                    custom_llm_provider=custom_llm_provider,
                )
                _final_cost += cost_for_built_in_tools
                if additional_costs:
                    _final_cost += sum(additional_costs.values())

                return _adjusted_stored_cost(
                    original_cost=_final_cost,
                    prompt_cost=prompt_tokens_cost_usd_dollar,
                    completion_cost=completion_tokens_cost_usd_dollar,
                    tool_cost=cost_for_built_in_tools,
                    additional_costs=additional_costs,
                    custom_llm_provider=custom_llm_provider,
                    pricing_provider=_pricing_provider_for_cost_candidate(
                        candidate_provider=candidate_pricing_provider,
                        request_provider=candidate_request_provider,
                        current_provider=custom_llm_provider,
                    ),
                    model=model,
                    discount_model=model_for_discount,
                    region_name=region_name if isinstance(region_name, str) else None,
                    litellm_logging_obj=litellm_logging_obj,
                    usage=cost_per_token_usage_object,
                    service_tier=service_tier,
                    data_residency=data_residency,
                    vertex_location=vertex_location,
                    custom_cost_per_token=custom_cost_per_token,
                    bedrock_model_info=deployment_model_info or bedrock_model_info,
                    api_base=_request_api_base(litellm_logging_obj, response_api_base),
                    api_key=_request_api_key(litellm_logging_obj),
                )
            except Exception as e:
                verbose_logger.debug(
                    "litellm.cost.dispatch.py::completion_cost() - Error calculating cost for model=%s - %s", model, e
                )
                if idx == len(cost_candidates) - 1 or (
                    idx == len(potential_model_names) - 1 and custom_llm_provider != "ai21_chat"
                ):
                    raise e
        raise Exception(f"Unable to calculate cost for received potential model names - {potential_model_names}")
    except Exception as e:
        raise e


def _estimated_prompt_usage(
    model: str | None, messages: Sequence[object], prompt_tokens: int, completion_tokens: int
) -> Usage | None:
    audio_tokens: Final = input_audio_tokens(model, messages)
    if audio_tokens == 0:
        return None
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=audio_tokens, text_tokens=max(prompt_tokens - audio_tokens, 0)
        ),
    )


_ADDITIONAL_HEADERS: Final = TypeAdapter(Mapping[str, object])


def get_response_cost_from_hidden_params(
    hidden_params: Mapping[str, object] | BaseModel,
) -> float | None:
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
    Returns
    - float or None: cost of response
    """
    try:
        response_cost: float = 0.0
        if cache_hit is not None and cache_hit is True:
            response_cost = 0.0
        else:
            if isinstance(response_object, BaseModel):
                if hasattr(response_object, HIDDEN_PARAMS_ATTR):
                    hidden_params: Final[dict[str, object] | BaseModel] = getattr(response_object, HIDDEN_PARAMS_ATTR)
                    provider_response_cost: Final = get_response_cost_from_hidden_params(hidden_params)
                    if provider_response_cost is not None and not custom_pricing:
                        if _breakdown_total(litellm_logging_obj) != provider_response_cost:
                            header_priced_model: Final = select_model_name_for_cost_calc(
                                model=model,
                                completion_response=response_object,
                                custom_llm_provider=custom_llm_provider,
                                custom_pricing=custom_pricing,
                                base_model=base_model,
                                router_model_id=router_model_id,
                                region_name=region_name,
                            )
                            header_input_cost, header_output_cost = split_reported_cost_by_cost_map_ratio(
                                reported_total=provider_response_cost,
                                model=header_priced_model or model,
                                custom_llm_provider=pricing_provider or custom_llm_provider,
                                usage=get_usage_object(response_object),
                                call_type=call_type,
                                service_tier=service_tier,
                                data_residency=data_residency,
                            )
                            _store_cost_breakdown_in_logging_obj(
                                litellm_logging_obj=litellm_logging_obj,
                                prompt_tokens_cost_usd_dollar=header_input_cost,
                                completion_tokens_cost_usd_dollar=header_output_cost,
                                cost_for_built_in_tools_cost_usd_dollar=0.0,
                                total_cost_usd_dollar=provider_response_cost,
                                original_cost=provider_response_cost,
                            )
                        return provider_response_cost

            response_cost = completion_cost(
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
            )
        return response_cost
    except Exception as e:
        raise e


def _has_registered_rerank_price(call_type: str | None, model: str | None, custom_llm_provider: str | None) -> bool:
    if call_type not in _RERANK_CALL_TYPES or model is None or custom_llm_provider is None:
        return False
    return any(
        cost_map_entry_prices_anything(entry)
        for _, entry in provider_matched_runtime_model_cost_registrations(model, custom_llm_provider)
    )
