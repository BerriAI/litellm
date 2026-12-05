from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import litellm
from litellm import verbose_logger
from litellm.cost.chat.providers import azure, replicate, together_ai, vertex_ai
from litellm.cost.chat.providers.anthropic_refusal import is_unbilled_anthropic_refusal
from litellm.cost.decisions.calculator import raise_for_decisions_response_without_usage
from litellm.cost.dispatch import cost_per_token
from litellm.cost.ocr.calculator import ocr_model_info
from litellm.cost.realtime.calculator import split_responses_ws_logging_object_by_service_tier
from litellm.cost.shared.candidates import (
    Candidate,
    ModelNameCandidates,
    model_name_candidates,
    price_first_counted_candidate,
    response_carries_usage,
)
from litellm.cost.shared.constants import (
    CALL_TYPES_WITH_DEDICATED_PRICING,
    SPEECH_CALL_TYPES,
    TRANSCRIPTION_CALL_TYPES,
)
from litellm.cost.shared.model_resolution import (
    bedrock_pricing_info,
    foreign_deployment_model_info,
    get_provider_for_cost_calc,
    pricing_provider_for_cost_candidate,
    request_api_base,
    request_api_key,
    response_api_base,
    serving_provider,
)
from litellm.cost.shared.reported_cost import adjusted_provider_billed_cost
from litellm.cost.shared.response_costs import (
    adjusted_stored_cost,
    response_time_ms_for_cost,
    without_provider_stated_cost,
)
from litellm.cost.shared.response_usage import (
    ResponseTokenCounts,
    get_response_model,
    get_usage_object,
    request_service_tier,
    response_token_counts,
)
from litellm.cost.shared.rust_pricing import rust_priced_cost
from litellm.cost.shared.tool_call_cost_tracking import StandardBuiltInToolCostTracking
from litellm.cost.speech.calculator import speech_billed_characters
from litellm.cost.transcription.calculator import transcription_duration_for_cost
from litellm.litellm_core_utils.core_helpers import billed_usage_cost
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import CallTypes, LiteLLMRealtimeStreamLoggingObject, ModelInfo, Usage
from litellm.utils import token_counter

if TYPE_CHECKING:
    from litellm.cost.routes import CostRequest


@dataclass(frozen=True, slots=True)
class _TokenPricing:
    """What every model-name candidate of one call is priced with"""

    usage: Usage | None
    service_tier: str | None
    names: ModelNameCandidates
    explicit_pricing: bool
    caller_set_prices: bool
    bedrock_model_info: ModelInfo | None
    deployment_model_info: ModelInfo | None
    response_api_base: str | None
    response_counts: ResponseTokenCounts | None


@dataclass(frozen=True, slots=True)
class BilledUnits:
    prompt_tokens: int
    completion_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    prompt_characters: int | None
    audio_transcription_file_duration: float
    rerank_billed_units: RerankBilledUnits | None


@dataclass(frozen=True, slots=True)
class TokenBilling:
    units: Callable[[CostRequest, ResponseTokenCounts, Candidate], BilledUnits]
    reported_cost_applies: Callable[[CostRequest, Candidate], bool]


def token_cost(request: CostRequest) -> float:
    """The cost of a call priced per token, or per character, second, or search unit where the model is priced so"""
    raise_for_decisions_response_without_usage(request.completion_response)
    if request.call_type == CallTypes.aresponses_websocket.value and isinstance(
        request.completion_response, LiteLLMRealtimeStreamLoggingObject
    ):
        tier_parts: Final = split_responses_ws_logging_object_by_service_tier(request.completion_response)
        if tier_parts is not None:
            custom_llm_provider: Final = request.pricing_provider or request.custom_llm_provider
            return sum(
                _single_tier_token_cost(
                    replace(request, completion_response=part, custom_llm_provider=custom_llm_provider), _TOKEN_BILLING
                )
                for part in tier_parts
            )
    return _single_tier_token_cost(request, _TOKEN_BILLING)


def token_cost_billed_by(request: CostRequest, billing: TokenBilling) -> float:
    """Token pricing for a call type that counts its own billed units and never arrives over a Responses WebSocket"""
    raise_for_decisions_response_without_usage(request.completion_response)
    return _single_tier_token_cost(request, billing)


def _single_tier_token_cost(request: CostRequest, billing: TokenBilling) -> float:
    custom_llm_provider: Final = request.pricing_provider or request.custom_llm_provider
    provider_usage: Final = get_usage_object(completion_response=request.completion_response)
    usage: Final = without_provider_stated_cost(provider_usage) if request.custom_pricing else provider_usage
    if is_unbilled_anthropic_refusal(
        request.completion_response, request.model, request.custom_llm_provider, provider_usage
    ):
        return 0.0

    service_tier: Final = request_service_tier(
        request.service_tier, request.optional_params, request.completion_response, usage
    )
    names: Final = model_name_candidates(
        model=request.model,
        completion_response=request.completion_response,
        custom_llm_provider=custom_llm_provider,
        custom_pricing=request.custom_pricing,
        base_model=request.base_model,
        router_model_id=request.router_model_id,
        region_name=request.region_name,
        optional_params=request.optional_params,
        litellm_logging_obj=request.litellm_logging_obj,
    )
    explicit_pricing: Final = request.custom_pricing is True or names.priced_base_model is not None
    caller_set_prices: Final = (
        explicit_pricing or request.custom_cost_per_token is not None or request.custom_cost_per_second is not None
    )
    bedrock_model_info: Final = bedrock_pricing_info(
        request.model or get_response_model(request.completion_response),
        names.invoked_model_id,
        get_provider_for_cost_calc(request.model, custom_llm_provider),
        explicit_pricing,
    )
    deployment_model_info: Final = (
        foreign_deployment_model_info(
            request.router_model_id,
            request.custom_pricing,
            names.request_pricing_provider or serving_provider(request.completion_response, request.model),
        )
        if request.requested_model_info_override is None and request.call_type not in CALL_TYPES_WITH_DEDICATED_PRICING
        else None
    )
    rust_priced: Final = (
        rust_priced_cost(
            completion_response=request.completion_response,
            model=request.model,
            call_type=request.call_type,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            region_name=request.region_name,
            base_model=request.base_model,
            custom_pricing=request.custom_pricing,
            router_model_id=request.router_model_id,
            invoked_model_id=names.invoked_model_id,
            service_tier=service_tier,
            data_residency=request.data_residency,
            vertex_location=request.vertex_location,
            standard_built_in_tools_params=request.standard_built_in_tools_params,
            litellm_logging_obj=request.litellm_logging_obj,
            reported_cost_applies=not caller_set_prices,
        )
        if names.pricing_provider_override is None
        and request.custom_cost_per_token is None
        and request.custom_cost_per_second is None
        and request.requested_model_info_override is None
        and deployment_model_info is None
        else None
    )
    if rust_priced is not None:
        return rust_priced

    pricing: Final = _TokenPricing(
        usage=usage,
        service_tier=service_tier,
        names=names,
        explicit_pricing=explicit_pricing,
        caller_set_prices=caller_set_prices,
        bedrock_model_info=bedrock_model_info,
        deployment_model_info=deployment_model_info,
        response_api_base=response_api_base(request.completion_response),
        response_counts=(
            response_token_counts(request.completion_response)
            if response_carries_usage(request.completion_response)
            else None
        ),
    )
    return price_first_counted_candidate(
        names,
        completion_response=request.completion_response,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=request.pricing_provider,
        region_name=request.region_name,
        litellm_logging_obj=request.litellm_logging_obj,
        count=lambda name: pricing.response_counts or _text_token_counts(request, name),
        price=lambda candidate, counts: _candidate_cost(request, pricing, billing, candidate, counts),
    )


def _text_token_counts(request: CostRequest, name: str) -> ResponseTokenCounts:
    return ResponseTokenCounts(
        prompt_tokens=(
            token_counter(model=name, messages=request.messages)
            if len(request.messages) > 0
            else token_counter(model=name, text=request.prompt)
            if len(request.prompt) > 0
            else 0
        ),
        completion_tokens=token_counter(
            model=name,
            text=request.completion
            if request.completion is None or isinstance(request.completion, str)
            else list(request.completion),
        ),
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )


def token_billed_units(request: CostRequest, counts: ResponseTokenCounts, candidate: Candidate) -> BilledUnits:
    return BilledUnits(
        prompt_tokens=counts.prompt_tokens,
        completion_tokens=counts.completion_tokens,
        cache_creation_input_tokens=counts.cache_creation_input_tokens,
        cache_read_input_tokens=counts.cache_read_input_tokens,
        prompt_characters=(
            speech_billed_characters(
                request.completion_response
                if isinstance(request.completion_response, HttpxBinaryResponseContent)
                else None,
                request.prompt,
                candidate.custom_llm_provider,
            )
            if request.call_type in SPEECH_CALL_TYPES
            else None
        ),
        audio_transcription_file_duration=(
            transcription_duration_for_cost(request.completion_response)
            if request.call_type in TRANSCRIPTION_CALL_TYPES
            else 0.0
        ),
        rerank_billed_units=None,
    )


_TOKEN_BILLING: Final = TokenBilling(units=token_billed_units, reported_cost_applies=lambda _request, _candidate: True)


def _candidate_cost(
    request: CostRequest,
    pricing: _TokenPricing,
    billing: TokenBilling,
    candidate: Candidate,
    counts: ResponseTokenCounts,
) -> float:
    if verbose_logger.isEnabledFor(logging.DEBUG):
        verbose_logger.debug("selected model name for cost calculation: %s", candidate.name)
    custom_llm_provider: Final = candidate.custom_llm_provider
    billed: Final = billing.units(request, counts, candidate)
    response_time_ms: Final = response_time_ms_for_cost(
        completion_response=request.completion_response,
        litellm_logging_obj=request.litellm_logging_obj,
        total_time=request.total_time,
    )
    discount_model: Final = (request.model if request.custom_pricing is True else None) or (
        candidate.model.removeprefix("ai21/") if candidate.from_ai21_catalog else candidate.model
    )
    pricing_provider: Final = pricing_provider_for_cost_candidate(
        candidate_provider=candidate.listed_pricing_provider,
        request_provider=None if candidate.from_ai21_catalog else pricing.names.request_pricing_provider,
        current_provider=custom_llm_provider,
    )
    if (
        not pricing.caller_set_prices
        and (reported_cost := billed_usage_cost(request.completion_response, custom_llm_provider)) is not None
        and billing.reported_cost_applies(request, candidate)
    ):
        return adjusted_provider_billed_cost(
            reported_cost=reported_cost,
            custom_llm_provider=custom_llm_provider,
            pricing_provider=pricing_provider,
            model=discount_model,
            region_name=candidate.region_name,
            litellm_logging_obj=request.litellm_logging_obj,
            usage=pricing.usage,
            call_type=request.call_type,
            service_tier=pricing.service_tier,
            data_residency=request.data_residency,
        )
    priced_by_size_category: Final = together_ai.is_priced_by_together_size_category(
        candidate.model, custom_llm_provider, litellm.model_cost
    )
    if not priced_by_size_category and replicate.is_priced_by_replicate_run_time(
        candidate.model, litellm.replicate_models, litellm.model_cost
    ):
        return replicate.get_replicate_completion_pricing(request.completion_response, response_time_ms)
    model: Final = (
        together_ai.get_model_params_and_category(candidate.model, call_type=CallTypes(request.call_type))
        if priced_by_size_category
        else candidate.model
    )
    vertex_prompt_characters: Final = (
        vertex_ai.billed_prompt_characters(request.messages) if custom_llm_provider == "vertex_ai" else None
    )
    api_base: Final = request_api_base(request.litellm_logging_obj, pricing.response_api_base)
    api_key: Final = request_api_key(request.litellm_logging_obj)
    prompt_cost, completion_cost = cost_per_token(
        model=model,
        prompt_tokens=billed.prompt_tokens or 0,
        completion_tokens=billed.completion_tokens or 0,
        custom_llm_provider=pricing_provider,
        response_time_ms=response_time_ms,
        region_name=None if pricing.explicit_pricing else candidate.region_name,
        custom_cost_per_second=request.custom_cost_per_second,
        custom_cost_per_token=request.custom_cost_per_token,
        requested_model_info_override=request.requested_model_info_override or pricing.deployment_model_info,
        prompt_characters=(billed.prompt_characters if vertex_prompt_characters is None else vertex_prompt_characters),
        completion_characters=(
            vertex_ai.billed_completion_characters(request.completion_response)
            if custom_llm_provider == "vertex_ai"
            else None
        ),
        cache_creation_input_tokens=billed.cache_creation_input_tokens,
        cache_read_input_tokens=billed.cache_read_input_tokens,
        usage_object=pricing.usage,
        call_type=request.call_type,
        audio_transcription_file_duration=billed.audio_transcription_file_duration,
        rerank_billed_units=billed.rerank_billed_units,
        service_tier=pricing.service_tier,
        data_residency=request.data_residency,
        vertex_location=request.vertex_location,
        response=request.completion_response,
        custom_model_info=ocr_model_info(request.litellm_logging_obj, request.custom_pricing, request.router_model_id),
        bedrock_model_info=pricing.bedrock_model_info,
        api_base=api_base,
        api_key=api_key,
    )
    routing_fees: Final = azure.routing_fees(
        model=model,
        custom_llm_provider=custom_llm_provider,
        request_model=request.litellm_logging_obj.model if request.litellm_logging_obj is not None else None,
        completion_response=request.completion_response,
        prompt_tokens=billed.prompt_tokens or 0,
        completion_tokens=billed.completion_tokens or 0,
    )
    tool_cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=request.completion_response,
        usage=pricing.usage,
        standard_built_in_tools_params=request.standard_built_in_tools_params,
        custom_llm_provider=custom_llm_provider,
    )
    return adjusted_stored_cost(
        original_cost=prompt_cost + completion_cost + tool_cost + (sum(routing_fees.values()) if routing_fees else 0),
        prompt_cost=prompt_cost,
        completion_cost=completion_cost,
        tool_cost=tool_cost,
        additional_costs=None if routing_fees is None else dict(routing_fees),
        custom_llm_provider=custom_llm_provider,
        pricing_provider=pricing_provider,
        model=model,
        discount_model=discount_model,
        region_name=candidate.region_name,
        litellm_logging_obj=request.litellm_logging_obj,
        usage=pricing.usage,
        service_tier=pricing.service_tier,
        data_residency=request.data_residency,
        vertex_location=request.vertex_location,
        custom_cost_per_token=request.custom_cost_per_token,
        bedrock_model_info=pricing.deployment_model_info or pricing.bedrock_model_info,
        api_base=api_base,
        api_key=api_key,
    )
