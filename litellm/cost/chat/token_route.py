from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Final

from litellm.cost.chat.providers.anthropic import advisor_cost as anthropic_advisor_cost
from litellm.cost.chat.providers.azure import azure_routing_fees
from litellm.cost.chat.providers.replicate import get_replicate_completion_pricing, is_unmapped_replicate_model
from litellm.cost.chat.providers.together_ai import (
    get_model_params_and_category,
    is_priced_by_together_model_size,
)
from litellm.cost.chat.providers.vertex_ai import vertex_completion_characters, vertex_prompt_characters
from litellm.cost.dispatch import cost_per_token
from litellm.cost.ocr.calculator import ocr_model_info
from litellm.cost.shared.cost_request import CostRequest, ResolvedCandidate
from litellm.cost.shared.model_resolution import (
    own_provider_row,
    pricing_provider_for_cost_candidate,
    request_api_base,
    request_api_key,
)
from litellm.cost.shared.reported_cost import adjusted_provider_billed_cost, has_registered_rerank_price
from litellm.cost.shared.response_costs import adjusted_stored_cost, response_time_ms_for_cost
from litellm.cost.shared.tool_call_cost_tracking import StandardBuiltInToolCostTracking
from litellm.litellm_core_utils.core_helpers import billed_usage_cost
from litellm.litellm_core_utils.token_counter import input_audio_tokens
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import PromptTokensDetailsWrapper, Usage
from litellm.utils import CallTypes


def token_cost(
    request: CostRequest,
    resolved: ResolvedCandidate,
    *,
    completion_tokens: int | None = None,
    prompt_characters: int | None = None,
    rerank_billed_units: RerankBilledUnits | None = None,
    audio_transcription_file_duration: float = 0.0,
) -> float:
    """Price one candidate from its token counts, the path every call type without its own pricing ends on.

    The keyword arguments are the units a rerank, speech, or transcription route read off the response.
    """
    model: Final = resolved.model
    custom_llm_provider: Final = resolved.custom_llm_provider
    region_name: Final = resolved.region_name
    prompt_tokens: Final = resolved.token_counts.prompt_tokens or 0
    billed_completion_tokens: Final = (
        resolved.token_counts.completion_tokens if completion_tokens is None else completion_tokens
    ) or 0
    candidate_provider: Final = pricing_provider_for_cost_candidate(
        candidate_provider=resolved.candidate.pricing_provider,
        request_provider=resolved.candidate.request_provider,
        current_provider=custom_llm_provider,
    )
    response_time_ms: Final = response_time_ms_for_cost(
        completion_response=request.completion_response,
        litellm_logging_obj=request.litellm_logging_obj,
        total_time=request.total_time,
    )
    model_for_discount: Final = request.custom_priced_request_model or (
        model.removeprefix("ai21/") if resolved.candidate.is_catalog_fallback else model
    )
    if (reported_cost := _billable_reported_cost(request, model, custom_llm_provider)) is not None:
        return adjusted_provider_billed_cost(
            reported_cost=reported_cost,
            custom_llm_provider=custom_llm_provider,
            pricing_provider=candidate_provider,
            model=model_for_discount,
            region_name=region_name,
            litellm_logging_obj=request.litellm_logging_obj,
            usage=request.usage,
            call_type=request.call_type,
            service_tier=request.service_tier,
            data_residency=request.data_residency,
        )
    priced_by_together_size: Final = is_priced_by_together_model_size(model, custom_llm_provider)
    if not priced_by_together_size and is_unmapped_replicate_model(model):
        return get_replicate_completion_pricing(request.completion_response, response_time_ms)  # pyright: ignore[reportArgumentType]  # replicate responses are dict-like, as before
    pricing_model: Final = (
        get_model_params_and_category(model, call_type=CallTypes(request.call_type))
        if priced_by_together_size
        else model
    )
    is_vertex: Final = custom_llm_provider == "vertex_ai"
    # A Router call's own price entry that sent no price (only an uplift, or nothing) still bills what the provider stated
    deployment_row: Final = own_provider_row(
        request.deployment_model_info or (None if request.caller_set_prices else request.model_info_override),
        candidate_provider,
    )
    api_base: Final = request_api_base(request.litellm_logging_obj, request.response_api_base)
    api_key: Final = request_api_key(request.litellm_logging_obj)
    request_rates: Final = partial(
        cost_per_token,
        model=pricing_model,
        custom_llm_provider=candidate_provider,
        response_time_ms=response_time_ms,
        region_name=None if request.explicit_pricing else region_name,
        custom_cost_per_second=request.custom_cost_per_second,
        custom_cost_per_token=request.custom_cost_per_token,
        requested_model_info_override=request.model_info_override,
        deployment_row=deployment_row,
        prompt_characters=(
            vertex_prompt_characters(request.messages, prompt_characters) if is_vertex else prompt_characters
        ),
        completion_characters=vertex_completion_characters(request.completion_response) if is_vertex else None,
        call_type=request.call_type,
        audio_transcription_file_duration=audio_transcription_file_duration,
        rerank_billed_units=rerank_billed_units,
        service_tier=request.service_tier,
        data_residency=request.data_residency,
        vertex_location=request.vertex_location,
        response=request.completion_response,
        custom_model_info=ocr_model_info(request.litellm_logging_obj, request.custom_pricing, request.router_model_id),
        bedrock_model_info=request.bedrock_model_info,
        api_base=api_base,
        api_key=api_key,
        completion_window=request.completion_window,
    )
    prompt_cost, completion_cost = request_rates(
        prompt_tokens=prompt_tokens,
        completion_tokens=billed_completion_tokens,
        cache_creation_input_tokens=resolved.token_counts.cache_creation_input_tokens,
        cache_read_input_tokens=resolved.token_counts.cache_read_input_tokens,
        usage_object=(
            request.usage
            if request.completion_response is not None
            else _estimated_prompt_usage(
                resolved.candidate.model, request.messages, prompt_tokens, billed_completion_tokens
            )
        ),
    )

    def advisor_tokens_cost(advisor_usage: Usage, advisor: str | None) -> float:
        priced: Final = (
            request_rates
            if advisor is None
            else partial(request_rates, model=advisor, requested_model_info_override=None, bedrock_model_info=None)
        )
        return sum(
            priced(
                prompt_tokens=advisor_usage.prompt_tokens,
                completion_tokens=advisor_usage.completion_tokens,
                usage_object=advisor_usage,
                response_time_ms=0.0,
            )
        )

    additional_costs: Final = azure_routing_fees(
        model=pricing_model,
        custom_llm_provider=custom_llm_provider,
        completion_response=request.completion_response,
        request_model=request.litellm_logging_obj.model if request.litellm_logging_obj is not None else None,
        prompt_tokens=prompt_tokens,
        completion_tokens=billed_completion_tokens,
    )
    tool_cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=pricing_model,
        response_object=request.completion_response,
        usage=request.usage,
        standard_built_in_tools_params=request.standard_built_in_tools_params,
        custom_llm_provider=custom_llm_provider,
        deployment_row=request.deployment_model_info,
    ) + anthropic_advisor_cost(
        request.usage,
        candidate_provider,
        advisor_tokens_cost,
        custom_pricing=(
            request.custom_pricing is True
            or request.custom_cost_per_token is not None
            or request.custom_cost_per_second is not None
        ),
    )
    return adjusted_stored_cost(
        original_cost=prompt_cost
        + completion_cost
        + tool_cost
        + (sum(additional_costs.values()) if additional_costs else 0),
        prompt_cost=prompt_cost,
        completion_cost=completion_cost,
        tool_cost=tool_cost,
        additional_costs=dict(additional_costs) if additional_costs is not None else None,
        custom_llm_provider=custom_llm_provider,
        pricing_provider=candidate_provider,
        model=pricing_model,
        discount_model=model_for_discount,
        region_name=region_name,
        litellm_logging_obj=request.litellm_logging_obj,
        usage=request.usage,
        service_tier=request.service_tier,
        data_residency=request.data_residency,
        vertex_location=request.vertex_location,
        custom_cost_per_token=request.custom_cost_per_token,
        bedrock_model_info=request.deployment_model_info or request.bedrock_model_info,
        api_base=api_base,
        api_key=api_key,
        completion_window=request.completion_window,
    )


def _billable_reported_cost(request: CostRequest, model: str, custom_llm_provider: str | None) -> float | None:
    if not request.reported_cost_applies:
        return None
    if not request.bills_provider_reported_cost and has_registered_rerank_price(
        request.call_type, model, custom_llm_provider
    ):
        return None
    return billed_usage_cost(request.completion_response, custom_llm_provider, request.bills_provider_reported_cost)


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
