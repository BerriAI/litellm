from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

from litellm import verbose_logger
from litellm.cost.realtime.calculator import ResponsesWebSocketTokenUsageProcessor
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.cost.shared.utils import get_token_type_cost_breakdown
from litellm.litellm_core_utils.llm_response_utils.response_metadata import response_ms_since_logging_start
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.types.llms.openai import OpenAIRealtimeStreamList
from litellm.types.utils import CallTypesLiteral, LiteLLMRealtimeStreamLoggingObject, ModelInfo, Usage
from litellm.utils import CostPerToken

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def without_provider_stated_cost(usage: Usage | None) -> Usage | None:
    if usage is None or getattr(usage, "cost", None) is None:
        return usage
    return usage.model_copy(update=MappingProxyType({"cost": None}))


def split_responses_ws_logging_object_by_service_tier(
    completion_response: LiteLLMRealtimeStreamLoggingObject,
) -> tuple[LiteLLMRealtimeStreamLoggingObject, ...] | None:
    partition: Final = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(
        cast(Sequence[Mapping[str, object]], completion_response.results)
    )
    if len(partition) <= 1:
        return None
    return tuple(
        LiteLLMRealtimeStreamLoggingObject(
            results=cast(OpenAIRealtimeStreamList, list(group)),
            usage=ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(group),
            service_tier=tier,
        )
        for tier, group in partition.items()
    )


def response_time_ms_for_cost(
    completion_response: object,
    litellm_logging_obj: LitellmLoggingObject | None,
    total_time: float | None,
) -> float:
    stamped: Final = getattr(completion_response, "_response_ms", None)
    if isinstance(stamped, (int, float)):
        return float(stamped)
    if total_time:
        return total_time
    if litellm_logging_obj is None:
        return 0.0
    reported_ms: Final = response_ms_since_logging_start(litellm_logging_obj)
    if reported_ms is not None and litellm_logging_obj.stream is not True:
        return reported_ms
    return litellm_logging_obj.get_response_ms()


def model_is_none_error(completion_response_text: str, litellm_logging_obj: LitellmLoggingObject | None) -> ValueError:
    message: Final = "Model is None and does not exist in passed completion_response."
    model_call_details: Final = {} if litellm_logging_obj is None else litellm_logging_obj.model_call_details
    if should_redact_message_logging(model_call_details) or model_call_details.get("query_image") is not None:
        return ValueError(message)
    return ValueError(f"{message} Passed completion_response={completion_response_text}, model=None")


def breakdown_total(litellm_logging_obj: LitellmLoggingObject | None) -> float | None:
    breakdown: Final = None if litellm_logging_obj is None else litellm_logging_obj.cost_breakdown
    total: Final[object] = None if breakdown is None else breakdown.get("total_cost")
    return float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None


def _cost_map_priced_input_output(
    model: str | None,
    custom_llm_provider: str | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float]:
    from litellm.cost.calculator import cost_per_token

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


def billed_flat_cost(
    base_cost: float,
    custom_llm_provider: str | None,
    model: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> float:
    adjusted: Final = adjusted_cost(base_cost, custom_llm_provider, model)
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=None,
        completion_tokens_cost_usd_dollar=None,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=base_cost,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
    )
    return adjusted.cost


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


def adjusted_stored_cost(
    *,
    original_cost: float,
    prompt_cost: float,
    completion_cost: float,
    tool_cost: float,
    additional_costs: dict[str, float] | None,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    model: str | None,
    discount_model: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    usage: Usage | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    custom_cost_per_token: CostPerToken | None,
    bedrock_model_info: ModelInfo | None,
    api_base: str | None,
    api_key: str | None,
) -> float:
    adjusted: Final = adjusted_cost(original_cost, custom_llm_provider, discount_model, region_name)
    token_breakdown: Final = (
        get_token_type_cost_breakdown(
            model=model,
            custom_llm_provider=pricing_provider,
            usage=usage,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            custom_cost_per_token=custom_cost_per_token,
            model_info=bedrock_model_info,
            api_base=api_base,
            api_key=api_key,
        )
        if litellm_logging_obj is not None and usage is not None and model
        else None
    )
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=prompt_cost,
        completion_tokens_cost_usd_dollar=completion_cost,
        cost_for_built_in_tools_cost_usd_dollar=tool_cost,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=original_cost,
        additional_costs=additional_costs,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
        cache_read_cost=None if token_breakdown is None else token_breakdown.cache_read_cost,
        cache_creation_cost=None if token_breakdown is None else token_breakdown.cache_creation_cost,
        reasoning_cost=None if token_breakdown is None else token_breakdown.reasoning_cost,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
    )
    return adjusted.cost
