from __future__ import annotations

from typing import TYPE_CHECKING, Final

from litellm import verbose_logger
from litellm.cost.dispatch import cost_per_token
from litellm.cost.shared.constants import RERANK_CALL_TYPES
from litellm.cost.shared.model_resolution import cost_map_entry_prices_anything
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj
from litellm.types.utils import CallTypesLiteral, Usage
from litellm.utils import provider_matched_runtime_model_cost_registrations

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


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


PROVIDERS_BILLED_AT_REPORTED_COST: Final = frozenset({"fireworks_ai"})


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
    if custom_llm_provider in PROVIDERS_BILLED_AT_REPORTED_COST:
        reported_input_cost, reported_output_cost = split_reported_cost_by_cost_map_ratio(
            reported_total=reported_cost,
            model=model,
            custom_llm_provider=pricing_provider,
            usage=usage,
            call_type=call_type,
            service_tier=service_tier,
            data_residency=data_residency,
        )
        store_cost_breakdown_in_logging_obj(
            litellm_logging_obj=litellm_logging_obj,
            prompt_tokens_cost_usd_dollar=reported_input_cost,
            completion_tokens_cost_usd_dollar=reported_output_cost,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            total_cost_usd_dollar=reported_cost,
            original_cost=reported_cost,
            service_tier=service_tier,
            data_residency=data_residency,
        )
        return reported_cost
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
    store_cost_breakdown_in_logging_obj(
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


def has_registered_rerank_price(call_type: str | None, model: str | None, custom_llm_provider: str | None) -> bool:
    if call_type not in RERANK_CALL_TYPES or model is None or custom_llm_provider is None:
        return False
    return any(
        cost_map_entry_prices_anything(entry)
        for _, entry in provider_matched_runtime_model_cost_registrations(model, custom_llm_provider)
    )
