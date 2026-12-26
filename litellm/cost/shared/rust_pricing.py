from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.cost.chat.providers.anthropic import advisor_iterations, has_server_side_fallback
from litellm.cost.shared.constants import NO_HIDDEN_PARAMS as _NO_HIDDEN_PARAMS
from litellm.cost.shared.constants import RUST_PRICED_CALL_TYPES as _RUST_PRICED_CALL_TYPES
from litellm.cost.shared.constants import RUST_PRICED_PROVIDERS as _RUST_PRICED_PROVIDERS
from litellm.cost.shared.model_resolution import get_hidden_str_for_cost_calc as _get_hidden_str_for_cost_calc
from litellm.cost.shared.model_resolution import is_azure_model_router
from litellm.cost.shared.pricing_bridge import (
    AdjustFacts,
    CallFacts,
    billed_token_rates,
    price,
    priced_usage,
    web_search_use,
)
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.cost.shared.response_usage import get_response_model as _get_response_model
from litellm.cost.shared.tool_call_cost_tracking import StandardBuiltInToolCostTracking
from litellm.cost.shared.web_search_requests import (
    get_anthropic_web_search_requests_from_response,
    get_web_search_requests_from_usage,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, billed_usage_cost
from litellm.rust_bridge._rust import RustReceipt
from litellm.types.utils import LlmProviders, StandardBuiltInToolsParams, Usage
from litellm.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.cost.shared.cost_request import CostRequest
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def hidden_params_of(completion_response: object) -> Mapping[str, object]:
    return as_str_mapping(attribute_or_none(completion_response, "_hidden_params")) or _NO_HIDDEN_PARAMS


def _reports_web_search_another_way(completion_response: object, usage: Usage, custom_llm_provider: str) -> bool:
    """The response reports web search through ``url_citation`` annotations or prompt token details, which
    ``completion_cost`` bills the old way."""
    if not isinstance(completion_response, ModelResponse):
        return False
    if StandardBuiltInToolCostTracking.response_reports_web_search_through_annotations(
        response_object=completion_response, custom_llm_provider=custom_llm_provider
    ):
        return True
    details: Final = usage.prompt_tokens_details
    return details is not None and getattr(details, "web_search_requests", None) is not None


def _bedrock_reports_a_negative_web_search_count(usage: Usage, custom_llm_provider: str) -> bool:
    """A negative count is no reported count, so ``completion_cost`` bills Bedrock's per-call search the old way."""
    reported: Final = get_web_search_requests_from_usage(usage)
    return custom_llm_provider == LlmProviders.BEDROCK.value and isinstance(reported, int) and reported < 0


def _web_search_requests_for_rust(completion_response: object, usage: Usage) -> int | None:
    """The web search count the Rust core bills: the usage's, else a raw Messages response's."""
    reported: Final = get_web_search_requests_from_usage(usage)
    if reported is not None or isinstance(completion_response, ModelResponse):
        return reported
    return get_anthropic_web_search_requests_from_response(completion_response)


_RUST_NON_TOKEN_RATE_FIELDS: Final = frozenset(
    {
        "cost_per_second",
        "input_cost_per_second",
        "output_cost_per_second",
        "input_cost_per_query",
        "input_cost_per_text_message",
        "tiered_pricing",
    }
)


def _is_rust_rate_field(field: str) -> bool:
    """``is_rate_field`` of the Rust catalog, which leaves a row priced only per character to the model's catalog row."""
    return field in _RUST_NON_TOKEN_RATE_FIELDS or ("cost_per" in field and "token" in field)


def rust_priced_request_cost(request: CostRequest) -> float | None:
    """``rust_priced_cost`` of a ``completion_cost`` request, or ``None`` when the caller or the deployment set the
    prices or the pricing provider, which Python prices."""
    deployment_row: Final = request.deployment_model_info
    unpriced_deployment: Final = (
        deployment_row is not None
        and request.model_info_override is deployment_row
        and not any(value is not None and _is_rust_rate_field(field) for field, value in deployment_row.items())
    )
    python_priced: Final = (
        request.pricing_provider_override,
        request.custom_cost_per_token,
        request.custom_cost_per_second,
        None if unpriced_deployment else request.model_info_override,
    )
    if any(setting is not None for setting in python_priced):
        return None
    return rust_priced_cost(
        completion_response=request.completion_response,
        model=request.requested_model,
        call_type=request.call_type,
        custom_llm_provider=request.custom_llm_provider,
        usage=request.usage,
        region_name=request.region_name,
        base_model=request.base_model,
        custom_pricing=request.custom_pricing,
        router_model_id=None if unpriced_deployment else request.router_model_id,
        invoked_model_id=request.invoked_model_id,
        service_tier=request.service_tier,
        data_residency=request.data_residency,
        vertex_location=request.vertex_location,
        standard_built_in_tools_params=request.standard_built_in_tools_params,
        litellm_logging_obj=request.litellm_logging_obj,
        reported_cost_applies=not request.caller_set_prices,
    )


def rust_priced_cost(
    completion_response: object,
    model: str | None,
    call_type: str,
    custom_llm_provider: object,
    usage: Usage | None,
    region_name: object,
    base_model: str | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
    invoked_model_id: str | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    reported_cost_applies: bool,
) -> float | None:
    """``completion_cost`` of a Claude token call on the /v1/messages providers, priced in Rust. ``None`` where
    ``completion_cost`` prices the call the old way: another provider or call kind, an Anthropic server-side fallback
    chain, built-in tools other than a reported web search, a provider-stated cost, or a call the Rust core leaves to
    Python."""
    if call_type not in _RUST_PRICED_CALL_TYPES or model is None or usage is None:
        return None
    if not isinstance(custom_llm_provider, str) or custom_llm_provider not in _RUST_PRICED_PROVIDERS:
        return None
    if custom_llm_provider == "anthropic" and has_server_side_fallback(usage):
        return None
    response: Final = (
        completion_response if isinstance(completion_response, ModelResponse) else as_str_mapping(completion_response)
    )
    if response is None:
        return None
    if reported_cost_applies and billed_usage_cost(response, custom_llm_provider) is not None:
        return None
    hidden_params: Final = hidden_params_of(response)
    hidden_region: Final[object] = hidden_params.get("region_name", region_name)
    hidden_models: Final = (hidden_params.get("model"), hidden_params.get("litellm_model_name"))
    tools_params: Final[Mapping[str, object]] = standard_built_in_tools_params or _NO_HIDDEN_PARAMS
    web_search_options: Final[object] = tools_params.get("web_search_options")
    search_context: Final[object] = (as_str_mapping(web_search_options) or _NO_HIDDEN_PARAMS).get("search_context_size")
    if hidden_params.get("custom_llm_provider", custom_llm_provider) != custom_llm_provider:
        return None
    if not (hidden_region is None or isinstance(hidden_region, str)):
        return None
    if _reports_web_search_another_way(response, usage, custom_llm_provider):
        return None
    if _bedrock_reports_a_negative_web_search_count(usage, custom_llm_provider):
        return None
    if advisor_iterations(usage):
        return None
    if any(isinstance(name, str) and is_azure_model_router(name) for name in hidden_models):
        return None
    if any(value for key, value in tools_params.items() if key != "web_search_options"):
        return None
    region: Final = hidden_region if isinstance(hidden_region, str) and hidden_region else None
    response_model: Final = _get_response_model(response)
    hidden_model: Final[object] = hidden_params.get("model")
    receipt: Final = price(
        CallFacts(
            by="call",
            provider=custom_llm_provider,
            request_model=model,
            response_model=response_model,
            base_model=base_model,
            custom_pricing=custom_pricing is True,
            deployment_id=router_model_id,
            region=_get_hidden_str_for_cost_calc(hidden_params, "region_name") or region,
            invoked_model_id=invoked_model_id,
            provider_response_model=_get_hidden_str_for_cost_calc(hidden_params, "provider_response_model"),
            hidden_model=hidden_model
            if response_model is None and isinstance(hidden_model, str) and hidden_model
            else None,
        ),
        priced_usage(
            usage,
            web_search_use(
                _web_search_requests_for_rust(response, usage),
                search_context if isinstance(search_context, str) else None,
            ),
        ),
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        requested_model=None if litellm_logging_obj is None else litellm_logging_obj.model,
        adjust=AdjustFacts(
            provider=custom_llm_provider,
            model=model if custom_pricing is True else None,
            region=region,
        ),
    )
    if receipt is None:
        return None
    store_receipt_breakdown(litellm_logging_obj, receipt, service_tier, data_residency, vertex_location)
    return receipt.total


def store_receipt_breakdown(
    litellm_logging_obj: LitellmLoggingObject | None,
    receipt: RustReceipt,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
) -> None:
    """The cost breakdown of a call Rust priced, stored on its logging object as ``completion_cost`` stores it."""
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=receipt.prompt_cost,
        completion_tokens_cost_usd_dollar=receipt.completion_cost,
        cost_for_built_in_tools_cost_usd_dollar=receipt.tools_cost,
        total_cost_usd_dollar=receipt.total,
        original_cost=receipt.original_cost,
        discount_percent=receipt.discount_percent,
        discount_amount=receipt.discount_amount,
        margin_percent=receipt.margin_percent,
        margin_fixed_amount=receipt.margin_fixed_amount,
        margin_total_amount=receipt.margin_total_amount,
        cache_read_cost=receipt.cache_read_cost,
        cache_creation_cost=receipt.cache_creation_cost,
        reasoning_cost=receipt.reasoning_cost,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        billed_token_rates=billed_token_rates(receipt),
    )
