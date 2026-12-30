from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.cost.shared.constants import IMAGE_CALL_TYPES, SPEECH_CALL_TYPES, VIDEO_CALL_TYPES
from litellm.cost.shared.pricing_bridge import adjusted_cost
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.cost.shared.token_cost import get_token_type_cost_breakdown
from litellm.litellm_core_utils.llm_response_utils.response_metadata import response_ms_since_logging_start
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.types.utils import ModelInfo, Usage
from litellm.utils import CallTypes, CostPerToken

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def provider_stated_cost_is_overridden(
    *,
    custom_pricing: bool | None,
    custom_cost_per_token: CostPerToken | None,
    custom_cost_per_second: float | None,
    requested_model_info_override: ModelInfo | None,
    request_set_prices: bool,
    router_model_id: str | None,
    call_type: str | None,
) -> bool:
    """A price passed for this one request always beats the total the provider stated, even one equal to the Router
    deployment's price. A deployment's custom price beats it only with
    ``litellm.custom_pricing_overrides_provider_returned_cost`` on. A custom price on a call no Router deployment served
    was passed for that request, and an image or video call keeps its deployment's price."""
    # Read on every call: the proxy sets it on the package after this module is imported.
    from litellm import custom_pricing_overrides_provider_returned_cost

    return (
        custom_cost_per_token is not None
        or custom_cost_per_second is not None
        or requested_model_info_override is not None
        or request_set_prices
        or (
            bool(custom_pricing)
            and (
                router_model_id is None
                or custom_pricing_overrides_provider_returned_cost is True
                or call_type in IMAGE_CALL_TYPES
                or call_type in VIDEO_CALL_TYPES
            )
        )
    )


_CHAT_CALL_TYPES: Final = frozenset(
    {CallTypes.completion.value, CallTypes.acompletion.value, CallTypes.anthropic_messages.value}
)
_RESPONSES_CALL_TYPES: Final = frozenset({CallTypes.responses.value, CallTypes.aresponses.value})
_DECISIONS_CALL_TYPES: Final = frozenset({CallTypes.decisions.value, CallTypes.adecisions.value})

PROVIDERS_STATING_EVERY_CALL_COST: Final = frozenset({"litellm_proxy", "opencode", "opencode_go"})
PROVIDER_STATED_COST_CALL_TYPES: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "openrouter": _CHAT_CALL_TYPES | _RESPONSES_CALL_TYPES | _DECISIONS_CALL_TYPES,
        "xai": _CHAT_CALL_TYPES,
        "perplexity": _CHAT_CALL_TYPES,
        "empiriolabs": _CHAT_CALL_TYPES,
        "vercel_ai_gateway": _DECISIONS_CALL_TYPES,
    }
)


def _provider_states_the_call_cost(custom_llm_provider: object, call_type: str | None) -> bool:
    if not isinstance(custom_llm_provider, str):
        return False
    if custom_llm_provider in PROVIDERS_STATING_EVERY_CALL_COST:
        return True
    return (call_type or CallTypes.completion.value) in PROVIDER_STATED_COST_CALL_TYPES.get(
        custom_llm_provider, frozenset()
    )


def provider_states_its_own_speech_cost(custom_llm_provider: object) -> bool:
    return custom_llm_provider == "opencode"


def deployment_price_yields_to_provider_stated_cost(
    *, custom_llm_provider: object, router_model_id: str | None, call_type: str | None
) -> bool:
    """Whether a call of this type to a Router deployment that sets its own price bills the cost its provider states
    instead: an upstream LiteLLM proxy's ``x-litellm-response-cost`` and OpenCode's usage cost on every call,
    OpenRouter's ``usage.cost`` and the usage fields of xAI, Perplexity and EmpirioLabs on chat calls, and the decisions
    cost OpenRouter and Vercel AI Gateway report. A call with no known type counts as a chat call. A speech call bills a
    stated cost only from a provider that states its own speech cost."""
    if not _provider_states_the_call_cost(custom_llm_provider, call_type):
        return False
    if call_type in SPEECH_CALL_TYPES and not provider_states_its_own_speech_cost(custom_llm_provider):
        return False
    return not provider_stated_cost_is_overridden(
        custom_pricing=True,
        custom_cost_per_token=None,
        custom_cost_per_second=None,
        requested_model_info_override=None,
        request_set_prices=False,
        router_model_id=router_model_id,
        call_type=call_type,
    )


def without_provider_stated_cost(usage: Usage | None) -> Usage | None:
    if usage is None or getattr(usage, "cost", None) is None:
        return usage
    return usage.model_copy(update=MappingProxyType({"cost": None}))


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


def _response_text(completion_response: object) -> str:
    if isinstance(completion_response, (bytes, bytearray)):
        return f"<{len(completion_response)} bytes>"
    return str(completion_response)


def model_is_none_error(completion_response: object, litellm_logging_obj: LitellmLoggingObject | None) -> ValueError:
    message: Final = "Model is None and does not exist in passed completion_response."
    model_call_details: Final = {} if litellm_logging_obj is None else litellm_logging_obj.model_call_details
    if should_redact_message_logging(model_call_details) or model_call_details.get("query_image") is not None:
        return ValueError(message)
    return ValueError(f"{message} Passed completion_response={_response_text(completion_response)}, model=None")


def breakdown_total(litellm_logging_obj: LitellmLoggingObject | None) -> float | None:
    breakdown: Final = None if litellm_logging_obj is None else litellm_logging_obj.cost_breakdown
    total: Final[object] = None if breakdown is None else breakdown.get("total_cost")
    return float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None


def billed_flat_cost(
    base_cost: float,
    custom_llm_provider: str | None,
    model: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    region_name: str | None = None,
) -> float:
    adjusted: Final = adjusted_cost(base_cost, custom_llm_provider, model, region_name)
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
    completion_window: str | None = None,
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
            completion_window=completion_window,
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
