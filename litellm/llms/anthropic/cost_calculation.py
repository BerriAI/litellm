"""
Helper util for handling anthropic-specific cost calculation
- e.g.: prompt caching
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Optional

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.llm_cost_calc.pricing_bridge import price_model
from litellm.litellm_core_utils.llm_cost_calc.utils import (
    generic_cost_per_token,
    get_provider_specific_geo_multiplier,
    get_provider_specific_speed_multiplier,
    get_web_search_requests_from_usage,
)
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo, Usage

# A refusal before any output is billed only in these categories, per
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#how-refusals-are-billed (2026-11-03)
BILLED_REFUSAL_CATEGORIES: Final = frozenset({"bio", "frontier_llm", "reasoning_extraction"})

_USAGE_ITERATIONS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_REFUSAL_CATEGORIES: Final = TypeAdapter(tuple[str | None, ...])
_PRICING_FIELDS: Final = ("inference_geo", "speed")


def cost_per_token(
    model: str, usage: "Usage", service_tier: str | None = None, model_info: "ModelInfo | None" = None
) -> tuple[float, float]:
    """
    Prompt and completion cost of ``usage`` on an Anthropic model, with the speed and geo uplifts its row carries.

    ``model`` is the model name without provider prefix, ``service_tier`` the tier the response was served at and
    ``model_info`` the deployment's effective prices when they override the public rates.
    """
    iterations: Final = _usage_iterations(usage)
    served_by: Final = _fallback_messages(iterations)
    if not served_by:
        return _single_model_cost_per_token(model, usage, service_tier, model_info)
    # Pricing by any model other than the one that answered means the deployment set its own prices or base_model
    prices_each_attempt_at_its_model: Final = _attempt_model(served_by[-1], model) == model
    costs: Final = tuple(
        _attempt_cost(
            attempt=attempt,
            attempt_model=_attempt_model(attempt, model) if prices_each_attempt_at_its_model else model,
            model=model,
            usage=usage,
            service_tier=service_tier,
            model_info=model_info,
        )
        for attempt in _billed_fallback_attempts(iterations, usage)
    )
    return sum(prompt_cost for prompt_cost, _ in costs), sum(completion_cost for _, completion_cost in costs)


def has_server_side_fallback(usage: "Usage") -> bool:
    """``usage`` reports a server-side fallback chain, which ``cost_per_token`` prices one attempt at a time."""
    return bool(_fallback_messages(_usage_iterations(usage)))


def _usage_iterations(usage: "Usage") -> Sequence[Mapping[str, object]]:
    return _USAGE_ITERATIONS.validate_python(getattr(usage, "iterations", None) or ())


def _fallback_messages(iterations: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    return tuple(attempt for attempt in iterations if attempt.get("type") == "fallback_message")


def _billed_fallback_attempts(
    iterations: Sequence[Mapping[str, object]], usage: "Usage"
) -> Sequence[Mapping[str, object]]:
    """The billed entries of a server-side fallback chain's ``usage.iterations``. The first
    ``fallback_refusal_categories`` entries declined, and one that declined before any output is billed only in a
    billed category."""
    categories: Final = _REFUSAL_CATEGORIES.validate_python(getattr(usage, "fallback_refusal_categories", None) or ())
    return tuple(
        attempt
        for index, attempt in enumerate(iterations)
        if index >= len(categories) or _produced_output(attempt) or categories[index] in BILLED_REFUSAL_CATEGORIES
    )


def _produced_output(attempt: Mapping[str, object]) -> bool:
    match attempt:
        case {"output_tokens": int() as output_tokens}:
            return output_tokens > 0
        case _:
            return False


def _attempt_model(attempt: Mapping[str, object], default: str) -> str:
    match attempt:
        case {"model": str() as attempt_model}:
            return attempt_model
        case _:
            return default


def _attempt_cost(
    attempt: Mapping[str, object],
    attempt_model: str,
    model: str,
    usage: "Usage",
    service_tier: str | None,
    model_info: "ModelInfo | None",
) -> tuple[float, float]:
    return _single_model_cost_per_token(
        model=attempt_model,
        usage=_attempt_usage(attempt, usage),
        service_tier=service_tier,
        model_info=model_info if attempt_model == model else None,
    )


def _attempt_usage(attempt: Mapping[str, object], usage: "Usage") -> "Usage":
    pricing_fields: Final = {field: getattr(usage, field) for field in _PRICING_FIELDS if hasattr(usage, field)}
    return litellm.AnthropicConfig().calculate_usage(usage_object={**attempt, **pricing_fields}, reasoning_content=None)


def _single_model_cost_per_token(
    model: str, usage: "Usage", service_tier: str | None, model_info: "ModelInfo | None"
) -> tuple[float, float]:
    priced: Final = price_model(
        model=model, provider="anthropic", usage=usage, service_tier=service_tier, row=model_info
    )
    if priced is not None:
        return priced
    return _python_cost_per_token(model, usage, service_tier, model_info)


def _python_cost_per_token(
    model: str, usage: "Usage", service_tier: str | None, model_info: "ModelInfo | None"
) -> tuple[float, float]:
    """Main's pricing, for a call the Rust core leaves to Python."""
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="anthropic",
        service_tier=service_tier,
        model_info=model_info,
    )
    try:
        effective_info: Final = (
            model_info
            if model_info is not None
            else litellm.get_model_info(model=model, custom_llm_provider="anthropic")
        )
        geo: Final = get_provider_specific_geo_multiplier(model_info=effective_info, usage=usage)
        speed: Final = get_provider_specific_speed_multiplier(model_info=effective_info, usage=usage)
    except Exception:  # noqa: BLE001  # copied from main: an unreadable uplift prices the call without either uplift
        return prompt_cost, completion_cost
    return prompt_cost * speed * geo, completion_cost * speed * geo


class _AnthropicServerToolUseProbe(LiteLLMBaseModel):
    web_search_requests: int | None = None


class _AnthropicUsageProbe(LiteLLMBaseModel):
    server_tool_use: _AnthropicServerToolUseProbe | None = None


class _AnthropicResponseProbe(LiteLLMBaseModel):
    usage: _AnthropicUsageProbe | None = None


def get_anthropic_web_search_requests_from_response(
    response_object: object,
) -> int | None:
    """Read usage.server_tool_use.web_search_requests from a raw Anthropic
    /v1/messages response dict, returning None when absent."""
    if not isinstance(response_object, dict):
        return None
    try:
        probe: Final = _AnthropicResponseProbe.model_validate(response_object)
    except ValidationError:
        return None
    if probe.usage is None or probe.usage.server_tool_use is None:
        return None
    return probe.usage.server_tool_use.web_search_requests


def get_cost_for_anthropic_web_search(
    model_info: Optional["ModelInfo"] = None,
    usage: Optional["Usage"] = None,
) -> float:
    """
    Get the cost of using a web search tool for Anthropic.
    """
    from litellm.types.utils import SearchContextCostPerQuery

    ## Check if web search requests are in the usage object
    if model_info is None:
        return 0.0

    if usage is None:
        return 0.0
    web_search_requests: Final = get_web_search_requests_from_usage(usage)
    if web_search_requests is None:
        return 0.0

    ## Get the cost per web search request
    search_context_pricing: Final[SearchContextCostPerQuery] = (
        model_info.get("search_context_cost_per_query") or SearchContextCostPerQuery()
    )
    cost_per_web_search_request: Final = search_context_pricing.get("search_context_size_medium", 0.0)
    if cost_per_web_search_request is None or cost_per_web_search_request == 0.0:
        return 0.0

    ## Calculate the total cost
    total_cost: Final = cost_per_web_search_request * web_search_requests
    return total_cost
