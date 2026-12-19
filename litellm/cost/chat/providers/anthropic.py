"""
Helper util for handling anthropic-specific cost calculation
- e.g.: prompt caching
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Optional

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.cost.shared.pricing_bridge import price_model
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.shared.uplifts import get_provider_specific_geo_multiplier, get_provider_specific_speed_multiplier
from litellm.cost.shared.web_search_requests import get_web_search_requests_from_usage
from litellm.exceptions import ModelNotMappedError
from litellm.litellm_core_utils.core_helpers import attribute_or_none, claude_subscription_usage
from litellm.types.llms.anthropic import advisor_iteration

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo, Usage


# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#how-refusals-are-billed
_REFUSAL_CATEGORIES_BILLED_BEFORE_OUTPUT: Final = frozenset({"bio", "frontier_llm", "reasoning_extraction"})


ANTHROPIC_API_HOST: Final = "api.anthropic.com"


class _RefusalStopDetails(TypedDict, total=False):
    category: ReadOnly[object]


_REFUSAL_STOP_DETAILS: Final[TypeAdapter[_RefusalStopDetails]] = TypeAdapter(_RefusalStopDetails)


def is_unbilled_refusal(message: Mapping[str, object], output_tokens: int) -> bool:
    """Whether Anthropic bills nothing for ``message``: a refusal before any output, outside the categories it bills.

    ``message`` carries the Messages API ``stop_reason`` and ``stop_details``, and ``output_tokens`` is what its usage
    reports. A refusal after partial output is billed, so any output token keeps the charge."""
    if message.get("stop_reason") != "refusal" or output_tokens > 0:
        return False
    try:
        category: Final = _REFUSAL_STOP_DETAILS.validate_python(message.get("stop_details")).get("category")
    except ValidationError:
        return True
    return not (isinstance(category, str) and category in _REFUSAL_CATEGORIES_BILLED_BEFORE_OUTPUT)


_USAGE_ITERATIONS: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_USAGE_ATTEMPTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_REFUSAL_CATEGORIES: Final = TypeAdapter(tuple[str | None, ...])
_PRICING_FIELDS: Final = ("inference_geo", "speed")


def advisor_iterations(usage: "Usage | None") -> tuple[tuple[str, "Usage"], ...]:
    """The advisor sub-inferences ``usage`` reports, each as the model that ran it and the tokens it used.

    Anthropic bills an ``advisor_message`` iteration at the rates of the model the iteration names, apart from the
    executor's own tokens: https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool#usage-and-billing"""
    try:
        iterations: Final = _USAGE_ITERATIONS.validate_python(attribute_or_none(usage, "iterations") or ())
    except ValidationError:
        return ()
    inference_geo: Final = attribute_or_none(usage, "inference_geo")
    return tuple(
        (
            advisor["model"],
            litellm.AnthropicConfig().calculate_usage(
                usage_object={**advisor, "inference_geo": inference_geo}, reasoning_content=None
            ),
        )
        for advisor in map(advisor_iteration, iterations)
        if advisor is not None
    )


def is_priced(model: str, custom_llm_provider: str | None) -> bool:
    """Whether the cost map gives ``model`` a rate of its own, which a model known only by a fallback rule lacks."""
    try:
        model_info: Final = litellm.utils.get_model_info_helper(
            model=model, custom_llm_provider=custom_llm_provider, preserve_unset_costs=True
        )
    except ModelNotMappedError:
        return False
    return model_info.get("input_cost_per_token") is not None


def advisor_cost(
    usage: "Usage | None",
    custom_llm_provider: str | None,
    request_cost: Callable[["Usage", str | None], float],
    *,
    custom_pricing: bool,
) -> float:
    """What the advisor sub-inferences of ``usage`` cost, each at the rates of the model that ran it.

    ``request_cost`` prices tokens the way the request's own tokens are priced, region and service tier included,
    at the rates of the model it is given or of the request's own model when given none. The request's own model
    bills an advisor model the cost map does not price, and every advisor when ``custom_pricing`` says the
    deployment sets its own rates."""
    return sum(
        request_cost(advisor_usage, None if custom_pricing or not is_priced(advisor, custom_llm_provider) else advisor)
        for advisor, advisor_usage in advisor_iterations(usage)
    )


def subscription_cost_per_token(
    model: str,
    usage: "Usage",
    service_tier: str | None,
    response: object | None,
    response_headers: Mapping[str, object] | None,
) -> tuple[float, float]:
    """Account for paid overage or an operator's API-rate reporting preference."""
    signals: Final = claude_subscription_usage(
        {"custom_llm_provider": "claude_subscription", "response_headers": response_headers}, response
    )
    if litellm.price_subscriptions_at_api_rates or (signals is not None and signals["is_overage"]):
        return cost_per_token(model=model, usage=usage, service_tier=service_tier)
    return 0.0, 0.0


def cost_per_token(
    model: str,
    usage: "Usage",
    service_tier: str | None = None,
    model_info: "ModelInfo | None" = None,
    custom_llm_provider: str = "anthropic",
) -> tuple[float, float]:
    """
    Prompt and completion cost of ``usage`` on an Anthropic model, with the speed and geo uplifts its row carries.

    ``model`` is the model name without provider prefix, ``service_tier`` the tier the response was served at,
    ``model_info`` the deployment's effective prices when they override the public rates and
    ``custom_llm_provider`` the first-party Claude API provider whose cost map rows price the call.
    """
    iterations: Final = _usage_attempts(usage)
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
    return bool(_fallback_messages(_usage_attempts(usage)))


def _usage_attempts(usage: "Usage") -> Sequence[Mapping[str, object]]:
    return _USAGE_ATTEMPTS.validate_python(getattr(usage, "iterations", None) or ())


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
        if index >= len(categories)
        or _produced_output(attempt)
        or categories[index] in _REFUSAL_CATEGORIES_BILLED_BEFORE_OUTPUT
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
        model=model, provider=custom_llm_provider, usage=usage, service_tier=service_tier, row=model_info
    )
    if priced is not None:
        return priced
    return _python_cost_per_token(model, usage, service_tier, model_info, custom_llm_provider)


def _python_cost_per_token(
    model: str,
    usage: "Usage",
    service_tier: str | None,
    model_info: "ModelInfo | None",
    custom_llm_provider: str,
) -> tuple[float, float]:
    """Main's pricing, for a call the Rust core leaves to Python."""
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        service_tier=service_tier,
        model_info=model_info,
    )
    try:
        effective_info: Final = (
            model_info
            if model_info is not None
            else litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        )
        geo: Final = get_provider_specific_geo_multiplier(model_info=effective_info, usage=usage)
        speed: Final = get_provider_specific_speed_multiplier(model_info=effective_info, usage=usage)
    except Exception:  # noqa: BLE001  # copied from main: an unreadable uplift prices the call without either uplift
        return prompt_cost, completion_cost
    return prompt_cost * speed * geo, completion_cost * speed * geo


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
