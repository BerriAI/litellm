"""
Helper util for handling anthropic-specific cost calculation
- e.g.: prompt caching
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Optional

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.cost.shared.pricing_bridge import price_model
from litellm.cost.shared.utils import (
    generic_cost_per_token,
    get_provider_specific_geo_multiplier,
    get_provider_specific_speed_multiplier,
    get_web_search_requests_from_usage,
)
from litellm.exceptions import ModelNotMappedError
from litellm.types.llms.anthropic import is_advisor_iteration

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


class _UsageIteration(TypedDict, total=False, extra_items=object):
    type: ReadOnly[object]
    model: ReadOnly[object]
    input_tokens: ReadOnly[int | None]
    output_tokens: ReadOnly[int | None]
    cache_creation_input_tokens: ReadOnly[int | None]
    cache_read_input_tokens: ReadOnly[int | None]


_USAGE_ITERATIONS: Final[TypeAdapter[tuple[_UsageIteration, ...]]] = TypeAdapter(tuple[_UsageIteration, ...])


def advisor_iterations(usage: "Usage | None") -> tuple[tuple[str, "Usage"], ...]:
    """The advisor sub-inferences ``usage`` reports, each as the model that ran it and the tokens it used.

    Anthropic bills an ``advisor_message`` iteration at the rates of the model the iteration names, apart from the
    executor's own tokens: https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool#usage-and-billing"""
    try:
        iterations: Final = _USAGE_ITERATIONS.validate_python(getattr(usage, "iterations", None) or ())
    except ValidationError:
        return ()
    inference_geo: Final = getattr(usage, "inference_geo", None)
    return tuple(
        (
            model,
            litellm.AnthropicConfig().calculate_usage(
                usage_object={**iteration, "inference_geo": inference_geo}, reasoning_content=None
            ),
        )
        for iteration in iterations
        if is_advisor_iteration(iteration) and isinstance(model := iteration.get("model"), str)
    )


def _advisor_iteration_cost(advisor: str, executor: str, usage: "Usage", custom_llm_provider: str | None) -> float:
    try:
        return sum(litellm.cost_per_token(model=advisor, custom_llm_provider=custom_llm_provider, usage_object=usage))
    except ModelNotMappedError:
        return sum(litellm.cost_per_token(model=executor, custom_llm_provider=custom_llm_provider, usage_object=usage))


def advisor_cost(usage: "Usage | None", model: str, custom_llm_provider: str | None) -> float:
    """What the advisor sub-inferences of ``usage`` cost, each at the rates of the model that ran it.

    An advisor model the cost map does not price bills at the rates of ``model``, the executor."""
    return sum(
        _advisor_iteration_cost(advisor, model, advisor_usage, custom_llm_provider)
        for advisor, advisor_usage in advisor_iterations(usage)
    )


def cost_per_token(
    model: str, usage: "Usage", service_tier: str | None = None, model_info: "ModelInfo | None" = None
) -> tuple[float, float]:
    """
    Prompt and completion cost of ``usage`` on an Anthropic model, with the speed and geo uplifts its row carries.

    ``model`` is the model name without provider prefix, ``service_tier`` the tier the response was served at and
    ``model_info`` the deployment's effective prices when they override the public rates.
    """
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
