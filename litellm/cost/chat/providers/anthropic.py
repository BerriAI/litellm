"""
Helper util for handling anthropic-specific cost calculation
- e.g.: prompt caching
"""

from collections.abc import Mapping, Sequence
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


class _CacheCreation(TypedDict, total=False):
    ephemeral_5m_input_tokens: ReadOnly[int | None]
    ephemeral_1h_input_tokens: ReadOnly[int | None]


class _OutputTokensDetails(TypedDict, total=False):
    thinking_tokens: ReadOnly[int | None]


class _UsageIteration(TypedDict, total=False):
    type: ReadOnly[str | None]
    model: ReadOnly[str | None]
    input_tokens: ReadOnly[int | None]
    output_tokens: ReadOnly[int | None]
    cache_creation_input_tokens: ReadOnly[int | None]
    cache_read_input_tokens: ReadOnly[int | None]
    cache_creation: ReadOnly[_CacheCreation | None]
    output_tokens_details: ReadOnly[_OutputTokensDetails | None]


_USAGE_ITERATION: Final[TypeAdapter[_UsageIteration]] = TypeAdapter(_UsageIteration)


class _AdvisorTokens(TypedDict):
    """What one ``advisor_message`` iteration used, on the advisor model it names."""

    model: ReadOnly[str]
    input: ReadOnly[int]
    output: ReadOnly[int]
    thinking: ReadOnly[int]
    cache_read: ReadOnly[int]
    cache_write: ReadOnly[int]
    cache_write_1h: ReadOnly[int]


def _advisor_tokens(iteration: object) -> _AdvisorTokens | None:
    """The tokens of ``iteration`` when it is an advisor sub-inference on a model the cost map prices."""
    try:
        parsed: Final = _USAGE_ITERATION.validate_python(iteration)
    except ValidationError:
        return None
    model: Final = parsed.get("model")
    if parsed.get("type") != "advisor_message" or not model:
        return None
    try:
        advisor_info: Final = litellm.get_model_info(model=model, custom_llm_provider="anthropic")
    except Exception:  # noqa: BLE001  # an advisor model without a price row stays billed at the executor's rates
        return None
    if not (advisor_info.get("input_cost_per_token") or 0) > 0:
        return None
    cache_write: Final = max(parsed.get("cache_creation_input_tokens") or 0, 0)
    return _AdvisorTokens(
        model=model,
        input=max(parsed.get("input_tokens") or 0, 0),
        output=max(parsed.get("output_tokens") or 0, 0),
        thinking=max((parsed.get("output_tokens_details") or {}).get("thinking_tokens") or 0, 0),
        cache_read=max(parsed.get("cache_read_input_tokens") or 0, 0),
        cache_write=cache_write,
        cache_write_1h=min(
            max((parsed.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0, 0), cache_write
        ),
    )


def _advisor_usage(tokens: _AdvisorTokens) -> "Usage":
    from litellm.types.utils import (
        CacheCreationTokenDetails,
        CompletionTokensDetailsWrapper,
        PromptTokensDetailsWrapper,
        Usage,
    )

    prompt_tokens: Final = tokens["input"] + tokens["cache_read"] + tokens["cache_write"]
    thinking: Final = min(tokens["thinking"], tokens["output"])
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=tokens["output"],
        total_tokens=prompt_tokens + tokens["output"],
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=tokens["cache_read"],
            cache_creation_tokens=tokens["cache_write"],
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=tokens["cache_write"] - tokens["cache_write_1h"],
                ephemeral_1h_input_tokens=tokens["cache_write_1h"],
            ),
            text_tokens=tokens["input"],
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(
            reasoning_tokens=thinking, text_tokens=tokens["output"] - thinking
        ),
        cache_creation_input_tokens=tokens["cache_write"],
        cache_read_input_tokens=tokens["cache_read"],
    )


def _less(count: int | None, taken: int) -> int | None:
    return None if count is None else max(count - taken, 0)


def _usage_without_advisors(usage: "Usage", advisors: Sequence[_AdvisorTokens]) -> "Usage":
    """``usage`` with the tokens of ``advisors`` taken out, leaving what bills at the executor's rates."""
    text: Final = sum(advisor["input"] for advisor in advisors)
    output: Final = sum(advisor["output"] for advisor in advisors)
    cache_read: Final = sum(advisor["cache_read"] for advisor in advisors)
    cache_write: Final = sum(advisor["cache_write"] for advisor in advisors)
    cache_write_1h: Final = sum(advisor["cache_write_1h"] for advisor in advisors)
    prompt_details: Final = usage.prompt_tokens_details
    write_details: Final = None if prompt_details is None else prompt_details.cache_creation_token_details
    completion_details: Final = usage.completion_tokens_details
    thinking: Final = min(
        sum(min(advisor["thinking"], advisor["output"]) for advisor in advisors),
        0 if completion_details is None else completion_details.reasoning_tokens or 0,
    )
    remaining_cache_read: Final = max(
        (0 if prompt_details is None else prompt_details.cached_tokens or 0) - cache_read, 0
    )
    remaining_cache_write: Final = max(
        (0 if prompt_details is None else prompt_details.cache_creation_tokens or 0) - cache_write, 0
    )
    return usage.model_copy(
        update={
            "iterations": None,
            "prompt_tokens": max(usage.prompt_tokens - text - cache_read - cache_write, 0),
            "completion_tokens": max(usage.completion_tokens - output, 0),
            "total_tokens": max(usage.total_tokens - text - cache_read - cache_write - output, 0),
            "prompt_tokens_details": None
            if prompt_details is None
            else prompt_details.model_copy(
                update={
                    "text_tokens": _less(prompt_details.text_tokens, text),
                    "cached_tokens": remaining_cache_read,
                    "cache_creation_tokens": remaining_cache_write,
                    "cache_write_tokens": _less(prompt_details.cache_write_tokens, cache_write),
                    "cache_creation_token_details": None
                    if write_details is None
                    else write_details.model_copy(
                        update={
                            "ephemeral_5m_input_tokens": _less(
                                write_details.ephemeral_5m_input_tokens, cache_write - cache_write_1h
                            ),
                            "ephemeral_1h_input_tokens": _less(write_details.ephemeral_1h_input_tokens, cache_write_1h),
                        }
                    ),
                }
            ),
            "completion_tokens_details": None
            if completion_details is None
            else completion_details.model_copy(
                update={
                    "reasoning_tokens": _less(completion_details.reasoning_tokens, thinking),
                    "text_tokens": _less(completion_details.text_tokens, output - thinking),
                }
            ),
            "cache_creation_input_tokens": remaining_cache_write,
            "cache_read_input_tokens": remaining_cache_read,
        }
    )


_USAGE_ITERATIONS: Final[TypeAdapter[Sequence[object] | None]] = TypeAdapter(Sequence[object] | None)


def priced_advisors(usage: "Usage") -> tuple[_AdvisorTokens, ...]:
    try:
        iterations: Final = _USAGE_ITERATIONS.validate_python(getattr(usage, "iterations", None))
    except ValidationError:
        return ()
    return tuple(advisor for iteration in iterations or () if (advisor := _advisor_tokens(iteration)) is not None)


def cost_per_token(
    model: str, usage: "Usage", service_tier: str | None = None, model_info: "ModelInfo | None" = None
) -> tuple[float, float]:
    """
    Prompt and completion cost of ``usage`` on an Anthropic model, with the speed and geo uplifts its row carries.

    ``model`` is the model name without provider prefix, ``service_tier`` the tier the response was served at and
    ``model_info`` the deployment's effective prices when they override the public rates. ``usage`` sums every
    ``usage.iterations`` entry, and Anthropic bills an ``advisor_message`` one at the advisor model's rates, so those
    tokens are priced on the model the iteration names.
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool#usage-and-billing
    """
    advisors: Final = priced_advisors(usage)
    if not advisors:
        return _single_model_cost(model, usage, service_tier, model_info)
    costs: Final = (
        _single_model_cost(model, _usage_without_advisors(usage, advisors), service_tier, model_info),
        *(_single_model_cost(advisor["model"], _advisor_usage(advisor), service_tier, None) for advisor in advisors),
    )
    return sum(prompt for prompt, _ in costs), sum(completion for _, completion in costs)


def _single_model_cost(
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
