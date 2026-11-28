"""Independent expected cost of one LLM call, from the usage the caller was shown.

Nothing here imports litellm or reads the proxy's own cost resolution. The rates
come from the cost map entry a test names or from rates the test configured, and
the arithmetic is written out per billing dimension, so a proxy that bills a
dimension at the wrong rate or drops one disagrees with this number.

Every surface is normalized to one shape first: input tokens include the cache
read and cache write tokens, and output tokens include the reasoning tokens.
Anthropic Messages reports input exclusive of the cache tokens, chat completions
and Responses report it inclusive.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Final, Literal

BillingComponent = Literal["cache_read", "cache_creation", "reasoning"]

COST_REL_TOLERANCE: Final = 1e-6
COST_ABS_TOLERANCE: Final = 1e-12


@dataclass(frozen=True, slots=True)
class Rates:
    """USD per token. A rate left None is undeclared, so tokens of that kind
    cannot be priced, except reasoning, which every in-scope provider (Gemini,
    OpenAI, Anthropic, Bedrock-hosted models) bills as output unless a separate
    reasoning rate is declared."""

    input: float
    output: float
    cache_read: float | None = None
    cache_creation: float | None = None
    reasoning: float | None = None


@dataclass(frozen=True, slots=True)
class BilledUsage:
    """`reasoning_tokens` is None when the surface reports no reasoning subcount."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int | None = None

    @property
    def fresh_input_tokens(self) -> int:
        return self.input_tokens - self.cache_read_tokens - self.cache_creation_tokens

    @property
    def text_output_tokens(self) -> int:
        return self.output_tokens - (self.reasoning_tokens or 0)


@dataclass(frozen=True, slots=True)
class CostLines:
    fresh_input: float
    cache_read: float
    cache_creation: float
    text_output: float
    reasoning: float

    @property
    def total(self) -> float:
        return self.fresh_input + self.cache_read + self.cache_creation + self.text_output + self.reasoning


@dataclass(frozen=True, slots=True)
class UnpricedComponent:
    component: BillingComponent
    tokens: int | None


@dataclass(frozen=True, slots=True)
class InconsistentUsage:
    reason: str


@dataclass(frozen=True, slots=True)
class MissingUsage:
    """The surface answered without a count the bill depends on. Never read as zero."""

    field: str


@dataclass(frozen=True, slots=True)
class InvalidRates:
    reason: str


Normalized = BilledUsage | MissingUsage | InconsistentUsage
Priced = CostLines | UnpricedComponent | InconsistentUsage | InvalidRates


def _normalized(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None,
    cache_creation_tokens: int | None,
    reasoning_tokens: int | None,
) -> Normalized:
    """Cache and reasoning counts the surface omits mean none were billed. Input and
    output counts it omits make the call unpriceable."""
    if input_tokens is None:
        return MissingUsage("input tokens")
    if output_tokens is None:
        return MissingUsage("output tokens")
    counts: Final = (
        input_tokens,
        output_tokens,
        cache_read_tokens or 0,
        cache_creation_tokens or 0,
        reasoning_tokens or 0,
    )
    if min(counts) < 0:
        return InconsistentUsage(f"negative token count in {counts}")
    usage: Final = BilledUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens or 0,
        cache_creation_tokens=cache_creation_tokens or 0,
        reasoning_tokens=reasoning_tokens,
    )
    if usage.fresh_input_tokens < 0:
        return InconsistentUsage(f"cache tokens exceed input tokens: {usage}")
    if usage.text_output_tokens < 0:
        return InconsistentUsage(f"reasoning tokens exceed output tokens: {usage}")
    return usage


def chat_usage(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    cache_creation_tokens: int | None,
    reasoning_tokens: int | None,
) -> Normalized:
    return _normalized(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cache_read_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def messages_usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_input_tokens: int | None,
    cache_creation_input_tokens: int | None,
) -> Normalized:
    if input_tokens is None:
        return MissingUsage("input tokens")
    return _normalized(
        input_tokens=input_tokens + (cache_read_input_tokens or 0) + (cache_creation_input_tokens or 0),
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_input_tokens,
        cache_creation_tokens=cache_creation_input_tokens,
        reasoning_tokens=None,
    )


def responses_usage(
    *, input_tokens: int | None, output_tokens: int | None, cached_tokens: int | None, reasoning_tokens: int | None
) -> Normalized:
    return _normalized(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached_tokens,
        cache_creation_tokens=None,
        reasoning_tokens=reasoning_tokens,
    )


def _invalid_rates(rates: Rates) -> InvalidRates | None:
    candidates: Final = (rates.input, rates.output, rates.cache_read, rates.cache_creation, rates.reasoning)
    declared: Final = tuple(rate for rate in candidates if rate is not None)
    if min(declared) < 0:
        return InvalidRates(f"negative rate in {rates}")
    return None


def _unpriced(usage: BilledUsage, rates: Rates) -> UnpricedComponent | None:
    if usage.cache_read_tokens and rates.cache_read is None:
        return UnpricedComponent("cache_read", usage.cache_read_tokens)
    if usage.cache_creation_tokens and rates.cache_creation is None:
        return UnpricedComponent("cache_creation", usage.cache_creation_tokens)
    if usage.reasoning_tokens is None and rates.reasoning is not None and rates.reasoning != rates.output:
        return UnpricedComponent("reasoning", None)
    return None


def price(usage: BilledUsage, rates: Rates) -> Priced:
    invalid: Final = _invalid_rates(rates)
    if invalid is not None:
        return invalid
    unpriced: Final = _unpriced(usage, rates)
    if unpriced is not None:
        return unpriced
    return CostLines(
        fresh_input=usage.fresh_input_tokens * rates.input,
        cache_read=usage.cache_read_tokens * (rates.cache_read or 0.0),
        cache_creation=usage.cache_creation_tokens * (rates.cache_creation or 0.0),
        text_output=usage.text_output_tokens * rates.output,
        reasoning=(usage.reasoning_tokens or 0) * (rates.output if rates.reasoning is None else rates.reasoning),
    )


def same_cost(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=COST_REL_TOLERANCE, abs_tol=COST_ABS_TOLERANCE)
