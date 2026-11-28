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

import math
from dataclasses import dataclass, replace
from math import isclose
from typing import Final, Literal

BillingComponent = Literal["cache_read", "cache_creation", "reasoning", "grounding", "audio", "code_interpreter"]

COST_REL_TOLERANCE: Final = 1e-6
COST_ABS_TOLERANCE: Final = 1e-12


@dataclass(frozen=True, slots=True)
class Rates:
    """USD per token. An undeclared grounding rate leaves grounding unpriced. Every other
    undeclared rate borrows the one litellm's quote borrows (rust/crates/cost/src/quote.rs
    Quote::rate): cache read and cache write the input rate, audio input, cached audio and
    audio output their text counterparts, and reasoning the output rate."""

    input: float
    output: float
    cache_read: float | None = None
    cache_creation: float | None = None
    reasoning: float | None = None
    grounding_request: float | None = None
    grounding_per_prompt: bool = False
    input_audio: float | None = None
    output_audio: float | None = None
    cache_read_audio: float | None = None
    code_interpreter_session: float | None = None


@dataclass(frozen=True, slots=True)
class BilledUsage:
    """`reasoning_tokens` is None when the surface reports no reasoning subcount."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int | None = None
    grounding_requests: int = 0
    code_interpreter_sessions: int = 0
    input_audio_tokens: int = 0
    cached_audio_tokens: int = 0
    output_audio_tokens: int = 0

    @property
    def fresh_input_tokens(self) -> int:
        return self.input_tokens - self.cache_read_tokens - self.cache_creation_tokens

    @property
    def fresh_audio_input_tokens(self) -> int:
        return self.input_audio_tokens - self.cached_audio_tokens

    @property
    def text_output_tokens(self) -> int:
        return self.output_tokens - (self.reasoning_tokens or 0) - self.output_audio_tokens


@dataclass(frozen=True, slots=True)
class CostLines:
    fresh_input: float
    cache_read: float
    cache_creation: float
    text_output: float
    reasoning: float
    grounding: float = 0.0
    audio_input: float = 0.0
    audio_cache_read: float = 0.0
    audio_output: float = 0.0
    code_interpreter: float = 0.0

    @property
    def total(self) -> float:
        return math.fsum(
            (
                self.fresh_input,
                self.cache_read,
                self.cache_creation,
                self.text_output,
                self.reasoning,
                self.grounding,
                self.code_interpreter,
                self.audio_input,
                self.audio_cache_read,
                self.audio_output,
            )
        )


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


Unit = Literal["search", "image", "page", "second"]


@dataclass(frozen=True, slots=True)
class UnitUsage:
    """A call billed per unit instead of per token: rerank search units, generated
    images, OCR pages, seconds of transcribed audio. `units` is the amount the caller
    was shown."""

    units: float
    unit: Unit


Normalized = BilledUsage | UnitUsage | MissingUsage | InconsistentUsage
Priced = CostLines | UnpricedComponent | InconsistentUsage | InvalidRates


def _normalized(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None,
    cache_creation_tokens: int | None,
    reasoning_tokens: int | None,
    grounding_requests: int | None = None,
) -> Normalized:
    """Cache, reasoning and grounding counts the surface omits mean none were billed.
    Input and output counts it omits make the call unpriceable."""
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
        grounding_requests=grounding_requests or 0,
    )
    if (grounding_requests or 0) < 0:
        return InconsistentUsage(f"negative grounding request count {grounding_requests}")
    if usage.fresh_input_tokens < 0:
        return InconsistentUsage(f"cache tokens exceed input tokens: {usage}")
    if usage.text_output_tokens < 0:
        return InconsistentUsage(f"reasoning and audio tokens exceed output tokens: {usage}")
    return usage


def chat_usage(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    cache_creation_tokens: int | None,
    reasoning_tokens: int | None,
    grounding_requests: int | None = None,
) -> Normalized:
    return _normalized(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cache_read_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        reasoning_tokens=reasoning_tokens,
        grounding_requests=grounding_requests,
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


def realtime_usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    input_audio_tokens: int | None,
    cached_tokens: int | None,
    cached_audio_tokens: int | None,
    output_audio_tokens: int | None,
) -> Normalized:
    """OpenAI realtime usage (litellm normalizes every realtime provider to it): input
    and output totals include their audio tokens, cached tokens include cached audio."""
    counts: Final = (input_audio_tokens or 0, cached_audio_tokens or 0, output_audio_tokens or 0)
    if min(counts) < 0:
        return InconsistentUsage(f"negative audio token count in {counts}")
    if (cached_audio_tokens or 0) > min(cached_tokens or 0, input_audio_tokens or 0):
        return InconsistentUsage(f"cached audio {cached_audio_tokens} exceeds cached or audio input tokens")
    normalized: Final = _normalized(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached_tokens,
        cache_creation_tokens=None,
        reasoning_tokens=None,
    )
    if not isinstance(normalized, BilledUsage):
        return normalized
    with_audio: Final = replace(
        normalized,
        input_audio_tokens=input_audio_tokens or 0,
        cached_audio_tokens=cached_audio_tokens or 0,
        output_audio_tokens=output_audio_tokens or 0,
    )
    if with_audio.input_audio_tokens > with_audio.input_tokens or with_audio.text_output_tokens < 0:
        return InconsistentUsage(f"audio tokens exceed their totals: {with_audio}")
    if with_audio.fresh_input_tokens < with_audio.fresh_audio_input_tokens:
        return InconsistentUsage(f"cached and uncached audio tokens add up to more than the input: {with_audio}")
    return with_audio


def gemini_usage(
    *,
    prompt_tokens: int | None,
    candidates_tokens: int | None,
    thoughts_tokens: int | None,
    cached_tokens: int | None,
    tool_use_prompt_tokens: int | None,
    total_tokens: int | None,
) -> Normalized:
    """Gemini usageMetadata. Input is the prompt plus the tool-use prompt (url context
    and similar tools bill their retrieved tokens as input), cached content is part of
    the prompt. Gemini reports candidates either inclusive or exclusive of thoughts;
    they are inclusive exactly when prompt + candidates + tool-use prompt equals the
    total, otherwise the thoughts are added to the output."""
    if prompt_tokens is None:
        return MissingUsage("promptTokenCount")
    if candidates_tokens is None:
        return MissingUsage("candidatesTokenCount")
    tool_use: Final = tool_use_prompt_tokens or 0
    thoughts: Final = thoughts_tokens or 0
    inclusive: Final = prompt_tokens + candidates_tokens + tool_use == total_tokens
    return _normalized(
        input_tokens=prompt_tokens + tool_use,
        output_tokens=candidates_tokens if inclusive else candidates_tokens + thoughts,
        cache_read_tokens=cached_tokens,
        cache_creation_tokens=None,
        reasoning_tokens=thoughts_tokens,
    )


def _invalid_rates(rates: Rates) -> InvalidRates | None:
    candidates: Final = (
        rates.input,
        rates.output,
        rates.cache_read,
        rates.cache_creation,
        rates.reasoning,
        rates.grounding_request,
        rates.input_audio,
        rates.output_audio,
        rates.cache_read_audio,
        rates.code_interpreter_session,
    )
    declared: Final = tuple(rate for rate in candidates if rate is not None)
    if min(declared) < 0:
        return InvalidRates(f"negative rate in {rates}")
    return None


def _unpriced(usage: BilledUsage, rates: Rates) -> UnpricedComponent | None:
    if usage.reasoning_tokens is None and rates.reasoning is not None and rates.reasoning != rates.output:
        return UnpricedComponent("reasoning", None)
    if usage.grounding_requests and rates.grounding_request is None:
        return UnpricedComponent("grounding", usage.grounding_requests)
    if usage.code_interpreter_sessions and rates.code_interpreter_session is None:
        return UnpricedComponent("code_interpreter", usage.code_interpreter_sessions)
    return None


def price(usage: BilledUsage, rates: Rates) -> Priced:
    invalid: Final = _invalid_rates(rates)
    if invalid is not None:
        return invalid
    unpriced: Final = _unpriced(usage, rates)
    if unpriced is not None:
        return unpriced
    cache_read: Final = rates.input if rates.cache_read is None else rates.cache_read
    return CostLines(
        fresh_input=(usage.fresh_input_tokens - usage.fresh_audio_input_tokens) * rates.input,
        cache_read=(usage.cache_read_tokens - usage.cached_audio_tokens) * cache_read,
        cache_creation=usage.cache_creation_tokens
        * (rates.input if rates.cache_creation is None else rates.cache_creation),
        text_output=usage.text_output_tokens * rates.output,
        reasoning=(usage.reasoning_tokens or 0) * (rates.output if rates.reasoning is None else rates.reasoning),
        grounding=_billable_grounding(usage, rates) * (rates.grounding_request or 0.0),
        code_interpreter=usage.code_interpreter_sessions * (rates.code_interpreter_session or 0.0),
        audio_input=usage.fresh_audio_input_tokens * (rates.input if rates.input_audio is None else rates.input_audio),
        audio_cache_read=usage.cached_audio_tokens
        * (cache_read if rates.cache_read_audio is None else rates.cache_read_audio),
        audio_output=usage.output_audio_tokens * (rates.output if rates.output_audio is None else rates.output_audio),
    )


def _billable_grounding(usage: BilledUsage, rates: Rates) -> int:
    """Per-query grounding bills every query; per-prompt grounding bills one fee for a
    prompt that grounded at all."""
    if rates.grounding_per_prompt:
        return 1 if usage.grounding_requests else 0
    return usage.grounding_requests


def unit_usage(units: float | None, unit: Unit) -> Normalized:
    if units is None:
        return MissingUsage(f"{unit} count")
    if units < 0:
        return InconsistentUsage(f"negative {unit} count {units}")
    return UnitUsage(units=units, unit=unit)


def price_units(usage: UnitUsage, rate: float) -> float | InvalidRates:
    if rate < 0:
        return InvalidRates(f"negative per-{usage.unit} rate {rate}")
    return usage.units * rate


def same_cost(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=COST_REL_TOLERANCE, abs_tol=COST_ABS_TOLERANCE)
