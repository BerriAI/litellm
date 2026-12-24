from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Final, TypedDict

from typing_extensions import ReadOnly

from litellm._internal_context import current_billing_time
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.cost.shared.token_details import (
    CompletionTokensDetailsResult,
    PromptTokensDetailsResult,
    parse_completion_tokens_details,
    parse_prompt_tokens_details,
    whole_token_count,
)
from litellm.litellm_core_utils.model_cost_table import ModelCostVersion, model_cost_version
from litellm.rust_bridge._rust import RustCallContext, RustPrices, RustQuote, RustTokenUsage
from litellm.types.utils import (
    Usage,
)


def _billed_prompt_tokens(usage: Usage) -> PromptTokensDetailsResult:
    """Prompt-side counts with the overlap between cached and per-modality tokens removed.

    Some providers (like xAI) report text_tokens = prompt_tokens, cached tokens included. That shows
    as text + cached + other modalities adding up to more than prompt_tokens. See issues #19680,
    #14874 and #14875. Cached and per-modality counts are both subsets of prompt_tokens and may
    overlap, so a modality only bills what the cache did not already cover.
    """
    if not usage.prompt_tokens_details:
        return PromptTokensDetailsResult(
            cache_hit_tokens=0,
            cache_hit_audio_tokens=0,
            cached_text_tokens=0,
            cached_audio_tokens=0,
            cached_image_tokens=0,
            has_cached_tokens_details=False,
            cache_creation_tokens=0,
            cache_creation_token_details=None,
            text_tokens=usage.prompt_tokens,
            audio_tokens=0,
            image_tokens=0,
            video_tokens=0,
            character_count=0,
            image_count=0,
            video_length_seconds=0.0,
            audio_length_seconds=0.0,
            query_count=0,
        )
    details: Final = parse_prompt_tokens_details(usage)
    cache_hit: Final = details["cache_hit_tokens"]
    cache_creation: Final = details["cache_creation_tokens"]
    text_tokens: Final = details["text_tokens"]
    audio_tokens: Final = details["audio_tokens"]
    image_tokens: Final = details["image_tokens"]
    video_tokens: Final = details["video_tokens"]
    total_details: Final = text_tokens + cache_hit + audio_tokens + cache_creation + image_tokens + video_tokens
    if (cache_hit > 0 or cache_creation > 0) and total_details > usage.prompt_tokens:
        uncached_budget: Final = max(usage.prompt_tokens - cache_hit - cache_creation, 0)
        billable_audio: Final = min(audio_tokens, uncached_budget)
        billable_image: Final = min(image_tokens, uncached_budget - billable_audio)
        billable_video: Final = min(video_tokens, uncached_budget - billable_audio - billable_image)
        return {
            **details,
            "audio_tokens": billable_audio,
            "image_tokens": billable_image,
            "video_tokens": billable_video,
            "text_tokens": uncached_budget - billable_audio - billable_image - billable_video,
        }
    if text_tokens == 0 and details["image_count"] == 0:
        # inconsistent streaming usage can report more parts than prompt tokens, so clamp at zero
        remainder: Final = usage.prompt_tokens - cache_hit - audio_tokens - cache_creation - image_tokens - video_tokens
        return {**details, "text_tokens": max(remainder, 0)}
    return details


def _billed_completion_tokens(usage: Usage) -> CompletionTokensDetailsResult:
    """Completion-side counts. Text tokens the provider did not report are whatever the reasoning,
    audio, image and video tokens leave, or every completion token when there is no breakdown."""
    if usage.completion_tokens_details is None:
        return CompletionTokensDetailsResult(
            audio_tokens=0,
            text_tokens=usage.completion_tokens,
            reasoning_tokens=0,
            image_tokens=0,
            video_tokens=0,
        )
    details: Final = parse_completion_tokens_details(usage)
    other_tokens: Final = (
        details["reasoning_tokens"] + details["audio_tokens"] + details["image_tokens"] + details["video_tokens"]
    )
    if details["text_tokens"] != 0:
        return details
    if other_tokens > 0:
        return {**details, "text_tokens": max(0, usage.completion_tokens - other_tokens)}
    return {**details, "text_tokens": usage.completion_tokens}


def _reads_explicit_cache(usage: Usage) -> bool:
    details: Final = usage.prompt_tokens_details
    if details is None or getattr(details, "cache_type", None) != "ephemeral":
        return False
    return parse_prompt_tokens_details(usage)["cache_hit_tokens"] > 0


def billed_cache_read_rate(quote: RustQuote, usage: Usage) -> float:
    """The rate ``usage``'s cached tokens bill at: the explicit cache-read rate when they are reads of a
    cache the caller created, the implicit one otherwise."""
    return quote.explicit_cache_read if _reads_explicit_cache(usage) else quote.cache_read


class ModalityCounts(TypedDict):
    text: ReadOnly[int]
    audio: ReadOnly[int]
    image: ReadOnly[int]
    video: ReadOnly[int]


class CacheReadCounts(TypedDict):
    text: ReadOnly[int]
    audio: ReadOnly[int]
    image: ReadOnly[int]
    explicit: ReadOnly[bool]


class CacheWriteCounts(TypedDict):
    default: ReadOnly[int]
    one_hour: ReadOnly[int]
    twelve_hours: ReadOnly[int]


class BilledUsage(TypedDict):
    """The quantities one call bills on each meter, the pricing core's ``TokenUsage`` document."""

    prompt_tokens: ReadOnly[int]
    input: ReadOnly[ModalityCounts]
    cache_read: ReadOnly[CacheReadCounts]
    cache_write: ReadOnly[CacheWriteCounts]
    output: ReadOnly[ModalityCounts]
    reasoning: ReadOnly[int]
    input_characters: ReadOnly[int]
    input_images: ReadOnly[int]
    input_audio_seconds: ReadOnly[float]
    input_video_seconds: ReadOnly[float]
    queries: ReadOnly[int]


def billed_usage(usage: Usage) -> BilledUsage:
    """How much of each type of token ``usage`` used, with the overlap between them factored out.

    See ``BilledUsage`` above, and ``Meter`` in ``litellm/rust/crates/cost/src/price/meter.rs``,
    for the types that exist.
    """
    prompt: Final = _billed_prompt_tokens(usage)
    completion: Final = _billed_completion_tokens(usage)
    classified_cached_tokens: Final = (
        prompt["cached_text_tokens"] + prompt["cached_audio_tokens"] + prompt["cached_image_tokens"]
    )
    write_details: Final = prompt["cache_creation_token_details"]
    one_hour_writes: Final = 0 if write_details is None else whole_token_count(write_details.ephemeral_1h_input_tokens)
    twelve_hour_writes: Final = (
        0 if write_details is None else whole_token_count(write_details.ephemeral_12h_input_tokens)
    )
    short_lived_writes: Final = (
        0
        if write_details is None
        else whole_token_count(write_details.ephemeral_5m_input_tokens)
        + whole_token_count(write_details.ephemeral_30m_input_tokens)
    )
    # writes no lifetime count covers bill at the base write rate, as the short-lived ones do
    unattributed_writes: Final = max(
        prompt["cache_creation_tokens"] - short_lived_writes - one_hour_writes - twelve_hour_writes, 0
    )
    return BilledUsage(
        prompt_tokens=whole_token_count(usage.prompt_tokens),
        input=ModalityCounts(
            text=whole_token_count(prompt["text_tokens"]),
            audio=whole_token_count(prompt["audio_tokens"]),
            image=whole_token_count(prompt["image_tokens"]),
            video=whole_token_count(prompt["video_tokens"]),
        ),
        cache_read=CacheReadCounts(
            text=whole_token_count(
                prompt["cached_text_tokens"] + max(prompt["cache_hit_tokens"] - classified_cached_tokens, 0)
            ),
            audio=whole_token_count(prompt["cached_audio_tokens"]),
            image=whole_token_count(prompt["cached_image_tokens"]),
            explicit=_reads_explicit_cache(usage),
        ),
        cache_write=CacheWriteCounts(
            default=whole_token_count(unattributed_writes + short_lived_writes),
            one_hour=one_hour_writes,
            twelve_hours=twelve_hour_writes,
        ),
        output=ModalityCounts(
            text=whole_token_count(completion["text_tokens"]),
            audio=whole_token_count(completion["audio_tokens"]),
            image=whole_token_count(completion["image_tokens"]),
            video=whole_token_count(completion["video_tokens"]),
        ),
        reasoning=whole_token_count(completion["reasoning_tokens"]),
        input_characters=whole_token_count(prompt["character_count"]),
        input_images=whole_token_count(prompt["image_count"]),
        input_audio_seconds=max(float(prompt["audio_length_seconds"]), 0.0),
        input_video_seconds=max(float(prompt["video_length_seconds"]), 0.0),
        queries=whole_token_count(prompt["query_count"]),
    )


def billed_quantities(usage: Usage) -> RustTokenUsage:
    return RustTokenUsage(billed_usage(usage))


@dataclass(frozen=True, slots=True, eq=False)
class _Row:
    row: Mapping[str, object]

    def __hash__(self) -> int:
        return id(self.row)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Row) and other.row is self.row


@lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)
def _prices_at(_version: ModelCostVersion, row: _Row, provider: str | None) -> RustPrices:
    return RustPrices(row.row, provider)


def prices_for(row: Mapping[str, object], provider: str | None) -> RustPrices:
    """``RustPrices`` for ``row``, built once per row object and cost map version."""
    return _prices_at(model_cost_version(), _Row(row), provider)


def call_context(
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    current_time: datetime | None,
    completion_window: str | None = None,
) -> RustCallContext:
    """The call facts that pick a price. A missing ``current_time`` is the pinned billing moment, and a
    naive one is read as UTC."""
    reference: Final = current_time if current_time is not None else current_billing_time()
    return RustCallContext(
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        at=reference.astimezone(timezone.utc)
        if reference.tzinfo is not None
        else reference.replace(tzinfo=timezone.utc),
        completion_window=completion_window,
    )
