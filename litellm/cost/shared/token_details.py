from typing import Final, TypedDict, cast

from typing_extensions import ReadOnly

from litellm.types.utils import (
    CacheCreationTokenDetails,
    Usage,
    text_tokens_without_nested_reasoning,
)


def token_detail_value(details: object, key: str) -> int | None:
    if isinstance(details, dict):
        value = details.get(key)
    else:
        value = getattr(details, key, None)
    return value if isinstance(value, int) else None


def get_billable_input_tokens(usage: Usage) -> int:
    """
    Returns the number of billable input tokens.
    Subtracts cached tokens from prompt tokens if applicable.
    """
    details: Final = parse_prompt_tokens_details(usage)
    return usage.prompt_tokens - details["cache_hit_tokens"]


class PromptTokensDetailsResult(TypedDict):
    cache_hit_tokens: int
    cache_hit_audio_tokens: ReadOnly[int]

    cached_text_tokens: ReadOnly[int]
    cached_audio_tokens: ReadOnly[int]
    cached_image_tokens: ReadOnly[int]
    has_cached_tokens_details: ReadOnly[bool]
    cache_creation_tokens: int
    cache_creation_token_details: CacheCreationTokenDetails | None
    text_tokens: int
    audio_tokens: int
    image_tokens: int
    video_tokens: int
    character_count: int
    image_count: int
    video_length_seconds: float
    audio_length_seconds: float
    query_count: int


AUTO_CACHE_WRITING_PROVIDERS: Final = frozenset({"openai", "azure"})
AUTO_CACHE_WRITING_MINIMUM_PROMPT_TOKENS: Final = 1024


def provider_writes_prompt_to_cache_unasked(custom_llm_provider: object, prompt_tokens: int) -> bool:
    """OpenAI and Azure write a long prompt into their own cache without the request asking for it
    and bill every written token at the cache-creation rate, which runs above the input rate. Both
    of them cache from 1024 tokens up and nothing below that, so a shorter prompt bills the plain
    input rate. Every other provider writes only the blocks a request marks with cache_control."""
    return (
        custom_llm_provider in AUTO_CACHE_WRITING_PROVIDERS
        and prompt_tokens >= AUTO_CACHE_WRITING_MINIMUM_PROMPT_TOKENS
    )


def parse_prompt_tokens_details(usage: Usage) -> PromptTokensDetailsResult:
    cache_hit_tokens: Final = cast(int | None, getattr(usage.prompt_tokens_details, "cached_tokens", 0)) or 0
    cache_creation_tokens: Final = (
        cast(
            int | None,
            getattr(usage.prompt_tokens_details, "cache_write_tokens", 0)
            or getattr(usage.prompt_tokens_details, "cache_creation_tokens", 0),
        )
        or 0
    )
    cache_creation_token_details: Final = (
        cast(
            CacheCreationTokenDetails | None,
            getattr(usage.prompt_tokens_details, "cache_creation_token_details", None),
        )
        or None
    )
    cached_tokens_details: Final = getattr(usage.prompt_tokens_details, "cached_tokens_details", None)
    cached_audio_tokens: Final = min(token_detail_value(cached_tokens_details, "audio_tokens") or 0, cache_hit_tokens)
    cached_text_tokens: Final = min(
        token_detail_value(cached_tokens_details, "text_tokens") or 0,
        cache_hit_tokens - cached_audio_tokens,
    )
    cached_image_tokens: Final = min(
        token_detail_value(cached_tokens_details, "image_tokens") or 0,
        cache_hit_tokens - cached_audio_tokens - cached_text_tokens,
    )
    text_tokens: Final = max(
        (
            cast(int | None, getattr(usage.prompt_tokens_details, "text_tokens", None))
            or 0  # default to prompt tokens, if this field is not set
        )
        - cached_text_tokens,
        0,
    )
    audio_tokens: Final = max(
        (cast(int | None, getattr(usage.prompt_tokens_details, "audio_tokens", 0)) or 0) - cached_audio_tokens,
        0,
    )
    image_tokens: Final = max(
        (cast(int | None, getattr(usage.prompt_tokens_details, "image_tokens", 0)) or 0) - cached_image_tokens,
        0,
    )
    video_tokens: Final = _coerce_token_count(getattr(usage.prompt_tokens_details, "video_tokens", 0))
    character_count: Final = (
        cast(
            int | None,
            getattr(usage.prompt_tokens_details, "character_count", 0),
        )
        or 0
    )
    image_count: Final = cast(int | None, getattr(usage.prompt_tokens_details, "image_count", 0)) or 0
    video_length_seconds: Final = (
        cast(
            float | None,
            getattr(usage.prompt_tokens_details, "video_length_seconds", 0),
        )
        or 0.0
    )
    audio_length_seconds: Final = (
        cast(
            float | None,
            getattr(usage.prompt_tokens_details, "audio_length_seconds", 0),
        )
        or 0.0
    )
    query_count: Final = _coerce_token_count(getattr(usage.prompt_tokens_details, "query_count", 0))

    return PromptTokensDetailsResult(
        cache_hit_tokens=cache_hit_tokens,
        cache_hit_audio_tokens=cached_audio_tokens,
        cached_text_tokens=cached_text_tokens,
        cached_audio_tokens=cached_audio_tokens,
        cached_image_tokens=cached_image_tokens,
        has_cached_tokens_details=cached_tokens_details is not None,
        cache_creation_tokens=cache_creation_tokens,
        cache_creation_token_details=cache_creation_token_details,
        text_tokens=text_tokens,
        audio_tokens=audio_tokens,
        image_tokens=image_tokens,
        video_tokens=video_tokens,
        character_count=character_count,
        image_count=image_count,
        video_length_seconds=float(video_length_seconds),
        audio_length_seconds=float(audio_length_seconds),
        query_count=query_count,
    )


class CompletionTokensDetailsResult(TypedDict):
    audio_tokens: int
    text_tokens: int
    reasoning_tokens: int
    image_tokens: int
    video_tokens: int


def parse_completion_tokens_details(usage: Usage) -> CompletionTokensDetailsResult:
    audio_tokens: Final = (
        cast(
            int | None,
            getattr(usage.completion_tokens_details, "audio_tokens", 0),
        )
        or 0
    )
    reported_text_tokens: Final = (
        cast(
            int | None,
            getattr(usage.completion_tokens_details, "text_tokens", None),
        )
        or 0  # default to completion tokens, if this field is not set
    )
    reasoning_tokens: Final = (
        cast(
            int | None,
            getattr(usage.completion_tokens_details, "reasoning_tokens", 0),
        )
        or 0
    )
    image_tokens: Final = (
        cast(
            int | None,
            getattr(usage.completion_tokens_details, "image_tokens", 0),
        )
        or 0
    )
    video_tokens: Final = _coerce_token_count(getattr(usage.completion_tokens_details, "video_tokens", 0))
    text_tokens: Final = text_tokens_without_nested_reasoning(
        completion_tokens=usage.completion_tokens,
        text_tokens=reported_text_tokens,
        reasoning_tokens=reasoning_tokens,
        other_modality_tokens=audio_tokens + image_tokens + video_tokens,
    )

    return CompletionTokensDetailsResult(
        audio_tokens=audio_tokens,
        text_tokens=text_tokens,
        reasoning_tokens=reasoning_tokens,
        image_tokens=image_tokens,
        video_tokens=video_tokens,
    )


def whole_token_count(value: float | None) -> int:
    return max(int(value or 0), 0)


def _coerce_token_count(value: object) -> int:
    return value if isinstance(value, int) and value > 0 else 0


def reasoning_token_count(usage: Usage) -> int:
    parsed: Final = (
        parse_completion_tokens_details(usage)["reasoning_tokens"] if usage.completion_tokens_details is not None else 0
    )
    return parsed or _coerce_token_count(getattr(usage, "reasoning_tokens", 0))


def cache_token_counts(usage: Usage) -> tuple[int, int, int, CacheCreationTokenDetails | None]:
    """(cache read tokens, cached audio tokens, cache creation tokens, cache creation details): read from
    prompt_tokens_details first, then the private top-level counters the Usage constructor mirrors cache
    tokens onto for providers/callers that bypass the details."""
    parsed: Final = parse_prompt_tokens_details(usage) if usage.prompt_tokens_details is not None else None
    parsed_read: Final = parsed["cache_hit_tokens"] if parsed is not None else 0
    parsed_creation: Final = parsed["cache_creation_tokens"] if parsed is not None else 0
    return (
        parsed_read or _coerce_token_count(getattr(usage, "_cache_read_input_tokens", 0)),
        parsed["cache_hit_audio_tokens"] if parsed is not None else 0,
        parsed_creation or _coerce_token_count(getattr(usage, "_cache_creation_input_tokens", 0)),
        parsed["cache_creation_token_details"] if parsed is not None else None,
    )
