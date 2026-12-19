"""
Transformation logic for context caching.

Why separate file? Make it easy to see how transformation works
"""

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.prompt_templates.factory import convert_to_gemini_tool_call_invoke
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    is_system_message,
    place_mid_conversation_system,
    split_leading_system_run,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import CachedContentRequestBody
from litellm.utils import is_cached_message

from ..common_utils import get_supports_system_message
from ..gemini.transformation import (
    gemini_convert_messages_with_history,
    transform_system_message,
)


def get_first_continuous_block_idx(
    filtered_messages: list[tuple[int, AllMessageValues]],  # (idx, message)
) -> int:
    """
    Find the array index that ends the first continuous sequence of message blocks.

    Args:
        filtered_messages: List of tuples containing (index, message) pairs

    Returns:
        int: The array index where the first continuous sequence ends
    """
    if not filtered_messages:
        return -1

    if len(filtered_messages) == 1:
        return 0

    current_value = filtered_messages[0][0]

    # Search forward through the array indices
    for i in range(1, len(filtered_messages)):
        if filtered_messages[i][0] != current_value + 1:
            return i - 1
        current_value = filtered_messages[i][0]

    # If we made it through the whole list, return the last index
    return len(filtered_messages) - 1


def extract_ttl_from_cached_messages(messages: Sequence[AllMessageValues]) -> str | None:
    """
    Returns the longest valid TTL on the cached parts, normalized to Gemini's "<seconds>s" form, since one
    Gemini cache holds every marked part and must outlive the longest-lived of them.
    """
    ttls: Final = chain.from_iterable(
        _cache_control_ttls(message) for message in messages if is_cached_message(message)
    )
    return max(ttls, key=lambda ttl: float(ttl[:-1]), default=None)


def _cache_control_ttls(message: AllMessageValues) -> Iterator[str]:
    fields: Final = as_str_mapping(message)
    parts: Final = None if fields is None else as_object_list(fields.get("content"))
    return (ttl for part in parts or () if (ttl := _ephemeral_cache_control_ttl(part)) is not None)


def _ephemeral_cache_control_ttl(part: object) -> str | None:
    fields: Final = as_str_mapping(part)
    control: Final = None if fields is None else as_str_mapping(fields.get("cache_control"))
    if control is None or control.get("type") != "ephemeral":
        return None
    return _normalize_ttl_to_seconds(control.get("ttl"))


_TTL_PATTERN: Final = re.compile(r"^([0-9]*\.?[0-9]+)([smh])$")
_TTL_UNIT_SECONDS: Final = MappingProxyType({"s": 1, "m": 60, "h": 3600})
_LAST_EXPIRY_GOOGLE_ACCEPTS: Final = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def _normalize_ttl_to_seconds(ttl: object) -> str | None:
    if not isinstance(ttl, str):
        return None
    match: Final = _TTL_PATTERN.match(ttl)
    if match is None:
        return None
    seconds: Final = round(float(match.group(1)) * _TTL_UNIT_SECONDS[match.group(2)], 9)
    longest_ttl: Final = (_LAST_EXPIRY_GOOGLE_ACCEPTS - datetime.now(timezone.utc)).total_seconds()
    if not 0 < seconds <= longest_ttl:
        return None
    return f"{seconds:.9f}".rstrip("0").rstrip(".") + "s"


def _cached_block_start(
    messages: Sequence[AllMessageValues], leading_run_end: int, block_start: int, block_end: int
) -> int:
    return next(
        (idx for idx in range(block_start, block_end) if idx < leading_run_end or not is_system_message(messages[idx])),
        block_end,
    )


def _cached_block_end(
    messages: Sequence[AllMessageValues], leading_run_end: int, block_start: int, block_end: int
) -> int:
    return next(
        (
            end
            for end in range(block_end, block_start, -1)
            if end <= leading_run_end or not is_system_message(messages[end - 1])
        ),
        block_start,
    )


@dataclass(frozen=True, slots=True)
class _MarkedBlock:
    leading_run_end: int
    block: range


def _marked_block(messages: Sequence[AllMessageValues]) -> _MarkedBlock | None:
    filtered_messages: Final = [(idx, message) for idx, message in enumerate(messages) if is_cached_message(message)]
    if not filtered_messages:
        return None
    leading_system_run, _ = split_leading_system_run(messages)
    marked_end: Final = filtered_messages[get_first_continuous_block_idx(filtered_messages)][0] + 1
    return _MarkedBlock(len(leading_system_run), range(filtered_messages[0][0], marked_end))


def cached_block_ttl(messages: Sequence[AllMessageValues]) -> str | None:
    """
    The TTL the caller marked on the leading system run or the first continuous cached block, read before
    separate_cached_messages trims a later system run off either end of that block, so a reminder that carries
    the only TTL still sets how long the cache lives.
    """
    marked: Final = _marked_block(messages)
    if marked is None:
        return None
    return extract_ttl_from_cached_messages(
        [*messages[: marked.leading_run_end], *(messages[idx] for idx in marked.block)]
    )


def _the_next_turn_reads_only_the_system_run(
    messages: Sequence[AllMessageValues], marked: _MarkedBlock, block_start: int, block_cached_end: int
) -> bool:
    return all(is_system_message(message) for message in messages[block_cached_end:]) and any(
        not is_system_message(message) for message in messages[marked.leading_run_end : block_start]
    )


def separate_cached_messages(
    messages: list[AllMessageValues],
    cache_accepts: Callable[[Sequence[AllMessageValues]], bool],
    supports_system_message: bool = True,
) -> tuple[list[AllMessageValues], list[AllMessageValues]]:
    """
    Returns the messages that go into the cachedContent and the remaining messages.

    Gemini reads a cachedContent as a prefix of contents, so the cached set is the whole conversation prefix
    ending at the first continuous block of cached messages, the leading run of system messages included,
    since generateContent rejects a system_instruction beside a cachedContent. A later system message inside
    that prefix stays in its place and becomes a user turn there. A later system run that ends the cached
    block stays out of the cached set, since it would let a block that ends on a model turn reach the cache
    only because a reminder follows it, and a block made only of such a run caches the leading system run
    alone, so a reminder added each turn changes neither the cached set nor its cache key. A block that would
    leave only system messages uncached caches the leading system run alone too when an unmarked turn comes
    before the block, since a client that marks each newest turn never reads a cache of the whole conversation
    again, while it reads the system run every turn. Otherwise the whole marked prefix is cached, so a repeat
    of the same request reads it. A prefix the cache does not accept caches the leading system run alone, and
    its turns go out uncached. The remaining messages come back with their system messages already converted
    to user turns in place. A model without system message support gets its later system messages back as they
    are, so the request renders them the way it does without a cache.
    """
    marked: Final = _marked_block(messages)
    if marked is None:
        return [], messages

    block_start: Final = _cached_block_start(messages, marked.leading_run_end, marked.block.start, marked.block.stop)
    block_end: Final = _cached_block_end(messages, marked.leading_run_end, block_start, marked.block.stop)
    block_cached_end: Final = (
        max(marked.leading_run_end, block_end) if block_start < block_end else marked.leading_run_end
    )
    caches_the_system_run_alone: Final = not cache_accepts(
        messages[:block_cached_end]
    ) or _the_next_turn_reads_only_the_system_run(messages, marked, block_start, block_cached_end)
    cached_end: Final = marked.leading_run_end if caches_the_system_run_alone else block_cached_end
    remaining_messages: Final = messages[cached_end:]
    return (
        messages[:cached_end],
        list(
            place_mid_conversation_system(remaining_messages, supports_mid_conversation_system=False)
            if supports_system_message
            else remaining_messages
        ),
    )


def cached_messages_end_on_supported_turn(cached_messages: Sequence[AllMessageValues]) -> bool:
    """
    The cachedContents API rejects contents ending on a model turn, which is how it
    classifies both assistant messages and tool results, with HTTP 400
    "Requests ending with a model turn are not supported". The cached set never ends on
    a later system message, and the leading ones are extracted into system_instruction
    before contents are built, so the terminal turn is the last non-system message.
    """
    non_system_messages: Final = tuple(message for message in cached_messages if message.get("role") != "system")
    if not non_system_messages:
        return bool(cached_messages)
    return non_system_messages[-1].get("role") not in ("assistant", "tool", "function")


def reject_unusable_tool_call_arguments(
    cached_messages: Sequence[AllMessageValues],
    model: str,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    drop_params: bool,
) -> None:
    if drop_params:
        return
    for message in cached_messages:
        if message["role"] == "assistant":
            convert_to_gemini_tool_call_invoke(message, model=model, custom_llm_provider=custom_llm_provider)


def transform_openai_messages_to_gemini_context_caching(
    model: str,
    messages: list[AllMessageValues],
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    cache_key: str,
    ttl: str | None,
    vertex_project: str | None,
    vertex_location: str | None,
    drop_params: bool = False,
    litellm_params: Mapping[str, object] | None = None,
) -> CachedContentRequestBody:
    supports_system_message: Final = get_supports_system_message(model=model, custom_llm_provider=custom_llm_provider)

    transformed_system_messages, new_messages = transform_system_message(
        supports_system_message=supports_system_message,
        messages=messages,
        drop_params=drop_params,
        model=model,
        custom_llm_provider=custom_llm_provider,
    )

    transformed_messages: Final = gemini_convert_messages_with_history(
        messages=new_messages,
        model=model,
        litellm_params={**(litellm_params or {}), "drop_params": drop_params},
        custom_llm_provider=custom_llm_provider,
        ends_request=False,
    )

    model_name = f"models/{model}"

    if custom_llm_provider == "vertex_ai" or custom_llm_provider == "vertex_ai_beta":
        model_name = f"projects/{vertex_project}/locations/{vertex_location}/publishers/google/{model_name}"

    data: Final = CachedContentRequestBody(
        contents=transformed_messages,
        model=model_name,
        displayName=cache_key,
    )

    # Add TTL if present and valid
    if ttl:
        data["ttl"] = ttl

    if transformed_system_messages is not None:
        data["system_instruction"] = transformed_system_messages

    return data
