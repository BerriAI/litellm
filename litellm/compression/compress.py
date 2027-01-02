"""
Main compress() function — normalizes input messages, orchestrates BM25/embedding
scoring, message stubbing, and retrieval tool injection.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from functools import cache, partial, reduce
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias, cast

from pydantic import TypeAdapter, ValidationError

from litellm.caching.dual_cache import DualCache
from litellm.compression.message_stubbing import (
    TRUNCATION_MARKER,
    UNREADABLE_TOOL_RESULT_STUB,
    MessageCut,
    cut_message,
    extract_key,
    stub_message,
    stub_tool_result_text,
    with_retrieval_hint,
)
from litellm.compression.retrieval_tool import build_retrieval_tool
from litellm.compression.scoring.bm25 import bm25_score_messages
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.harness_context import SYSTEM_REMINDER_MARKERS, MarkerPairs, human_text
from litellm.litellm_core_utils.token_counter import max_input_tokens, token_counter
from litellm.types.compression import CompressedResult
from litellm.types.utils import CallTypes

# CallTypes that produce Anthropic-shaped messages (structured content blocks).
# Everything else is treated as OpenAI chat-completions shape.
_ANTHROPIC_CALL_TYPES: Final = frozenset({CallTypes.anthropic_messages.value})
# CallTypes that are valid targets for compression.  Compression operates on
# message-shaped inputs, so we only accept call types whose payload is a list
# of role/content messages.
_SUPPORTED_CALL_TYPES: Final = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.anthropic_messages.value,
    }
)
_THINKING_BLOCK_TYPES: Final = frozenset({"thinking", "redacted_thinking"})
_ATTACHMENT_BLOCK_TYPES: Final = frozenset({"image", "document"})
_MAPPING: Final = TypeAdapter(Mapping[str, object])
_MAPPING_LIST: Final = TypeAdapter(list[Mapping[str, object]])


def _normalize_call_type(call_type: CallTypes | str) -> str:
    """Return the string value for a ``CallTypes`` enum or a raw string."""
    if isinstance(call_type, CallTypes):
        return call_type.value
    return call_type


def _is_anthropic_call_type(call_type: str) -> bool:
    return call_type in _ANTHROPIC_CALL_TYPES


def _build_retrieval_tools(keys: list[str], call_type: str) -> list[dict[str, object]]:
    """
    Build retrieval tool definitions in the target request schema.

    - Chat-completions call types: keep OpenAI function-tool schema.
    - Anthropic messages call type: remap to Anthropic's custom tool schema.
    """
    if not keys:
        return []

    openai_tools: Final = [build_retrieval_tool(keys)]
    if not _is_anthropic_call_type(call_type):
        return openai_tools

    # Lazy import to avoid introducing provider transformation imports during
    # module import for non-Anthropic call paths.
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    anthropic_tools, _mcp_servers = AnthropicConfig().map_tools(openai_tools)
    return cast(list[dict], anthropic_tools)


def _content_to_text(content: object) -> str:
    """
    Convert OpenAI/Anthropic message content blocks to plain text.

    Text extraction policy:
    - Include text-bearing fields only (`text` blocks + string values).
    - For `tool_result`, expand into nested `content` items.
    - Ignore non-textual blocks (images/documents/tool metadata/thinking metadata).

    Implemented iteratively (stack-based) to avoid unbounded recursion.
    """
    parts: Final[list[str]] = []
    stack: Final[list[object]] = [content]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, list):
            # Push list items in reverse order so they are processed left-to-right.
            for element in reversed(item):
                stack.append(element)
        elif isinstance(item, dict):
            item_type = item.get("type")
            if item_type == "text":
                parts.append(str(item.get("text", "")))
            elif item_type == "tool_result":
                stack.append(item.get("content", ""))
    return " ".join(parts)


_READABLE_RESULT_BLOCK_TYPES: Final = frozenset({"text", "search_result"})


def _readable_text(content: object) -> str | None:
    if isinstance(content, str):
        return content
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return None
    if not all(block.get("type") in _READABLE_RESULT_BLOCK_TYPES for block in blocks):
        return None
    return " ".join(map(_result_block_text, blocks))


def _result_block_text(block: Mapping[str, object]) -> str:
    if block.get("type") != "search_result":
        return _content_to_text(block)
    labels: Final = (str(block[field]) for field in ("title", "source") if block.get(field))
    return "\n".join((*labels, _content_to_text(block.get("content", ""))))


def _has_search_result(content: object) -> bool:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return False
    return any(block.get("type") == "search_result" for block in blocks)


def _normalize_messages_for_compression(
    messages: Sequence[Mapping[str, object]],
    call_type: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """
    Normalize each original message to a text-surrogate content for scoring.

    Returns:
        (normalized_messages, original_messages_copy)
    """
    if call_type not in _SUPPORTED_CALL_TYPES:
        raise ValueError(
            f"Unsupported call_type={call_type!r} for compression. Expected one of: {sorted(_SUPPORTED_CALL_TYPES)}."
        )

    original_messages: Final[list[dict[str, object]]] = [dict(m) for m in messages]

    normalized_messages: Final[list[dict[str, object]]] = []
    for msg in original_messages:
        normalized_messages.append(
            {
                **msg,
                "content": _content_to_text(msg.get("content", "")),
            }
        )
    return normalized_messages, original_messages


def _extract_tool_use_ids(content: object) -> list[str]:
    if not isinstance(content, list):
        return []
    tool_use_ids: Final[list[str]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") != "tool_use":
            continue
        tool_use_id = part.get("id")
        if isinstance(tool_use_id, str) and tool_use_id:
            tool_use_ids.append(tool_use_id)
    return tool_use_ids


def _extract_tool_result_ids(content: object) -> set[str]:
    if not isinstance(content, list):
        return set()
    tool_result_ids: Final[set[str]] = set()
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") != "tool_result":
            continue
        tool_use_id = part.get("tool_use_id")
        if isinstance(tool_use_id, str) and tool_use_id:
            tool_result_ids.add(tool_use_id)
    return tool_result_ids


def _server_tool_block_ids(content: object) -> tuple[frozenset[str], frozenset[str]]:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return frozenset(), frozenset()
    calls: Final = frozenset(
        str(block.get("id")) for block in blocks if block.get("type") in ("server_tool_use", "mcp_tool_use")
    )
    results: Final = frozenset(str(block.get("tool_use_id")) for block in blocks if _is_server_tool_result(block))
    return calls, results


def _is_server_tool_result(block: Mapping[str, object]) -> bool:
    block_type: Final = block.get("type")
    return isinstance(block_type, str) and block_type.endswith("_tool_result") and block_type != "tool_result"


def _server_tool_turns(messages: Sequence[Mapping[str, object]]) -> frozenset[int]:
    """Messages holding a web search, code execution, or MCP connector call or result, which stay whole, since a
    stub would hide a call the model could then run again and a split pair is rejected by the provider."""
    ids_by_message: Final = [_server_tool_block_ids(message.get("content")) for message in messages]
    return frozenset(index for index, (calls, results) in enumerate(ids_by_message) if calls or results)


def _extract_anthropic_tool_exchange_spans(
    messages: Sequence[Mapping[str, object]],
) -> tuple[list[set[int]], str | None]:
    """
    Return atomic 2-message spans for Anthropic tool exchanges.

    Each assistant message containing `tool_use` must be immediately followed by a
    user message containing matching `tool_result` blocks for all tool_use ids.
    """
    spans: Final[list[set[int]]] = []
    i = 0
    while i < len(messages):
        current = messages[i]
        if current.get("role") != "assistant":
            i += 1
            continue

        tool_use_ids = _extract_tool_use_ids(current.get("content"))
        if not tool_use_ids:
            i += 1
            continue

        if i + 1 >= len(messages):
            return [], "invalid_anthropic_tool_sequence"

        next_msg = messages[i + 1]
        if next_msg.get("role") != "user":
            return [], "invalid_anthropic_tool_sequence"

        tool_result_ids = _extract_tool_result_ids(next_msg.get("content"))
        if not tool_result_ids:
            return [], "invalid_anthropic_tool_sequence"

        for tool_use_id in tool_use_ids:
            if tool_use_id not in tool_result_ids:
                return [], "invalid_anthropic_tool_sequence"

        spans.append({i, i + 1})
        i += 2

    return spans, None


def _message_has_cache_control(message: Mapping[str, object]) -> bool:
    if message.get("cache_control") is not None:
        return True
    content: Final = message.get("content")
    if isinstance(content, list):
        return any(isinstance(part, Mapping) and part.get("cache_control") is not None for part in content)
    return False


def _cached_prefix_indices(messages: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
    last_breakpoint: Final = max(
        (index for index, msg in enumerate(messages) if _message_has_cache_control(msg)),
        default=-1,
    )
    return tuple(range(last_breakpoint + 1))


def get_protected_indices(messages: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
    """
    Return indices of messages that must never be compressed:
    - All system messages
    - The last user message
    - The last assistant message
    - Every message up to and including the last one carrying an Anthropic cache_control breakpoint

    The last user message is what the model is being asked to act on right now,
    so compressing it replaces the live instruction with a marker. Compression
    guardrails share this policy; see the Headroom guardrail. A cache_control
    breakpoint pins the provider's prompt-cache prefix to the exact bytes of every
    row up to it, so rewriting any row inside that prefix turns the next request's
    cache read into a cache write.
    """
    system_indices: Final = tuple(index for index, msg in enumerate(messages) if msg.get("role", "") == "system")
    last_user: Final = tuple(index for index, msg in enumerate(messages) if msg.get("role", "") == "user")[-1:]
    assistant_indices: Final = tuple(index for index, msg in enumerate(messages) if msg.get("role", "") == "assistant")
    return tuple(dict.fromkeys(system_indices + last_user + assistant_indices[-1:] + _cached_prefix_indices(messages)))


_ALWAYS_KEPT_REQUEST_SHARE_OF_LIMIT: Final = 0.02
_CLIENT_NOTICE_MARKERS: Final[MarkerPairs] = (
    ("<environment_details>", "</environment_details>"),
    ("<task-notification>", "</task-notification>"),
)
# The local token count reads up to 40% below Claude 5.x's own tokenizer, so a request whose local count passes
# half the window can already be over it.
COUNTED_SHARE_OF_CONTEXT_WINDOW: Final = 0.5


def _holds_tool_result(content: object) -> bool:
    return any((as_str_mapping(part) or {}).get("type") == "tool_result" for part in as_object_list(content) or ())


def _request_index(messages: Sequence[Mapping[str, object]], harness_markers: MarkerPairs) -> int | None:
    """The newest user turn holding text its user typed, past the tool results and harness text beside it."""
    return next(
        (
            index
            for index in reversed(range(len(messages)))
            if messages[index].get("role") == "user" and human_text(messages[index].get("content"), harness_markers)
        ),
        None,
    )


def _ranking_query(messages: Sequence[Mapping[str, object]], request: int | None, harness_markers: MarkerPairs) -> str:
    last_user: Final = next(
        (index for index in reversed(range(len(messages))) if messages[index].get("role") == "user"), None
    )
    if last_user is None:
        return ""
    last_content: Final = messages[last_user].get("content", "")
    if request is None or (request == last_user and not _holds_tool_result(last_content)):
        return _content_to_text(last_content)
    return human_text(messages[request].get("content"), harness_markers)


def _scores_against_the_last_user_turn(
    messages: Sequence[Mapping[str, object]], query: str, scores: Sequence[float]
) -> Sequence[float]:
    """A request such as "ok" shares no word with the history, so every message ranks the same against it. What the
    last user turn holds, such as the file a tool just read, then orders the messages that tie."""
    last_user_text: Final = next(
        (
            _content_to_text(message.get("content", ""))
            for message in reversed(messages)
            if message.get("role") == "user"
        ),
        "",
    )
    return scores if last_user_text == query else bm25_score_messages(last_user_text, messages)


def _request_limit(model: str, stub_attachments_past_tokens: int | None, compression_trigger: int) -> int:
    if stub_attachments_past_tokens is not None:
        return stub_attachments_past_tokens
    context_window: Final = max_input_tokens(model)
    return compression_trigger if context_window is None else int(context_window * COUNTED_SHARE_OF_CONTEXT_WINDOW)


def _request_kept_whole(
    messages: Sequence[Mapping[str, object]],
    request: int | None,
    kept_indices: AbstractSet[int],
    model: str,
    sent_beside_kept_rows: int,
    limit: int,
    compression_trigger: int,
) -> tuple[int, ...]:
    """When the last user message is not the request, as mid tool loop, the request is kept whole while it is no
    bigger than ``compression_trigger`` and fits under ``limit`` beside everything else sent whole. A request under 2%
    of ``limit`` is kept anyway, since its stub would save almost nothing and the rest of the prompt decides whether it
    overflows. A request typed beside a tool result needs nothing more, since a left-out tool exchange keeps its text
    and stubs only the result, and one holding an image or document is left to the attachment rules, since the count
    cannot see its size."""
    if request is None or request in kept_indices:
        return ()
    content: Final = messages[request].get("content")
    if _holds_tool_result(content) or _has_attachment(content):
        return ()
    request_tokens: Final = token_counter(model=model, messages=[dict(messages[request])])
    if request_tokens > compression_trigger:
        return ()
    if request_tokens <= limit * _ALWAYS_KEPT_REQUEST_SHARE_OF_LIMIT:
        return (request,)
    kept_rows: Final = [dict(messages[index]) for index in sorted(kept_indices)]
    kept_tokens: Final = token_counter(model=model, messages=kept_rows) if kept_rows else 0
    return (request,) if kept_tokens + sent_beside_kept_rows + request_tokens <= limit else ()


def _replays_thinking(message: Mapping[str, object]) -> bool:
    if message.get("role") != "assistant":
        return False
    if message.get("thinking_blocks"):
        return True
    content: Final = message.get("content")
    if not isinstance(content, list):
        return False
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return False
    return any(block.get("type") in _THINKING_BLOCK_TYPES for block in blocks)


def _first_replayed_thinking_index(messages: Sequence[Mapping[str, object]]) -> int | None:
    return next((index for index, msg in enumerate(messages) if _replays_thinking(msg)), None)


def binds_thinking_to_history(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    try:
        _, resolved_provider = resolve_model_and_provider_for_metadata(
            model=model, custom_llm_provider=custom_llm_provider
        )
    except BadRequestError:
        return False
    return AnthropicModelInfo.supports_model_capability(model, "supports_thinking_block_binding", resolved_provider)


def _cache_marker_after(messages: Sequence[Mapping[str, object]], index: int) -> bool:
    return any(_message_has_cache_control(message) for message in messages[index:])


def _without_thinking(message: Mapping[str, object]) -> Mapping[str, object] | None:
    without_field: Final = {key: value for key, value in message.items() if key != "thinking_blocks"}
    content: Final = message.get("content")
    if not isinstance(content, list):
        return without_field
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return without_field
    kept_blocks: Final = [block for block in blocks if block.get("type") not in _THINKING_BLOCK_TYPES]
    if kept_blocks:
        return {**without_field, "content": kept_blocks}
    return {**without_field, "content": None} if without_field.get("tool_calls") else None


def _without_replayed_thinking(messages: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    return [stripped for stripped in map(_without_thinking, messages) if stripped is not None]


def _keep_replayed_thinking_turns(
    prefix: CompressedResult | None,
    original_messages: Sequence[Mapping[str, object]],
    replayed_thinking_index: int,
    original_tokens: int,
    model: str,
) -> CompressedResult:
    if prefix is None or "compression_skipped_reason" in prefix:
        return CompressedResult(
            messages=[dict(message) for message in original_messages],
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            compression_ratio=0.0,
            cache={},
            tools=[],
            compression_skipped_reason="replayed_thinking",
        )
    messages: Final = [*prefix["messages"], *(dict(turn) for turn in original_messages[replayed_thinking_index:])]
    compressed_tokens: Final = token_counter(model=model, messages=messages)
    return CompressedResult(
        messages=messages,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=(round(1 - (compressed_tokens / original_tokens), 4) if original_tokens > 0 else 0.0),
        cache=prefix["cache"],
        tools=prefix["tools"],
    )


def _compress_around_replayed_thinking(
    original_messages: Sequence[Mapping[str, object]],
    replayed_thinking_index: int,
    original_tokens: int,
    compression_headroom: int,
    compression_trigger: int,
    embedding_model: str | None,
    model: str,
    compress_history: Callable[[Sequence[Mapping[str, object]], str | None], CompressedResult],
) -> CompressedResult:
    """
    A model that binds each thinking signature to the tools and messages it was generated after rejects any rewrite
    of them, so the history before the first replayed thinking block is compressed exactly as on the request that
    produced it and the turns from it on stay verbatim. Once the session grows past the trigger, or past the room
    compression made when that history was already over it, which stays so on every later turn, every replayed
    thinking block is dropped and the rest compressed when anything is left to cut, since each later turn's thinking
    was then signed after a history with none. The size checks score without embeddings, so a request makes one
    embedding call either way.
    """
    if _cache_marker_after(original_messages, replayed_thinking_index):
        return _keep_replayed_thinking_turns(None, original_messages, replayed_thinking_index, original_tokens, model)
    prefix: Final = original_messages[:replayed_thinking_index]
    sized_prefix: Final = compress_history(prefix, None)
    sized_kept: Final = _keep_replayed_thinking_turns(
        sized_prefix, original_messages, replayed_thinking_index, original_tokens, model
    )
    drop_threshold: Final = (
        compression_trigger
        if sized_prefix["compressed_tokens"] <= compression_trigger
        else sized_prefix["compressed_tokens"] + compression_headroom
    )
    if sized_kept["compressed_tokens"] > drop_threshold:
        stripped: Final = _without_replayed_thinking(original_messages)
        sized_without_thinking: Final = compress_history(stripped, None)
        without_thinking: Final = (
            sized_without_thinking
            if embedding_model is None or not sized_without_thinking["cache"]
            else compress_history(stripped, embedding_model)
        )
        history_compressed: Final = bool(without_thinking["cache"])
        dropped_tokens: Final = (
            without_thinking["compressed_tokens"] if history_compressed else without_thinking["original_tokens"]
        )
        return CompressedResult(
            messages=without_thinking["messages"] if history_compressed else [dict(turn) for turn in stripped],
            original_tokens=original_tokens,
            compressed_tokens=dropped_tokens,
            compression_ratio=(round(1 - (dropped_tokens / original_tokens), 4) if original_tokens > 0 else 0.0),
            cache=without_thinking["cache"],
            tools=without_thinking["tools"],
            replayed_thinking_dropped=True,
        )
    if embedding_model is None:
        return sized_kept
    return _keep_replayed_thinking_turns(
        compress_history(prefix, embedding_model), original_messages, replayed_thinking_index, original_tokens, model
    )


def _combine_scores(
    bm25_scores: list[float],
    emb_scores: list[float],
    bm25_weight: float = 0.4,
) -> list[float]:
    """Weighted average of BM25 and embedding scores, with min-max normalization."""

    def _normalize(scores: list[float]) -> list[float]:
        min_s: Final = min(scores) if scores else 0.0
        max_s: Final = max(scores) if scores else 0.0
        rng: Final = max_s - min_s
        if rng == 0:
            return [0.0] * len(scores)
        return [(s - min_s) / rng for s in scores]

    norm_bm25: Final = _normalize(bm25_scores)
    norm_emb: Final = _normalize(emb_scores)
    emb_weight: Final = 1.0 - bm25_weight

    return [bm25_weight * b + emb_weight * e for b, e in zip(norm_bm25, norm_emb)]


def _cut_to_fit(
    message: Mapping[str, object],
    remaining: int,
    model: str,
    notes_removed_parts: bool,
    text_tokens: int,
    cuts_by_characters: bool,
) -> tuple[MessageCut, int]:
    """
    The message cut to the budget left and its token count. A cut sized from the
    text's average characters per token can land past the budget when the part
    it keeps is denser, so a pass that cuts by characters cuts once more, scaled
    by how far the first cut landed past it.
    """
    cut: Final = cut_message(
        message,
        remaining,
        notes_removed_parts=notes_removed_parts,
        text_tokens=text_tokens,
        cuts_by_characters=cuts_by_characters,
    )
    cut_tokens: Final = token_counter(model=model, text=str(cut.message.get("content", "") or ""))
    if not cuts_by_characters or cut_tokens <= remaining:
        return cut, cut_tokens
    refit: Final = cut_message(
        message,
        remaining * remaining // cut_tokens,
        notes_removed_parts=notes_removed_parts,
        text_tokens=text_tokens,
        cuts_by_characters=True,
    )
    return refit, token_counter(model=model, text=str(refit.message.get("content", "") or ""))


def _select_kept_indices_for_budget(
    normalized_messages: Sequence[Mapping[str, object]],
    original_messages: Sequence[dict[str, object]],
    combined_scores: list[float],
    compression_target: int,
    model: str,
    initial_kept_indices: set[int],
    tool_exchange_spans: list[set[int]],
    tool_exchange_costs: Sequence[tuple[int, int]],
    notes_removed_parts: bool = True,
    kept_whole_for_content: AbstractSet[int] = frozenset(),
    cuts_by_characters: bool = True,
    tie_break_scores: Callable[[], Sequence[float]] | None = None,
) -> tuple[set[int], dict[int, dict[str, object]]]:
    kept_indices: Final = set(initial_kept_indices)
    current_tokens = sum(
        left_out
        for span, (_whole, left_out) in zip(tool_exchange_spans, tool_exchange_costs)
        if not span & kept_indices
    )
    for i in kept_indices:
        # An image or a server tool result has no text to count, so a message kept for one is counted as sent.
        current_tokens += (
            token_counter(model=model, messages=[original_messages[i]])
            if i in kept_whole_for_content
            else token_counter(model=model, text=cast(str, normalized_messages[i].get("content", "") or ""))
        )

    # Fill token budget from highest-scoring units.
    # A unit is either:
    # 1) a single message index, or
    # 2) an Anthropic tool-exchange span that must be kept/dropped atomically.
    truncated_overrides: Final[dict[int, dict[str, object]]] = {}  # idx -> truncated message dict
    span_id_by_index: Final[dict[int, int]] = {}
    for span_id, span in enumerate(tool_exchange_spans):
        for idx in span:
            span_id_by_index[idx] = span_id

    # Build single-message candidate units (non-span messages).
    scores_to_order: Final = [score for idx, score in enumerate(combined_scores) if idx not in kept_indices]
    some_tie: Final = len(set(scores_to_order)) < len(scores_to_order)
    has_room: Final = current_tokens < compression_target
    ranks: Final = tuple(
        zip(
            combined_scores,
            tie_break_scores() if tie_break_scores is not None and some_tie and has_room else combined_scores,
        )
    )
    candidate_units: Final[list[tuple[tuple[float, float], tuple[int, ...], bool, int | None]]] = []
    for idx in range(len(normalized_messages)):
        if idx in span_id_by_index or idx in kept_indices:
            continue
        candidate_units.append((ranks[idx], (idx,), True, None))

    # Build span candidate units (atomic keep/drop for tool exchanges).
    for span, (whole, left_out) in zip(tool_exchange_spans, tool_exchange_costs):
        span_indices = tuple(sorted(span))
        if any(idx in kept_indices for idx in span_indices):
            continue
        span_score = max(ranks[idx] for idx in span_indices)
        candidate_units.append((span_score, span_indices, False, whole - left_out))

    # Sort by descending relevance score.
    candidate_units.sort(key=lambda item: item[0], reverse=True)

    for _score, indices, can_truncate, extra_tokens in candidate_units:
        if any(idx in kept_indices for idx in indices):
            continue
        msg_tokens = (
            extra_tokens
            if extra_tokens is not None
            else sum(
                token_counter(model=model, text=cast(str, normalized_messages[idx].get("content", "") or ""))
                for idx in indices
            )
        )
        remaining = compression_target - current_tokens

        if remaining <= 0:
            break  # budget exhausted

        if current_tokens + msg_tokens <= compression_target:
            # Fits entirely
            kept_indices.update(indices)
            current_tokens += msg_tokens
        elif can_truncate and len(indices) == 1 and remaining >= 100:
            # Too large to fit whole single message, but we have budget — truncate it.
            idx = indices[0]
            cut, truncated_tokens = _cut_to_fit(
                original_messages[idx], remaining, model, notes_removed_parts, msg_tokens, cuts_by_characters
            )
            truncated_overrides[idx] = dict(cut.message)
            kept_indices.add(idx)
            current_tokens += truncated_tokens
            if cut.by_characters:
                # The cut is sized to the whole budget left, and its rounding leaves room that would only cut a sliver
                # of whichever message best matches the latest question, which moves the prompt cache's first miss.
                break

    return kept_indices, truncated_overrides


def _get_dropped_tool_span_indices(kept_indices: set[int], tool_exchange_spans: list[set[int]]) -> set[int]:
    dropped_tool_span_indices: Final[set[int]] = set()
    for span in tool_exchange_spans:
        if not any(idx in kept_indices for idx in span):
            dropped_tool_span_indices.update(span)
    return dropped_tool_span_indices


def _stubbable_result_text(block: Mapping[str, object], index: int, stubs_search_results: bool) -> str | None:
    """A search result stays whole while the request is clear of the context window, since a stub can only be read
    back as text and the model can no longer cite the source."""
    if block.get("type") != "tool_result":
        return None
    if not stubs_search_results and _has_search_result(block.get("content")):
        return None
    text: Final = _readable_text(block.get("content", ""))
    if text is None or len(stub_tool_result_text(text, f"message_{index}")) >= len(text):
        return None
    return text


def _is_unreadable_result(block: Mapping[str, object]) -> bool:
    return block.get("type") == "tool_result" and _readable_text(block.get("content", "")) is None


def _with_unreadable_parts_stubbed(content: object) -> str | Sequence[Mapping[str, object]]:
    try:
        parts: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return UNREADABLE_TOOL_RESULT_STUB
    return [
        part if part.get("type") == "text" else {"type": "text", "text": UNREADABLE_TOOL_RESULT_STUB} for part in parts
    ]


def _stubbed_result_block(
    block: Mapping[str, object],
    position: int,
    keys: Mapping[int, str],
    results: Mapping[int, str],
    unreadable: bool,
) -> Mapping[str, object]:
    if position in keys:
        return {**block, "content": stub_tool_result_text(results[position], keys[position])}
    return {**block, "content": _with_unreadable_parts_stubbed(block.get("content"))} if unreadable else block


def _stub_tool_results(
    message: Mapping[str, object],
    index: int,
    taken_keys: AbstractSet[str],
    stubs_unreadable: bool = False,
) -> tuple[Mapping[str, object], Mapping[str, str]]:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(message.get("content"))
    except ValidationError:
        return message, {}
    results: Final = {
        position: text
        for position, text in enumerate(
            map(partial(_stubbable_result_text, index=index, stubs_search_results=stubs_unreadable), blocks)
        )
        if text is not None
    }
    claimed_keys: Final = set(taken_keys)
    keys: Final = {
        position: extract_key({"content": text}, fallback_index=index, used_keys=claimed_keys)
        for position, text in results.items()
    }
    stubbed_blocks: Final = [
        _stubbed_result_block(block, position, keys, results, stubs_unreadable and _is_unreadable_result(block))
        for position, block in enumerate(blocks)
    ]
    return {**message, "content": stubbed_blocks}, {keys[position]: results[position] for position in keys}


def _block_text(block: Mapping[str, object]) -> str | None:
    match block.get("type"):
        case "text":
            return str(block.get("text", ""))
        case "tool_use":
            return f"{block.get('name', '')} {json.dumps(block.get('input', {}), default=str)}"
        case "tool_result":
            return _readable_text(block.get("content", ""))
        case _:
            return None


@cache
def _message_overhead_tokens(model: str) -> int:
    message_tokens: Final = token_counter(model=model, messages=[{"role": "user", "content": "x"}])
    return message_tokens - token_counter(model=model, text="x")


def _exchange_message_tokens(model: str, message: Mapping[str, object]) -> int:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(message.get("content"))
    except ValidationError:
        return token_counter(model=model, messages=[dict(message)])
    texts: Final = tuple(text for text in map(_block_text, blocks) if text is not None)
    if len(texts) != len(blocks):
        return token_counter(model=model, messages=[dict(message)])
    return _message_overhead_tokens(model) + token_counter(model=model, text=" ".join(texts))


def _tool_exchange_costs(
    messages: Sequence[Mapping[str, object]], span: AbstractSet[int], model: str, left_out_result: Mapping[str, object]
) -> tuple[int, int]:
    """Tokens a tool exchange costs kept whole, and what it still costs left out, since the call stays and only
    results the model can read back become stubs."""
    call_index, result_index = sorted(span)
    call_tokens: Final = _exchange_message_tokens(model, messages[call_index])
    whole_result: Final = _exchange_message_tokens(model, messages[result_index])
    stubbed_result: Final = _exchange_message_tokens(model, left_out_result)
    return call_tokens + whole_result, call_tokens + stubbed_result


_SentMessage: TypeAlias = tuple[Mapping[str, object], Mapping[str, str]]
_StubbedToolResults: TypeAlias = tuple[AbstractSet[str], Mapping[int, _SentMessage]]


def _stub_every_tool_result(
    messages: Sequence[Mapping[str, object]],
    tool_exchange_spans: Sequence[AbstractSet[int]],
    stubs_unreadable: bool,
) -> Mapping[int, _SentMessage]:
    result_indices: Final = sorted(max(span) for span in tool_exchange_spans)

    def stub_next(done: _StubbedToolResults, index: int) -> _StubbedToolResults:
        claimed, stubbed = done
        stubbed_message, results = _stub_tool_results(
            messages[index],
            index=index,
            taken_keys=claimed,
            stubs_unreadable=stubs_unreadable,
        )
        return claimed | results.keys(), {**stubbed, index: (stubbed_message, results)}

    empty: Final[_StubbedToolResults] = (frozenset(), MappingProxyType({}))
    return reduce(stub_next, result_indices, empty)[1]


def _stubs_attachments(original_tokens: int, past_tokens: int | None, drops_left_out_tool_exchanges: bool) -> bool:
    return drops_left_out_tool_exchanges or (past_tokens is not None and original_tokens > past_tokens)


def _server_tool_turns_kept_whole(
    messages: Sequence[Mapping[str, object]],
    tool_exchange_spans: Sequence[AbstractSet[int]],
    drops_left_out_tool_exchanges: bool,
) -> frozenset[int]:
    if drops_left_out_tool_exchanges:
        return frozenset()
    return _server_tool_turns(messages) - frozenset(chain.from_iterable(tool_exchange_spans))


def _opening_request_crowded_out(
    messages: Sequence[Mapping[str, object]],
    normalized_messages: Sequence[Mapping[str, object]],
    model: str,
    compression_target: int,
    kept_tool_call_tokens: int,
    kept_indices: AbstractSet[int],
) -> tuple[int, int] | None:
    """The first user message states the task and its standing rules. The tool calls a long session keeps can use up
    the target before any message is ranked, so when they leave no room for it, it is kept ahead of the ranking.
    Returns its index and its tokens, which the caller adds to the target so the ranked messages keep their room."""
    opening: Final = next(
        (index for index, message in enumerate(normalized_messages) if message.get("role") == "user"), None
    )
    if opening is None or opening in kept_indices or _has_attachment(messages[opening].get("content")):
        return None
    tokens: Final = token_counter(model=model, text=str(normalized_messages[opening].get("content", "") or ""))
    crowded_out: Final = tokens <= compression_target < kept_tool_call_tokens + tokens
    return (opening, tokens) if crowded_out else None


def _left_out_tool_results(
    messages: Sequence[Mapping[str, object]],
    tool_exchange_spans: Sequence[AbstractSet[int]],
    stubs_unreadable: bool,
    drops_left_out_tool_exchanges: bool,
) -> Mapping[int, _SentMessage]:
    if drops_left_out_tool_exchanges:
        return MappingProxyType({})
    return _stub_every_tool_result(messages, tool_exchange_spans, stubs_unreadable=stubs_unreadable)


def _left_out_exchange_costs(
    messages: Sequence[Mapping[str, object]],
    normalized_messages: Sequence[Mapping[str, object]],
    span: AbstractSet[int],
    model: str,
    stubbed_tool_results: Mapping[int, _SentMessage],
    counts_tool_call_input: bool,
) -> tuple[int, int]:
    stubbed: Final = stubbed_tool_results.get(max(span))
    if stubbed is not None:
        return _tool_exchange_costs(messages, span, model, stubbed[0])
    dropped: Final = sum(
        _exchange_message_tokens(model, messages[index])
        if counts_tool_call_input
        else token_counter(model=model, text=str(normalized_messages[index].get("content", "") or ""))
        for index in span
    )
    return dropped, 0


def _whole_search_result_tokens(
    model: str,
    tool_exchange_spans: Sequence[AbstractSet[int]],
    kept_indices: AbstractSet[int],
    stubbed_tool_results: Mapping[int, _SentMessage],
) -> int:
    """Tokens of the left-out search results that are sent whole to keep their source links. Ranking cannot save
    them, so the caller adds them to the target and the user's own messages keep their room."""
    left_out_results: Final = (
        stubbed_tool_results[max(span)][0]
        for span in tool_exchange_spans
        if not span & kept_indices and max(span) in stubbed_tool_results
    )
    texts: Final = chain.from_iterable(_whole_search_result_texts(result.get("content")) for result in left_out_results)
    return sum(token_counter(model=model, text=text) for text in texts)


def _whole_search_result_texts(content: object) -> tuple[str, ...]:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return ()
    return tuple(
        _readable_text(block.get("content")) or _content_to_text(block.get("content"))
        for block in blocks
        if block.get("type") == "tool_result" and _has_search_result(block.get("content"))
    )


def _message_as_sent(
    message: Mapping[str, object],
    index: int,
    normalized: Mapping[str, object],
    truncated: Mapping[str, object] | None,
    taken_keys: AbstractSet[str],
    kept: bool,
    in_left_out_tool_exchange: bool,
    stubbed_tool_results: Mapping[int, _SentMessage],
    drops_left_out_tool_exchanges: bool,
) -> _SentMessage | None:
    if in_left_out_tool_exchange:
        return None if drops_left_out_tool_exchanges else stubbed_tool_results.get(index, (message, {}))
    if kept and drops_left_out_tool_exchanges:
        return (message if truncated is None else truncated), {}
    if kept:
        return _kept_message(message, index=index, normalized=normalized, truncated=truncated, taken_keys=taken_keys)
    return _left_out_message(message, index=index, normalized=normalized, taken_keys=taken_keys)


def _has_attachment(content: object) -> bool:
    try:
        blocks: Final = _MAPPING_LIST.validate_python(content)
    except ValidationError:
        return False
    return any(block.get("type") in _ATTACHMENT_BLOCK_TYPES for block in blocks)


def _left_out_message(
    message: Mapping[str, object],
    index: int,
    normalized: Mapping[str, object],
    taken_keys: AbstractSet[str],
) -> tuple[Mapping[str, object], Mapping[str, str]]:
    key: Final = extract_key(dict(normalized), fallback_index=index, used_keys=set(taken_keys))
    return stub_message(dict(message), key), {key: _content_to_text(message.get("content", ""))}


def _kept_message(
    message: Mapping[str, object],
    index: int,
    normalized: Mapping[str, object],
    truncated: Mapping[str, object] | None,
    taken_keys: AbstractSet[str],
) -> tuple[Mapping[str, object], Mapping[str, str]]:
    if truncated is None:
        return message, {}
    content: Final = str(truncated.get("content", ""))
    if TRUNCATION_MARKER not in content:
        return truncated, {}
    key: Final = extract_key(dict(normalized), fallback_index=index, used_keys=set(taken_keys))
    return {**truncated, "content": with_retrieval_hint(content, key)}, {
        key: _content_to_text(message.get("content", ""))
    }


def compress(
    messages: Sequence[Mapping[str, object]],
    model: str,
    call_type: CallTypes | str = CallTypes.completion,
    compression_trigger: int = 200_000,
    compression_target: int | None = None,
    embedding_model: str | None = None,
    embedding_model_params: Mapping[str, object] | None = None,
    compression_cache: DualCache | None = None,
    custom_llm_provider: str | None = None,
    base_model: str | None = None,
    thinking_block_binding: bool | None = None,
    stub_attachments_past_tokens: int | None = None,
    drops_left_out_tool_exchanges: bool = False,
    harness_markers: MarkerPairs = SYSTEM_REMINDER_MARKERS,
    cuts_by_characters: bool = True,
) -> CompressedResult:
    """
    Compress a list of messages by replacing low-relevance content with stubs.

    Messages below ``compression_trigger`` tokens pass through unchanged.
    Messages above are scored with BM25 (and optionally embeddings), ranked,
    and the lowest-relevance messages are replaced with stubs.  Originals are
    cached and a retrieval tool is injected so the model can recover dropped
    content on demand.

    Parameters:
        messages: The conversation messages to (potentially) compress.
        model: The LLM model name — used for token counting.
        call_type: The LiteLLM call type whose message schema these messages
            follow.  Supported values:
            - ``CallTypes.completion`` / ``CallTypes.acompletion`` — OpenAI
              chat-completions shape (default)
            - ``CallTypes.anthropic_messages`` — Anthropic Messages shape
              (structured content blocks + atomic tool exchanges)
        compression_trigger: Only compress if input exceeds this token count.
        compression_target: Target token count after compression.
            Defaults to ``compression_trigger // 2``.
        embedding_model: If provided, use BM25 + embeddings for scoring.
            If ``None``, BM25 only.
        embedding_model_params: Optional kwargs forwarded to
            ``litellm.embedding()`` when ``embedding_model`` is set.
        compression_cache: Passed through to ``litellm.embedding()`` for
            cross-turn caching of embedding vectors.
        custom_llm_provider: The provider serving ``model`` when its name
            carries no provider prefix, used to tell whether the model binds
            replayed thinking to the history before it.
        base_model: The cost map name of a deployment served under its own
            name, read for the same check.
        thinking_block_binding: The deployment's own
            ``supports_thinking_block_binding`` flag, which wins over the cost map.
        stub_attachments_past_tokens: Past this many tokens a request could overflow the
            model's context window, so a left-out message holding an image or document is
            stubbed too, as is a left-out tool result holding one, though only their text can
            be read back. Below it they are sent whole. It also caps the user's request once a
            tool result follows it: the request stays whole while it is no bigger than
            ``compression_trigger`` and it and everything else sent whole fit under this cap, or
            while it is under 2% of the cap. Without it the cap is half the
            model's context window from the cost map, or ``compression_trigger`` for a model the
            cost map lacks.
        drops_left_out_tool_exchanges: Compress the way this function did before it kept
            left-out tool calls, for a route with no live proof of the newer behavior. A
            left-out tool exchange is dropped whole, attachments and server tool turns get
            no special handling, a result that saves nothing is still returned, and the last
            user message is the request even when it holds only tool results, since a request
            kept whole beside dropped tool calls sends the model back to make them again.
        harness_markers: The marker pairs around text a coding agent adds to a user turn
            that its user never typed, such as ``<system-reminder>`` blocks, which are never
            taken for the request. ``<environment_details>`` blocks and ``<task-notification>``
            turns are never taken for it either.
        cuts_by_characters: Cut a relevant message by characters when its lines are too
            long for the line cut, as with minified JSON, and count each left-out tool
            exchange's tool call input, since the room that cut frees would otherwise
            keep old tool calls counted at almost nothing. A route that cannot read a cut
            back passes False until the request would otherwise overflow, since the cut
            middle is lost for good there.

    Returns:
        A ``CompressedResult`` dict containing compressed messages, token
        counts, a cache of original content, and the retrieval tool definition.
    """
    call_type_str: Final = _normalize_call_type(call_type)
    normalized_messages, original_messages = _normalize_messages_for_compression(
        messages=messages,
        call_type=call_type_str,
    )

    if compression_target is None:
        compression_target = compression_trigger * 7 // 10

    original_tokens: Final = token_counter(
        model=model,
        messages=original_messages,
    )
    past_stub_threshold: Final = _stubs_attachments(
        original_tokens, stub_attachments_past_tokens, drops_left_out_tool_exchanges
    )

    # Pass through if below trigger
    if original_tokens <= compression_trigger:
        return CompressedResult(
            messages=original_messages,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            compression_ratio=0.0,
            cache={},
            tools=[],
            compression_skipped_reason="below_trigger",
        )

    replayed_thinking_index: Final = _first_replayed_thinking_index(original_messages)
    binds_thinking: Final = replayed_thinking_index is not None and (
        thinking_block_binding
        if thinking_block_binding is not None
        else any(binds_thinking_to_history(name, custom_llm_provider) for name in (model, base_model) if name)
    )
    if replayed_thinking_index is not None and binds_thinking:

        def compress_history(
            history: Sequence[Mapping[str, object]], scoring_embedding_model: str | None
        ) -> CompressedResult:
            return compress(
                history,
                model=model,
                call_type=call_type_str,
                compression_trigger=compression_trigger,
                compression_target=compression_target,
                embedding_model=scoring_embedding_model,
                embedding_model_params=embedding_model_params,
                compression_cache=compression_cache,
                custom_llm_provider=custom_llm_provider,
                base_model=base_model,
                stub_attachments_past_tokens=stub_attachments_past_tokens,
                drops_left_out_tool_exchanges=drops_left_out_tool_exchanges,
                harness_markers=harness_markers,
                cuts_by_characters=cuts_by_characters,
            )

        return _compress_around_replayed_thinking(
            original_messages=original_messages,
            replayed_thinking_index=replayed_thinking_index,
            original_tokens=original_tokens,
            compression_headroom=compression_trigger - compression_target,
            compression_trigger=compression_trigger,
            embedding_model=embedding_model,
            model=model,
            compress_history=compress_history,
        )

    # Extract query for relevance scoring
    request_markers: Final = (*harness_markers, *_CLIENT_NOTICE_MARKERS)
    reads_request: Final = not drops_left_out_tool_exchanges and _is_anthropic_call_type(call_type_str)
    request_index: Final = _request_index(original_messages, request_markers) if reads_request else None
    query: Final = _ranking_query(original_messages, request_index, request_markers)

    # Score each message
    bm25_scores: Final = bm25_score_messages(query, normalized_messages)

    if embedding_model:
        from litellm.compression.scoring.embedding_scorer import (
            embedding_score_messages,
        )

        emb_scores: Final = embedding_score_messages(
            query,
            normalized_messages,
            model=embedding_model,
            cache=compression_cache,
            embedding_model_params=embedding_model_params,
        )
        combined_scores = _combine_scores(bm25_scores, emb_scores, bm25_weight=0.4)
    else:
        combined_scores = bm25_scores

    # Protected messages are never compressed
    protected_indices: Final = get_protected_indices(original_messages)
    kept_indices: set[int] = set(protected_indices)
    attachments_kept_whole: Final = (
        frozenset()
        if past_stub_threshold
        else frozenset(
            index for index, message in enumerate(original_messages) if _has_attachment(message.get("content"))
        )
    )
    kept_indices.update(attachments_kept_whole)
    server_tool_turns: frozenset[int] = frozenset()

    tool_exchange_spans: list[set[int]] = []
    if _is_anthropic_call_type(call_type_str):
        tool_exchange_spans, tool_sequence_error = _extract_anthropic_tool_exchange_spans(original_messages)
        if tool_sequence_error is not None:
            return CompressedResult(
                messages=original_messages,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                compression_ratio=0.0,
                cache={},
                tools=[],
                compression_skipped_reason=tool_sequence_error,
            )

        server_tool_turns = _server_tool_turns_kept_whole(
            original_messages, tool_exchange_spans, drops_left_out_tool_exchanges
        )
        kept_indices.update(server_tool_turns)
        for span in tool_exchange_spans:
            # If any message in the span is protected, keep the whole span.
            if any(idx in kept_indices for idx in span):
                kept_indices.update(span)

    stubbed_tool_results: Final = _left_out_tool_results(
        original_messages, tool_exchange_spans, past_stub_threshold, drops_left_out_tool_exchanges
    )
    tool_exchange_costs: Final = tuple(
        (0, 0)
        if span & kept_indices
        else _left_out_exchange_costs(
            original_messages, normalized_messages, span, model, stubbed_tool_results, cuts_by_characters
        )
        for span in tool_exchange_spans
    )
    ranking_target: Final = compression_target + _whole_search_result_tokens(
        model, tool_exchange_spans, kept_indices, stubbed_tool_results
    )
    crowded_out_opening: Final = (
        None
        if drops_left_out_tool_exchanges or any(0 in span for span in tool_exchange_spans)
        else _opening_request_crowded_out(
            original_messages,
            normalized_messages,
            model,
            compression_target,
            kept_tool_call_tokens=sum(left_out for _whole, left_out in tool_exchange_costs),
            kept_indices=kept_indices,
        )
    )
    opening_tokens: Final = 0 if crowded_out_opening is None else crowded_out_opening[1]
    if crowded_out_opening is not None:
        kept_indices.add(crowded_out_opening[0])
    kept_indices.update(
        _request_kept_whole(
            original_messages,
            request_index,
            kept_indices,
            model,
            sent_beside_kept_rows=sum(left_out for _whole, left_out in tool_exchange_costs),
            limit=_request_limit(model, stub_attachments_past_tokens, compression_trigger),
            compression_trigger=compression_trigger,
        )
    )
    kept_indices, truncated_overrides = _select_kept_indices_for_budget(
        normalized_messages=normalized_messages,
        original_messages=original_messages,
        combined_scores=combined_scores,
        compression_target=ranking_target + opening_tokens,
        model=model,
        initial_kept_indices=kept_indices,
        tool_exchange_spans=tool_exchange_spans,
        tool_exchange_costs=tool_exchange_costs,
        notes_removed_parts=not drops_left_out_tool_exchanges,
        kept_whole_for_content=attachments_kept_whole | server_tool_turns,
        cuts_by_characters=cuts_by_characters,
        tie_break_scores=partial(_scores_against_the_last_user_turn, normalized_messages, query, combined_scores),
    )

    # Build compressed messages and cache
    compressed_messages: Final[list[dict[str, object]]] = []
    cache: Final[dict[str, str]] = {}
    used_keys: Final[set[str]] = set()
    dropped_tool_span_indices: Final = _get_dropped_tool_span_indices(
        kept_indices=kept_indices, tool_exchange_spans=tool_exchange_spans
    )

    used_keys.update(chain.from_iterable(results for _stubbed, results in stubbed_tool_results.values()))
    for i, msg in enumerate(original_messages):
        as_sent = _message_as_sent(
            msg,
            index=i,
            normalized=normalized_messages[i],
            truncated=truncated_overrides.get(i),
            taken_keys=used_keys,
            kept=i in kept_indices,
            in_left_out_tool_exchange=i in dropped_tool_span_indices,
            stubbed_tool_results=stubbed_tool_results,
            drops_left_out_tool_exchanges=drops_left_out_tool_exchanges,
        )
        if as_sent is None:
            continue
        sent, sent_cache = as_sent
        compressed_messages.append(dict(sent))
        cache.update(sent_cache)
        used_keys.update(sent_cache)

    # Build retrieval tool in the target request schema
    tools: Final = _build_retrieval_tools(list(cache.keys()), call_type=call_type_str)

    compressed_tokens: Final = token_counter(
        model=model,
        messages=compressed_messages,
    )
    retrieval_tool_tokens: Final = token_counter(model=model, text=json.dumps(tools)) if tools else 0
    if not drops_left_out_tool_exchanges and compressed_tokens + retrieval_tool_tokens >= original_tokens:
        return CompressedResult(
            messages=original_messages,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            compression_ratio=0.0,
            cache={},
            tools=[],
            compression_skipped_reason="no_savings",
        )

    return CompressedResult(
        messages=compressed_messages,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=(round(1 - (compressed_tokens / original_tokens), 4) if original_tokens > 0 else 0.0),
        cache=cache,
        tools=tools,
    )
