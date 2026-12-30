import base64
import binascii
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain, groupby
from typing import Final, cast  # noqa: TID251  # Existing casts retained unchanged in this pure move

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.reasoning_effort_utils import persistent_reasoning_items
from litellm.types.llms.openai import (
    ChatCompletionReasoningItem,
    ChatCompletionReasoningSummaryTextBlock,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
)


def _provider_text_or_none(value: object) -> str | None:
    return cast(str | None, value)  # cast-ok: reasoning fields arrive in untyped provider messages


def extract_reasoning_content(message: Mapping[str, object]) -> tuple[str | None, str | None]:
    """
    Extract reasoning content and main content from a message.

    Args:
        message (dict): The message dictionary that may contain reasoning_content

    Returns:
        tuple[Optional[str], Optional[str]]: A tuple of (reasoning_content, content)
    """
    message_content: Final = message.get("content")
    if "reasoning_content" in message:
        return _provider_text_or_none(message["reasoning_content"]), _provider_text_or_none(message_content)
    elif "reasoning" in message:
        return _provider_text_or_none(message["reasoning"]), _provider_text_or_none(message_content)
    elif isinstance(message_content, str):
        return parse_content_for_reasoning(message_content)
    return None, _provider_text_or_none(message_content)


_extract_reasoning_content = extract_reasoning_content


def _readable_thinking_text(block: Mapping[str, object]) -> str:
    """The text a chat model can read back, empty for redacted blocks and malformed ones."""
    if block.get("type") != "thinking":
        return ""
    thinking: Final = block.get("thinking")
    chunks: Final = as_object_list(thinking)
    if chunks is None:
        return str(thinking or "")
    return "".join(text for chunk in chunks if isinstance(text := (as_str_mapping(chunk) or {}).get("text"), str))


def reasoning_content_from_thinking_blocks(
    thinking_blocks: Iterable[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock],
) -> str:
    """Flatten Anthropic thinking blocks into the `reasoning_content` string chat models expect.

    Redacted blocks carry no readable text, so they contribute nothing.
    """
    return "\n".join(text for block in thinking_blocks if (text := _readable_thinking_text(block)))


ENCRYPTED_REASONING_SIGNATURE_PREFIX: Final = "litellm_encrypted_reasoning:"
REASONING_ORIGIN_PREFIX: Final = "litellm_reasoning_origin:"
TURN_SETTINGS_MARKER: Final = "litellm_turn_settings:"
TURN_SETTINGS_END: Final = ";"
GEMINI_THOUGHT_SIGNATURE_PREFIX: Final = "litellm_thought_signature:"
DUMMY_GEMINI_THOUGHT_SIGNATURE: Final = base64.b64encode(b"skip_thought_signature_validator").decode("ascii")


def _prefixed_payload(value: object, prefix: str) -> str | None:
    if not isinstance(value, str) or not value.startswith(prefix):
        return None
    return value.removeprefix(prefix) or None


class _TurnSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    persistent_reasoning_items: tuple[Mapping[str, object], ...] = ()


def _turn_settings_segment(carried: Sequence[Mapping[str, object]]) -> str:
    if not carried:
        return ""
    settings: Final = json.dumps(
        {"persistent_reasoning_items": [dict(item) for item in carried]}, separators=(",", ":")
    )
    encoded: Final = base64.urlsafe_b64encode(settings.encode()).decode().rstrip("=")
    return f"{TURN_SETTINGS_MARKER}{encoded}{TURN_SETTINGS_END}"


def encrypted_reasoning_signature(encrypted_content: str, carried: Sequence[Mapping[str, object]] = ()) -> str:
    """The opaque value a Responses API reasoning item's `encrypted_content` travels in.

    Anthropic clients echo a thinking block's `signature` and a redacted block's `data`
    back verbatim, so either field can carry the encrypted reasoning across turns; the
    prefix tells the two apart from a signature Anthropic minted. `carried` holds the
    persistent reasoning timing items OpenAI emitted ahead of this reasoning item, which
    a stateless continuation must replay in place.
    """
    return f"{ENCRYPTED_REASONING_SIGNATURE_PREFIX}{_turn_settings_segment(carried)}{encrypted_content}"


def _carries_encrypted_reasoning(signature: object) -> bool:
    return isinstance(signature, str) and signature.startswith(ENCRYPTED_REASONING_SIGNATURE_PREFIX)


def _without_turn_settings(payload: str) -> str:
    """A signature may carry `litellm_turn_settings:<settings>;` ahead of the blob. The settings never contain `;`."""
    if not payload.startswith(TURN_SETTINGS_MARKER):
        return payload
    _, separator, blob = payload.partition(TURN_SETTINGS_END)
    return blob if separator else ""


def encrypted_content_from_signature(signature: object) -> str | None:
    if not isinstance(signature, str) or not _carries_encrypted_reasoning(signature):
        return None
    return _without_turn_settings(signature.removeprefix(ENCRYPTED_REASONING_SIGNATURE_PREFIX)) or None


def is_real_gemini_thought_signature(signature: object) -> bool:
    if not isinstance(signature, str):
        return False
    raw: Final = (
        signature.removeprefix(GEMINI_THOUGHT_SIGNATURE_PREFIX)
        if signature.startswith(GEMINI_THOUGHT_SIGNATURE_PREFIX)
        else signature
    )
    return bool(raw) and raw != DUMMY_GEMINI_THOUGHT_SIGNATURE


def gemini_thought_signature(thought_signature: str) -> str:
    """The opaque value a Gemini `thoughtSignature` travels in on `/v1/messages`.

    Anthropic clients echo a thinking block's `signature` and a redacted block's `data`
    back verbatim, so either field can carry the Gemini signature across turns; the
    prefix distinguishes it from Anthropic-minted and Responses-bridge signatures.
    """
    if thought_signature.startswith(GEMINI_THOUGHT_SIGNATURE_PREFIX):
        return thought_signature
    return f"{GEMINI_THOUGHT_SIGNATURE_PREFIX}{thought_signature}"


def thought_signature_from_signature(signature: object) -> str | None:
    raw: Final = _prefixed_payload(signature, GEMINI_THOUGHT_SIGNATURE_PREFIX)
    return raw if raw is not None and is_real_gemini_thought_signature(raw) else None


def _field(source: object, name: str) -> object:
    mapping: Final = as_str_mapping(source)
    return mapping.get(name) if mapping is not None else getattr(source, name, None)


def tool_call_thought_signature(
    tool_call: object,
    *,
    id_separator: str | None = None,
    require_real: bool = True,
) -> str | None:
    """Extract a Gemini `thought_signature` from a tool call mapping or object."""
    for holder in (tool_call, _field(tool_call, "function")):
        if holder is None:
            continue
        fields = as_str_mapping(_field(holder, "provider_specific_fields"))
        if fields is not None:
            sig = fields.get("thought_signature")
            if isinstance(sig, str) and (is_real_gemini_thought_signature(sig) if require_real else bool(sig)):
                return sig
    if id_separator:
        call_id: Final = _field(tool_call, "id")
        if isinstance(call_id, str) and id_separator in call_id:
            embedded: Final = call_id.split(id_separator, 1)[1]
            if is_real_gemini_thought_signature(embedded) if require_real else bool(embedded):
                return embedded
    return None


def _encrypted_reasoning_field(block: Mapping[str, object]) -> object:
    match block.get("type"):
        case "thinking":
            return block.get("signature")
        case "redacted_thinking":
            return block.get("data")
        case _:
            return None


def encrypted_content_of_block(block: Mapping[str, object]) -> str | None:
    return encrypted_content_from_signature(_encrypted_reasoning_field(block))


def _turn_settings_of_block(block: Mapping[str, object]) -> _TurnSettings | None:
    signature: Final = _encrypted_reasoning_field(block)
    if not isinstance(signature, str) or not _carries_encrypted_reasoning(signature):
        return None
    payload: Final = signature.removeprefix(ENCRYPTED_REASONING_SIGNATURE_PREFIX)
    if not payload.startswith(TURN_SETTINGS_MARKER):
        return None
    encoded: Final = payload.removeprefix(TURN_SETTINGS_MARKER).partition(TURN_SETTINGS_END)[0]
    try:
        decoded: Final = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        return _TurnSettings.model_validate_json(decoded)
    except (binascii.Error, ValueError, ValidationError):
        return None


def persistent_reasoning_items_of_block(block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    settings: Final = _turn_settings_of_block(block)
    return persistent_reasoning_items(settings.persistent_reasoning_items) if settings is not None else ()


def thought_signature_of_block(block: Mapping[str, object]) -> str | None:
    return thought_signature_from_signature(_encrypted_reasoning_field(block))


_UNVERIFIED_ENCRYPTED_CONTENT: Final = re.compile(r"encrypted content \S+ could not be verified", re.IGNORECASE)


def _provider_error_code(body: object) -> str | None:
    mapping: Final = as_str_mapping(body)
    if mapping is None:
        return None
    nested: Final = as_str_mapping(mapping.get("error"))
    source: Final = nested if nested is not None else mapping
    code: Final = source.get("code")
    return code if isinstance(code, str) else None


def names_invalid_encrypted_content(code: object, body: object, text: str) -> bool:
    return (
        code == "invalid_encrypted_content"
        or _provider_error_code(body) == "invalid_encrypted_content"
        or "invalid_encrypted_content" in text
    )


def rejects_encrypted_reasoning(code: object, body: object, text: str) -> bool:
    """The backend refused the request because it cannot decrypt replayed encrypted reasoning."""
    return names_invalid_encrypted_content(code, body, text) or _UNVERIFIED_ENCRYPTED_CONTENT.search(text) is not None


def warn_resending_without_rejected_reasoning(
    *, provider: str, model: str, status_code: int, code: object, body: object, text: str
) -> None:
    verbose_logger.warning(
        "Backend rejected replayed encrypted reasoning, retrying once without it. "
        "Enable the encrypted_content_affinity pre-call check to drop such blocks before the call. "
        "provider=%s model=%s status=%s code=%s",
        provider,
        model,
        status_code,
        "invalid_encrypted_content" if names_invalid_encrypted_content(code, body, text) else "could_not_be_verified",
    )


_REASONING_SUMMARY_SEPARATOR: Final = "\n\n"


_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])


def _object_sequence(value: object) -> tuple[object, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    return _OBJECT_TUPLE.validate_python(value)


def _iter_mappings(value: object) -> tuple[Mapping[str, object], ...]:
    return tuple(mapping for item in _object_sequence(value) if (mapping := as_str_mapping(item)) is not None)


def _reasoning_summary_part_text(part: object) -> str:
    mapping: Final = as_str_mapping(part)
    if mapping is not None:
        text: Final = mapping.get("text")
        return text if isinstance(text, str) else ""
    text_attr: Final = getattr(part, "text", None)
    return text_attr if isinstance(text_attr, str) else ""


def _reasoning_parts_text(parts: object) -> str:
    texts: Final = tuple(_reasoning_summary_part_text(part) for part in _object_sequence(parts))
    return _REASONING_SUMMARY_SEPARATOR.join(text for text in texts if text)


def _reasoning_item_text(item: Mapping[str, object]) -> str:
    return _reasoning_parts_text(item.get("summary")) or _reasoning_parts_text(item.get("content"))


def thinking_block_from_reasoning_item(
    item: object,
) -> ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock | None:
    """The chat thinking block that carries one Responses `reasoning` item back to an Anthropic client.

    `encrypted_content` rides the same `litellm_encrypted_reasoning:` signature the Responses
    adapter uses. A summary becomes thinking text, and so does the raw `reasoning_text` content of an
    item that has no summary. Bytes with neither become `redacted_thinking`, because an empty thinking
    string is not something the client can replay.
    """
    mapping: Final = as_str_mapping(item)
    if mapping is None or mapping.get("type") not in (None, "reasoning"):
        return None
    encrypted_content: Final = mapping.get("encrypted_content")
    if not isinstance(encrypted_content, str) or not encrypted_content:
        return None
    signature: Final = encrypted_reasoning_signature(encrypted_content)
    text: Final = _reasoning_item_text(mapping)
    if not text:
        return ChatCompletionRedactedThinkingBlock(type="redacted_thinking", data=signature)
    return ChatCompletionThinkingBlock(type="thinking", thinking=text, signature=signature)


def thinking_blocks_from_reasoning_items(
    items: object,
) -> tuple[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock, ...]:
    return tuple(
        block for item in _object_sequence(items) if (block := thinking_block_from_reasoning_item(item)) is not None
    )


def _block_encrypted_content(block: object) -> str | None:
    mapping: Final = as_str_mapping(block)
    if mapping is None:
        return None
    return encrypted_content_of_block(mapping)


def thinking_blocks_with_encrypted_reasoning(
    thinking_blocks: object,
    reasoning_items: object,
) -> tuple[Mapping[str, object], ...]:
    """Thinking blocks already on the message, plus any encrypted reasoning item they do not already carry."""
    direct: Final = _iter_mappings(thinking_blocks)
    represented: Final = frozenset(
        content for block in direct if (content := _block_encrypted_content(block)) is not None
    )
    extra: Final = tuple(
        block
        for block in thinking_blocks_from_reasoning_items(_iter_mappings(reasoning_items))
        if _block_encrypted_content(block) not in represented
    )
    return (*extra, *direct)


def _block_carries_prefix(block: object, prefix: str) -> bool:
    mapping: Final = as_str_mapping(block)
    if mapping is None:
        return False
    field: Final = _encrypted_reasoning_field(mapping)
    return isinstance(field, str) and field.startswith(prefix)


def is_encrypted_reasoning_block(block: object) -> bool:
    """A thinking or redacted_thinking block carrying Responses API encrypted reasoning.

    Only the Responses API that minted the content can read it back, so an Anthropic
    backend has to drop such a block rather than fail signature verification on it.
    """
    return _block_carries_prefix(block, ENCRYPTED_REASONING_SIGNATURE_PREFIX)


def is_gemini_thought_signature_block(block: object) -> bool:
    """A thinking or redacted_thinking block carrying a Gemini `thoughtSignature`.

    Only Gemini can validate the signature back, so an Anthropic backend has to drop
    such a block rather than fail signature verification on it.
    """
    return _block_carries_prefix(block, GEMINI_THOUGHT_SIGNATURE_PREFIX)


def is_bridge_reasoning_block(block: object) -> bool:
    """A thinking or redacted_thinking block carrying non-Anthropic bridge reasoning."""
    return is_encrypted_reasoning_block(block) or is_gemini_thought_signature_block(block)


def is_unsignable_thinking_block(block: object) -> bool:
    """A thinking block Anthropic cannot accept on input.

    Anthropic verifies the signature cryptographically, so a block with a null,
    empty, or missing signature (e.g. from an open-source reasoning model) is
    rejected with a 400, and so is a block whose signature or data carries
    another provider's encrypted reasoning. A signed block is kept whatever its
    text, since ``display: omitted`` returns signed blocks with empty ``thinking``.
    `redacted_thinking` blocks carry no signature and are always kept.
    """
    if is_bridge_reasoning_block(block):
        return True
    if not isinstance(block, Mapping):
        return False
    mapping: Final = cast(Mapping[str, object], block)  # cast-ok: narrowed by isinstance
    if mapping.get("type") != "thinking":
        return False
    signature: Final = mapping.get("signature")
    return not (isinstance(signature, str) and len(signature) > 0)


def has_blank_redacted_data(block: object) -> bool:
    match block:
        case {"type": "redacted_thinking", "data": str() as data}:
            return not data.strip()
        case {"type": "redacted_thinking"}:
            return True
        case _:
            return False


def native_redacted_thinking_data(data: str) -> str:
    """Claude's own `data` string for a redacted_thinking block.

    Bedrock Converse carries it base64-wrapped as `redactedContent`, and LiteLLM passed that
    wrapper through as `data` until it started decoding Converse replies, so histories saved
    before then still hold it. Claude's own value never decodes twice, since its first byte
    decodes to a protobuf tag outside the base64 alphabet.
    """
    return _converse_wrapped_payload(data) or data


def converse_redacted_content(data: str) -> str:
    """The `redactedContent` Bedrock Converse expects for a redacted_thinking block's `data`."""
    return base64.b64encode(native_redacted_thinking_data(data).encode()).decode()


def _converse_wrapped_payload(data: str) -> str | None:
    try:
        payload: Final = base64.b64decode(data, validate=True).decode("ascii")
        _ = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    else:
        return payload


def strip_encrypted_reasoning_from_messages(
    messages: object,
    *,
    should_strip: Callable[[Mapping[str, object]], bool] | None = None,
) -> None:
    """Drop the bridge-tagged reasoning blocks a routed deployment cannot decrypt from
    Anthropic-shaped history.

    The whole block goes, the way #40280 drops undecryptable Responses ``input`` items: a
    provider that did not mint the block rejects it signed (a foreign signature) and unsigned
    (a missing signature) alike, so keeping its text as an unsigned thinking block only moves
    the 400 from the router to the provider.

    Mutates the content lists in place: the router's fallback snapshot shares these
    message objects, so a rebound list would replay the stripped blocks on the fallback hop.
    """
    if not isinstance(messages, list):
        return
    for content in anthropic_content_lists(cast(list[object], messages)):  # cast-ok: untyped client json
        _strip_encrypted_reasoning_from_blocks(content, should_strip=should_strip)


def anthropic_content_lists(messages: Sequence[object]) -> Iterator[object]:
    return (
        cast(list[object], content)  # cast-ok: narrowed by isinstance
        for message in messages
        if isinstance(message, Mapping)
        for content in (cast(Mapping[str, object], message).get("content"),)  # cast-ok: narrowed by isinstance
        if isinstance(content, list)
    )


def _strip_encrypted_reasoning_from_blocks(
    content: object,
    *,
    should_strip: Callable[[Mapping[str, object]], bool] | None = None,
) -> None:
    blocks: Final = cast(list[object], content)  # cast-ok: narrowed by the caller's isinstance
    kept: Final = tuple(
        block
        for block in blocks
        if not is_encrypted_reasoning_block(block)
        or (should_strip is not None and not should_strip(cast(Mapping[str, object], block)))
    )
    blocks[:] = kept


def _reasoning_replay_group_key(indexed_block: tuple[int, Mapping[str, object]]) -> str:
    index, block = indexed_block
    return f"encrypted:{index}" if is_encrypted_reasoning_block(block) else "summary"


def _reasoning_item_from_block_group(group: tuple[Mapping[str, object], ...]) -> ChatCompletionReasoningItem | None:
    summary: Final[list[ChatCompletionReasoningSummaryTextBlock]] = [  # mutable-ok: API message payload
        ChatCompletionReasoningSummaryTextBlock(type="summary_text", text=text)
        for block in group
        if (text := _readable_thinking_text(block))
    ]
    encrypted_content: Final = encrypted_content_of_block(group[0])
    if encrypted_content is not None:
        return ChatCompletionReasoningItem(type="reasoning", summary=summary, encrypted_content=encrypted_content)
    if not summary:
        return None
    return ChatCompletionReasoningItem(type="reasoning", summary=summary)


def responses_reasoning_items_from_thinking_blocks(
    thinking_blocks: Iterable[Mapping[str, object]],
) -> tuple[ChatCompletionReasoningItem, ...]:
    """Build Responses API `reasoning` input items from Anthropic thinking blocks.

    A block carrying encrypted reasoning replays the item it came from byte for byte;
    a run of plain thinking blocks collapses into one summary-only item. No item carries
    an `id`: the Responses API 404s on any id it did not mint itself and rejects an empty
    one, while an item without an id is always accepted.
    """
    return tuple(
        item
        for _, group in groupby(enumerate(thinking_blocks), key=_reasoning_replay_group_key)
        if (item := _reasoning_item_from_block_group(tuple(block for _, block in group))) is not None
    )


def responses_input_items_from_thinking_blocks(
    thinking_blocks: Iterable[Mapping[str, object]],
) -> tuple[Mapping[str, object], ...]:
    """Reasoning tagged with an origin was minted on the chat bridge by one provider and model, and no
    other backend can decrypt it, so this path, which never serves that origin, leaves it out."""
    replayable: Final = (
        block
        for block in thinking_blocks
        if not (encrypted_content_of_block(block) or "").startswith(REASONING_ORIGIN_PREFIX)
    )
    groups: Final = (
        tuple(block for _, block in group)
        for _, group in groupby(enumerate(replayable), key=_reasoning_replay_group_key)
    )
    return tuple(chain.from_iterable(_input_items_of_block_group(group) for group in groups))


def _input_items_of_block_group(group: tuple[Mapping[str, object], ...]) -> tuple[Mapping[str, object], ...]:
    item: Final = _reasoning_item_from_block_group(group)
    return (*persistent_reasoning_items_of_block(group[0]), *((item,) if item is not None else ()))


def parse_content_for_reasoning(
    message_text: str | None,
) -> tuple[str | None, str | None]:
    """
    Parse the content for reasoning

    Returns:
    - reasoning_content: The content of the reasoning
    - content: The content of the message
    """
    if not message_text:
        return None, message_text

    reasoning_match: Final = re.match(
        r"<(?:think|thinking|budget:thinking)>(.*?)</(?:think|thinking|budget:thinking)>(.*)",
        message_text,
        re.DOTALL,
    )

    if reasoning_match:
        return reasoning_match.group(1), reasoning_match.group(2)

    return None, message_text


_parse_content_for_reasoning = parse_content_for_reasoning
