import base64
import binascii
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, groupby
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


_FLATTENED_PART_TYPES: Final = frozenset({"text", "thinking", "reasoning", "reference", "image_url"})


@dataclass(frozen=True, slots=True)
class FlattenedContentParts:
    message: Mapping[str, object]
    provider_fields: Mapping[str, object]
    images: tuple[Mapping[str, object], ...]


def flatten_content_parts(message: Mapping[str, object]) -> FlattenedContentParts:
    """Turn a content part list into string content, keeping the provider fields and images its parts carried."""
    content: Final = as_object_list(message.get("content"))
    if content is None:
        return FlattenedContentParts(message=message, provider_fields={}, images=())
    _warn_on_dropped_parts(content)
    parts: Final = tuple(part for item in content if (part := as_str_mapping(item)) is not None)
    texts: Final = tuple(map(_part_text, parts))
    reasoning: Final = "\n".join(filter(None, map(_readable_part_reasoning, parts)))
    provider_sent_reasoning: Final = (
        message.get("reasoning_content") is not None or message.get("reasoning") is not None
    )
    return FlattenedContentParts(
        message={
            **message,
            "content": "".join(texts),
            **({"reasoning_content": reasoning} if reasoning and not provider_sent_reasoning else {}),
        },
        provider_fields=_part_provider_fields(parts, texts),
        images=tuple(part for part in parts if part.get("type") == "image_url"),
    )


def _part_provider_fields(parts: Sequence[Mapping[str, object]], texts: Sequence[str]) -> Mapping[str, object]:
    offsets: Final = tuple(accumulate(map(len, texts), initial=0))
    references: Final = tuple(
        {**part, "text_offset": offset}
        for part, offset in zip(parts, offsets, strict=False)
        if part.get("type") == "reference"
    )
    citations: Final = tuple(
        [{**citation, "text_offset": offset, "text_length": len(text)} for citation in part_citations]
        for part, offset, text in zip(parts, offsets, texts, strict=False)
        if (part_citations := _text_part_citations(part))
    )
    return {
        **({"references": list(references)} if references else {}),
        **({"citations": list(citations)} if citations else {}),
    }


def _part_text(part: Mapping[str, object]) -> str:
    text: Final = part.get("text")
    return text if part.get("type") == "text" and isinstance(text, str) else ""


def _text_part_citations(part: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    citations: Final = as_object_list(part.get("citations")) if part.get("type") == "text" else None
    return tuple(citation for item in citations or () if (citation := as_str_mapping(item)) is not None)


def _warn_on_dropped_parts(content: Iterable[object]) -> None:
    dropped: Final = ", ".join(sorted({_part_type_name(item) for item in content} - _FLATTENED_PART_TYPES))
    if dropped:
        verbose_logger.warning("Dropped chat response content parts a message cannot carry, types: %s", dropped)


def _part_type_name(item: object) -> str:
    part: Final = as_str_mapping(item)
    return str(part.get("type")) if part is not None else type(item).__name__


def _is_mistral_think_chunk(part: Mapping[str, object]) -> bool:
    return part.get("type") == "thinking" and as_object_list(part.get("thinking")) is not None


def _readable_part_reasoning(part: Mapping[str, object]) -> str:
    if _is_mistral_think_chunk(part):
        return ""
    if part.get("type") != "reasoning":
        return _readable_thinking_text(part)
    summaries: Final = as_object_list(part.get("summary")) or ()
    return "".join(
        text for summary in summaries if isinstance(text := (as_str_mapping(summary) or {}).get("text"), str)
    )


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


def is_encrypted_reasoning_block(block: object) -> bool:
    """A thinking or redacted_thinking block carrying Responses API encrypted reasoning.

    Only the Responses API that minted the content can read it back, so an Anthropic
    backend has to drop such a block rather than fail signature verification on it.
    """
    if not isinstance(block, Mapping):
        return False
    mapping: Final = cast(Mapping[str, object], block)  # cast-ok: narrowed by isinstance
    return _carries_encrypted_reasoning(_encrypted_reasoning_field(mapping))


def is_unsignable_thinking_block(block: object) -> bool:
    """A thinking block Anthropic cannot accept on input.

    Anthropic verifies the signature cryptographically, so a block with a null,
    empty, or missing signature (e.g. from an open-source reasoning model) is
    rejected with a 400, and so is a block whose signature or data carries
    another provider's encrypted reasoning. A signed block is kept whatever its
    text, since ``display: omitted`` returns signed blocks with empty ``thinking``.
    `redacted_thinking` blocks carry no signature and are always kept.
    """
    if is_encrypted_reasoning_block(block):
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


_SIGNED_REASONING_TAG: Final = "rsn_"
_COMPACT_JWS: Final = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


class _SignedReasoningHeader(BaseModel):
    model_config = ConfigDict(frozen=True)

    certificate: str


class _SignerCertificateClaims(BaseModel):
    model_config = ConfigDict(frozen=True)

    providers: tuple[str, ...]


def is_converse_signed_redacted_reasoning(data: str) -> bool:
    """Whether a redacted_thinking block's `data` is the signed `redactedContent` a non-Claude model returned on Converse."""
    return _signed_reasoning_token(data) is not None


def converse_redacted_reasoning_signers(data: str) -> frozenset[str]:
    """Who signed the `redactedContent` a non-Claude model returned on Converse.

    It is base64 of `rsn_` and a compact JWS whose header carries the signer's certificate, itself a compact JWS whose
    payload lists `providers`: `oai` on OpenAI GPT, `amazon` on Ergo and `xai` on Grok (us-east-1, 2026-12-03 and
    2026-12-04). Anything that does not parse that way has no signer.
    """
    token: Final = _signed_reasoning_token(data)
    return frozenset() if token is None else _signers(token)


def is_converse_reasoning_signature(signature: str) -> bool:
    """Whether a `reasoningText.signature` is the `rsn_`-signed kind a non-Claude model returned on Converse."""
    return signature.startswith(_SIGNED_REASONING_TAG)


def converse_reasoning_signature_signers(signature: str) -> frozenset[str] | None:
    """Who signed a `reasoningText.signature` a non-Claude model returned on Converse, or None for any other signature.

    Grok 4.6 signs its reasoning text with `rsn_` and the same JWS its `redactedContent` carries, unwrapped
    (us-east-1, 2026-12-04). Claude's signatures never start with `rsn_`.
    """
    if not is_converse_reasoning_signature(signature):
        return None
    return _signers(signature.removeprefix(_SIGNED_REASONING_TAG))


def _signers(token: str) -> frozenset[str]:
    providers: Final = _certificate_providers(token) if _COMPACT_JWS.fullmatch(token) else None
    if providers is None:
        verbose_logger.warning(
            "Dropped Bedrock Converse signed reasoning whose signer could not be read. A signature cut short, like one"
            " stored past MAX_STRING_LENGTH_PROMPT_IN_DB, reads this way"
        )
        return frozenset()
    return providers


def _certificate_providers(token: str) -> frozenset[str] | None:
    try:
        header: Final = _SignedReasoningHeader.model_validate_json(_jws_segment(token, 0))
        claims: Final = _SignerCertificateClaims.model_validate_json(_jws_segment(header.certificate, 1))
    except (ValueError, IndexError):
        return None
    return frozenset(claims.providers)


def _signed_reasoning_token(data: str) -> str | None:
    try:
        raw: Final = base64.b64decode(data, validate=True).decode("ascii")
    except ValueError:
        return None
    return raw.removeprefix(_SIGNED_REASONING_TAG) if raw.startswith(_SIGNED_REASONING_TAG) else None


def _jws_segment(token: str, index: int) -> bytes:
    segment: Final = token.split(".")[index]
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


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
