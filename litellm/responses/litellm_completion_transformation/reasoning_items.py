import json
import uuid
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.responses.utils import ResponsesAPIRequestUtils

REASONING_ITEM_ID_PREFIX: Final = "rs_"
WRAPPED_ENCRYPTED_CONTENT_PREFIX: Final = "litellm_enc:"
_JSON_LIST: Final = TypeAdapter(list[object])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_HOSTED_TOOL_RESULT_TYPES: Final = frozenset(("web_search_tool_result", "web_fetch_tool_result"))
_TEXT_OFFSETS_TYPE: Final = "litellm_thinking_text_offsets"


def mint_reasoning_item_id() -> str:
    return f"{REASONING_ITEM_ID_PREFIX}{uuid.uuid4()}"


def is_verifiable_thinking_block(block: Mapping[str, object]) -> bool:
    block_type: Final = block.get("type")
    if block_type == "thinking":
        return bool(block.get("signature"))
    if block_type == "redacted_thinking":
        return bool(block.get("data"))
    return False


def is_hosted_tool_result(block: Mapping[str, object]) -> bool:
    return block.get("type") in _HOSTED_TOOL_RESULT_TYPES and isinstance(block.get("tool_use_id"), str)


def _text_offset_of(block: Mapping[str, object]) -> int | None:
    offset: Final = block.get("text_offset")
    return offset if isinstance(offset, int) and not isinstance(offset, bool) else None


def _text_offsets_member(blocks: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    offsets: Final = [_text_offset_of(block) for block in blocks]
    return () if all(offset is None for offset in offsets) else ({"type": _TEXT_OFFSETS_TYPE, "offsets": offsets},)


def encode_thinking_blocks(
    thinking_blocks: Sequence[Mapping[str, object]],
    late_hosted_tool_results: Sequence[Mapping[str, object]] = (),
) -> str | None:
    """
    A hosted tool result that arrives a response after its ``server_tool_use`` rides
    along, since a client resends this field untouched and a ``web_search_call``
    item has no field for the result.

    ``text_offset`` is LiteLLM's own key, and a LiteLLM version from before it
    existed sends every key of a thinking block to the provider, which rejects
    the unknown one. The offsets go in a member of their own, which those
    versions skip, so a conversation still continues after a rollback.
    """
    blocks: Final = [block for block in thinking_blocks if is_verifiable_thinking_block(block)]
    preserved: Final = [
        *({key: value for key, value in block.items() if key != "text_offset"} for block in blocks),
        *filter(is_hosted_tool_result, late_hosted_tool_results),
        *_text_offsets_member(blocks),
    ]
    return json.dumps(preserved, separators=(",", ":")) if preserved else None


def _json_object(member: object) -> Mapping[str, object] | None:
    try:
        return _JSON_OBJECT.validate_python(member)
    except ValidationError:
        return None


def _json_members(encrypted_content: object) -> tuple[object, ...]:
    if not isinstance(encrypted_content, str) or not encrypted_content.strip():
        return ()
    try:
        return tuple(_JSON_LIST.validate_json(encrypted_content))
    except ValidationError:
        return ()


def _member_text_offsets(members: Sequence[Mapping[str, object] | None]) -> tuple[object, ...]:
    for member in members:
        if member is not None and member.get("type") == _TEXT_OFFSETS_TYPE:
            try:
                return tuple(_JSON_LIST.validate_python(member.get("offsets")))
            except ValidationError:
                return ()
    return ()


def decode_thinking_blocks(encrypted_content: object) -> tuple[Mapping[str, object], ...] | None:
    members: Final = tuple(map(_json_object, _json_members(encrypted_content)))
    blocks: Final = tuple(block for block in members if block is not None and is_verifiable_thinking_block(block))
    offsets: Final = _member_text_offsets(members)
    return (
        tuple(
            {**block, "text_offset": offset} if isinstance(offset, int) and not isinstance(offset, bool) else block
            for block, offset in zip_longest(blocks, offsets[: len(blocks)])
        )
        or None
    )


def decode_late_hosted_tool_results(encrypted_content: object) -> tuple[Mapping[str, object], ...]:
    return tuple(
        block
        for block in map(_json_object, _json_members(encrypted_content))
        if block is not None and is_hosted_tool_result(block)
    )


def _minted_blob(encrypted_content: object) -> str | None:
    if not isinstance(encrypted_content, str):
        return None
    _, original = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(encrypted_content)
    return original if decode_thinking_blocks(original) is not None else None


def _thinking_text(block: Mapping[str, object] | None) -> str | None:
    if block is None or block.get("type") != "thinking":
        return None
    text: Final = block.get("thinking")
    return text if isinstance(text, str) else None


def thinking_block_texts(encrypted_content: object) -> Mapping[int, str]:
    blocks: Final = map(_json_object, _json_members(_minted_blob(encrypted_content)))
    return MappingProxyType({index: text for index, block in enumerate(blocks) if (text := _thinking_text(block))})


def with_thinking_text(encrypted_content: str, block_index: int, text: str) -> str:
    original: Final = _minted_blob(encrypted_content)
    if original is None or thinking_block_texts(original).get(block_index, text) == text:
        return encrypted_content
    members: Final = _json_members(original)
    block: Final = _JSON_OBJECT.validate_python(members[block_index])
    rewritten: Final = (*members[:block_index], {**block, "thinking": text}, *members[block_index + 1 :])
    return encrypted_content.removesuffix(original) + json.dumps(rewritten, separators=(",", ":"))


def is_minted_reasoning_item_id(item_id: object) -> bool:
    if not isinstance(item_id, str) or not item_id.startswith(REASONING_ITEM_ID_PREFIX):
        return False
    suffix: Final = item_id.removeprefix(REASONING_ITEM_ID_PREFIX)
    try:
        parsed: Final = uuid.UUID(suffix)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == suffix


def _reasoning_fields(item: object) -> Mapping[str, object] | None:
    try:
        fields: Final = _JSON_OBJECT.validate_python(
            item.model_dump(exclude_none=True) if isinstance(item, BaseModel) else item
        )
    except ValidationError:
        return None
    return fields if fields.get("type") == "reasoning" else None


def _is_minted(fields: Mapping[str, object]) -> bool:
    return (
        is_minted_reasoning_item_id(fields.get("id"))
        or decode_thinking_blocks(fields.get("encrypted_content")) is not None
        or bool(decode_late_hosted_tool_results(fields.get("encrypted_content")))
    )


def is_litellm_minted_reasoning_item(item: object) -> bool:
    fields: Final = _reasoning_fields(item)
    return fields is not None and _is_minted(fields)


def is_other_provider_reasoning_item(item: object) -> bool:
    fields: Final = _reasoning_fields(item)
    if fields is None:
        return False
    encrypted_content: Final = fields.get("encrypted_content")
    return (
        _is_minted(fields)
        or bool(fields.get("content"))
        or (isinstance(encrypted_content, str) and encrypted_content.startswith(WRAPPED_ENCRYPTED_CONTENT_PREFIX))
    )
