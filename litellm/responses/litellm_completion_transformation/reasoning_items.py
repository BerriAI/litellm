import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, chain
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.responses.litellm_completion_transformation.code_execution_steps import is_code_execution_result
from litellm.responses.utils import ResponsesAPIRequestUtils

REASONING_ITEM_ID_PREFIX: Final = "rs_"
WRAPPED_ENCRYPTED_CONTENT_PREFIX: Final = "litellm_enc:"
_JSON_LIST: Final = TypeAdapter(list[object])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_HOSTED_TOOL_RESULT_TYPES: Final = frozenset(("web_search_tool_result", "web_fetch_tool_result"))
_CODE_RESULT_TEXT_FIELDS: Final = ("stdout", "stderr", "content")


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


def _is_server_tool_use(block: Mapping[str, object]) -> bool:
    return block.get("type") == "server_tool_use" and isinstance(block.get("id"), str)


def _is_written_block(block: Mapping[str, object]) -> bool:
    return is_verifiable_thinking_block(block) or _is_server_tool_use(block) or is_code_execution_result(block)


def encode_thinking_blocks(
    thinking_blocks: Sequence[Mapping[str, object]],
    late_hosted_tool_results: Sequence[Mapping[str, object]] = (),
) -> str | None:
    """
    A hosted tool result that arrives a response after its ``server_tool_use`` rides
    along, since a client resends this field untouched and a ``web_search_call``
    item has no field for the result. Claude's code execution steps keep their
    place among the thinking blocks, since a ``code_interpreter_call`` item cannot
    hold Claude's exact step.
    """
    preserved: Final = [
        *filter(_is_written_block, thinking_blocks),
        *filter(is_hosted_tool_result, late_hosted_tool_results),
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


def decode_thinking_blocks(encrypted_content: object) -> tuple[Mapping[str, object], ...] | None:
    blocks: Final = tuple(
        block
        for block in map(_json_object, _json_members(encrypted_content))
        if block is not None and is_verifiable_thinking_block(block)
    )
    return blocks or None


def decode_late_hosted_tool_results(encrypted_content: object) -> tuple[Mapping[str, object], ...]:
    return tuple(
        block
        for block in map(_json_object, _json_members(encrypted_content))
        if block is not None and is_hosted_tool_result(block)
    )


def _is_finished_code_step(block: Mapping[str, object], finished_ids: frozenset[object]) -> bool:
    if _is_server_tool_use(block):
        return block.get("id") in finished_ids
    return is_code_execution_result(block) and block.get("tool_use_id") in finished_ids


def _finished_code_step_ids(blocks: Sequence[Mapping[str, object]]) -> frozenset[object]:
    result_ids: Final = frozenset(block.get("tool_use_id") for block in blocks if is_code_execution_result(block))
    return frozenset(
        block.get("id") for block in blocks if _is_server_tool_use(block) and block.get("id") in result_ids
    )


def decode_code_execution_segment(encrypted_content: object) -> tuple[Mapping[str, object], ...] | None:
    """
    The thinking blocks and code execution steps of ``encrypted_content`` in the
    order Claude wrote them, or ``None`` when it holds no finished code step.
    """
    blocks: Final = tuple(filter(None, map(_json_object, _json_members(encrypted_content))))
    finished_ids: Final = _finished_code_step_ids(blocks)
    if not finished_ids:
        return None
    return tuple(
        block for block in blocks if is_verifiable_thinking_block(block) or _is_finished_code_step(block, finished_ids)
    )


@dataclass(frozen=True, slots=True)
class CodeStepText:
    step_id: str
    block_index: int
    path: tuple[str | int, ...]
    text: str


def _unwrapped_blob(encrypted_content: object) -> object:
    if not isinstance(encrypted_content, str):
        return encrypted_content
    return ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(encrypted_content)[1]


def _tool_input_texts(step_id: str, block_index: int, block: Mapping[str, object]) -> tuple[CodeStepText, ...]:
    tool_input: Final = _json_object(block.get("input")) or {}
    return tuple(
        CodeStepText(step_id, block_index, ("input", key), value)
        for key, value in tool_input.items()
        if isinstance(value, str) and value
    )


def _result_texts(step_id: str, block_index: int, block: Mapping[str, object]) -> tuple[CodeStepText, ...]:
    content: Final = _json_object(block.get("content")) or {}
    lines: Final = as_object_list(content.get("lines")) or ()
    return (
        *(
            CodeStepText(step_id, block_index, ("content", field), value)
            for field in _CODE_RESULT_TEXT_FIELDS
            if isinstance(value := content.get(field), str) and value
        ),
        *(
            CodeStepText(step_id, block_index, ("content", "lines", line_index), line)
            for line_index, line in enumerate(lines)
            if isinstance(line, str) and line
        ),
    )


def _code_step_block_texts(block_index: int, block: Mapping[str, object]) -> tuple[CodeStepText, ...]:
    if _is_server_tool_use(block):
        return _tool_input_texts(str(block.get("id")), block_index, block)
    return _result_texts(str(block.get("tool_use_id")), block_index, block)


def code_step_texts(encrypted_content: object) -> tuple[CodeStepText, ...]:
    """
    The texts of each finished code execution step ``encrypted_content`` carries
    to Claude, in the order Claude wrote them: every string the call passed in,
    then the result's output and the text it read or wrote.
    """
    blocks: Final = tuple(map(_json_object, _json_members(_unwrapped_blob(encrypted_content))))
    finished_ids: Final = _finished_code_step_ids(tuple(filter(None, blocks)))
    return tuple(
        chain.from_iterable(
            _code_step_block_texts(index, block)
            for index, block in enumerate(blocks)
            if block is not None and _is_finished_code_step(block, finished_ids)
        )
    )


def _child_at(value: object, key: str | int) -> object:
    if isinstance(key, int):
        items: Final = as_object_list(value) or ()
        return items[key] if 0 <= key < len(items) else None
    return (_json_object(value) or {}).get(key)


def _with_child(child: object, parent_at: tuple[object, str | int]) -> object:
    parent, key = parent_at
    if isinstance(key, int):
        return [child if index == key else item for index, item in enumerate(as_object_list(parent) or ())]
    return {**(_json_object(parent) or {}), key: child}


def _with_value_at(value: object, path: Sequence[str | int], text: str) -> object:
    parents: Final = tuple(accumulate(path, _child_at, initial=value))[:-1]
    return reduce(_with_child, reversed(tuple(zip(parents, path, strict=True))), text)


def _member_with_texts(member: object, rewrites: Sequence[CodeStepText]) -> object:
    return reduce(lambda value, rewrite: _with_value_at(value, rewrite.path, rewrite.text), rewrites, member)


def with_code_step_texts(encrypted_content: str, rewrites: Sequence[CodeStepText]) -> str:
    """``encrypted_content`` with each rewritten code step text put back where it was read."""
    original: Final = _unwrapped_blob(encrypted_content)
    current: Final = MappingProxyType({(text.block_index, text.path): text.text for text in code_step_texts(original)})
    changed: Final = tuple(
        rewrite
        for rewrite in rewrites
        if current.get((rewrite.block_index, rewrite.path), rewrite.text) != rewrite.text
    )
    if not changed or not isinstance(original, str):
        return encrypted_content
    members: Final = _json_members(original)
    rewritten: Final = [
        _member_with_texts(member, tuple(rewrite for rewrite in changed if rewrite.block_index == index))
        for index, member in enumerate(members)
    ]
    return encrypted_content.removesuffix(original) + json.dumps(rewritten, separators=(",", ":"))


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
        or decode_code_execution_segment(fields.get("encrypted_content")) is not None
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
