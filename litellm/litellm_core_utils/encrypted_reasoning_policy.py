import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import pairwise
from typing import Final

from pydantic import BaseModel

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_ORIGIN_FIELDS: Final = frozenset({"encrypted_content", "id", "status"})
_TURN_START_ROLES: Final = frozenset({"user", "developer", "system"})
_INVALID_ENCRYPTED_REASONING: Final = re.compile(r"\binvalid[ _]encrypted[ _]reasoning\b", re.IGNORECASE)
_ENCRYPTED_CONTENT_PREFIX: Final = re.compile(r"\bencrypted content ", re.IGNORECASE)
_UNVERIFIED_CONTENT_SUFFIX: Final = re.compile(r"(?:.+? )?could not be verified\b", re.IGNORECASE)


def _error_fields(body: object) -> Mapping[str, object]:
    root: Final = as_str_mapping(body) or {}
    nested: Final = as_str_mapping(root.get("error"))
    return root if nested is None else nested


def names_invalid_encrypted_content(code: object, body: object, text: str) -> bool:
    return (
        code == "invalid_encrypted_content"
        or _error_fields(body).get("code") == "invalid_encrypted_content"
        or "invalid_encrypted_content" in text.casefold()
    )


def _rejects_reasoning_text(text: str) -> bool:
    return _INVALID_ENCRYPTED_REASONING.search(text) is not None or any(
        (prefix := _ENCRYPTED_CONTENT_PREFIX.search(line)) is not None
        and _UNVERIFIED_CONTENT_SUFFIX.match(line, prefix.end()) is not None
        for line in text.split("\n")
    )


def rejects_encrypted_reasoning(code: object, body: object, text: str) -> bool:
    fields: Final = _error_fields(body)
    return names_invalid_encrypted_content(code, body, text) or any(
        isinstance(value, str) and _rejects_reasoning_text(value)
        for value in (text, code, fields.get("code"), fields.get("message"))
    )


def _has_readable_text(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return any(bool((as_str_mapping(block) or {}).get("text")) for block in as_object_list(value) or ())


def readable_reasoning(reasoning: Mapping[str, object]) -> Mapping[str, object] | None:
    if not any(_has_readable_text(reasoning.get(key)) for key in ("summary", "content")):
        return None
    return {key: value for key, value in reasoning.items() if key not in _ORIGIN_FIELDS}


def item_fields(item: object) -> Mapping[str, object]:
    if isinstance(item, BaseModel):
        return item.model_dump(exclude_none=True, mode="json")
    return as_str_mapping(item) or {}


def response_item_origin(item: object) -> str | None:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    fields: Final = item_fields(item)
    item_id: Final = fields.get("id")
    if isinstance(item_id, str) and (decoded := ResponsesAPIRequestUtils.decode_encrypted_item_id(item_id)):
        return decoded.get("model_id")
    content: Final = fields.get("encrypted_content")
    return _wrapped_origin(content) if isinstance(content, str) else None


def _wrapped_origin(content: str) -> str | None:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    origin, _ = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(content)
    return origin or None


def anthropic_block_origin(block: Mapping[str, object]) -> str | None:
    from litellm.litellm_core_utils.prompt_templates.reasoning_utils import encrypted_content_of_block

    content: Final = encrypted_content_of_block(block)
    return _wrapped_origin(content) if content is not None else None


def replay_origins(request_input: object, messages: object) -> tuple[str, ...]:
    def candidates() -> Iterator[str]:
        for item in reversed(as_object_list(request_input) or ()):
            if origin := response_item_origin(item):
                yield origin
        for message in reversed(as_object_list(messages) or ()):
            for block in reversed(as_object_list(item_fields(message).get("content")) or ()):
                if origin := anthropic_block_origin(item_fields(block)):
                    yield origin

    return tuple(dict.fromkeys(candidates()))


def _turn_start(item: Mapping[str, object]) -> bool:
    role: Final = item.get("role")
    return isinstance(role, str) and role in _TURN_START_ROLES


def _is_encrypted_reasoning(item: Mapping[str, object]) -> bool:
    return item.get("type") == "reasoning" and bool(item.get("encrypted_content"))


def _without_dependent_id(item: object, fields: Mapping[str, object]) -> object:
    if (
        "id" in fields
        and not _turn_start(fields)
        and fields.get("type")
        not in (
            "reasoning",
            "item_reference",
            "function_call_output",
            "custom_tool_call_output",
            "mcp_approval_request",
        )
    ):
        return {key: value for key, value in fields.items() if key != "id"}
    return item


def responses_input_without_encrypted_reasoning(
    items: Sequence[object],
    *,
    should_strip: Callable[[Mapping[str, object]], bool] | None = None,
) -> tuple[object, ...]:
    fields: Final = tuple(map(item_fields, items))
    stripped: Final = frozenset(
        index
        for index, item in enumerate(fields)
        if _is_encrypted_reasoning(item) and (should_strip is None or should_strip(item))
    )
    if not stripped:
        return tuple(items)
    boundaries: Final = (0, *(index for index, item in enumerate(fields) if index and _turn_start(item)), len(items))

    def turn(start: int, end: int) -> Iterable[object]:
        if stripped.isdisjoint(range(start, end)):
            yield from items[start:end]
            return
        for index in range(start, end):
            if index in stripped:
                if (readable := readable_reasoning(fields[index])) is not None:
                    yield readable
            else:
                yield _without_dependent_id(items[index], fields[index])

    return tuple(item for start, end in pairwise(boundaries) for item in turn(start, end))
