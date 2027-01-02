import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.vertex_ai.gemini.web_search_calls import is_gemini_web_search_call

_WEB_SEARCH_CALL_TYPE: Final = "web_search_call"
_UNSCANNED_ITEM_FIELDS: Final = frozenset({"id", "type", "status", "encrypted_content"})
_DISCRIMINATOR: Final = "type"
_JSON_VALUE_ADAPTER: Final = TypeAdapter(object)


def is_sent_web_search_call(item: object) -> bool:
    fields: Final = as_str_mapping(item)
    return fields is not None and fields.get("type") == _WEB_SEARCH_CALL_TYPE and not is_gemini_web_search_call(fields)


@dataclass(frozen=True, slots=True)
class _Unappliable:
    pass


_UNAPPLIABLE: Final = _Unappliable()


def _children(value: object) -> Iterable[object] | None:
    fields: Final = as_str_mapping(value)
    if fields is not None:
        return (inner for key, inner in fields.items() if key != _DISCRIMINATOR)
    return as_object_list(value)


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _search_texts(value: object, depth: int) -> Iterator[str]:
    if isinstance(value, str):
        return iter((value,) if value else ())
    children: Final = _children(value)
    if children is None:
        return iter(())
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return iter((_json_text(value),))
    return chain.from_iterable(_search_texts(child, depth + 1) for child in children)


def web_search_call_texts(item: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        chain.from_iterable(_search_texts(value, 0) for key, value in item.items() if key not in _UNSCANNED_ITEM_FIELDS)
    )


def _is_unappliable(values: Iterable[object]) -> bool:
    return any(isinstance(value, _Unappliable) for value in values)


def _decoded_subtree(value: object, text: str) -> object:
    if text == _json_text(value):
        return value
    try:
        return _JSON_VALUE_ADAPTER.validate_json(text)
    except ValidationError:
        return _UNAPPLIABLE


def _with_search_texts(value: object, texts: Iterator[str], depth: int) -> object:
    if isinstance(value, str):
        return next(texts) if value else value
    if _children(value) is None:
        return value
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return _decoded_subtree(value, next(texts))
    fields: Final = as_str_mapping(value)
    if fields is not None:
        rewritten_fields: Final = {
            key: inner if key == _DISCRIMINATOR else _with_search_texts(inner, texts, depth + 1)
            for key, inner in fields.items()
        }
        return _UNAPPLIABLE if _is_unappliable(rewritten_fields.values()) else rewritten_fields
    rewritten_items: Final = [_with_search_texts(inner, texts, depth + 1) for inner in as_object_list(value) or ()]
    return _UNAPPLIABLE if _is_unappliable(rewritten_items) else rewritten_items


def web_search_call_with_texts(item: Mapping[str, object], texts: Sequence[str]) -> Mapping[str, object] | None:
    if len(texts) != len(web_search_call_texts(item)):
        return None
    remaining: Final = iter(texts)
    rewritten: Final = {
        key: _with_search_texts(value, remaining, 0) for key, value in item.items() if key not in _UNSCANNED_ITEM_FIELDS
    }
    return None if _is_unappliable(rewritten.values()) else rewritten
