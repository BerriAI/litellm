import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial, reduce
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.anthropic.messages.utils import fits_openai_strict_mode, openai_strict_json_schema

_EMPTY_PARAMETERS: Final[Mapping[str, object]] = MappingProxyType({"type": "object", "properties": {}})
_DEFINITION_KEYS: Final = ("$defs", "definitions")
_NAMED_SUBSCHEMAS: Final = ("properties", *_DEFINITION_KEYS)
_LISTED_SUBSCHEMAS: Final = ("anyOf", "oneOf", "allOf")
_DEFINITION_REF: Final = re.compile(r"#/(?:\$defs|definitions)/(.+)", re.DOTALL)
_MAX_WRITTEN_OUT_SCHEMA_CHARS: Final = 131_072
_MAX_REF_EXPANSIONS: Final = 2


def _subschemas(schema: Mapping[str, object]) -> Iterable[object]:
    named: Final = ((as_str_mapping(schema.get(key)) or {}).values() for key in _NAMED_SUBSCHEMAS)
    listed: Final = (as_object_list(schema.get(key)) or () for key in _LISTED_SUBSCHEMAS)
    return chain((schema["items"],) if "items" in schema else (), *named, *listed)


def _closes_every_object(schema: object) -> bool:
    node: Final = as_str_mapping(schema)
    return node is None or (
        node.get("additionalProperties", False) is False and all(map(_closes_every_object, _subschemas(node)))
    )


def _types_an_object(node_type: object) -> bool:
    return node_type == "object" or (isinstance(node_type, list) and "object" in node_type)


def _lists_object_among_types(schema: object) -> bool:
    node: Final = as_str_mapping(schema)
    return node is not None and (
        (isinstance(node.get("type"), list) and _types_an_object(node.get("type")))
        or any(map(_lists_object_among_types, _subschemas(node)))
    )


def _ref_name(node: Mapping[str, object]) -> str | None:
    ref: Final = node.get("$ref")
    matched: Final = _DEFINITION_REF.fullmatch(ref) if isinstance(ref, str) else None
    return None if matched is None else matched[1]


def _mapped_subschemas(schema: Mapping[str, object], walk: Callable[[object], object]) -> Mapping[str, object]:
    return {key: _mapped_child(key, value, walk) for key, value in schema.items()}


def _mapped_child(key: str, value: object, walk: Callable[[object], object]) -> object:
    if key in ("items", "additionalProperties"):
        return walk(value) if as_str_mapping(value) is not None else value
    named: Final = as_str_mapping(value) if key in _NAMED_SUBSCHEMAS else None
    if named is not None:
        return {name: walk(schema) for name, schema in named.items()}
    branches: Final = as_object_list(value) if key in _LISTED_SUBSCHEMAS else None
    return value if branches is None else [walk(branch) for branch in branches]


def _ref_names(value: object) -> Iterator[str]:
    node: Final = as_str_mapping(value)
    if node is not None:
        name: Final = _ref_name(node)
        yield from () if name is None else (name,)
        yield from chain.from_iterable(map(_ref_names, node.values()))
    listed: Final = as_object_list(value) if node is None else None
    yield from chain.from_iterable(map(_ref_names, listed or ()))


_Inlined: TypeAlias = tuple[object, int] | None
_InlinedPairs: TypeAlias = tuple[tuple[tuple[str, object], ...], int] | None
_InlinedItems: TypeAlias = tuple[tuple[object, ...], int] | None


def _with_inlined_pair(
    definitions: Mapping[str, object], path: tuple[str, ...], done: _InlinedPairs, pair: tuple[str, object]
) -> _InlinedPairs:
    if done is None:
        return None
    pairs, budget = done
    child: Final = _inlined(pair[1], definitions, path, budget)
    return None if child is None else ((*pairs, (pair[0], child[0])), child[1])


def _with_inlined_item(
    definitions: Mapping[str, object], path: tuple[str, ...], done: _InlinedItems, item: object
) -> _InlinedItems:
    if done is None:
        return None
    items, budget = done
    child: Final = _inlined(item, definitions, path, budget)
    return None if child is None else ((*items, child[0]), child[1])


def _written_size(node: Mapping[str, object] | None, value: object) -> int:
    if node is not None:
        return 2 + sum(len(key) + 4 for key in node)
    return 2 if as_object_list(value) is not None else len(str(value)) + 2


def _inlined(value: object, definitions: Mapping[str, object], path: tuple[str, ...], budget: int) -> _Inlined:
    node: Final = as_str_mapping(value)
    listed: Final = as_object_list(value) if node is None else None
    left: Final = budget - _written_size(node, value)
    if left < 0:
        return None
    if node is None and listed is None:
        return value, left
    if node is None:
        no_items: Final[_InlinedItems] = ((), left)
        items: Final = reduce(partial(_with_inlined_item, definitions, path), listed or (), no_items)
        return None if items is None else (list(items[0]), items[1])
    name: Final = _ref_name(node)
    target: Final = None if name is None or path.count(name) >= _MAX_REF_EXPANSIONS else definitions.get(name)
    target_schema: Final = as_str_mapping(target)
    if name is not None and target_schema is not None:
        resolved: Final = {**target_schema, **{key: child for key, child in node.items() if key != "$ref"}}
        return _inlined(resolved, definitions, (*path, name), budget)
    no_pairs: Final[_InlinedPairs] = ((), left)
    pairs: Final = reduce(partial(_with_inlined_pair, definitions, path), node.items(), no_pairs)
    return None if pairs is None else (dict(pairs[0]), pairs[1])


def _definition_entries(schema: Mapping[str, object]) -> Iterable[tuple[str, object]]:
    return chain.from_iterable((as_str_mapping(schema.get(key)) or {}).items() for key in _DEFINITION_KEYS)


def _with_refs_inlined(schema: Mapping[str, object]) -> Mapping[str, object]:
    definitions: Final = MappingProxyType(dict(_definition_entries(schema)))
    if not definitions:
        return schema
    without_definitions: Final = {key: value for key, value in schema.items() if key not in _DEFINITION_KEYS}
    inlined: Final = _inlined(without_definitions, definitions, (), _MAX_WRITTEN_OUT_SCHEMA_CHARS)
    written_out: Final = None if inlined is None else as_str_mapping(inlined[0])
    if written_out is None:
        return schema
    if next(_ref_names(written_out), None) is None:
        return written_out
    return {**written_out, **{key: value for key, value in schema.items() if key in _DEFINITION_KEYS}}


def _without_strict(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in tool.items() if key != "strict"}


def _perplexity_subschema(value: object, requires_every_property: bool) -> object:
    schema: Final = as_str_mapping(value)
    return value if schema is None else _perplexity_schema(schema, requires_every_property)


def _perplexity_schema(schema: Mapping[str, object], requires_every_property: bool) -> Mapping[str, object]:
    untitled: Final = {key: value for key, value in schema.items() if key != "title"}
    walked: Final = _mapped_subschemas(untitled, lambda child: _perplexity_subschema(child, requires_every_property))
    if not _types_an_object(walked.get("type")):
        return walked
    properties: Final = as_str_mapping(walked.get("properties"))
    required: Final = {"required": list(properties)} if requires_every_property and properties is not None else {}
    keeps_sent_extras: Final = not requires_every_property and "additionalProperties" in walked
    closing: Final = {} if keeps_sent_extras else {"additionalProperties": False}
    return {**walked, **required, **closing}


def _perplexity_function(holder: Mapping[str, object], schema_key: str, sent_strict: object) -> Mapping[str, object]:
    without_strict: Final = _without_strict(holder)
    schema: Final = as_str_mapping(holder.get(schema_key))
    if schema is None:
        return without_strict
    return {
        **without_strict,
        schema_key: _perplexity_schema(_with_refs_inlined(schema), requires_every_property=sent_strict is not False),
    }


def azure_responses_billed_tool(tool: Mapping[str, object]) -> Mapping[str, object]:
    """The function tool as Azure's Responses API bills it. Azure renders no strict flag, and with strict unset it
    bills a schema strict mode accepts the way strict mode enforces it, every property required and every object
    closed, and any other schema as sent."""
    if tool.get("type") != "function":
        return tool
    if "strict" in tool:
        return _without_strict(tool) if tool["strict"] is True else tool
    parameters: Final = tool.get("parameters", _EMPTY_PARAMETERS)
    if not (fits_openai_strict_mode(parameters) and _closes_every_object(parameters)):
        return tool
    if _lists_object_among_types(parameters):
        return tool
    return {**tool, "parameters": openai_strict_json_schema(parameters)}


def perplexity_responses_billed_tool(tool: Mapping[str, object]) -> Mapping[str, object]:
    """The function tool, in the format it was sent, as Perplexity's Responses API bills it. Perplexity renders no
    strict flag, bills every object of the schema with every property required and extra keys closed, and only closes
    them when strict reaches it as false, as an Anthropic tool's strict does once coerced to a bool."""
    if "input_schema" in tool:
        return _perplexity_function(tool, "input_schema", bool(tool["strict"]) if "strict" in tool else None)
    if tool.get("type") != "function":
        return tool
    function: Final = as_str_mapping(tool.get("function"))
    if function is None:
        return _perplexity_function(tool, "parameters", tool.get("strict"))
    return {**tool, "function": _perplexity_function(function, "parameters", function.get("strict"))}
