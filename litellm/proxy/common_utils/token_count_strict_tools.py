from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial, reduce
from graphlib import CycleError, TopologicalSorter
from itertools import chain
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.anthropic.messages.utils import fits_openai_strict_mode, openai_strict_json_schema

_EMPTY_PARAMETERS: Final[Mapping[str, object]] = MappingProxyType({"type": "object", "properties": {}})
_DEFINITION_KEYS: Final = ("$defs", "definitions")
_NAMED_SUBSCHEMAS: Final = ("properties", *_DEFINITION_KEYS)
_LISTED_SUBSCHEMAS: Final = ("anyOf", "oneOf", "allOf")
_REF_PREFIXES: Final = tuple(f"#/{key}/" for key in _DEFINITION_KEYS)
_MAX_INLINED_SCHEMA_NODES: Final = 2048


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
    if not isinstance(ref, str):
        return None
    return next((ref.removeprefix(prefix) for prefix in _REF_PREFIXES if ref.startswith(prefix)), None)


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


def _expanded_nodes(value: object, sizes: Mapping[str, int]) -> int:
    node: Final = as_str_mapping(value)
    listed: Final = as_object_list(value) if node is None else None
    if node is None:
        return sum(_expanded_nodes(item, sizes) for item in listed or ())
    name: Final = _ref_name(node)
    if name is not None and name in sizes:
        return sizes[name]
    return 1 + sum(_expanded_nodes(child, sizes) for child in node.values())


def _definition_order(definitions: Mapping[str, object]) -> tuple[str, ...] | None:
    graph: Final = {name: frozenset(_ref_names(schema)) & definitions.keys() for name, schema in definitions.items()}
    try:
        return tuple(TopologicalSorter(graph).static_order())
    except CycleError:
        return None


def _with_definition_size(definitions: Mapping[str, object], sizes: Mapping[str, int], name: str) -> Mapping[str, int]:
    return MappingProxyType({**sizes, name: _expanded_nodes(definitions[name], sizes)})


def _definition_sizes(order: Iterable[str], definitions: Mapping[str, object]) -> Mapping[str, int]:
    no_sizes: Final[Mapping[str, int]] = MappingProxyType({})
    return reduce(partial(_with_definition_size, definitions), order, no_sizes)


def _inlined_schema(value: object, definitions: Mapping[str, object]) -> object:
    node: Final = as_str_mapping(value)
    if node is None:
        return value
    name: Final = _ref_name(node)
    target: Final = None if name is None else as_str_mapping(definitions.get(name))
    if target is not None:
        return _inlined_schema({**target, **{key: child for key, child in node.items() if key != "$ref"}}, definitions)
    return _mapped_subschemas(node, lambda child: _inlined_schema(child, definitions))


def _definition_entries(schema: Mapping[str, object]) -> Iterable[tuple[str, object]]:
    return chain.from_iterable((as_str_mapping(schema.get(key)) or {}).items() for key in _DEFINITION_KEYS)


def _with_refs_inlined(schema: Mapping[str, object]) -> Mapping[str, object]:
    definitions: Final = MappingProxyType(dict(_definition_entries(schema)))
    order: Final = _definition_order(definitions) if definitions else None
    if order is None:
        return schema
    without_definitions: Final = {key: value for key, value in schema.items() if key not in _DEFINITION_KEYS}
    if _expanded_nodes(without_definitions, _definition_sizes(order, definitions)) > _MAX_INLINED_SCHEMA_NODES:
        return schema
    inlined: Final = as_str_mapping(_inlined_schema(without_definitions, definitions))
    return schema if inlined is None or next(_ref_names(inlined), None) is not None else inlined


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
    closing: Final = {} if "additionalProperties" in walked else {"additionalProperties": False}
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
