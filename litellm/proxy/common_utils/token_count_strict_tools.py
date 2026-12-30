from collections.abc import Iterable, Mapping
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


def _inlined_schema(value: object, definitions: Mapping[str, object], expanding: frozenset[str]) -> object:
    node: Final = as_str_mapping(value)
    if node is None:
        return value
    name: Final = _ref_name(node)
    target: Final = None if name is None or name in expanding else as_str_mapping(definitions.get(name))
    if name is not None and target is not None:
        resolved: Final = {**target, **{key: child for key, child in node.items() if key != "$ref"}}
        return _inlined_schema(resolved, definitions, expanding | {name})
    return {key: _inlined_child(key, child, definitions, expanding) for key, child in node.items()}


def _inlined_child(key: str, value: object, definitions: Mapping[str, object], expanding: frozenset[str]) -> object:
    if key == "items":
        return _inlined_schema(value, definitions, expanding)
    properties: Final = as_str_mapping(value) if key == "properties" else None
    if properties is not None:
        return {name: _inlined_schema(schema, definitions, expanding) for name, schema in properties.items()}
    branches: Final = as_object_list(value) if key in _LISTED_SUBSCHEMAS else None
    return value if branches is None else [_inlined_schema(branch, definitions, expanding) for branch in branches]


def _definition_entries(schema: Mapping[str, object]) -> Iterable[tuple[str, object]]:
    return chain.from_iterable((as_str_mapping(schema.get(key)) or {}).items() for key in _DEFINITION_KEYS)


def _with_refs_inlined(schema: Mapping[str, object]) -> Mapping[str, object]:
    definitions: Final = MappingProxyType(dict(_definition_entries(schema)))
    if not definitions:
        return schema
    without_definitions: Final = {key: value for key, value in schema.items() if key not in _DEFINITION_KEYS}
    inlined: Final = as_str_mapping(_inlined_schema(without_definitions, definitions, frozenset()))
    return without_definitions if inlined is None else inlined


def _without_strict(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in tool.items() if key != "strict"}


def _perplexity_subschema(value: object, requires_every_property: bool) -> object:
    schema: Final = as_str_mapping(value)
    return value if schema is None else _perplexity_schema(schema, requires_every_property)


def _perplexity_child(key: str, value: object, requires_every_property: bool) -> object:
    if key == "items":
        return _perplexity_subschema(value, requires_every_property)
    properties: Final = as_str_mapping(value) if key == "properties" else None
    if properties is not None:
        return {name: _perplexity_subschema(schema, requires_every_property) for name, schema in properties.items()}
    branches: Final = as_object_list(value) if key in _LISTED_SUBSCHEMAS else None
    return (
        value if branches is None else [_perplexity_subschema(branch, requires_every_property) for branch in branches]
    )


def _perplexity_schema(schema: Mapping[str, object], requires_every_property: bool) -> Mapping[str, object]:
    walked: Final = {key: _perplexity_child(key, value, requires_every_property) for key, value in schema.items()}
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
