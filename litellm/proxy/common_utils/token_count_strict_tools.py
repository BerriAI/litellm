from collections.abc import Iterable, Mapping
from itertools import chain
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.anthropic.messages.utils import fits_openai_strict_mode, openai_strict_json_schema

_EMPTY_PARAMETERS: Final[Mapping[str, object]] = MappingProxyType({"type": "object", "properties": {}})
_NAMED_SUBSCHEMAS: Final = ("properties", "$defs", "definitions")
_LISTED_SUBSCHEMAS: Final = ("anyOf", "oneOf", "allOf")


def _subschemas(schema: Mapping[str, object]) -> Iterable[object]:
    named: Final = ((as_str_mapping(schema.get(key)) or {}).values() for key in _NAMED_SUBSCHEMAS)
    listed: Final = (as_object_list(schema.get(key)) or () for key in _LISTED_SUBSCHEMAS)
    return chain((schema["items"],) if "items" in schema else (), *named, *listed)


def _closes_every_object(schema: object) -> bool:
    node: Final = as_str_mapping(schema)
    return node is None or (
        node.get("additionalProperties", False) is False and all(map(_closes_every_object, _subschemas(node)))
    )


def _without_strict(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in tool.items() if key != "strict"}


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
    return {**tool, "parameters": openai_strict_json_schema(parameters)}
