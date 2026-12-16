import json
import re
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict

_DECODED_RESPONSE: Final = TypeAdapter(object)
# Proto3-JSON encodes int64 JSON Schema constraint keywords as strings (e.g. "minLength": "1").
_INT_SCHEMA_CONSTRAINT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    }
)
_INTEGER_STRING: Final = re.compile(r"[+-]?\d+")


def normalize_json_schema_types(
    schema: object,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_RECURSE_DEPTH,
) -> object:
    """
    Normalize JSON schema types from uppercase to lowercase format and coerce
    proto3-JSON string-encoded integer constraints to ``int``.

    Some providers (like certain Google services) use uppercase types like 'BOOLEAN', 'STRING', 'ARRAY', 'OBJECT'
    and encode int64 schema constraints (``minLength``, ``maxLength``, ``minItems``, ``maxItems``,
    ``minProperties``, ``maxProperties``) as strings, whereas standard JSON Schema requires lowercase types
    and integer constraint values.

    Args:
        schema: The schema to normalize (dict, list, or other)
        depth: Current recursion depth
        max_depth: Maximum recursion depth to prevent infinite loops

    Returns:
        The normalized schema with lowercase types and integer constraint values
    """
    # Prevent infinite recursion
    if depth >= max_depth:
        return schema

    if not isinstance(schema, (dict, list)):
        return schema

    # Type mapping from uppercase to lowercase
    type_mapping: Final = {
        "BOOLEAN": "boolean",
        "STRING": "string",
        "ARRAY": "array",
        "OBJECT": "object",
        "NUMBER": "number",
        "INTEGER": "integer",
        "NULL": "null",
    }

    if isinstance(schema, list):
        return [normalize_json_schema_types(item, depth + 1, max_depth) for item in schema]

    if isinstance(schema, dict):
        normalized_schema: Final[dict[str, object]] = {}

        for key, value in schema.items():
            if key == "type" and isinstance(value, str) and value in type_mapping:
                normalized_schema[key] = type_mapping[value]
            elif key in _INT_SCHEMA_CONSTRAINT_KEYS and isinstance(value, str) and _INTEGER_STRING.fullmatch(value):
                normalized_schema[key] = int(value)
            elif key == "properties" and isinstance(value, dict):
                # Recursively normalize properties
                normalized_schema[key] = {
                    prop_key: normalize_json_schema_types(prop_value, depth + 1, max_depth)
                    for prop_key, prop_value in value.items()
                }
            elif key == "items" and isinstance(value, (dict, list)):
                # Recursively normalize array items
                normalized_schema[key] = normalize_json_schema_types(value, depth + 1, max_depth)
            elif isinstance(value, (dict, list)):
                # Recursively normalize any nested dict or list
                normalized_schema[key] = normalize_json_schema_types(value, depth + 1, max_depth)
            else:
                normalized_schema[key] = value

        return normalized_schema

    return schema


def normalize_tool_schema(tool: Mapping[str, object]) -> Mapping[str, object]:
    """
    Normalize a tool's parameter schema to use standard JSON Schema lowercase types.

    Args:
        tool: The tool definition containing function parameters

    Returns:
        The tool with normalized schema types
    """
    if not isinstance(tool, dict):
        return tool

    normalized_tool: Final = tool.copy()

    # Normalize function parameters if present
    if "function" not in tool:
        return normalized_tool
    function: Final = tool["function"]
    if is_str_keyed_dict(function):
        normalized_function: Final = function.copy()
        normalized_tool["function"] = normalized_function
        if "parameters" in function:
            normalized_function["parameters"] = normalize_json_schema_types(function["parameters"])

    return normalized_tool


def validate_schema(schema: Mapping[str, object], response: str):
    """
    Validate if the returned json response follows the schema.

    Params:
    - schema - dict: JSON schema
    - response - str: Received json response as string.
    """
    from jsonschema import ValidationError, validate

    from litellm import JSONSchemaValidationError

    try:
        response_dict: Final = _DECODED_RESPONSE.validate_python(json.loads(response))
    except json.JSONDecodeError:
        raise JSONSchemaValidationError(model="", llm_provider="", raw_response=response, schema=json.dumps(schema))

    try:
        validate(response_dict, schema=schema)
    except ValidationError:
        raise JSONSchemaValidationError(model="", llm_provider="", raw_response=response, schema=json.dumps(schema))
