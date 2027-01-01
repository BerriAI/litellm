import json
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_strict_tools import (
    azure_responses_billed_tool,
    perplexity_responses_billed_tool,
)


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "web_search"},
        {"type": "file_search", "vector_store_ids": ["vs_1"]},
        {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com"},
    ],
)
def test_a_hosted_tool_is_counted_as_sent(tool: dict[str, object]) -> None:
    billed: Final = azure_responses_billed_tool(tool)

    assert billed == tool


_WEATHER_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
_NORMALIZED_WEATHER_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_CLOSED_WEATHER_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "additionalProperties": False,
}


def _perplexity_parameters(parameters: Mapping[str, object], **strict: bool) -> str:
    billed: Final = perplexity_responses_billed_tool(
        {"type": "function", "name": "f", "parameters": parameters, **strict}
    )
    return json.dumps(billed["parameters"])


# Measured on 2026-12-25 against POST /v1/responses bills through Perplexity xai/grok-4.3, which bills a function tool's
# schema with every property required and every object closed unless strict is false, when it only closes objects
@pytest.mark.parametrize(
    ("strict", "billed_schema"),
    [
        ({}, _NORMALIZED_WEATHER_SCHEMA),
        ({"strict": True}, _NORMALIZED_WEATHER_SCHEMA),
        ({"strict": None}, _NORMALIZED_WEATHER_SCHEMA),
        ({"strict": False}, _CLOSED_WEATHER_SCHEMA),
    ],
)
def test_perplexity_bills_the_schema_its_strict_setting_enforces_without_the_strict_key(
    strict: Mapping[str, object], billed_schema: Mapping[str, object]
) -> None:
    sent: Final = {"type": "function", "name": "get_weather", "parameters": _WEATHER_SCHEMA, **strict}

    billed: Final = perplexity_responses_billed_tool(sent)

    assert json.dumps(billed) == json.dumps({"type": "function", "name": "get_weather", "parameters": billed_schema})


# Measured on 2026-12-30: Perplexity bills a schema with an unreferenced $defs the same as without it (309 and 309)
def test_perplexity_requires_every_property_and_closes_every_object_its_schema_reaches() -> None:
    sent: Final = {
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {"type": "string"},
            "options": {"type": "object", "properties": {"force": {"type": "boolean"}}},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["old"],
                    "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                },
            },
            "target": {"anyOf": [{"type": "object", "properties": {"line": {"type": "integer"}}}, {"type": "null"}]},
            "mode": {"oneOf": [{"type": "object", "properties": {}}]},
            "meta": {"allOf": [{"type": "object"}]},
        },
        "$defs": {"kept": {"type": "object", "properties": {"x": {"type": "string"}}}},
    }

    assert _perplexity_parameters(sent) == json.dumps(
        {
            "type": "object",
            "required": ["path", "options", "edits", "target", "mode", "meta"],
            "properties": {
                "path": {"type": "string"},
                "options": {
                    "type": "object",
                    "properties": {"force": {"type": "boolean"}},
                    "required": ["force"],
                    "additionalProperties": False,
                },
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["old", "new"],
                        "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
                "target": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"line": {"type": "integer"}},
                            "required": ["line"],
                            "additionalProperties": False,
                        },
                        {"type": "null"},
                    ]
                },
                "mode": {
                    "oneOf": [{"type": "object", "properties": {}, "required": [], "additionalProperties": False}]
                },
                "meta": {"allOf": [{"type": "object", "additionalProperties": False}]},
            },
            "additionalProperties": False,
        }
    )


def test_a_false_strict_on_perplexity_closes_every_object_without_touching_required() -> None:
    sent: Final = {
        "type": "object",
        "properties": {
            "options": {"type": "object", "properties": {"force": {"type": "boolean"}}},
            "labels": {"type": "object", "additionalProperties": {"type": "string"}},
            "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}}}},
        },
        "required": ["options"],
    }

    assert _perplexity_parameters(sent, strict=False) == json.dumps(
        {
            "type": "object",
            "properties": {
                "options": {
                    "type": "object",
                    "properties": {"force": {"type": "boolean"}},
                    "additionalProperties": False,
                },
                "labels": {"type": "object", "additionalProperties": {"type": "string"}},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"old": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["options"],
            "additionalProperties": False,
        }
    )


# Measured on 2026-12-30: an object whose additionalProperties is a $ref to a five-property schema billed 316 sent as
# is, 316 with additionalProperties false, and 316 with it left out, while Azure bills an open object as sent
@pytest.mark.parametrize("open_value", [True, {"type": "string"}])
def test_perplexity_closes_and_requires_every_property_of_an_object_left_open_where_azure_bills_it_as_sent(
    open_value: object,
) -> None:
    sent: Final = {
        "type": "object",
        "properties": {
            "tags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"k": {"type": "string"}},
                    "additionalProperties": open_value,
                },
            }
        },
    }

    assert azure_responses_billed_tool({"type": "function", "name": "f", "parameters": sent})["parameters"] == sent
    assert _perplexity_parameters(sent) == json.dumps(
        {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"k": {"type": "string"}},
                        "additionalProperties": False,
                        "required": ["k"],
                    },
                }
            },
            "required": ["tags"],
            "additionalProperties": False,
        }
    )


@pytest.mark.parametrize("strict", [{}, {"strict": True}, {"strict": False}])
def test_perplexity_counts_a_function_without_parameters_as_sent(strict: Mapping[str, object]) -> None:
    billed: Final = perplexity_responses_billed_tool(
        {"type": "function", "name": "ping", "description": "Check the service", **strict}
    )

    assert billed == {"type": "function", "name": "ping", "description": "Check the service"}


def test_perplexity_renders_each_function_tool_in_the_format_it_was_sent_and_passes_other_tools_through() -> None:
    hosted: Final = ({"type": "web_search"}, {"type": "web_search_20250305", "name": "web_search"})
    sent: Final = (
        {"type": "function", "function": {"name": "a", "parameters": _WEATHER_SCHEMA, "strict": True}},
        {"type": "function", "name": "b", "parameters": _WEATHER_SCHEMA, "strict": True},
        {"name": "c", "input_schema": _WEATHER_SCHEMA, "strict": True},
        *hosted,
    )

    billed: Final = tuple(map(perplexity_responses_billed_tool, sent))

    assert json.dumps(billed[:3]) == json.dumps(
        (
            {"type": "function", "function": {"name": "a", "parameters": _NORMALIZED_WEATHER_SCHEMA}},
            {"type": "function", "name": "b", "parameters": _NORMALIZED_WEATHER_SCHEMA},
            {"name": "c", "input_schema": _NORMALIZED_WEATHER_SCHEMA},
        )
    )
    assert billed[3] is hosted[0]
    assert billed[4] is hosted[1]


@pytest.mark.parametrize(
    ("strict", "billed_schema"),
    [
        ({}, _NORMALIZED_WEATHER_SCHEMA),
        ({"strict": None}, _CLOSED_WEATHER_SCHEMA),
        ({"strict": 0}, _CLOSED_WEATHER_SCHEMA),
        ({"strict": 1}, _NORMALIZED_WEATHER_SCHEMA),
    ],
)
def test_an_anthropic_tool_reaches_perplexity_with_its_strict_coerced_to_a_bool(
    strict: Mapping[str, object], billed_schema: Mapping[str, object]
) -> None:
    billed: Final = perplexity_responses_billed_tool({"name": "get_weather", "input_schema": _WEATHER_SCHEMA, **strict})

    assert json.dumps(billed) == json.dumps({"name": "get_weather", "input_schema": billed_schema})


_ADDRESS_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}}}


# Measured on 2026-12-30 against POST /v1/responses bills through Perplexity xai/grok-4.3: a tool whose two properties
# $ref one $defs entry billed 457, the same as the tool with both written out
@pytest.mark.parametrize("definitions_key", ["$defs", "definitions"])
def test_perplexity_bills_a_referenced_definition_as_if_it_were_written_out(definitions_key: str) -> None:
    ref: Final = {"$ref": f"#/{definitions_key}/Address"}
    referenced: Final = {
        "type": "object",
        "properties": {"ship_to": ref, "bill_to": ref},
        definitions_key: {"Address": _ADDRESS_SCHEMA},
    }
    written_out: Final = {"type": "object", "properties": {"ship_to": _ADDRESS_SCHEMA, "bill_to": _ADDRESS_SCHEMA}}

    assert _perplexity_parameters(referenced) == _perplexity_parameters(written_out)


# Measured on 2026-12-30: a category tree whose Node $refs itself billed 494, which the count matches within 1% with
# the Node written out twice along the path and the $defs kept for the reference left at the bottom
def test_perplexity_writes_a_recursive_definition_out_twice_and_keeps_the_definition_for_the_reference_left() -> None:
    node_ref: Final = {"$ref": "#/$defs/Node"}
    sent: Final = {
        "type": "object",
        "properties": {"root": node_ref},
        "$defs": {"Node": {"type": "object", "properties": {"children": {"type": "array", "items": node_ref}}}},
    }

    billed: Final = json.loads(_perplexity_parameters(sent))

    second: Final = billed["properties"]["root"]["properties"]["children"]["items"]
    assert second["properties"]["children"]["items"] == node_ref
    assert billed["$defs"]["Node"]["additionalProperties"] is False


def test_perplexity_keeps_references_whose_written_out_schema_would_explode() -> None:
    levels: Final = 20
    definitions: Final = {
        f"D{level}": {"type": "object", "properties": {side: {"$ref": f"#/$defs/D{level + 1}"} for side in "ab"}}
        for level in range(levels)
    }
    sent: Final = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/D0"}},
        "$defs": {**definitions, f"D{levels}": {"type": "string"}},
    }

    billed: Final = _perplexity_parameters(sent)

    assert len(billed) < 4 * len(json.dumps(sent))
    assert json.loads(billed)["properties"]["x"] == {"$ref": "#/$defs/D0"}


_LARGE_DEFINITION: Final = {"type": "object", "properties": {"note": {"type": "string", "description": "d" * 40_000}}}


@pytest.mark.parametrize(("references", "written_out"), [(2, True), (10, False)])
def test_perplexity_writes_out_a_large_shared_definition_only_while_the_written_out_schema_stays_small(
    references: int, written_out: bool
) -> None:
    sent: Final = {
        "type": "object",
        "properties": {f"copy_{index}": {"$ref": "#/$defs/Large"} for index in range(references)},
        "$defs": {"Large": _LARGE_DEFINITION},
    }

    billed: Final = json.loads(_perplexity_parameters(sent))

    assert ("$defs" not in billed) is written_out
    assert len(json.dumps(billed)) < (references + 2) * len(json.dumps(_LARGE_DEFINITION))
    assert (billed["properties"]["copy_0"] == {"$ref": "#/$defs/Large"}) is not written_out


# Measured on 2026-12-30: with strict false Perplexity billed the $ref under additionalProperties written out (446)
@pytest.mark.parametrize(("strict", "written_out"), [({}, False), ({"strict": False}, True)])
def test_perplexity_writes_out_a_reference_under_additional_properties_only_where_it_keeps_them(
    strict: Mapping[str, bool], written_out: bool
) -> None:
    sent: Final = {
        "type": "object",
        "properties": {"items": {"type": "object", "additionalProperties": {"$ref": "#/$defs/Meta"}}},
        "$defs": {"Meta": _ADDRESS_SCHEMA},
    }

    billed: Final = json.loads(_perplexity_parameters(sent, **strict))
    extras: Final = billed["properties"]["items"]["additionalProperties"]

    assert "$defs" not in billed
    assert (extras is not False and extras["properties"] == _ADDRESS_SCHEMA["properties"]) is written_out


# Measured on 2026-12-30: a Pydantic-style schema billed 427 with its title keywords and 427 without them
def test_perplexity_leaves_out_title_keywords_and_keeps_a_property_named_title() -> None:
    sent: Final = {
        "title": "Book",
        "type": "object",
        "properties": {"title": {"title": "Title", "type": "string"}},
    }

    billed: Final = json.loads(_perplexity_parameters(sent))

    assert "title" not in billed
    assert billed["properties"] == {"title": {"type": "string"}}


@pytest.mark.parametrize("recursive", [True, False])
def test_perplexity_writes_out_a_root_reference_and_keeps_the_definitions_only_a_recursive_one_still_needs(
    recursive: bool,
) -> None:
    child: Final = {"$ref": "#/$defs/Node"} if recursive else {"type": "string"}
    sent: Final = {
        "$ref": "#/$defs/Node",
        "$defs": {"Node": {"type": "object", "properties": {"children": {"type": "array", "items": child}}}},
    }

    billed: Final = json.loads(_perplexity_parameters(sent))

    assert "$ref" not in billed
    assert billed["properties"]["children"]["type"] == "array"
    assert ("$defs" in billed) is recursive


def test_perplexity_keeps_properties_named_like_definition_keys() -> None:
    sent: Final = {"type": "object", "properties": {"$defs": {"type": "string"}, "definitions": {"type": "string"}}}

    assert json.loads(_perplexity_parameters(sent))["required"] == ["$defs", "definitions"]


_NULLABLE_FILTER_SCHEMA: Final = {
    "type": "object",
    "properties": {"filter": {"type": ["object", "null"], "properties": {"status": {"type": "string"}}}},
}


# Measured on 2026-12-30 against POST /v1/responses bills: Perplexity bills an object typed ["object", "null"] the way
# it bills the same object under anyOf with null, closed with every property required, while Azure grok-4-1 bills a
# schema holding one as sent (188 with strict unset and with strict false) and still rewrites ["string", "null"]
def test_perplexity_closes_an_object_typed_with_null_and_requires_its_properties() -> None:
    nullable: Final = json.loads(_perplexity_parameters(_NULLABLE_FILTER_SCHEMA))["properties"]["filter"]

    assert (nullable["required"], nullable["additionalProperties"]) == (["status"], False)


def test_azure_bills_a_schema_with_an_object_typed_with_null_as_sent_and_rewrites_a_nullable_string() -> None:
    nullable_object: Final = {"type": "function", "name": "f", "parameters": _NULLABLE_FILTER_SCHEMA}
    nullable_string: Final = {
        "type": "function",
        "name": "f",
        "parameters": {"type": "object", "properties": {"note": {"type": ["string", "null"]}}},
    }

    assert azure_responses_billed_tool(nullable_object) == nullable_object
    assert azure_responses_billed_tool(nullable_string)["parameters"]["required"] == ["note"]
