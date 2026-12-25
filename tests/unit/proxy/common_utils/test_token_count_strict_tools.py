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
            "$defs": {"kept": {"type": "object", "properties": {"x": {"type": "string"}}}},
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


@pytest.mark.parametrize("open_value", [True, {"type": "string"}])
def test_perplexity_requires_every_property_of_an_object_left_open_where_azure_bills_it_as_sent(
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
                        "additionalProperties": open_value,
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
