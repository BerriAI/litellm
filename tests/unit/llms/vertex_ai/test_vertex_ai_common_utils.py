import copy
import json
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from enum import Enum
from functools import reduce
from operator import getitem
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm import anthropic_beta_headers_manager
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler
from litellm.llms.vertex_ai.common_utils import (
    MAX_ANYOF_MERGE_GROWTH_BYTES,
    GeminiRowFlag,
    VertexAITokenCounter,
    _fix_enum_types,
    build_json_schema,
    build_vertex_schema,
    convert_anyof_null_to_nullable,
    convert_vertex_datetime_to_openai_datetime,
    gemini_row_flag,
    get_vertex_location_from_url,
    get_vertex_project_id_from_url,
    enums_fit,
    get_vertex_url,
    has_const,
    needs_parameters_json_schema,
    parameters_json_schema_for,
    pop_vertex_request_labels,
    set_schema_property_ordering,
    supports_response_json_schema,
    validate_vertex_location,
    vertex_request_labels_from_litellm_params,
    with_forced_bare_root_unions_on_parameters,
)
from litellm.llms.vertex_ai.count_tokens import handler as vertex_count_tokens_handler
from litellm.llms.vertex_ai.json_schema_branch_copies import (
    _GEMINI_MAX_JSON_SCHEMA_DEPTH,
    _JSON_SCHEMA_HOIST_BUDGET,
    _JSON_SCHEMA_READ_BUDGET,
    _JSON_SCHEMA_SEARCH_BUDGET,
    _MAX_JSON_SCHEMA_HOISTS_PER_PATH,
)
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig
from litellm.types.utils import CountContextManagement, TokenCountMessagesFormat, TokenCountResponse


@pytest.mark.asyncio
@pytest.mark.parametrize("messages_format", ("openai", "anthropic"))
async def test_vertex_gemini_rejects_non_text_system_blocks_before_request(
    messages_format: TokenCountMessagesFormat,
) -> None:
    result: Final = await VertexAITokenCounter().count_tokens(
        model_to_use="gemini-4-argon",
        messages=[{"role": "user", "content": "Count this"}],
        contents=None,
        request_model="vertex_ai/gemini-4-argon",
        system=[{"type": "image", "source": {"type": "base64", "data": "AAAA"}}],
        messages_format=messages_format,
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert "text blocks" in (result.error_message or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    (
        "zai-org/glm-5.2-maas",
        "deepseek-ai/deepseek-v3.2-maas",
        "qwen/qwen3-coder-480b-a35b-instruct-maas",
        "mistral-medium-3",
        "codestral-2501",
        "openai/gpt-oss-120b-maas",
        "google/gemma-4-26b-a4b-it-maas",
        "meta/muse-spark-1.3",
    ),
)
async def test_vertex_partner_model_without_an_inference_matching_count_answers_400_naming_the_model(
    model: str,
) -> None:
    result: Final = await VertexAITokenCounter().count_tokens(
        model_to_use=model,
        messages=[{"role": "user", "content": "Count this"}],
        contents=None,
        deployment={"litellm_params": {"vertex_project": "test-project", "vertex_location": "global"}},
        request_model=f"vertex_ai/{model}",
        messages_format="anthropic",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert result.error_message == f"LiteLLM does not support counting tokens for Vertex AI model {model}."


class _VertexCountTokensPeer:
    def __init__(self, status_code: int) -> None:
        self.status_code: Final = status_code
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if self.status_code == 200:
            return httpx.Response(200, json={"totalTokens": 37}, request=request)
        return httpx.Response(
            self.status_code,
            json={
                "error": {"code": self.status_code, "message": "Invalid function name", "status": "INVALID_ARGUMENT"}
            },
            request=request,
        )


@contextmanager
def _vertex_count_tokens_peer(status_code: int) -> Iterator[_VertexCountTokensPeer]:
    peer: Final = _VertexCountTokensPeer(status_code)
    with (
        patch.object(
            gemini_count_tokens_handler,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
        ),
        patch.object(
            vertex_count_tokens_handler.VertexAITokenCounter,
            "_ensure_access_token_async",
            new=AsyncMock(return_value=("fake-token", "test-project")),
        ),
    ):
        yield peer


_VERTEX_DEPLOYMENT: Final = {"litellm_params": {"vertex_project": "test-project", "vertex_location": "us-central1"}}
_JSON_BODY: Final = TypeAdapter(dict[str, JsonValue])


@pytest.mark.asyncio
async def test_vertex_gemini_count_answers_with_the_status_google_rejected_it_with() -> None:
    with _vertex_count_tokens_peer(400) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment=_VERTEX_DEPLOYMENT,
            request_model="vertex_ai/gemini-2.5-flash",
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert "Invalid function name" in (result.error_message or "")
    assert len(peer.requests) == 1


@pytest.mark.asyncio
async def test_vertex_gemini_count_rejects_an_image_url_it_refuses_to_fetch_without_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/image.png"}}],
                }
            ],
            contents=None,
            deployment=_VERTEX_DEPLOYMENT,
            request_model="vertex_ai/gemini-2.5-flash",
            messages_format="anthropic",
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert "http://127.0.0.1:9/image.png" in (result.error_message or "")
    assert peer.requests == ()


def _weather_tool_result_messages(text: JsonValue) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [{"type": "text", "text": text}, {"type": "text", "text": "partly cloudy"}],
                }
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5))
async def test_vertex_gemini_count_rejects_a_non_string_tool_result_text_without_request(text: JsonValue) -> None:
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=_weather_tool_result_messages(text),
            contents=None,
            deployment=_VERTEX_DEPLOYMENT,
            request_model="vertex_ai/gemini-2.5-flash",
            messages_format="anthropic",
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert result.error_message == "tool_result toolu_01 content.0.text: Input should be a valid string"
    assert peer.requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5))
async def test_vertex_gemini_count_rejects_a_non_string_user_text_without_request(text: JsonValue) -> None:
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": text}]}],
            contents=None,
            deployment=_VERTEX_DEPLOYMENT,
            request_model="vertex_ai/gemini-2.5-flash",
            messages_format="anthropic",
        )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert result.error_message == "messages.0.content.1.text: Input should be a valid string"
    assert peer.requests == ()


@pytest.mark.asyncio
async def test_vertex_gemini_count_leaves_out_a_numeric_tool_result_text_when_the_deployment_drops_params() -> None:
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=_weather_tool_result_messages(5),
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                    "drop_params": True,
                }
            },
            request_model="vertex_ai/gemini-2.5-flash",
            messages_format="anthropic",
        )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 37
    assert _JSON_BODY.validate_json(peer.requests[0].content)["contents"] == [
        {"role": "user", "parts": [{"text": "What is the weather in Paris?"}]},
        {"role": "model", "parts": [{"function_call": {"name": "get_weather", "args": {"city": "Paris"}}}]},
        {
            "role": "user",
            "parts": [{"function_response": {"name": "get_weather", "response": {"content": "partly cloudy"}}}],
        },
    ]


_TOOL_OUTPUT: Final = "line of a long file that the agent read earlier. " * 180


def _tool_round(index: int) -> tuple[dict[str, object], ...]:
    return (
        {"role": "user", "content": f"Read file {index}."},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": f"toolu_{index}", "name": "read_file", "input": {"path": f"{index}"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": _TOOL_OUTPUT}],
        },
    )


@pytest.mark.asyncio
async def test_vertex_gemini_count_applies_the_context_edits_inference_applies() -> None:
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[*_tool_round(0), *_tool_round(1), *_tool_round(2), {"role": "user", "content": "Summarize."}],
            contents=None,
            deployment={
                "litellm_params": {**_VERTEX_DEPLOYMENT["litellm_params"], "model": "vertex_ai/gemini-2.5-flash"}
            },
            request_model="vertex_ai/gemini-2.5-flash",
            tools=[
                {"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
            ],
            messages_format="anthropic",
            context_management=CountContextManagement(
                spec={
                    "edits": [
                        {
                            "type": "clear_tool_uses_20250919",
                            "trigger": {"type": "input_tokens", "value": 500},
                            "keep": {"type": "tool_uses", "value": 1},
                        }
                    ]
                },
                drop_invalid_edits=False,
            ),
        )

    assert result is not None
    assert result.total_tokens == 37
    assert len(peer.requests) == 1
    assert peer.requests[0].content.decode().count(_TOOL_OUTPUT) == 1


@pytest.mark.asyncio
async def test_vertex_gemini_count_sends_a_union_root_tool_as_parameters_since_vertex_counts_only_that_field() -> None:
    with _vertex_count_tokens_peer(200) as peer:
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Look up Atlas."}],
            contents=None,
            deployment=_VERTEX_DEPLOYMENT,
            request_model="vertex_ai/gemini-2.5-flash",
            tools=[
                {
                    "name": "lookup",
                    "input_schema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                        "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                    },
                }
            ],
            messages_format="anthropic",
        )

    assert result is not None
    assert result.total_tokens == 37
    sent_tools: Final = _JSON_BODY.validate_json(peer.requests[0].content)["tools"]
    assert isinstance(sent_tools, list) and isinstance(sent_tools[0], dict)
    declarations: Final = sent_tools[0]["functionDeclarations"]
    assert isinstance(declarations, list) and isinstance(declarations[0], dict)
    assert ("parameters" in declarations[0], "parametersJsonSchema" in declarations[0]) == (True, False)


@pytest.mark.parametrize("location", ["us", "eu", "us-central1", "europe-west1", "global"])
def test_validate_vertex_location_accepts_valid(location):
    assert validate_vertex_location(location) == location


@pytest.mark.parametrize(
    "location",
    ["attacker.example/", "evil.com#", "us.attacker.example", "us/../..", "US", "us_central1", "-us", "", None],
)
def test_validate_vertex_location_rejects_invalid(location):
    with pytest.raises(ValueError, match=r"vertex_location is required|Invalid vertex_location format"):
        validate_vertex_location(location)


@pytest.mark.asyncio
async def test_get_vertex_project_id_from_url():
    """Test _get_vertex_project_id_from_url with various URLs"""
    # Test with valid URL
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent"
    project_id = get_vertex_project_id_from_url(url)
    assert project_id == "test-project"

    # Test with invalid URL
    url = "https://invalid-url.com"
    project_id = get_vertex_project_id_from_url(url)
    assert project_id is None


@pytest.mark.asyncio
async def test_get_vertex_location_from_url():
    """Test _get_vertex_location_from_url with various URLs"""
    # Test with valid URL
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent"
    location = get_vertex_location_from_url(url)
    assert location == "us-central1"

    # Test with invalid URL
    url = "https://invalid-url.com"
    location = get_vertex_location_from_url(url)
    assert location is None


def test_basic_anyof_conversion():
    """Test basic conversion of anyOf with 'null'."""
    schema = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    }

    convert_anyof_null_to_nullable(schema)

    expected = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "string", "nullable": True}]}},
    }
    assert schema == expected


def test_nested_anyof_conversion():
    """Test nested conversion with 'anyOf' inside properties."""
    schema = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "inner": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "string"},
                            {"type": "null"},
                        ]
                    }
                },
            }
        },
    }

    convert_anyof_null_to_nullable(schema)

    expected = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "inner": {
                        "anyOf": [
                            {
                                "type": "array",
                                "items": {"type": "string"},
                                "nullable": True,
                            },
                            {"type": "string", "nullable": True},
                        ]
                    }
                },
            }
        },
    }
    assert schema == expected


def test_anyof_conversion_with_multiple_null_branches():
    """Adjacent null branches must all be removed."""
    schema: Final = {
        "type": "object",
        "properties": {
            "example": {
                "anyOf": [
                    {"type": "null"},
                    {"type": "null"},
                    {"type": "string"},
                ]
            }
        },
    }

    convert_anyof_null_to_nullable(schema)

    expected: Final = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "string", "nullable": True}]}},
    }
    assert schema == expected


def test_anyof_conversion_with_null_before_empty_object():
    """An empty-object branch following a null branch still gets a type."""
    schema: Final = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "null"}, {}]}},
    }

    convert_anyof_null_to_nullable(schema)

    expected: Final = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "object", "nullable": True}]}},
    }
    assert schema == expected


@pytest.mark.parametrize("null_count", [1, 2, 4])
def test_anyof_conversion_with_only_null_branches_keeps_one_nullable_null(null_count: int):
    """Vertex accepts a NULL type, so a null-only union is forwarded as one nullable null branch."""
    schema: Final = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "null"} for _ in range(null_count)]}},
    }

    convert_anyof_null_to_nullable(schema)

    expected: Final = {
        "type": "object",
        "properties": {"example": {"anyOf": [{"type": "null", "nullable": True}]}},
    }
    assert schema == expected


def test_anyof_conversion_leaves_empty_anyof_for_the_provider_to_judge():
    """An empty union has no null branch to strip, so it is forwarded unchanged."""
    schema: Final = {"type": "object", "properties": {"example": {"anyOf": []}}}

    convert_anyof_null_to_nullable(schema)

    assert schema == {"type": "object", "properties": {"example": {"anyOf": []}}}


@pytest.mark.parametrize("malformed", ["string", {"type": "string"}], ids=["string", "object"])
def test_anyof_conversion_forwards_a_non_list_anyof_unchanged(malformed: JsonValue):
    """A malformed union is the provider's to judge, as it was before null branches were stripped in one pass."""
    schema: Final = {"type": "object", "properties": {"example": {"anyOf": copy.deepcopy(malformed)}}}

    convert_anyof_null_to_nullable(schema)

    assert schema == {"type": "object", "properties": {"example": {"anyOf": malformed}}}


@pytest.mark.parametrize(
    ("branches", "expected"),
    [
        ([{"type": "null"}, 5], [5]),
        ([True, {"type": "null"}], [True]),
        ([{"type": "null"}, 5, {"type": "string"}], [5, {"type": "string", "nullable": True}]),
    ],
    ids=["null-int", "true-null", "null-int-string"],
)
def test_anyof_conversion_forwards_a_non_object_branch_for_the_provider_to_judge(
    branches: list[JsonValue], expected: list[JsonValue]
):
    schema: Final = {"type": "object", "properties": {"example": {"anyOf": branches}}}

    convert_anyof_null_to_nullable(schema)

    assert schema == {"type": "object", "properties": {"example": {"anyOf": expected}}}


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ({"type": ["integer", "null"]}, {"anyOf": [{"type": "integer", "nullable": True}]}),
        (
            {
                "anyOf": [
                    {"type": "object", "properties": {"x": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}},
                    {"type": "null"},
                ]
            },
            {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"x": {"anyOf": [{"type": "integer", "nullable": True}]}},
                        "nullable": True,
                    }
                ]
            },
        ),
        (
            {"type": ["object", "null"], "properties": {"x": {"type": ["string", "null"]}}},
            {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"x": {"anyOf": [{"type": "string", "nullable": True}]}},
                        "nullable": True,
                    }
                ]
            },
        ),
        (
            {"type": "array", "items": {"type": ["number", "null"]}},
            {"type": "array", "items": {"anyOf": [{"type": "number", "nullable": True}]}},
        ),
    ],
    ids=["type-array", "null-inside-a-union-branch", "nullable-object-with-nullable-property", "nullable-items"],
)
def test_vertex_schema_folds_every_null_branch_into_nullable(field: JsonValue, expected: JsonValue):
    schema: Final = build_vertex_schema({"type": "object", "properties": {"value": field}})

    assert schema["properties"]["value"] == expected


def test_anyof_with_excessive_nesting():
    """Test conversion with excessive nesting > max levels +1 deep."""
    # generate a schema with excessive nesting
    schema = {"type": "object", "properties": {}}
    current = schema
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 1):
        current["properties"] = {
            "nested": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "properties": {},
            }
        }
        current = current["properties"]["nested"]

    # running the conversion will raise an error
    with pytest.raises(
        ValueError,
        match=f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting.",
    ):
        convert_anyof_null_to_nullable(schema)


@pytest.mark.asyncio
async def test_get_supports_system_message():
    """Test get_supports_system_message with different models"""
    from litellm.llms.vertex_ai.common_utils import get_supports_system_message

    # fine-tuned vertex gemini models will specifiy they are in the /gemini spec format
    result = get_supports_system_message(model="gemini/1234567890", custom_llm_provider="vertex_ai")
    assert result == True

    # non-fine-tuned vertex gemini models will not specifiy they are in the /gemini spec format
    result = get_supports_system_message(model="random-model-name", custom_llm_provider="vertex_ai")
    assert result == False


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-2.0-flash", True),
        ("gemini-1.5-pro", False),
        ("random-model-name", False),
        ("gemini-3-flash-preview", True),
        ("gemini-123-pro", True),
        ("vertex_ai/gemini-3.1-pro-preview", True),
        ("gemini-1.0-pro-vision", False),
        ("gemini-pro", False),
        ("gemini-pro-vision", False),
        ("gemini-flash-latest", False),
        ("gemini-unnumbered-name", True),
        ("gemini/gemini-unnumbered-name", True),
        ("gemini/1234567890", False),
    ],
)
def test_supports_response_json_schema(model: str, expected: bool):
    """Every Gemini name newer than 1.x takes responseJsonSchema, whether or not it carries a generation number"""

    assert supports_response_json_schema(model) == expected


_GEMINI_ROW_FLAGS: Final = (
    "gemini_supports_function_call_id",
    "gemini_supports_penalty_parameters",
    "gemini_uses_thinking_level",
    "gemini_supports_integer_enums",
    "gemini_requires_thought_signature",
    "gemini_uses_v1alpha_api",
    "gemini_supports_response_json_schema",
)


@pytest.mark.parametrize("key", _GEMINI_ROW_FLAGS)
@pytest.mark.parametrize("model", ["gemini-flash-custom", "gemini-3-custom"])
@pytest.mark.parametrize("row_value", [True, False])
def test_gemini_row_flag_wins_over_what_the_model_name_implies(
    monkeypatch: pytest.MonkeyPatch, key: GeminiRowFlag, model: str, row_value: bool
) -> None:
    from_name: Final = gemini_row_flag(model, key)
    monkeypatch.setitem(litellm.model_cost, f"gemini/{model}", {key: row_value})

    assert (gemini_row_flag(model, key), gemini_row_flag(f"{model}-unlisted", key)) == (row_value, from_name)


@pytest.mark.parametrize("key", _GEMINI_ROW_FLAGS)
@pytest.mark.parametrize("row_value", [True, False])
def test_gemini_row_flag_keeps_the_name_answer_for_an_alias_of_a_flagged_row(
    monkeypatch: pytest.MonkeyPatch, key: GeminiRowFlag, row_value: bool
) -> None:
    from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry

    target, alias = "gemini/gemini-3-custom", "gemini/custom-latest"
    from_name: Final = gemini_row_flag(alias, key)
    row: Final = AliasedCostEntry({key: row_value}, (target, alias))
    monkeypatch.setitem(litellm.model_cost, target, row)
    monkeypatch.setitem(litellm.model_cost, alias, row)

    assert (gemini_row_flag(target, key), gemini_row_flag(alias, key)) == (row_value, from_name)


@pytest.mark.parametrize("key", _GEMINI_ROW_FLAGS)
@pytest.mark.parametrize("row_value", [True, False])
def test_a_custom_row_seeded_from_a_flagged_row_takes_its_gemini_row_flags(
    monkeypatch: pytest.MonkeyPatch, key: GeminiRowFlag, row_value: bool
) -> None:
    base, custom = "gemini-2.5-flash", "vertex_ai/gemini-2.5-flash-001"
    monkeypatch.setitem(litellm.model_cost, base, {**litellm.model_cost[base], key: row_value})
    monkeypatch.setitem(litellm.model_cost, custom, {})
    del litellm.model_cost[custom]

    litellm.register_model({custom: {"input_cost_per_token": 1e-6}})

    assert (
        litellm.model_cost[custom].get(key),
        gemini_row_flag(custom, key, custom_llm_provider="vertex_ai"),
    ) == (row_value, row_value)


@pytest.mark.parametrize("row_value", [True, False])
def test_a_route_that_wraps_ai_studio_reads_the_ai_studio_row_flag(
    monkeypatch: pytest.MonkeyPatch, row_value: bool
) -> None:
    model, key = "gemini-custom-flash", "gemini_uses_thinking_level"
    monkeypatch.setitem(litellm.model_cost, f"gemini/{model}", {key: row_value})
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", {key: not row_value})

    assert (
        gemini_row_flag(model, key, custom_llm_provider="opencode_go"),
        gemini_row_flag(model, key, custom_llm_provider="gemini"),
        gemini_row_flag(model, key, custom_llm_provider="vertex_ai_beta"),
    ) == (row_value, row_value, not row_value)


@pytest.mark.parametrize("route", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    "uses_thinking_level, expected",
    [
        (True, {"thinkingLevel": "low", "includeThoughts": True}),
        (False, {"thinkingBudget": 1024, "includeThoughts": True}),
    ],
)
def test_reasoning_effort_is_sent_in_the_thinking_shape_the_called_provider_row_declares(
    monkeypatch: pytest.MonkeyPatch, route: str, uses_thinking_level: bool, expected: Mapping[str, object]
) -> None:
    from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    model: Final = "gemini-flash-custom" if uses_thinking_level else "gemini-3-custom"
    other_route: Final = "gemini" if route == "vertex_ai" else "vertex_ai"
    monkeypatch.setitem(litellm.model_cost, f"{route}/{model}", {"gemini_uses_thinking_level": uses_thinking_level})
    monkeypatch.setitem(
        litellm.model_cost, f"{other_route}/{model}", {"gemini_uses_thinking_level": not uses_thinking_level}
    )
    config: Final = VertexGeminiConfig() if route == "vertex_ai" else GoogleAIStudioGeminiConfig()

    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"}, optional_params={}, model=model, drop_params=False
    )

    assert optional_params["thinkingConfig"] == expected


def test_set_schema_property_ordering_with_excessive_nesting():
    """Test set_schema_property_ordering with excessive nesting > max levels +1 deep."""
    # generate a schema with excessive nesting
    schema = {"type": "object", "properties": {}}
    current = schema
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 1):
        current["properties"] = {"nested": {"type": "object", "properties": {}}}
        current = current["properties"]["nested"]

    # running the function will raise an error
    with pytest.raises(
        ValueError,
        match=f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting.",
    ):
        set_schema_property_ordering(schema)


def test_set_schema_property_ordering_skips_non_dict_property_values():
    """Non-dict property values must be skipped, not recursed into (they used to raise)."""
    schema = {
        "properties": {
            "a": "hello",
            "b": {"type": "string"},
            "c": ["x"],
            "d": "a string mentioning items",
        }
    }

    result = set_schema_property_ordering(schema)

    assert result["propertyOrdering"] == ["a", "b", "c", "d"]


def test_build_vertex_schema():
    """Test build_vertex_schema with a sample schema"""
    from litellm.llms.vertex_ai.common_utils import build_vertex_schema

    parameters = {
        "properties": {
            "state": {
                "properties": {
                    "messages": {"items": {}, "type": "array"},
                    "conversation_id": {"type": "string"},
                },
                "required": ["messages", "conversation_id"],
                "type": "object",
            },
            "config": {
                "description": "Configuration for a Runnable.",
                "properties": {
                    "tags": {"items": {"type": "string"}, "type": "array"},
                    "metadata": {"type": "object"},
                    "callbacks": {"anyOf": [{"items": {}, "type": "array"}, {}, {"type": "null"}]},
                    "run_name": {"type": "string"},
                    "max_concurrency": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "recursion_limit": {"type": "integer"},
                    "configurable": {"type": "object"},
                    "run_id": {
                        "anyOf": [
                            {"format": "uuid", "type": "string"},
                            {"type": "null"},
                        ]
                    },
                },
                "type": "object",
            },
            "kwargs": {"default": None, "type": "object"},
        },
        "required": ["state", "config"],
        "type": "object",
    }

    expected_output = {
        "properties": {
            "state": {
                "properties": {
                    "messages": {"items": {"type": "object"}, "type": "array"},
                    "conversation_id": {"type": "string"},
                },
                "required": ["messages", "conversation_id"],
                "type": "object",
            },
            "config": {
                "description": "Configuration for a Runnable.",
                "properties": {
                    "tags": {"items": {"type": "string"}, "type": "array"},
                    "metadata": {"type": "object"},
                    "callbacks": {
                        "anyOf": [
                            {
                                "type": "array",
                                "items": {"type": "object"},
                                "nullable": True,
                            },
                            {"type": "object", "nullable": True},
                        ]
                    },
                    "run_name": {"type": "string"},
                    "max_concurrency": {"anyOf": [{"type": "integer", "nullable": True}]},
                    "recursion_limit": {"type": "integer"},
                    "configurable": {"type": "object"},
                    "run_id": {"anyOf": [{"type": "string", "nullable": True}]},
                },
                "type": "object",
            },
            "kwargs": {"default": None, "type": "object"},
        },
        "required": ["state", "config"],
        "type": "object",
    }

    assert build_vertex_schema(parameters) == expected_output


def test_process_items_with_excessive_nesting():
    """Test process_items with excessive nesting > max levels +1 deep."""
    # generate a schema with excessive nesting
    from litellm.llms.vertex_ai.common_utils import process_items

    schema = {"type": "object", "properties": {}}
    current = schema
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 1):
        current["properties"] = {"nested": {"type": "object", "properties": {}}}
        current = current["properties"]["nested"]

    with pytest.raises(
        ValueError,
        match=f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting.",
    ):
        process_items(schema)


def test_process_items_basic():
    """Test basic functionality of process_items."""
    from litellm.llms.vertex_ai.common_utils import process_items

    # Test empty items
    schema = {"type": "array", "items": {}}
    process_items(schema)
    assert schema["items"] == {"type": "object"}

    # Test nested items
    schema = {"type": "array", "items": {"type": "array", "items": {}}}
    process_items(schema)
    assert schema["items"]["items"] == {"type": "object"}

    # Test items in properties
    schema = {
        "type": "object",
        "properties": {"nested": {"type": "array", "items": {}}},
    }
    process_items(schema)
    assert schema["properties"]["nested"]["items"] == {"type": "object"}

    # Vertex rejects array types missing `items` entirely (not just empty).
    # Synthesize {"type": "object"} so the request validates.
    schema = {"type": "array"}
    process_items(schema)
    assert schema["items"] == {"type": "object"}

    # Test array missing items inside anyOf branch
    schema = {
        "type": "object",
        "properties": {
            "callbacks": {
                "anyOf": [{"type": "array"}, {"type": "object"}],
            }
        },
    }
    process_items(schema)
    assert schema["properties"]["callbacks"]["anyOf"][0]["items"] == {"type": "object"}


def test_build_vertex_schema_array_branch_missing_items_in_anyof():
    """
    Regression: an `anyOf` branch with `{"type": "array"}` (no items) must
    end up with synthesized `items: {"type": "object"}` after the schema
    transform — Vertex returns INVALID_ARGUMENT otherwise.
    """
    from litellm.llms.vertex_ai.common_utils import build_vertex_schema

    parameters = {
        "properties": {
            "callbacks": {
                "anyOf": [
                    {"type": "array"},
                    {"type": "object"},
                    {"type": "null"},
                ]
            }
        },
        "type": "object",
    }

    result = build_vertex_schema(parameters)
    callbacks_anyof = result["properties"]["callbacks"]["anyOf"]
    array_branches = [b for b in callbacks_anyof if b.get("type") == "array"]
    assert array_branches, "expected an array branch to remain after transform"
    for branch in array_branches:
        assert branch.get("items") == {"type": "object"}, f"array branch must have items synthesized; got {branch}"


def test_vertex_ai_complex_response_schema():
    from copy import deepcopy

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    non_default_params = {
        "messages": [{"role": "user", "content": "Hello, world!"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "generic_schema",
                "schema": {
                    "$id": "https://example.com/schema",
                    "type": "object",
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "required": ["field1", "field2", "field3"],
                    "properties": {
                        "field3": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["subfield1", "subfield2"],
                                "properties": {
                                    "subfield1": {
                                        "type": "string",
                                        "description": "string field",
                                    },
                                    "subfield2": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "oneOf": [
                                                {
                                                    "title": "Type1",
                                                    "required": ["Type1"],
                                                },
                                                {
                                                    "title": "Type2",
                                                    "required": ["Type2"],
                                                },
                                                {
                                                    "title": "Type3",
                                                    "required": ["Type3"],
                                                },
                                            ],
                                            "properties": {
                                                "Type1": {
                                                    "type": "object",
                                                    "required": ["prop1", "prop2"],
                                                    "properties": {
                                                        "prop1": {
                                                            "type": "string",
                                                            "description": "string value",
                                                        },
                                                        "prop2": {
                                                            "type": "string",
                                                            "description": "string value",
                                                        },
                                                    },
                                                    "additionalProperties": False,
                                                },
                                                "Type3": {
                                                    "type": "object",
                                                    "required": ["prop1", "prop3"],
                                                    "properties": {
                                                        "prop1": {
                                                            "type": "string",
                                                            "description": "string value",
                                                        },
                                                        "prop3": {
                                                            "type": "array",
                                                            "items": {
                                                                "type": "object",
                                                                "required": [
                                                                    "item1",
                                                                    "item2",
                                                                ],
                                                                "properties": {
                                                                    "item1": {
                                                                        "type": "string",
                                                                        "description": "string value",
                                                                    },
                                                                    "item2": {
                                                                        "type": "boolean",
                                                                        "description": "boolean value",
                                                                    },
                                                                },
                                                                "additionalProperties": False,
                                                            },
                                                        },
                                                    },
                                                    "additionalProperties": False,
                                                },
                                                "Type2": {
                                                    "type": "object",
                                                    "required": ["prop1", "prop3"],
                                                    "properties": {
                                                        "prop1": {
                                                            "type": "string",
                                                            "description": "string value",
                                                        },
                                                        "prop3": {
                                                            "type": "array",
                                                            "items": {
                                                                "type": "object",
                                                                "required": [
                                                                    "item1",
                                                                    "item2",
                                                                ],
                                                                "properties": {
                                                                    "item1": {
                                                                        "type": "string",
                                                                        "description": "string value",
                                                                    },
                                                                    "item2": {
                                                                        "type": "boolean",
                                                                        "description": "boolean value",
                                                                    },
                                                                },
                                                                "additionalProperties": False,
                                                            },
                                                        },
                                                    },
                                                    "additionalProperties": False,
                                                },
                                            },
                                            "additionalProperties": False,
                                        },
                                    },
                                },
                                "additionalProperties": False,
                            },
                        },
                        "field1": {"type": "string", "description": "string field"},
                        "field2": {"type": "string", "description": "string field"},
                    },
                    "additionalProperties": False,
                },
                "strict": True,
                "description": "Generic schema for testing",
            },
        },
    }
    original_non_default_params = deepcopy(non_default_params)
    optional_params = {}

    v.apply_response_schema_transformation(
        value=non_default_params["response_format"],
        optional_params=optional_params,
        model="gemini-1.5-pro-preview-0409",
    )

    # Assertions for the transformed schema
    transformed_schema = optional_params["response_schema"]

    # Check top level structure
    assert transformed_schema["type"] == "object"
    assert "propertyOrdering" in transformed_schema
    assert transformed_schema["propertyOrdering"] == ["field3", "field1", "field2"]
    assert set(transformed_schema["required"]) == {"field1", "field2", "field3"}

    # Check field3 structure (array of objects)
    field3 = transformed_schema["properties"]["field3"]
    assert field3["type"] == "array"

    # Check field3 items structure
    field3_items = field3["items"]
    assert field3_items["type"] == "object"
    assert "propertyOrdering" in field3_items
    assert field3_items["propertyOrdering"] == ["subfield1", "subfield2"]
    assert set(field3_items["required"]) == {"subfield1", "subfield2"}

    # Check subfield2 structure (array of objects)
    subfield2 = field3_items["properties"]["subfield2"]
    assert subfield2["type"] == "array"

    subfield2_branches = subfield2["items"]["anyOf"]
    assert [branch["required"] for branch in subfield2_branches] == [["Type1"], ["Type2"], ["Type3"]]
    for branch in subfield2_branches:
        assert branch["type"] == "object"
        assert list(branch["properties"]) == ["Type1", "Type3", "Type2"]
        assert set(branch["properties"]["Type1"]["required"]) == {"prop1", "prop2"}
        assert set(branch["properties"]["Type2"]["required"]) == {"prop1", "prop3"}
        assert set(branch["properties"]["Type3"]["required"]) == {"prop1", "prop3"}
        assert set(branch["properties"]["Type3"]["properties"]["prop3"]["items"]["required"]) == {"item1", "item2"}

    # Verify additionalProperties were removed during transformation
    assert "additionalProperties" not in json.dumps(transformed_schema)


@pytest.mark.parametrize(
    "stream, expected_endpoint_suffix",
    [
        (True, "streamGenerateContent?alt=sse"),
        (False, "generateContent"),
    ],
)
def test_get_vertex_url_global_region(stream, expected_endpoint_suffix):
    """
    Test get_vertex_url when vertex_location is 'global' for chat mode.
    """
    mode = "chat"
    model = "gemini-1.5-pro-preview-0409"
    vertex_project = "test-g-project"
    vertex_location = "global"
    vertex_api_version = "v1"

    # Mock litellm.VertexGeminiConfig.get_model_for_vertex_ai_url to return model as is
    # as we are not testing that part here, just the URL construction
    with patch(
        "litellm.VertexGeminiConfig.get_model_for_vertex_ai_url",
        side_effect=lambda model: model,
    ):
        url, endpoint = get_vertex_url(
            mode=mode,
            model=model,
            stream=stream,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_api_version=vertex_api_version,
        )

    expected_url_base = f"https://aiplatform.googleapis.com/{vertex_api_version}/projects/{vertex_project}/locations/global/publishers/google/models/{model}"

    if stream:
        expected_endpoint = "streamGenerateContent"
        expected_url = f"{expected_url_base}:{expected_endpoint}?alt=sse"
    else:
        expected_endpoint = "generateContent"
        expected_url = f"{expected_url_base}:{expected_endpoint}"

    assert endpoint == expected_endpoint
    assert url == expected_url


@pytest.mark.parametrize(
    "model_cost_entry, vertex_region, expected_region",
    [
        # Model with supported_regions=["global"], no user region -> use "global"
        ({"supported_regions": ["global"]}, None, "global"),
        # Model with supported_regions=["global"], user passes unsupported region -> override to "global"
        ({"supported_regions": ["global"]}, "us-central1", "global"),
        # Model with supported_regions=["global"], user passes unsupported region -> override to "global"
        ({"supported_regions": ["global"]}, "europe-west1", "global"),
        # Model with supported_regions=["us-west2"], no user region -> use "us-west2"
        ({"supported_regions": ["us-west2"]}, None, "us-west2"),
        # Model with supported_regions=["us-west2", "us-central1"], user passes supported region -> respect it
        (
            {"supported_regions": ["us-west2", "us-central1"]},
            "us-central1",
            "us-central1",
        ),
        # Model with supported_regions=["us-west2", "us-central1"], user passes unsupported region -> override
        (
            {"supported_regions": ["us-west2", "us-central1"]},
            "europe-west1",
            "us-west2",
        ),
        # No model_cost entry, no user region -> default us-central1
        ({}, None, "us-central1"),
        # No model_cost entry, user specifies region -> use specified region
        ({}, "europe-west1", "europe-west1"),
        # No model_cost entry, user specifies region -> use specified region
        ({}, "us-east1", "us-east1"),
    ],
)
def test_get_vertex_region_global_only_model(model_cost_entry, vertex_region, expected_region):
    """Test get_vertex_region resolves region from model_cost supported_regions"""
    import litellm
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    vertex_base = VertexBase()

    with patch.dict(
        litellm.model_cost,
        {"vertex_ai/test-model": model_cost_entry},
        clear=False,
    ):
        result = vertex_base.get_vertex_region(vertex_region=vertex_region, model="test-model")

        assert result == expected_region


def test_vertex_filter_format_uri():
    import json

    from litellm.llms.vertex_ai.common_utils import filter_schema_fields

    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "format": "uri",
                "description": "The URL to fetch content from",
            },
            "prompt": {
                "type": "string",
                "description": "The prompt to run on the fetched content",
            },
        },
        "required": ["url", "prompt"],
        "$schema": "http://json-schema.org/draft-07/schema#",
    }
    valid_schema_fields = {
        "minLength",
        "nullable",
        "maxItems",
        "required",
        "default",
        "items",
        "propertyOrdering",
        "maximum",
        "properties",
        "anyOf",
        "description",
        "minProperties",
        "minimum",
        "minItems",
        "maxProperties",
        "title",
        "pattern",
        "example",
        "format",
        "enum",
        "maxLength",
        "type",
    }

    new_parameters = filter_schema_fields(
        schema_dict=parameters,
        valid_fields=valid_schema_fields,
    )

    assert "uri" not in json.dumps(new_parameters)


def test_convert_schema_types_type_array_conversion():
    """
    Test _convert_schema_types function handles type arrays and case conversion.

    This test verifies the fix for the issue where type arrays like ["string", "number"]
    would raise an exception in Vertex AI schema validation.

    Relevant issue: https://github.com/BerriAI/litellm/issues/14091
    """
    from litellm.llms.vertex_ai.common_utils import _convert_schema_types

    # Input: OpenAI-style schema with type array (the problematic case)
    input_schema = {
        "type": "object",
        "properties": {
            "studio": {
                "type": ["string", "number"],
                "description": "The studio ID or name",
            }
        },
        "required": ["studio"],
        "additionalProperties": False,
        "$schema": "http://json-schema.org/draft-07/schema#",
    }

    # Expected output: Vertex AI compatible schema with anyOf and uppercase types
    expected_output = {
        "type": "object",
        "properties": {
            "studio": {
                "anyOf": [{"type": "string"}, {"type": "number"}],
                "description": "The studio ID or name",
            }
        },
        "required": ["studio"],
        "additionalProperties": False,
        "$schema": "http://json-schema.org/draft-07/schema#",
    }

    converted, _ = _convert_schema_types(input_schema)

    assert converted == expected_output


def test_fix_enum_empty_strings():
    """
    Test _fix_enum_empty_strings function replaces empty strings with None in enum arrays.

    This test verifies the fix for the issue where Gemini rejects tool definitions
    with empty strings in enum values, causing API failures.

    Relevant issue: Gemini does not accept empty strings in enum values
    """
    from litellm.llms.vertex_ai.common_utils import _fix_enum_empty_strings

    # Input: Schema with empty string in enum (the problematic case)
    input_schema = {
        "type": "object",
        "properties": {
            "user_agent_type": {
                "enum": ["", "desktop", "mobile", "tablet"],
                "type": "string",
                "description": "Device type for user agent",
            }
        },
        "required": ["user_agent_type"],
    }

    # Expected output: Empty strings replaced with None
    expected_output = {
        "type": "object",
        "properties": {
            "user_agent_type": {
                "enum": [None, "desktop", "mobile", "tablet"],
                "type": "string",
                "description": "Device type for user agent",
            }
        },
        "required": ["user_agent_type"],
    }

    # Apply the transformation
    _fix_enum_empty_strings(input_schema)

    # Verify the transformation
    assert input_schema == expected_output

    # Verify specific transformations:
    # 1. Empty string replaced with None
    enum_values = input_schema["properties"]["user_agent_type"]["enum"]
    assert "" not in enum_values
    assert None in enum_values

    # 2. Other enum values preserved
    assert "desktop" in enum_values
    assert "mobile" in enum_values
    assert "tablet" in enum_values


def test_get_vertex_model_id_from_url():
    """Test get_vertex_model_id_from_url with various URLs"""
    from litellm.llms.vertex_ai.common_utils import get_vertex_model_id_from_url

    # Test with valid URL
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id == "gemini-pro"

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro?key=provider-secret#frag"
    assert get_vertex_model_id_from_url(url) == "gemini-pro"

    # Test with invalid URL
    url = "https://invalid-url.com"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id is None


def test_get_vertex_model_id_from_url_with_slashes():
    """Test get_vertex_model_id_from_url with model names containing slashes (e.g., gcp/google/gemini-2.5-flash)

    Regression test for NVIDIA issue: custom model names with slashes in passthrough URLs
    were being truncated (e.g., 'gcp/google/gemini-2.5-flash' -> 'gcp'), causing access_groups
    checks to fail.
    """
    from litellm.llms.vertex_ai.common_utils import get_vertex_model_id_from_url

    # Test with model name containing slashes: gcp/google/gemini-2.5-flash
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gcp/google/gemini-2.5-flash:generateContent"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id == "gcp/google/gemini-2.5-flash"

    # Test with model name containing slashes: gcp/google/gemini-3-flash-preview
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/google/models/gcp/google/gemini-3-flash-preview:streamGenerateContent"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id == "gcp/google/gemini-3-flash-preview"

    # Test with custom model path: custom/model
    url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/custom/model:generateContent"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id == "custom/model"

    # Test passthrough URL format (without host)
    url = "v1/projects/my-project/locations/us-central1/publishers/google/models/gcp/google/gemini-2.5-flash:generateContent"
    model_id = get_vertex_model_id_from_url(url)
    assert model_id == "gcp/google/gemini-2.5-flash"


def test_construct_target_url_with_version_prefix():
    """Test construct_target_url with version prefixes"""
    from litellm.llms.vertex_ai.common_utils import construct_target_url

    # Test with /v1/ prefix
    url = "/v1/publishers/google/models/gemini-pro:streamGenerateContent"
    vertex_project = "test-project"
    vertex_location = "us-central1"
    base_url = "https://us-central1-aiplatform.googleapis.com"

    target_url = construct_target_url(
        base_url=base_url,
        requested_route=url,
        vertex_project=vertex_project,
        vertex_location=vertex_location,
    )

    expected_url = "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent"
    assert str(target_url) == expected_url

    # Test with /v1beta1/ prefix
    url = "/v1beta1/publishers/google/models/gemini-pro:streamGenerateContent"

    target_url = construct_target_url(
        base_url=base_url,
        requested_route=url,
        vertex_project=vertex_project,
        vertex_location=vertex_location,
    )

    expected_url = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:streamGenerateContent"
    assert str(target_url) == expected_url


@pytest.mark.parametrize(
    ("requested_route", "expected_url"),
    [
        (
            "/projects/test-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
            "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
        ),
        (
            "/projects/test-project/locations/global/publishers/anthropic/models/count-tokens:rawPredict",
            "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/anthropic/models/count-tokens:rawPredict",
        ),
        (
            "/projects/other-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:rawPredict",
            "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6:rawPredict",
        ),
        (
            "/projects/test-project/locations/global/cachedContents",
            "https://aiplatform.googleapis.com/v1beta1/projects/test-project/locations/global/cachedContents",
        ),
        (
            "/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
            "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict",
        ),
        (
            "/v1beta1/projects/test-project/locations/global/cachedContents",
            "https://aiplatform.googleapis.com/v1beta1/projects/test-project/locations/global/cachedContents",
        ),
    ],
)
def test_construct_target_url_versionless_project_route_gets_api_version(
    requested_route: str, expected_url: str
) -> None:
    from litellm.llms.vertex_ai.common_utils import construct_target_url

    target_url = construct_target_url(
        base_url="https://aiplatform.googleapis.com",
        requested_route=requested_route,
        vertex_project="test-project",
        vertex_location="global",
    )

    assert str(target_url) == expected_url


def test_fix_enum_types():
    """
    Test _fix_enum_types keeps string enums, converts integer enums to the form
    Gemini accepts, and removes enums on other non-string types.

    Gemini rejects non-string enum values, causing API failures. Integer enums are
    sent as type INTEGER with string values.
    """
    from litellm.llms.vertex_ai.common_utils import _fix_enum_types

    # Input: Schema with enum on non-string type (the problematic case)
    input_schema = {
        "type": "object",
        "properties": {
            "truncateMode": {
                "enum": ["auto", "none", "start", "end"],
                "type": "string",  # This should keep the enum
                "description": "How to truncate content",
            },
            "maxLength": {
                "enum": [100, 200, 500],
                "type": "integer",
                "description": "Maximum length",
            },
            "enabled": {
                "enum": [True, False],  # This should be removed
                "type": "boolean",
                "description": "Whether feature is enabled",
            },
            "nested": {
                "type": "object",
                "properties": {
                    "innerEnum": {
                        "enum": ["a", "b", "c"],  # This should be kept
                        "type": "string",
                    },
                    "innerNonStringEnum": {
                        "enum": [1, 2, 3],
                        "type": "integer",
                    },
                },
            },
            "anyOfField": {
                "anyOf": [
                    {
                        "type": "string",
                        "enum": ["option1", "option2"],
                    },  # This should be kept
                    {"type": "integer", "enum": [1, 2, 3]},
                ]
            },
        },
    }

    # Expected output: string enums kept, integer enums converted, others removed
    expected_output = {
        "type": "object",
        "properties": {
            "truncateMode": {
                "enum": ["auto", "none", "start", "end"],  # Kept - string type
                "type": "string",
                "description": "How to truncate content",
            },
            "maxLength": {
                "enum": ["100", "200", "500"],
                "type": "integer",
                "description": "Maximum length",
            },
            "enabled": {  # enum removed
                "type": "boolean",
                "description": "Whether feature is enabled",
            },
            "nested": {
                "type": "object",
                "properties": {
                    "innerEnum": {
                        "enum": ["a", "b", "c"],  # Kept - string type
                        "type": "string",
                    },
                    "innerNonStringEnum": {
                        "enum": ["1", "2", "3"],
                        "type": "integer",
                    },
                },
            },
            "anyOfField": {
                "anyOf": [
                    {
                        "type": "string",
                        "enum": ["option1", "option2"],
                    },  # Kept - has string type
                    {"type": "integer", "enum": ["1", "2", "3"]},
                ]
            },
        },
    }

    # Apply the transformation
    _fix_enum_types(input_schema, send_integer_enums=True)

    # Verify the transformation
    assert input_schema == expected_output

    # Verify specific transformations:
    # 1. String enums are preserved
    assert "enum" in input_schema["properties"]["truncateMode"]
    assert input_schema["properties"]["truncateMode"]["enum"] == [
        "auto",
        "none",
        "start",
        "end",
    ]

    assert "enum" in input_schema["properties"]["nested"]["properties"]["innerEnum"]
    assert input_schema["properties"]["nested"]["properties"]["innerEnum"]["enum"] == [
        "a",
        "b",
        "c",
    ]

    # 2. Integer enums are converted, other non-string enums are removed
    assert input_schema["properties"]["maxLength"]["enum"] == ["100", "200", "500"]
    assert "enum" not in input_schema["properties"]["enabled"]
    assert input_schema["properties"]["nested"]["properties"]["innerNonStringEnum"]["enum"] == ["1", "2", "3"]

    # 3. anyOf keeps the string enum and converts the integer one
    assert "enum" in input_schema["properties"]["anyOfField"]["anyOf"][0]
    assert input_schema["properties"]["anyOfField"]["anyOf"][1]["enum"] == ["1", "2", "3"]

    # 4. Other properties preserved
    assert input_schema["properties"]["maxLength"]["type"] == "integer"
    assert input_schema["properties"]["enabled"]["type"] == "boolean"


@pytest.mark.parametrize(
    ("owner", "expected_owner"),
    [
        ({"enum": ["alice", "bob"]}, {"enum": ["alice", "bob"], "type": "string"}),
        (
            {"description": "Who owns it", "enum": ["alice", "bob"]},
            {"description": "Who owns it", "enum": ["alice", "bob"], "type": "string"},
        ),
        (
            {"type": "array", "items": {"enum": ["alice", "bob"]}},
            {"type": "array", "items": {"enum": ["alice", "bob"], "type": "string"}},
        ),
        (
            {"anyOf": [{"enum": ["alice", "bob"]}, {"type": "number"}]},
            {"anyOf": [{"enum": ["alice", "bob"], "type": "string"}, {"type": "number"}]},
        ),
        ({"enum": ["alice", ""]}, {"enum": ["alice", None], "type": "string"}),
        ({"enum": ["alice"], "properties": {}}, {"type": "object"}),
        (
            {"enum": ["alice"], "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}}},
        ),
        ({"enum": [1, 2]}, {"type": "object"}),
        ({"enum": ["alice", 1]}, {"type": "object"}),
        ({"enum": ["alice", None]}, {"enum": ["alice", None], "type": "string"}),
        ({"enum": [None]}, {"type": "object"}),
        ({"enum": []}, {"type": "object"}),
    ],
    ids=[
        "string-enum",
        "string-enum-with-description",
        "string-enum-in-array-items",
        "string-enum-on-an-any-of-branch",
        "string-enum-with-an-empty-string",
        "string-enum-beside-empty-properties-stays-an-object",
        "string-enum-beside-properties-stays-an-object",
        "integer-enum-stays-untyped",
        "mixed-enum-stays-untyped",
        "string-enum-with-null",
        "null-only-enum-stays-untyped",
        "empty-enum-stays-untyped",
    ],
)
def test_build_vertex_schema_keeps_a_string_enum_that_declares_no_type(
    owner: dict[str, JsonValue], expected_owner: dict[str, JsonValue]
) -> None:
    sent: Final = build_vertex_schema({"type": "object", "properties": {"owner": owner}})

    assert sent == {"type": "object", "properties": {"owner": expected_owner}}, sent


def test_build_vertex_schema_keeps_tool_parameters_an_object_when_the_root_is_an_untyped_string_enum() -> None:
    sent: Final = build_vertex_schema({"enum": ["alice", "bob"]})

    assert sent == {"type": "object"}, sent


def test_build_vertex_schema_sends_integer_enum_as_string_values():
    """An integer enum tool parameter reaches Gemini as INTEGER with string values and no enum format."""
    from litellm.llms.vertex_ai.common_utils import _build_vertex_schema

    parameters = {
        "type": "object",
        "properties": {
            "level": {"type": "integer", "enum": [1, 2, 5]},
            "flag": {"type": "boolean", "enum": [True]},
        },
        "required": ["level"],
    }

    result = _build_vertex_schema(parameters, send_integer_enums=True)

    assert "format" not in result["properties"]["level"]
    assert result["properties"]["level"]["enum"] == ["1", "2", "5"]
    assert result["properties"]["level"]["type"].lower() == "integer"
    assert "enum" not in result["properties"]["flag"]


@pytest.mark.parametrize(
    ("enum_values", "send_integer_enums", "expected_level"),
    [
        (
            [1, 2, 5],
            True,
            {"anyOf": [{"type": "integer", "enum": ["1", "2", "5"], "nullable": True}]},
        ),
        (
            [1, 2, 5, None],
            True,
            {"anyOf": [{"type": "integer", "enum": ["1", "2", "5"], "nullable": True}]},
        ),
        ([1, 2, 5], False, {"anyOf": [{"type": "integer", "nullable": True}]}),
        ([1, "a"], True, {"anyOf": [{"type": "integer", "nullable": True}]}),
    ],
    ids=["sent", "null-in-enum", "not-sent", "mixed-values"],
)
def test_build_vertex_schema_keeps_integer_enum_on_nullable_type_list(
    enum_values: list[object], send_integer_enums: bool, expected_level: JsonValue
) -> None:
    schema: Final = build_vertex_schema(
        {"type": "object", "properties": {"level": {"type": ["integer", "null"], "enum": enum_values}}},
        send_integer_enums=send_integer_enums,
    )

    assert schema["properties"]["level"] == expected_level


def test_map_function_keeps_integer_enum_when_tools_are_reused():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_priority",
                "parameters": {
                    "type": "object",
                    "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}},
                    "required": ["level"],
                },
            },
        }
    ]
    config = VertexGeminiConfig()

    sent = [
        config._map_function(tools, {}, send_integer_enums=True)[0]["function_declarations"][0]["parameters"][
            "properties"
        ]["level"]
        for _ in range(2)
    ]

    assert sent[0]["enum"] == ["1", "2", "5"]
    assert sent[1]["enum"] == ["1", "2", "5"]
    assert sent[0] == sent[1]


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        (
            {"type": "object", "properties": {"kinds": {"type": "array", "items": {"const": "card"}}}},
            {
                "type": "object",
                "properties": {"kinds": {"type": "array", "items": {"type": "string", "enum": ["card"]}}},
            },
        ),
        (
            {
                "type": "object",
                "properties": {"kind": {"anyOf": [{"const": "card", "type": "string"}, {"type": "null"}]}},
            },
            {
                "type": "object",
                "properties": {"kind": {"anyOf": [{"type": "string", "enum": ["card"], "nullable": True}]}},
            },
        ),
        (
            {
                "type": "object",
                "properties": {"payment": {"$ref": "#/$defs/Card"}},
                "$defs": {"Card": {"type": "object", "properties": {"kind": {"const": "card"}}, "required": ["kind"]}},
            },
            {
                "type": "object",
                "properties": {
                    "payment": {
                        "type": "object",
                        "properties": {"kind": {"type": "string", "enum": ["card"]}},
                        "required": ["kind"],
                    }
                },
            },
        ),
        (
            {"type": "object", "properties": {"code": {"type": "string", "const": 7}}},
            {"type": "object", "properties": {"code": {"type": "string"}}},
        ),
        (
            {"type": "object", "properties": {"kind": {"type": ["string", "null"], "const": "card"}}},
            {"type": "object", "properties": {"kind": {"type": "string", "enum": ["card"]}}},
        ),
        (
            {"type": "object", "properties": {"note": {"type": "string", "const": ""}}},
            {"type": "object", "properties": {"note": {"type": "string"}}},
        ),
        (
            {
                "type": "object",
                "properties": {"kind": {"anyOf": [{"type": "string"}, {"type": "null"}], "const": "card"}},
            },
            {"type": "object", "properties": {"kind": {"anyOf": [{"type": "string", "enum": ["card"]}]}}},
        ),
        (
            {
                "type": "object",
                "properties": {"kind": {"anyOf": [{"type": "string"}, {"type": "integer"}], "const": "card"}},
            },
            {"type": "object", "properties": {"kind": {"anyOf": [{"type": "string", "enum": ["card"]}]}}},
        ),
        (
            {
                "type": "object",
                "properties": {"kind": {"anyOf": [{"const": "card"}, {"const": "bank"}], "const": "bank"}},
            },
            {"type": "object", "properties": {"kind": {"anyOf": [{"type": "string", "enum": ["bank"]}]}}},
        ),
        (
            {"type": "object", "properties": {"note": {"const": ""}}},
            {"type": "object", "properties": {"note": {"type": "string"}}},
        ),
    ],
    ids=[
        "items",
        "any-of-branch",
        "ref-to-defs",
        "const-the-type-cannot-hold",
        "nullable-type-list",
        "empty-string",
        "const-beside-any-of",
        "const-beside-mixed-type-any-of",
        "const-beside-branches-with-other-consts",
        "typeless-empty-string",
    ],
)
def test_build_vertex_schema_pins_a_nested_const_as_a_one_value_enum(
    parameters: dict[str, JsonValue], expected: dict[str, JsonValue]
) -> None:
    assert build_vertex_schema(parameters) == expected


_PINNED_CARD: Final = {"type": "string", "enum": ["card"]}


_SUBSCHEMA_PLACES: Final[tuple[Callable[[JsonValue], dict[str, JsonValue]], ...]] = (
    lambda schema: {"type": "object", "properties": {"kind": schema}},
    lambda schema: {"type": "object", "patternProperties": {"^kind$": schema}},
    lambda schema: {"type": "object", "additionalProperties": schema},
    lambda schema: {"$ref": "#/$defs/Kind", "$defs": {"Kind": schema}},
    lambda schema: {"$ref": "#/definitions/Kind", "definitions": {"Kind": schema}},
    lambda schema: {"type": "array", "items": schema},
    lambda schema: {"type": "array", "items": [schema]},
    lambda schema: {"type": "array", "prefixItems": [schema]},
    lambda schema: {"type": "array", "contains": schema},
    lambda schema: {"not": schema},
    lambda schema: {"anyOf": [schema]},
    lambda schema: {"oneOf": [schema]},
    lambda schema: {"allOf": [schema]},
)


@pytest.mark.parametrize(
    "place",
    _SUBSCHEMA_PLACES,
    ids=[
        "properties",
        "pattern-properties",
        "additional-properties",
        "defs",
        "definitions",
        "items",
        "items-list",
        "prefix-items",
        "contains",
        "not",
        "any-of",
        "one-of",
        "all-of",
    ],
)
def test_build_json_schema_pins_a_const_in_every_subschema_keyword(
    place: Callable[[JsonValue], dict[str, JsonValue]],
) -> None:
    assert build_json_schema(place({"const": "card"})) == place(_PINNED_CARD)


def _payment_union(other: JsonValue) -> dict[str, JsonValue]:
    return {"anyOf": [{"type": "object", "properties": {"kind": {"const": "card"}, "other": other}}]}


@pytest.mark.parametrize(
    "build",
    [build_json_schema, parameters_json_schema_for],
    ids=["response-json-schema", "parameters-json-schema"],
)
@pytest.mark.parametrize(
    ("other", "expected_other"),
    [
        ({"type": "object", "default": {"const": "bank"}}, {"type": "object", "default": {"const": "bank"}}),
        ({"type": "object", "examples": [{"const": "bank"}]}, {"type": "object", "examples": [{"const": "bank"}]}),
        ({"type": "object", "properties": {"const": True}}, {"type": "object", "properties": {"const": True}}),
        ({"const": None}, {"const": None}),
        ({"const": {"kind": "bank"}}, {"const": {"kind": "bank"}}),
        ({"const": ["bank"]}, {"const": ["bank"]}),
        ({"const": "bank", "type": ["string", "null"]}, {"type": "string", "enum": ["bank"]}),
        ({"const": 7.0, "type": "integer"}, {"type": "integer", "enum": [7]}),
        ({"const": 7.0, "type": "number"}, {"type": "number", "enum": [7.0]}),
        ({"const": ""}, {"type": "string", "enum": [""]}),
        ({"const": 2**53}, {"const": 2**53}),
        ({"const": 1e16, "type": "integer"}, {"const": 1e16, "type": "integer"}),
        (
            {"anyOf": [{"type": "string"}, {"type": "null"}], "const": "bank"},
            {"anyOf": [{"type": "string", "enum": ["bank"]}]},
        ),
        (
            {"anyOf": [{"type": "string"}, {"type": "integer"}], "const": "bank"},
            {"anyOf": [{"type": "string", "enum": ["bank"]}]},
        ),
        (
            {"anyOf": [{"type": "integer"}, {"type": "null"}], "const": "bank"},
            {"anyOf": [{"type": "integer"}, {"type": "null"}], "const": "bank"},
        ),
        ({"oneOf": [{"type": "string"}], "const": "bank"}, {"oneOf": [{"type": "string", "enum": ["bank"]}]}),
        ({"const": 7, "type": "number"}, {"type": "number", "enum": [7]}),
        ({"const": "bank", "type": "STRING"}, {"type": "STRING", "enum": ["bank"]}),
        ({"const": 7, "type": "string"}, {"const": 7, "type": "string"}),
        ({"const": "7", "type": ["integer", "null"]}, {"const": "7", "type": ["integer", "null"]}),
    ],
    ids=[
        "default",
        "examples",
        "property-named-const",
        "null-const",
        "object-const",
        "array-const",
        "typed-const",
        "whole-float-const-under-integer",
        "whole-float-const-under-number",
        "empty-string-const",
        "integer-const-past-exact-range",
        "whole-float-const-past-exact-range",
        "const-beside-any-of",
        "const-beside-mixed-type-any-of",
        "const-no-branch-holds",
        "const-beside-one-of",
        "integer-const-under-number",
        "upper-case-type",
        "const-the-type-cannot-hold",
        "const-no-listed-type-holds",
    ],
)
def test_json_schema_builders_pin_only_scalar_consts_their_declared_type_can_hold(
    build: Callable[[dict[str, JsonValue]], Mapping[str, JsonValue] | None],
    other: JsonValue,
    expected_other: JsonValue,
) -> None:
    assert build(_payment_union(other)) == {
        "anyOf": [{"type": "object", "properties": {"kind": _PINNED_CARD, "other": expected_other}}]
    }


@pytest.mark.parametrize("build", [build_vertex_schema, build_json_schema], ids=["parameters", "response-json-schema"])
def test_schema_builders_keep_a_const_out_of_a_branch_another_property_shares(
    build: Callable[[dict[str, JsonValue]], dict[str, object]],
) -> None:
    shared: Final[dict[str, JsonValue]] = {"type": "string"}
    sent: Final[dict[str, JsonValue]] = {
        "type": "object",
        "properties": {"kind": {"anyOf": [shared, {"type": "null"}], "const": "card"}, "memo": shared},
    }

    assert build(sent)["properties"] == {"kind": {"anyOf": [_PINNED_CARD]}, "memo": {"type": "string"}}


def _kind_beside_a_leaf_at_depth(kind: JsonValue, depth: int, leaf: JsonValue) -> dict[str, JsonValue]:
    nested: Final = reduce(lambda inner, _: {"type": "object", "properties": {"next": inner}}, range(depth - 1), leaf)
    return {"type": "object", "properties": {"kind": kind, "next": nested}}


@pytest.mark.parametrize(
    ("depth", "expected_leaf"),
    [(DEFAULT_MAX_RECURSE_DEPTH, _PINNED_CARD), (DEFAULT_MAX_RECURSE_DEPTH + 1, {"const": "card"})],
    ids=["at-the-cap", "past-the-cap"],
)
def test_build_json_schema_pins_consts_down_to_the_recursion_cap_and_sends_deeper_ones_as_given(
    depth: int, expected_leaf: JsonValue
) -> None:
    sent: Final = _kind_beside_a_leaf_at_depth({"const": "card"}, depth, {"const": "card"})

    assert build_json_schema(sent) == _kind_beside_a_leaf_at_depth(_PINNED_CARD, depth, expected_leaf)


_OBJECT_BRANCH: Final = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
_DEEP_ROOT_REF_CHAIN_LENGTH: Final = 3000


def _deep_root_ref_chain(end: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    links: Final = {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(_DEEP_ROOT_REF_CHAIN_LENGTH)}
    return {"$ref": "#/$defs/d0", "$defs": {**links, f"d{_DEEP_ROOT_REF_CHAIN_LENGTH}": end}}


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({"type": "object", "properties": {"a": {"type": "string"}}}, False),
        ({"type": "OBJECT", "properties": {"a": {"type": "string"}}}, False),
        ({"properties": {"a": {"type": "string"}}}, False),
        ({"type": "object", "properties": {"a": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}, False),
        ({"$ref": "#/$defs/Lookup", "$defs": {"Lookup": _OBJECT_BRANCH}}, False),
        ({"$ref": "#/$defs/Missing", "$defs": {"Lookup": {"anyOf": [_OBJECT_BRANCH]}}}, False),
        ({"$ref": "#/definitions/Lookup", "definitions": {"Lookup": {"anyOf": [_OBJECT_BRANCH]}}}, False),
        ({"type": "object", "anyOf": [{"required": ["a"]}]}, True),
        ({"anyOf": [_OBJECT_BRANCH]}, True),
        ({"oneOf": [_OBJECT_BRANCH]}, True),
        ({"allOf": [_OBJECT_BRANCH]}, True),
        ({"type": ["object", "null"], "properties": {"a": {"type": "string"}}}, True),
        ({"type": "string"}, True),
        ({"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"anyOf": [_OBJECT_BRANCH]}}}, True),
        ({"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"type": ["object", "null"]}}}, True),
        ({"type": ["object"], "properties": {"a": {"type": "string"}}}, False),
        ({"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"type": ["OBJECT"]}}}, False),
        ({"$ref": "#/$defs/A", "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"anyOf": [_OBJECT_BRANCH]}}}, True),
        ({"$ref": "#/$defs/A", "$defs": {"A": {"$ref": "#/$defs/B"}, "B": _OBJECT_BRANCH}}, False),
        ({"$ref": "#/$defs/Lookup", "anyOf": [{"required": ["a"]}], "$defs": {"Lookup": _OBJECT_BRANCH}}, True),
        (
            {
                "$ref": "#/$defs/A",
                "$defs": {"A": {"$ref": "#/$defs/B", "oneOf": [_OBJECT_BRANCH]}, "B": _OBJECT_BRANCH},
            },
            True,
        ),
        ({"$ref": "#/$defs/A", "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}, False),
        (
            {
                "$ref": "#/$defs/A",
                "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A", "anyOf": [_OBJECT_BRANCH]}},
            },
            False,
        ),
        (
            {
                "$ref": "#/$defs/A",
                "anyOf": [{"required": ["a"]}],
                "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}},
            },
            False,
        ),
        (_deep_root_ref_chain({"anyOf": [_OBJECT_BRANCH]}), True),
        (_deep_root_ref_chain(_OBJECT_BRANCH), False),
    ],
    ids=[
        "object",
        "uppercase-object",
        "untyped-properties",
        "union-inside-a-property",
        "root-ref-to-object",
        "root-ref-to-missing-def",
        "root-ref-into-definitions",
        "object-with-any-of",
        "root-any-of",
        "root-one-of",
        "root-all-of",
        "type-list",
        "non-object-type",
        "root-ref-to-union",
        "root-ref-to-type-list",
        "single-object-type-list",
        "root-ref-to-single-object-type-list",
        "chained-root-ref-to-union",
        "chained-root-ref-to-object",
        "root-ref-to-object-beside-a-union",
        "chained-root-ref-through-a-union-to-object",
        "cyclic-root-ref",
        "cyclic-root-ref-through-a-union",
        "cyclic-root-ref-beside-a-union",
        "deep-root-ref-chain-to-union",
        "deep-root-ref-chain-to-object",
    ],
)
def test_needs_parameters_json_schema(parameters: Mapping[str, JsonValue], expected: bool) -> None:
    assert needs_parameters_json_schema(parameters) is expected


def _missing_root_ref(size: int) -> Mapping[str, JsonValue]:
    return {"$ref": "#/$defs/" + "m" * size, "$defs": {f"d{i}": {} for i in range(size // 16)}}


def _long_named_root_ref_cycle(size: int) -> Mapping[str, JsonValue]:
    first, second = "a" * size, "b" * size
    fillers: Final = {f"d{i}": {"type": "string"} for i in range(size // 16)}
    cycle: Final = {first: {"$ref": f"#/$defs/{second}"}, second: {"$ref": f"#/$defs/{first}"}}
    return {"$ref": f"#/$defs/{first}", "$defs": {**cycle, **fillers}}


def _root_ref_cost(parameters: Mapping[str, JsonValue]) -> float:
    def once() -> float:
        started: Final = time.perf_counter()
        needs_parameters_json_schema(parameters)
        return time.perf_counter() - started

    return min(once() for _ in range(3))


@pytest.mark.parametrize("build", [_missing_root_ref, _long_named_root_ref_cycle], ids=["missing-ref", "ref-cycle"])
def test_needs_parameters_json_schema_stays_linear_on_long_refs_and_many_defs(
    build: Callable[[int], Mapping[str, JsonValue]],
) -> None:
    """Tool parameters are caller-controlled, so 4x longer refs with 4x more $defs must not cost 16x.
    Comparing two sizes keeps this honest on a slow box, and the quadratic walk this replaced grew 13x to 16x."""
    growth: Final = _root_ref_cost(build(256 * 1024)) / _root_ref_cost(build(64 * 1024))

    assert growth < 10.0, f"cost grew {growth:.1f}x for 4x the input"


class _Priority(int, Enum):
    LOW = 1
    HIGH = 3


@pytest.mark.parametrize(
    ("enum_values", "send_integer_enums", "expected_enum"),
    [
        ([1, 2, 5], False, None),
        (["-3", "007", 4], True, ["-3", "7", "4"]),
        ([1, 2**53], True, None),
        ([1, -(2**53)], True, None),
        (["1", str(2**53)], True, None),
        ([-(2**53 - 1), 2**53 - 1], True, [str(-(2**53 - 1)), str(2**53 - 1)]),
        ([str(-(2**53 - 1)), str(2**53 - 1)], True, [str(-(2**53 - 1)), str(2**53 - 1)]),
        (["1", "9" * 5000], True, None),
        (["1", "--2"], True, None),
        (["1", "\u00b2"], True, None),
        ([True, 1], True, None),
        ([1.5, 2], True, None),
        ([], True, None),
        ([_Priority.LOW, _Priority.HIGH], True, ["1", "3"]),
    ],
)
def test_fix_enum_types_sends_only_integer_enums_gemini_accepts(
    enum_values: list[object], send_integer_enums: bool, expected_enum: list[str] | None
) -> None:
    schema: Final = {"type": "integer", "enum": enum_values}

    _fix_enum_types(schema, send_integer_enums=send_integer_enums)

    assert schema.get("enum") == expected_enum
    assert "format" not in schema


def test_get_token_url():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexLLM,
    )

    vertex_llm = VertexLLM()
    vertex_ai_project = "pathrise-convert-1606954137718"
    vertex_ai_location = "us-central1"
    vertex_credentials = ""

    _, url = vertex_llm.get_token_and_url(
        auth_header=None,
        vertex_project=vertex_ai_project,
        vertex_location=vertex_ai_location,
        vertex_credentials=vertex_credentials,
        gemini_api_key="",
        custom_llm_provider="vertex_ai_beta",
        should_use_v1beta1_features=False,
        api_base=None,
        model="",
        stream=False,
    )

    print("url=", url)

    _, url = vertex_llm.get_token_and_url(
        auth_header=None,
        vertex_project=vertex_ai_project,
        vertex_location=vertex_ai_location,
        vertex_credentials=vertex_credentials,
        gemini_api_key="",
        custom_llm_provider="vertex_ai_beta",
        should_use_v1beta1_features=False,
        api_base=None,
        model="",
        stream=False,
    )

    print("url for normal request", url)

    assert "v1beta1" not in url
    assert "/v1/" in url


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_routes_partner_models():
    """
    Test that VertexAITokenCounter correctly routes partner models (Claude, Mistral, etc.)
    to the partner models token counter instead of the Gemini token counter.
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter
    from litellm.types.utils import TokenCountResponse

    token_counter = VertexAITokenCounter()

    # Mock the partner models handler
    with patch(
        "litellm.llms.vertex_ai.vertex_ai_partner_models.main.VertexAIPartnerModels.count_tokens"
    ) as mock_partner_count_tokens:
        mock_partner_count_tokens.return_value = {
            "input_tokens": 42,
            "tokenizer_used": "vertex_ai_partner_models",
        }

        # Test with a Claude model (partner model)
        result = await token_counter.count_tokens(
            model_to_use="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                }
            },
            request_model="vertex_ai/claude-3-5-sonnet-20241022",
        )

        # Verify partner models handler was called
        assert mock_partner_count_tokens.called
        assert result is not None
        assert isinstance(result, TokenCountResponse)
        assert result.total_tokens == 42
        assert result.tokenizer_type == "vertex_ai_partner_models"


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_forwards_system_and_tools_to_partner_request():
    from typing import Final
    from unittest.mock import AsyncMock, patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, int]:
            return {"input_tokens": 37}

    class FakeHttpClient:
        posted_bodies: tuple[dict[str, object], ...] = ()

        async def post(
            self,
            url: str,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> FakeResponse:
            self.posted_bodies = (*self.posted_bodies, json)
            return FakeResponse()

    fake_http_client: Final = FakeHttpClient()
    counter: Final = VertexAITokenCounter()
    model: Final = "claude-opus-5-5"
    messages: Final = [{"role": "user", "content": "Hello"}]
    system: Final = "Follow the system instructions"
    tools: Final = [
        {
            "name": "lookup",
            "description": "Look up a value",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    deployment: Final = {
        "litellm_params": {
            "vertex_project": "test-project",
            "vertex_location": "us-east5",
        }
    }

    with (
        patch.object(handler, "get_async_httpx_client", return_value=fake_http_client),
        patch.object(
            handler.VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            new=AsyncMock(return_value=("fake-token", "test-project")),
        ),
    ):
        with_optional_fields: Final = await counter.count_tokens(
            model_to_use=model,
            messages=messages,
            contents=None,
            deployment=deployment,
            system=system,
            tools=tools,
        )
        without_optional_fields: Final = await counter.count_tokens(
            model_to_use=model,
            messages=messages,
            contents=None,
            deployment=deployment,
        )

    assert fake_http_client.posted_bodies == (
        {"model": model, "messages": messages, "system": system, "tools": tools},
        {"model": model, "messages": messages},
    )
    assert with_optional_fields is not None
    assert with_optional_fields.total_tokens == 37
    assert without_optional_fields is not None
    assert without_optional_fields.total_tokens == 37


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edit_type", "expected_beta"),
    [("clear_tool_uses_20250919", "context-management-2025-06-27"), ("compact_20260112", "compact-2026-01-12")],
)
async def test_vertex_claude_count_forwards_the_context_edits_and_beta_vertex_inference_sends(
    edit_type: str, expected_beta: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, int]:
            return {"input_tokens": 21}

    class FakeHttpClient:
        posted: tuple[tuple[dict[str, str], dict[str, object]], ...] = ()

        async def post(
            self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float
        ) -> FakeResponse:
            self.posted = (*self.posted, (headers, json))
            return FakeResponse()

    fake_http_client: Final = FakeHttpClient()
    spec: Final[dict[str, JsonValue]] = {"edits": [{"type": edit_type}]}
    application_default_credentials: Final = MagicMock(token="fake-token", valid=True, expiry=None)
    monkeypatch.setattr(
        "google.auth.default", lambda *args, **kwargs: (application_default_credentials, "test-project")
    )
    with patch.object(handler, "get_async_httpx_client", return_value=fake_http_client):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="claude-opus-4-8",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={"litellm_params": {"vertex_project": "test-project", "vertex_location": "us-east5"}},
            messages_format="anthropic",
            context_management=CountContextManagement(spec=spec, drop_invalid_edits=False),
        )

    assert result is not None
    assert result.total_tokens == 21
    ((headers, body),) = fake_http_client.posted
    assert body["context_management"] == spec
    assert headers["anthropic-beta"] == expected_beta


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_drops", "thinking_sent"),
    (({}, True), ({"additional_drop_params": ["thinking"]}, False)),
)
async def test_vertex_claude_count_sends_the_thinking_vertex_inference_sends(
    deployment_drops: Mapping[str, JsonValue], thinking_sent: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, int]:
            return {"input_tokens": 21}

    class FakeHttpClient:
        posted: tuple[dict[str, object], ...] = ()

        async def post(
            self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float
        ) -> FakeResponse:
            self.posted = (*self.posted, json)
            return FakeResponse()

    fake_http_client: Final = FakeHttpClient()
    application_default_credentials: Final = MagicMock(token="fake-token", valid=True, expiry=None)
    monkeypatch.setattr(
        "google.auth.default", lambda *args, **kwargs: (application_default_credentials, "test-project")
    )
    with patch.object(handler, "get_async_httpx_client", return_value=fake_http_client):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="claude-opus-4-8",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {"vertex_project": "test-project", "vertex_location": "us-east5", **deployment_drops}
            },
            messages_format="anthropic",
            count_options={"thinking": {"type": "enabled", "budget_tokens": 2048}},
        )

    assert result is not None
    assert result.total_tokens == 21
    (body,) = fake_http_client.posted
    assert ("thinking" in body) is thinking_sent


@pytest.mark.asyncio
async def test_vertex_claude_count_with_an_edit_fetches_the_remote_beta_config_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, int]:
            return {"input_tokens": 21}

    class FakeHttpClient:
        async def post(
            self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float
        ) -> FakeResponse:
            return FakeResponse()

    class FetchThreads:
        seen: tuple[int, ...] = ()

        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.seen = (*self.seen, threading.get_ident())
            return httpx.Response(200, json={})

    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", raising=False)
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    fetch_threads: Final = FetchThreads()
    application_default_credentials: Final = MagicMock(token="fake-token", valid=True, expiry=None)
    monkeypatch.setattr(
        "google.auth.default", lambda *args, **kwargs: (application_default_credentials, "test-project")
    )
    with patch.object(handler, "get_async_httpx_client", return_value=FakeHttpClient()), respx.mock:
        respx.get(litellm.anthropic_beta_headers_url).mock(side_effect=fetch_threads)
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="claude-opus-4-8",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={"litellm_params": {"vertex_project": "test-project", "vertex_location": "us-east5"}},
            messages_format="anthropic",
            context_management=CountContextManagement(
                spec={"edits": [{"type": "clear_tool_uses_20250919"}]}, drop_invalid_edits=False
            ),
        )

    assert result is not None
    assert len(fetch_threads.seen) == 1
    assert threading.get_ident() not in fetch_threads.seen


_PARTNER_CHAT_TOOL_TURNS: Final[list[dict[str, object]]] = [
    {"role": "user", "content": "Weather in SF?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
]
_PARTNER_RESPONSES_TOOL: Final[dict[str, object]] = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {}},
}


async def _partner_count(
    model: str, messages: list[dict[str, object]], chat_params: dict[str, JsonValue] | None = None
) -> tuple[TokenCountResponse | None, tuple[dict[str, object], ...]]:
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class FakeResponse:
        status_code = 200

        def json(self) -> dict[str, int]:
            return {"input_tokens": 37}

    class FakeHttpClient:
        posted_bodies: tuple[dict[str, object], ...] = ()

        async def post(
            self, url: str, headers: dict[str, str], json: dict[str, object], timeout: float
        ) -> FakeResponse:
            self.posted_bodies = (*self.posted_bodies, json)
            return FakeResponse()

    fake_http_client: Final = FakeHttpClient()
    with (
        patch.object(handler, "get_async_httpx_client", return_value=fake_http_client),
        patch.object(
            handler.VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            new=AsyncMock(return_value=("fake-token", "test-project")),
        ),
    ):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use=model,
            messages=copy.deepcopy(messages),
            contents=None,
            deployment={"litellm_params": {"vertex_project": "test-project", "vertex_location": "us-east5"}},
            tools=[_PARTNER_RESPONSES_TOOL],
            chat_params=chat_params or {},
        )
    return result, fake_http_client.posted_bodies


async def _partner_counted_bodies(
    model: str, chat_params: dict[str, JsonValue] | None = None
) -> tuple[dict[str, object], ...]:
    result, bodies = await _partner_count(model, _PARTNER_CHAT_TOOL_TURNS, chat_params)
    assert result is not None
    assert result.total_tokens == 37
    return bodies


@pytest.mark.asyncio
async def test_vertex_claude_count_rejects_a_tool_call_chat_inference_rejects_without_calling_vertex() -> None:
    unparseable_arguments: Final = [
        _PARTNER_CHAT_TOOL_TURNS[0],
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "sunny?"}}
            ],
        },
        _PARTNER_CHAT_TOOL_TURNS[2],
    ]

    result, bodies = await _partner_count("claude-opus-5-5", unparseable_arguments)

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)


@pytest.mark.asyncio
async def test_vertex_claude_count_sends_chat_tool_use_in_the_shape_chat_inference_sends() -> None:
    assert await _partner_counted_bodies("claude-opus-5-5") == (
        {
            "model": "claude-opus-5-5",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Weather in SF?"}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]},
            ],
            "tools": [
                {
                    "name": "get_weather",
                    "input_schema": {"type": "object", "properties": {}},
                    "type": "custom",
                    "description": "",
                }
            ],
        },
    )


@pytest.mark.asyncio
async def test_vertex_claude_count_sends_the_structured_output_vertex_inference_sends() -> None:
    model: Final = "claude-haiku-4-5"
    chat_params: Final[dict[str, JsonValue]] = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
        }
    }
    config: Final = VertexAIAnthropicConfig()
    inference: Final = config.transform_request(
        model=model,
        messages=copy.deepcopy(_PARTNER_CHAT_TOOL_TURNS),
        optional_params=config.map_openai_params(
            {
                **chat_params,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "",
                            "parameters": _PARTNER_RESPONSES_TOOL["parameters"],
                        },
                    }
                ],
            },
            {},
            model,
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    (body,) = await _partner_counted_bodies(model, chat_params)

    assert (body["tools"], body.get("tool_choice"), body.get("output_config")) == (
        inference["tools"],
        inference.get("tool_choice"),
        inference.get("output_config"),
    )


@pytest.mark.asyncio
async def test_vertex_llama_count_sends_chat_tool_use_as_sent() -> None:
    assert await _partner_counted_bodies("meta/llama-4-maverick-17b-128e-instruct-maas") == (
        {
            "model": "meta/llama-4-maverick-17b-128e-instruct-maas",
            "messages": _PARTNER_CHAT_TOOL_TURNS,
            "tools": [_PARTNER_RESPONSES_TOOL],
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_failure", "expected_status", "expected_message"),
    [
        ("http_400", 400, 'tools.0: Input tag "function" does not match any of the expected tags'),
        ("credentials", 500, "could not resolve credentials"),
    ],
)
async def test_vertex_ai_token_counter_returns_partner_provider_error_as_value(
    provider_failure: str, expected_status: int, expected_message: str
):
    from typing import Final
    from unittest.mock import AsyncMock, patch

    import httpx

    from litellm.llms.custom_httpx.http_handler import MaskedHTTPStatusError
    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler

    class RejectingHttpClient:
        async def post(
            self,
            url: str,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> None:
            request: Final = httpx.Request("POST", url)
            response: Final = httpx.Response(400, text=expected_message, request=request)
            raise MaskedHTTPStatusError(
                httpx.HTTPStatusError("Client error '400 Bad Request'", request=request, response=response),
                message=expected_message,
                text=expected_message,
            )

    access_token: Final = (
        AsyncMock(side_effect=ValueError(expected_message))
        if provider_failure == "credentials"
        else AsyncMock(return_value=("fake-token", "test-project"))
    )
    with (
        patch.object(handler, "get_async_httpx_client", return_value=RejectingHttpClient()),
        patch.object(handler.VertexAIPartnerModelsTokenCounter, "_ensure_access_token_async", new=access_token),
    ):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="claude-opus-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={"litellm_params": {"vertex_project": "test-project", "vertex_location": "us-east5"}},
            request_model="vertex-claude",
            tools=[{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == expected_status
    assert result.error_message is not None
    assert expected_message in result.error_message
    assert result.total_tokens == 0
    assert result.request_model == "vertex-claude"
    assert result.tokenizer_type == "vertex_ai_partner_models"


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_uses_count_tokens_location():
    """
    Test that VertexAITokenCounter uses vertex_count_tokens_location to override
    vertex_location when counting tokens for partner models.

    Count tokens API is not available on global location for partner models:
    https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter

    token_counter = VertexAITokenCounter()

    # Mock the partner models handler
    with patch(
        "litellm.llms.vertex_ai.vertex_ai_partner_models.main.VertexAIPartnerModels.count_tokens"
    ) as mock_partner_count_tokens:
        mock_partner_count_tokens.return_value = {
            "input_tokens": 42,
            "tokenizer_used": "vertex_ai_partner_models",
        }

        # Test with vertex_count_tokens_location overriding vertex_location
        await token_counter.count_tokens(
            model_to_use="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "global",  # Original location (not supported for count_tokens)
                    "vertex_count_tokens_location": "us-east5",  # Override for count_tokens
                }
            },
            request_model="vertex_ai/claude-3-5-sonnet-20241022",
        )

        # Verify the partner models handler was called with the overridden location
        assert mock_partner_count_tokens.called
        call_kwargs = mock_partner_count_tokens.call_args.kwargs
        assert call_kwargs["vertex_location"] == "us-east5"
        assert call_kwargs["vertex_project"] == "test-project"


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_routes_gemini_models():
    """
    Test that VertexAITokenCounter correctly routes Gemini models
    to the Gemini token counter (not partner models).
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter
    from litellm.types.utils import TokenCountResponse

    token_counter = VertexAITokenCounter()

    # Mock the Gemini handler (different import path)
    with patch(
        "litellm.llms.vertex_ai.count_tokens.handler.VertexAITokenCounter.acount_tokens"
    ) as mock_gemini_count_tokens:
        mock_gemini_count_tokens.return_value = {
            "totalTokens": 50,
            "tokenizer_used": "gemini",
        }

        # Test with a Gemini model (not a partner model)
        result = await token_counter.count_tokens(
            model_to_use="gemini-1.5-pro",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                }
            },
            request_model="vertex_ai/gemini-1.5-pro",
        )

        # Verify Gemini handler was called
        assert mock_gemini_count_tokens.called
        assert result is not None
        assert isinstance(result, TokenCountResponse)
        assert result.total_tokens == 50


@pytest.mark.asyncio
async def test_vertex_gemini_count_tokens_uses_request_system_over_deployment_system_instruction() -> None:
    class VertexCountTokensPeer:
        def __init__(self) -> None:
            self.request_body: dict[str, JsonValue] | None = None

        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.request_body = TypeAdapter(dict[str, JsonValue]).validate_json(request.content)
            return httpx.Response(200, json={"totalTokens": 37}, request=request)

    peer: Final = VertexCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))

    with (
        patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client),
        patch.object(
            vertex_count_tokens_handler.VertexAITokenCounter,
            "_ensure_access_token_async",
            new=AsyncMock(return_value=("fake-token", "test-project")),
        ),
    ):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                    "system_instruction": {"parts": [{"text": "deployment-level"}]},
                }
            },
            request_model="vertex_ai/gemini-2.5-flash",
            system="You are terse.",
        )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 37
    assert peer.request_body is not None
    assert peer.request_body["systemInstruction"] == {"parts": [{"text": "You are terse."}]}


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_converts_messages_to_contents_for_gemini():
    """
    Regression test for #36921: acount_tokens passed contents=None to the
    Gemini countTokens endpoint when called with messages=, causing a
    silent zero token count. Verify messages are converted to Gemini
    contents format when contents is None.
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter

    token_counter = VertexAITokenCounter()

    with patch("litellm.llms.vertex_ai.count_tokens.handler.VertexAITokenCounter.acount_tokens") as mock_acount_tokens:
        mock_acount_tokens.return_value = {
            "totalTokens": 42,
            "tokenizer_used": "gemini",
        }

        await token_counter.count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                }
            },
            request_model="vertex_ai/gemini-2.5-flash",
        )

        mock_acount_tokens.assert_called_once()
        call_kwargs = mock_acount_tokens.call_args.kwargs
        passed_contents = call_kwargs["contents"]
        assert passed_contents is not None
        assert isinstance(passed_contents, list)
        assert len(passed_contents) >= 1
        assert "parts" in passed_contents[0]


@pytest.mark.asyncio
async def test_vertex_ai_token_counter_returns_none_when_api_omits_total_tokens():
    """
    Regression test for #36921: Vertex returns HTTP 200 with no totalTokens
    when contents is null. The old code read totalTokens with a default of 0
    and returned a silent zero. Verify we now return None so the caller falls
    back to local token counting.
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter

    token_counter = VertexAITokenCounter()

    with patch("litellm.llms.vertex_ai.count_tokens.handler.VertexAITokenCounter.acount_tokens") as mock_acount_tokens:
        mock_acount_tokens.return_value = {"tokenizer_used": "gemini"}

        result = await token_counter.count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                }
            },
            request_model="vertex_ai/gemini-2.5-flash",
        )

        assert result is None


@pytest.mark.asyncio
async def test_vertex_ai_partner_model_detection():
    """
    Test that VertexAIPartnerModels.is_vertex_partner_model correctly identifies
    partner models (Claude, Mistral, Llama, etc.).
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    # Test Claude models (should be detected as partner model)
    assert VertexAIPartnerModels.is_vertex_partner_model("claude-3-5-sonnet-20241022")
    assert VertexAIPartnerModels.is_vertex_partner_model("claude-3-opus-20240229")
    assert VertexAIPartnerModels.is_vertex_partner_model("claude-3-haiku-20240307")

    # Test Mistral models
    assert VertexAIPartnerModels.is_vertex_partner_model("mistral-large-2407")
    assert VertexAIPartnerModels.is_vertex_partner_model("mistral-7b-instruct-v0.3")

    # Test Meta/Llama models
    assert VertexAIPartnerModels.is_vertex_partner_model("meta/llama-3.1-405b")
    # Test Minimax models
    assert VertexAIPartnerModels.is_vertex_partner_model("minimaxai/minimax-m2-maas")
    # Test Moonshot models
    assert VertexAIPartnerModels.is_vertex_partner_model("moonshotai/kimi-k2-thinking-maas")

    # Test Gemini models (should NOT be detected as partner model)
    assert not VertexAIPartnerModels.is_vertex_partner_model("gemini-1.5-pro")
    assert not VertexAIPartnerModels.is_vertex_partner_model("gemini-1.0-pro")
    assert not VertexAIPartnerModels.is_vertex_partner_model("gemini-pro-vision")

    # Test other non-partner models
    assert not VertexAIPartnerModels.is_vertex_partner_model("text-bison-001")
    assert not VertexAIPartnerModels.is_vertex_partner_model("chat-bison-001")


def test_vertex_ai_minimax_uses_openai_handler():
    """
    Ensure Minimax partner models re-use the OpenAI-format handler.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.should_use_openai_handler("minimaxai/minimax-m2-maas")


def test_vertex_ai_moonshot_uses_openai_handler():
    """
    Ensure Moonshot partner models re-use the OpenAI-format handler.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.should_use_openai_handler("moonshotai/kimi-k2-thinking-maas")


def test_vertex_ai_zai_uses_openai_handler():
    """
    Ensure ZAI partner models re-use the OpenAI-format handler.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.should_use_openai_handler("zai-org/glm-4.7-maas")


def test_vertex_ai_zai_is_partner_model():
    """
    Ensure ZAI models are detected as Vertex AI partner models.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.is_vertex_partner_model("zai-org/glm-4.7-maas")


def test_vertex_ai_gemma_maas_is_partner_model():
    """
    Ensure Gemma MaaS models are detected as Vertex AI partner models so they
    route through the OpenAI-compatible /endpoints/openapi path (not the
    legacy non-gemini path or the vertex_ai/gemma/ predict-endpoint handler).
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.is_vertex_partner_model("google/gemma-4-26b-a4b-it-maas")


def test_vertex_ai_gemma_maas_uses_openai_handler():
    """
    Ensure Gemma MaaS partner models re-use the OpenAI-format handler.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert VertexAIPartnerModels.should_use_openai_handler("google/gemma-4-26b-a4b-it-maas")


def test_vertex_ai_gemma_maas_routes_to_partner_models():
    """
    Regression guard for owtaylor's worry that Gemma MaaS could be misrouted as
    a gemma model. get_vertex_ai_model_route must return PARTNER_MODELS, never
    GEMMA, MODEL_GARDEN, or NON_GEMINI.
    """
    from litellm.llms.vertex_ai.common_utils import (
        VertexAIModelRoute,
        get_vertex_ai_model_route,
    )

    route = get_vertex_ai_model_route("google/gemma-4-26b-a4b-it-maas")
    assert route == VertexAIModelRoute.PARTNER_MODELS


def test_vertex_ai_google_gemini_not_detected_as_gemma_maas():
    """
    Negative: adding the "google/gemma-" prefix must not widen detection to
    other google/* models like google/gemini-* (which should keep flowing
    through the gemini route, not partner_models).
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    assert not VertexAIPartnerModels.is_vertex_partner_model("google/gemini-1.5-pro")
    assert not VertexAIPartnerModels.should_use_openai_handler("google/gemini-1.5-pro")


def test_build_vertex_schema_empty_properties():
    """
    Test build_vertex_schema handles empty properties objects correctly.

    This test verifies the fix for the issue where Gemini rejects schemas
    with empty properties objects like {"properties": {}, "type": "object"}.

    Error from Gemini: "GenerateContentRequest.generation_config.response_schema
    .properties[\"action\"].items.any_of[0].properties[\"go_back\"].properties:
    should be non-empty for OBJECT type"

    The fix removes empty properties objects and their associated type/required fields.
    """
    from litellm.llms.vertex_ai.common_utils import build_vertex_schema

    # Input: Schema with empty properties (the problematic case from real request)
    input_schema = {
        "properties": {
            "action": {
                "description": "List of actions to execute",
                "items": {
                    "anyOf": [
                        {
                            "properties": {
                                "go_back": {
                                    "properties": {},
                                    "type": "object",
                                    "additionalProperties": False,
                                    "description": "Go back",
                                    "required": [],
                                }
                            },
                            "required": ["go_back"],
                            "type": "object",
                            "additionalProperties": False,
                        }
                    ]
                },
                "type": "array",
            }
        },
        "type": "object",
        "additionalProperties": False,
    }

    # Apply the transformation
    result = build_vertex_schema(input_schema)

    # Verify the transformation removed empty properties
    # Navigate to the go_back schema
    go_back_schema = result["properties"]["action"]["items"]["anyOf"][0]["properties"]["go_back"]

    # Verify empty properties was removed
    assert "properties" not in go_back_schema, "Empty properties should be removed"

    # Verify type is kept as object (Gemini requires type: object even without properties)
    assert go_back_schema.get("type") == "object", "Type should be kept as object when properties is empty"

    # Verify required was also removed
    assert "required" not in go_back_schema, "Required should be removed when properties is empty"

    # Verify description is preserved
    assert go_back_schema.get("description") == "Go back", "Description should be preserved"

    # Verify parent schema still has proper structure
    parent_schema = result["properties"]["action"]["items"]["anyOf"][0]
    assert parent_schema["type"] == "object", "Parent schema should still have object type"
    assert "go_back" in parent_schema["properties"], "go_back should still be in parent properties"


def test_add_object_type_schema_with_no_properties_and_no_type():
    """
    Test that add_object_type adds type: object when schema has no properties and no type.
    Fixes issue where tools with no arguments (e.g. EnterPlanMode) fail on Gemini.
    """
    from litellm.llms.vertex_ai.common_utils import add_object_type

    # Input: Schema with no properties and no type (the problematic case)
    input_schema = {"$schema": "https://json-schema.org/draft/2020-12/schema"}

    # Apply the transformation
    add_object_type(input_schema)

    # Verify type: object was added
    assert input_schema.get("type") == "object", "type: object should be added"

    # Verify $schema is preserved
    assert input_schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema"


def test_add_object_type_does_not_override_existing_type():
    """
    Test add_object_type does not override existing type field.
    """
    from litellm.llms.vertex_ai.common_utils import add_object_type

    # Input: Schema with existing type
    input_schema = {"type": "string", "description": "A string field"}

    # Apply the transformation
    add_object_type(input_schema)

    # Verify type was not changed
    assert input_schema.get("type") == "string", "Existing type should not be changed"


def test_add_object_type_does_not_add_type_when_anyof_present():
    """
    Test add_object_type does not add type: object when anyOf is present.
    """
    from litellm.llms.vertex_ai.common_utils import add_object_type

    # Input: Schema with anyOf but no type
    input_schema = {"anyOf": [{"type": "string"}, {"type": "null"}]}

    # Apply the transformation
    add_object_type(input_schema)

    # Verify type was not added (anyOf handles the type)
    assert "type" not in input_schema, "type should not be added when anyOf is present"


def test_vertex_request_labels_from_litellm_params_extracts_requester_metadata():
    assert vertex_request_labels_from_litellm_params(None) is None
    assert vertex_request_labels_from_litellm_params({}) is None
    assert vertex_request_labels_from_litellm_params({"metadata": None}) is None
    lp = {"metadata": {"requester_metadata": {"team": "analytics", "count": 3}}}
    assert vertex_request_labels_from_litellm_params(lp) == {"team": "analytics"}


def test_vertex_request_labels_from_litellm_params_accepts_litellm_metadata():
    lp = {"litellm_metadata": {"requester_metadata": {"team": "platform", "count": 3}}}
    assert vertex_request_labels_from_litellm_params(lp) == {"team": "platform"}


def test_vertex_request_labels_prefers_metadata_over_litellm_metadata():
    lp = {
        "metadata": {"requester_metadata": {"source": "metadata"}},
        "litellm_metadata": {"requester_metadata": {"source": "litellm_metadata"}},
    }
    assert vertex_request_labels_from_litellm_params(lp) == {"source": "metadata"}


def test_pop_vertex_request_labels_prefers_explicit_labels_then_metadata():
    optional = {"labels": {"env": "prod"}}
    litellm_params = {"metadata": {"requester_metadata": {"team": "x"}}}
    assert pop_vertex_request_labels(optional, litellm_params) == {"env": "prod"}
    assert "labels" not in optional

    optional2: dict = {}
    assert pop_vertex_request_labels(optional2, litellm_params) == {"team": "x"}

    optional3 = {"labels": {"team": 123}}
    assert pop_vertex_request_labels(optional3, litellm_params) == {"team": "x"}


def test_pop_vertex_request_labels_uses_litellm_metadata_when_metadata_absent():
    optional: dict = {}
    litellm_params = {"litellm_metadata": {"requester_metadata": {"team": "from_litellm_meta"}}}
    assert pop_vertex_request_labels(optional, litellm_params) == {"team": "from_litellm_meta"}


def test_vertex_text_embedding_request_includes_labels_from_metadata():
    import litellm

    req = litellm.vertexAITextEmbeddingConfig.transform_openai_request_to_vertex_embedding_request(
        input="hi",
        optional_params={},
        model="text-embedding-004",
        litellm_params={"metadata": {"requester_metadata": {"project_id": "cost-center-1"}}},
    )
    assert req.get("labels") == {"project_id": "cost-center-1"}


@pytest.mark.parametrize(
    ("model", "expected_api"),
    [
        ("lyria-002", "lyria_predict"),
        ("vertex_ai/lyria-002", "lyria_predict"),
        ("lyria-3-clip-preview", "lyria_interactions"),
        ("lyria-3-pro-preview", "lyria_interactions"),
    ],
)
def test_get_vertex_ai_lyria_model_info_resolves_audio_api(model, expected_api):
    from litellm.llms.vertex_ai.common_utils import get_vertex_ai_lyria_model_info

    model_info = get_vertex_ai_lyria_model_info(model=model)

    assert model_info is not None
    assert model_info["vertex_ai_audio_api"] == expected_api


@pytest.mark.parametrize("model", ["en-US-Studio-O", "gemini-2.5-flash-preview-tts", "chirp-3-hd-charon"])
def test_get_vertex_ai_lyria_model_info_is_none_for_non_lyria_speech_models(model):
    from litellm.llms.vertex_ai.common_utils import get_vertex_ai_lyria_model_info

    assert get_vertex_ai_lyria_model_info(model=model) is None


@pytest.fixture
def host_zone(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    "host_zone", ["UTC", "America/Los_Angeles", "Asia/Kolkata", "Pacific/Kiritimati"], indirect=True
)
@pytest.mark.parametrize(
    ("vertex_datetime", "utc_epoch"),
    [
        ("2024-12-04T21:53:12.120184Z", 1733349192),
        ("2026-10-08T23:41:07.902Z", 1791502867),
        ("2026-01-15T08:00:00.000000Z", 1768464000),
        ("2026-09-09T21:39:16Z", 1788989956),
        ("2026-10-09T08:19:53.576944123Z", 1791533993),
    ],
)
@pytest.mark.usefixtures("host_zone")
@pytest.mark.skipif(not hasattr(time, "tzset"), reason="switching the process timezone needs time.tzset()")
def test_convert_vertex_datetime_to_openai_datetime_is_the_utc_epoch_on_any_host_zone(
    vertex_datetime: str, utc_epoch: int
) -> None:
    assert convert_vertex_datetime_to_openai_datetime(vertex_datetime) == utc_epoch


@pytest.mark.parametrize(
    ("base_model", "vertex_counted_tokens"),
    [(None, None), ("gemini-3.8-flash", 7)],
    ids=["model_garden_route", "gemini_base_model"],
)
@pytest.mark.asyncio
async def test_vertex_ai_token_counter_routes_like_generate_content(
    base_model: str | None, vertex_counted_tokens: int | None
):
    from litellm.llms.vertex_ai.common_utils import VertexAITokenCounter

    with patch(
        "litellm.llms.vertex_ai.count_tokens.handler.VertexAITokenCounter.acount_tokens",
        new=AsyncMock(return_value={"totalTokens": 7}),
    ):
        result: Final = await VertexAITokenCounter().count_tokens(
            model_to_use="xai/grok-4.20-non-reasoning",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "vertex_project": "test-project",
                    "vertex_location": "global",
                    **({} if base_model is None else {"base_model": base_model}),
                }
            },
            request_model="vertex_ai/xai/grok-4.20-non-reasoning",
        )

    assert (None if result is None else result.total_tokens) == vertex_counted_tokens


def _named_branch(value: str) -> dict[str, JsonValue]:
    return {"properties": {"name": {"const": value}}}


def _object_with_properties(required: str) -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "required": [required],
    }


def test_map_function_keeps_type_list_anyof_branches_and_leaves_caller_tools_alone():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "retrieve",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "capabilities": {
                            "type": "array",
                            "items": {
                                "type": ["object", "null"],
                                "anyOf": [_named_branch("People"), _named_branch("Email")],
                                "required": ["name"],
                            },
                        }
                    },
                },
            },
        }
    ]
    caller_tools: Final = copy.deepcopy(tools)

    mapped: Final = VertexGeminiConfig()._map_function(tools, {})

    assert mapped[0]["function_declarations"][0]["parameters"]["properties"]["capabilities"]["items"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": [value]}},
                "required": ["name"],
                "nullable": True,
            }
            for value in ("People", "Email")
        ]
    }
    assert tools == caller_tools


def _tool(name: str, properties: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}}


def test_map_function_keeps_a_const_pinned_next_to_a_tool_whose_type_list_enum_has_anyof_branches():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    choice: Final[JsonValue] = {
        "type": ["string", "null"],
        "enum": [f"value_{i:02d}" for i in range(40)],
        "anyOf": [{"minLength": i} for i in range(1, 9)],
    }

    mapped: Final = VertexGeminiConfig()._map_function(
        [_tool("set_mode", {"mode": {"const": "fast"}}), _tool("pick", {"choice": choice})], {}
    )

    assert mapped[0]["function_declarations"][0]["parameters"]["properties"]["mode"] == {
        "type": "string",
        "enum": ["fast"],
    }


def _catalog_entry(statuses: int) -> dict[str, JsonValue]:
    return {
        "type": ["object", "null"],
        "properties": {
            "status": {"type": "string", "enum": [f"status_value_{i:02d}" for i in range(statuses)]},
            "kind": {"type": "string"},
        },
        "anyOf": [{"properties": {"kind": {"const": f"kind_{i}"}}} for i in range(6)],
    }


@pytest.mark.parametrize(("statuses", "branches"), [(3, 6), (50, 1)])
def test_map_function_merges_anyof_branches_only_while_their_enum_copies_leave_consts_pinned(
    statuses: int, branches: int
) -> None:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    mapped: Final = VertexGeminiConfig()._map_function(
        [_tool("set_mode", {"mode": {"const": "v2-strict"}}), _tool("catalog", {"entry": _catalog_entry(statuses)})],
        {},
    )

    declarations: Final = mapped[0]["function_declarations"]
    assert declarations[0]["parameters"]["properties"]["mode"] == {"type": "string", "enum": ["v2-strict"]}
    assert len(declarations[1]["parameters"]["properties"]["entry"]["anyOf"]) == branches


_OPTIONS_A_TYPE_LIST_DROPS: Final[dict[str, JsonValue]] = {
    "type": "array",
    "items": {
        "type": ["object", "null"],
        "anyOf": [{"properties": {"name": {"const": f"capability_{i:02d}"}}} for i in range(16)],
    },
}
_PARENT_FIELDS_A_SINGLE_TYPE_DROPS: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["status_value_a", "status_value_b", "status_value_c"]},
        "kind": {"type": "string"},
    },
    "anyOf": [{"properties": {"kind": {"const": "kind_0"}}}],
}


@pytest.mark.parametrize(
    "field",
    [_OPTIONS_A_TYPE_LIST_DROPS, _PARENT_FIELDS_A_SINGLE_TYPE_DROPS],
    ids=["type_list_options", "single_type_parent_fields"],
)
def test_map_function_keeps_consts_pinned_when_an_anyof_merge_would_send_enums_todays_output_drops(
    field: dict[str, JsonValue],
) -> None:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    region: Final[JsonValue] = {"type": "string", "enum": [f"region_{i:02d}".ljust(32, "x") for i in range(61)]}

    mapped: Final = VertexGeminiConfig()._map_function(
        [
            _tool("lookup", {"field": field}),
            _tool("pick_region", {"region": region}),
            _tool("set_mode", {"mode": {"const": "v2-strict"}}),
        ],
        {},
    )

    assert enums_fit(TypeAdapter(JsonValue).validate_python(mapped))
    assert mapped[0]["function_declarations"][2]["parameters"]["properties"]["mode"] == {
        "type": "string",
        "enum": ["v2-strict"],
    }


_ENTRY_PROPERTIES: Final[dict[str, JsonValue]] = {
    "kind": {"type": "string"},
    **{f"field_{i}": {"type": "string", "description": "x" * 40} for i in range(10)},
}


def _entry_whose_merge_adds_about_6_kb() -> dict[str, JsonValue]:
    return {
        "type": ["object", "null"],
        "properties": copy.deepcopy(_ENTRY_PROPERTIES),
        "anyOf": [{"description": f"kind {i}", "properties": {"kind": {"const": f"kind_{i}"}}} for i in range(8)],
    }


def test_map_function_shares_one_anyof_merge_budget_across_the_request_tools():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    mapped: Final = VertexGeminiConfig()._map_function(
        [_tool(f"tool_{n}", {"entry": _entry_whose_merge_adds_about_6_kb()}) for n in range(4)], {}
    )

    entries: Final = [
        declaration["parameters"]["properties"]["entry"] for declaration in mapped[0]["function_declarations"]
    ]
    assert [len(merged["anyOf"]) for merged in entries] == [8, 1, 1, 1]
    assert entries[1] == {"anyOf": [{"type": "object", "properties": _ENTRY_PROPERTIES, "nullable": True}]}


def test_forced_bare_root_unions_share_one_anyof_merge_budget_across_the_declarations():
    declarations: Final = [
        {
            "name": f"tool_{n}",
            "parametersJsonSchema": {
                "anyOf": [
                    {"type": "object", "properties": {"entry": _entry_whose_merge_adds_about_6_kb()}},
                    {"type": "object", "properties": {"other": {"type": "string"}}},
                ]
            },
        }
        for n in range(4)
    ]

    converted: Final = with_forced_bare_root_unions_on_parameters(
        [{"function_declarations": declarations}], {"functionCallingConfig": {"mode": "ANY"}}, False
    )

    entries: Final = [
        declaration["parameters"]["anyOf"][0]["properties"]["entry"]
        for declaration in converted[0]["function_declarations"]
    ]
    assert [len(merged["anyOf"]) for merged in entries] == [8, 1, 1, 1]


def test_forced_bare_root_unions_skip_anyof_merges_whose_enum_copies_pass_the_request_limit():
    region: Final[JsonValue] = {"type": "string", "enum": [f"region_{i:02d}".ljust(32, "x") for i in range(61)]}
    pinned_tool: Final[JsonValue] = {
        "function_declarations": [
            {
                "name": "pick_region",
                "parameters": {"type": "object", "properties": {"region": region, "mode": {"enum": ["v2-strict"]}}},
            }
        ]
    }
    forced_tool: Final[JsonValue] = {
        "function_declarations": [
            {
                "name": "lookup",
                "parametersJsonSchema": {
                    "anyOf": [
                        {"type": "object", "properties": {"field": _PARENT_FIELDS_A_SINGLE_TYPE_DROPS}},
                        {"type": "object", "properties": {"other": {"type": "string"}}},
                    ]
                },
            }
        ]
    }

    converted: Final = with_forced_bare_root_unions_on_parameters(
        [pinned_tool, forced_tool], {"functionCallingConfig": {"mode": "ANY"}}, False
    )

    assert enums_fit(converted)
    assert converted[0] == pinned_tool
    assert "parameters" in converted[1]["function_declarations"][0]


def test_map_function_types_each_const_it_sends_unpinned_by_its_value():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    region: Final[JsonValue] = {"type": "string", "enum": [f"region_{i:02d}".ljust(32, "x") for i in range(61)]}
    mapped: Final = VertexGeminiConfig()._map_function(
        [
            _tool("lookup", {"field": _OPTIONS_A_TYPE_LIST_DROPS}),
            _tool("pick_region", {"region": region}),
            _tool(
                "set_mode",
                {
                    "mode": {"const": "v2-strict".ljust(60, "x")},
                    "version": {"const": "a", "enum": ["a", 1]},
                    "retries": {"const": 3},
                },
            ),
        ],
        {},
    )

    declarations: Final = mapped[0]["function_declarations"]
    branches: Final = declarations[0]["parameters"]["properties"]["field"]["items"]["anyOf"]
    assert branches == [{"type": "object", "properties": {"name": {"type": "string"}}, "nullable": True}]
    assert declarations[2]["parameters"]["properties"] == {
        "mode": {"type": "string"},
        "version": {"type": "string"},
        "retries": {"type": "integer"},
    }


@pytest.mark.parametrize(
    ("field", "expected_branches"),
    [
        (
            {"type": ["string", "integer"], "anyOf": [{"const": "a"}, {"const": 1}]},
            [{"type": "string"}, {"type": "integer"}],
        ),
        (
            {"type": ["number", "boolean"], "anyOf": [{"const": True}, {"const": 2.5}]},
            [{"type": "boolean"}, {"type": "number"}],
        ),
        (
            {"type": ["object", "string"], "anyOf": [{"const": "a"}, {"properties": {"x": {"type": "string"}}}]},
            [{"type": "string"}, {"type": "object", "properties": {"x": {"type": "string"}}}],
        ),
        (
            {"type": ["string", "integer"], "anyOf": [{"const": "a"}, {"const": "b"}, {"const": 7}]},
            [{"type": "string"}, {"type": "integer"}],
        ),
        (
            {"type": ["string", "null"], "anyOf": [{"const": "a"}, {"const": "b"}]},
            [{"type": "string"}],
        ),
    ],
    ids=["string_integer", "number_boolean", "object_string", "same_type_consts", "string_null"],
)
def test_build_vertex_schema_sends_each_listed_type_once_for_unpinned_const_options(
    field: JsonValue, expected_branches: list[JsonValue]
):
    built: Final = build_vertex_schema({"type": "object", "properties": {"field": field}}, pin_consts=False)

    assert built["properties"]["field"] == {"anyOf": expected_branches}


@pytest.mark.parametrize("object_type", ["object", ["object"], ["object", "null"]], ids=str)
def test_build_vertex_schema_moves_fields_next_to_anyof_into_each_branch(object_type: str | list[str]):
    nullable: Final = {"nullable": True} if "null" in object_type else {}

    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": object_type,
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                    "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [{**_object_with_properties("a"), **nullable}, {**_object_with_properties("b"), **nullable}]
    }


def test_build_vertex_schema_moves_scalar_fields_next_to_anyof_into_each_branch():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": "string",
                    "description": "A short code",
                    "pattern": "^a",
                    "nullable": True,
                    "anyOf": [{"maxLength": 3}, {"maxLength": 5}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {"type": "string", "description": "A short code", "pattern": "^a", "nullable": True, "maxLength": 3},
            {"type": "string", "description": "A short code", "pattern": "^a", "nullable": True, "maxLength": 5},
        ],
    }


def _with_union_keyword(schema: JsonValue, keyword: str) -> JsonValue:
    match schema:
        case dict():
            return {
                (keyword if key == "oneOf" else key): _with_union_keyword(value, keyword) for key, value in schema.items()
            }
        case list():
            return [_with_union_keyword(item, keyword) for item in schema]
        case _:
            return schema


_ONEOF_TWO_OBJECTS: Final[list[JsonValue]] = [
    {"properties": {"a": {"type": "string"}}},
    {"properties": {"b": {"type": "string"}}},
]


@pytest.mark.parametrize(
    "field",
    [
        {"type": "object", "required": ["a"], "oneOf": _ONEOF_TWO_OBJECTS},
        {"type": ["object", "null"], "required": ["a"], "oneOf": _ONEOF_TWO_OBJECTS},
        {"type": "array", "items": {"type": "object", "required": ["a"], "oneOf": _ONEOF_TWO_OBJECTS}},
        {"type": "object", "properties": {"x": {"type": "string"}}, "oneOf": [{"required": ["x"]}, {}]},
        {"type": "string", "oneOf": [{"enum": ["red"]}, {"enum": ["blue"]}]},
        {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        {"oneOf": [True, {"type": "string"}]},
        {
            "type": "object",
            "required": ["id"],
            "properties": {"id": {"type": "string"}},
            "oneOf": [{"oneOf": _ONEOF_TWO_OBJECTS}],
        },
    ],
    ids=[
        "object",
        "nullable_object",
        "array_items",
        "required_only_branches",
        "enum_branches",
        "scalar",
        "true",
        "nested",
    ],
)
def test_build_vertex_schema_sends_a_oneof_field_as_the_anyof_it_matches(field: JsonValue):
    schema: Final = {"type": "object", "properties": {"field": field}}

    built: Final = build_vertex_schema(schema)

    assert '"anyOf"' in json.dumps(built)
    assert built == build_vertex_schema(_with_union_keyword(schema, "anyOf"))


def test_build_vertex_schema_defines_every_required_name_of_a_oneof_object_field():
    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"f": {"type": "object", "required": ["a"], "oneOf": _ONEOF_TWO_OBJECTS}}}
    )

    assert built["properties"]["f"] == {
        "anyOf": [
            {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}},
            {"type": "object", "properties": {"b": {"type": "string"}}},
        ]
    }


def test_build_vertex_schema_sends_a_pydantic_discriminated_union_as_anyof_branches():
    card: Final = {
        "type": "object",
        "properties": {"kind": {"const": "card", "type": "string"}, "number": {"type": "string"}},
        "required": ["kind", "number"],
    }
    bank: Final = {
        "type": "object",
        "properties": {"kind": {"const": "bank", "type": "string"}, "iban": {"type": "string"}},
        "required": ["kind", "iban"],
    }

    built: Final = build_vertex_schema(
        {
            "$defs": {"Card": card, "Bank": bank},
            "type": "object",
            "properties": {
                "payment": {
                    "discriminator": {"propertyName": "kind"},
                    "oneOf": [{"$ref": "#/$defs/Card"}, {"$ref": "#/$defs/Bank"}],
                }
            },
            "required": ["payment"],
        }
    )

    assert [branch["properties"]["kind"]["enum"] for branch in built["properties"]["payment"]["anyOf"]] == [
        ["card"],
        ["bank"],
    ]
    assert [branch["required"] for branch in built["properties"]["payment"]["anyOf"]] == [
        ["kind", "number"],
        ["kind", "iban"],
    ]


@pytest.mark.parametrize(
    "field, expected",
    [
        (
            {"type": "object", "anyOf": [{"properties": {"a": {"type": "string"}}}], "oneOf": _ONEOF_TWO_OBJECTS},
            {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}]},
        ),
        (
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "oneOf": []},
            {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
        ),
        (
            {"type": "object", "properties": {"oneOf": {"type": "string"}}, "default": {"oneOf": [{"a": 1}]}},
            {"type": "object", "properties": {"oneOf": {"type": "string"}}, "default": {"oneOf": [{"a": 1}]}},
        ),
    ],
    ids=["next_to_anyof", "empty", "property_name_and_default_data"],
)
def test_build_vertex_schema_keeps_todays_output_where_oneof_has_no_anyof_to_become(
    field: JsonValue, expected: JsonValue
):
    built: Final = build_vertex_schema({"type": "object", "properties": {"field": field}})

    assert built["properties"]["field"] == expected


def test_build_vertex_schema_keeps_todays_output_for_a_oneof_at_the_schema_root():
    branches: Final[list[JsonValue]] = [
        {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
        {"type": "object", "properties": {"y": {"type": "integer"}}, "required": ["y"]},
    ]

    built: Final = build_vertex_schema({"oneOf": branches})

    assert "anyOf" not in built
    assert "oneOf" not in built


@pytest.mark.parametrize("keyword", ["oneOf", "anyOf"])
def test_build_vertex_schema_sends_untyped_properties_next_to_union_branches_as_an_object(keyword: str):
    contact: Final = {
        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
        keyword: [{"required": ["email"]}, {"required": ["phone"]}],
    }

    built: Final = build_vertex_schema({"type": "object", "properties": {"contact": contact}})

    assert built == build_vertex_schema({"type": "object", "properties": {"contact": {**contact, "type": "object"}}})
    assert [(list(branch["properties"]), branch["required"]) for branch in built["properties"]["contact"]["anyOf"]] == [
        (["email", "phone"], ["email"]),
        (["email", "phone"], ["phone"]),
    ]


@pytest.mark.parametrize(
    "other_branch, key, value",
    [({"type": "null"}, "nullable", True), ({"type": "string"}, "type", "string")],
    ids=["null", "string"],
)
def test_build_vertex_schema_keeps_a_non_object_anyof_branch_next_to_untyped_properties(
    other_branch: JsonValue, key: str, value: JsonValue
):
    email: Final = {"properties": {"email": {"type": "string"}}}

    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"contact": {**email, "anyOf": [email, other_branch]}}}
    )

    assert any(branch.get(key) == value for branch in built["properties"]["contact"]["anyOf"])


_BIG_OBJECT: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {f"p{index}": {"type": "string", "description": "d" * 300} for index in range(30)},
    "required": ["p0"],
}


@pytest.mark.parametrize(
    "field, branches",
    [
        ({"properties": {"email": {"type": "string"}}}, [{"properties": {"a": {}}}, {"type": "null"}]),
        ({"properties": {"email": {"type": "string"}}}, [{"properties": {"a": {}}}, {"type": "string"}]),
        (_BIG_OBJECT, [{"required": ["p1"]}, {"required": ["p2"]}, {"required": ["p3"]}]),
    ],
    ids=["null_branch", "string_branch", "over_merge_budget"],
)
def test_build_vertex_schema_keeps_todays_output_where_oneof_cannot_carry_the_node_fields(
    field: dict[str, JsonValue], branches: list[JsonValue]
):
    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"field": {**field, "oneOf": branches}}}
    )

    assert built == build_vertex_schema({"type": "object", "properties": {"field": field}})
    assert built["properties"]["field"]["properties"]


def test_map_function_sends_oneof_tool_branches_and_leaves_caller_tools_alone():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    tools: Final = [
        _tool("record_it", {"f": {"type": ["object", "null"], "required": ["a"], "oneOf": _ONEOF_TWO_OBJECTS}})
    ]
    caller_tools: Final = copy.deepcopy(tools)

    mapped: Final = VertexGeminiConfig()._map_function(tools, {})

    assert mapped[0]["function_declarations"][0]["parameters"]["properties"]["f"] == {
        "anyOf": [
            {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}, "nullable": True},
            {"type": "object", "properties": {"b": {"type": "string"}}, "nullable": True},
        ]
    }
    assert tools == caller_tools


def test_build_vertex_schema_keeps_object_fields_off_a_scalar_anyof_branch():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {"field": {"type": "string", "maxItems": 3, "anyOf": [{"maxLength": 3}]}},
        }
    )

    assert built["properties"]["field"] == {"anyOf": [{"type": "string", "maxLength": 3}]}


def test_build_vertex_schema_keeps_the_integer_enum_without_null_on_an_anyof_branch():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {"field": {"type": ["integer", "null"], "enum": [1, 2, None], "anyOf": [{"minimum": 0}]}},
        },
        send_integer_enums=True,
    )

    assert built["properties"]["field"] == {
        "anyOf": [{"type": "integer", "enum": ["1", "2"], "minimum": 0, "nullable": True}]
    }


def test_build_vertex_schema_unions_required_and_lets_a_branch_override_a_property():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": "object",
                    "required": ["a", "b"],
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                    "anyOf": [
                        {"required": ["b", "c"], "properties": {"b": {"type": "integer"}, "c": {"type": "string"}}}
                    ],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "integer"}, "c": {"type": "string"}},
                "required": ["a", "b", "c"],
            }
        ]
    }


def test_build_vertex_schema_narrows_a_property_and_its_items_a_branch_restates():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": ["object", "null"],
                    "properties": {"size": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}},
                    "anyOf": [{"properties": {"size": {"minimum": 1}, "tags": {"items": {"maxLength": 5}}}}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "size": {"type": "integer", "minimum": 1},
                    "tags": {"type": "array", "items": {"type": "string", "maxLength": 5}},
                },
                "nullable": True,
            }
        ]
    }


def test_build_vertex_schema_sends_fields_next_to_anyof_once_when_a_branch_allows_anything():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "anyOf": [{"description": "any value"}, {"maxLength": 1}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {"anyOf": [{"type": "string", "minLength": 1, "nullable": True}]}


def test_build_vertex_schema_drops_required_names_a_branch_does_not_define():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": ["object", "null"],
                    "required": ["name"],
                    "anyOf": [
                        _named_branch("People"),
                        {"properties": {"other": {"type": "string"}}},
                        {"maxProperties": 2},
                    ],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": ["People"]}},
                "required": ["name"],
                "nullable": True,
            },
            {"type": "object", "properties": {"other": {"type": "string"}}, "nullable": True},
            {"type": "object", "maxProperties": 2, "nullable": True},
        ]
    }


def test_build_vertex_schema_copies_an_untyped_branch_once_per_listed_type():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": ["object", "string"],
                    "anyOf": [{"properties": {"a": {"type": "string"}}, "maxLength": 3}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}, "maxLength": 3},
            {"type": "string", "maxLength": 3},
        ]
    }


@pytest.mark.parametrize(
    ("type_list", "branches", "expected"),
    [
        (
            ["string", "integer"],
            [{"type": "string", "enum": ["x"]}, {"type": "integer", "minimum": 1}],
            [{"type": "string", "enum": ["x"]}, {"type": "integer", "minimum": 1}],
        ),
        (
            ["object", "null"],
            [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "null"}],
            [{"type": "object", "properties": {"a": {"type": "string"}}, "nullable": True}],
        ),
        (
            ["object", "null"],
            [{"type": ["object", "null"], "properties": {"a": {"type": "string"}}}],
            [{"type": "object", "properties": {"a": {"type": "string"}}, "nullable": True}],
        ),
        (["number", "null"], [{"type": "integer", "minimum": 1}], [{"type": "integer", "minimum": 1}]),
        (["integer", "null"], [{"type": "number", "minimum": 1}], [{"type": "integer", "minimum": 1}]),
        (
            ["object", "null"],
            [{"type": "string"}, {"properties": {"a": {"type": "string"}}}],
            [{"type": "object", "properties": {"a": {"type": "string"}}, "nullable": True}],
        ),
    ],
    ids=[
        "two_primitives",
        "null_branch",
        "branch_type_list",
        "narrower_branch_type",
        "wider_branch_type",
        "type_outside_the_list",
    ],
)
def test_build_vertex_schema_keeps_a_typed_branch_on_its_own_type(
    type_list: list[str], branches: list[JsonValue], expected: list[JsonValue]
):
    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"field": {"type": type_list, "anyOf": branches}}}
    )

    assert built["properties"]["field"] == {"anyOf": expected}


def test_build_vertex_schema_lets_a_branch_override_a_field_next_to_anyof():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {"type": "array", "items": {"type": "string"}, "minItems": 1, "anyOf": [{"minItems": 2}]}
            },
        }
    )

    assert built["properties"]["field"] == {"anyOf": [{"type": "array", "items": {"type": "string"}, "minItems": 2}]}


def test_build_vertex_schema_cleans_every_branch_a_shared_property_moved_into():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": "object",
                    "properties": {"shared": {"type": "string", "x-internal": True}},
                    "anyOf": [{"required": ["shared"]}, {"properties": {"other": {"type": "string"}}}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {"type": "object", "properties": {"shared": {"type": "string"}}, "required": ["shared"]},
            {"type": "object", "properties": {"shared": {"type": "string"}, "other": {"type": "string"}}},
        ]
    }


def test_build_vertex_schema_unwraps_a_one_item_type_list():
    built: Final = build_vertex_schema({"type": "object", "properties": {"field": {"type": ["string"]}}})

    assert built["properties"]["field"] == {"type": "string"}


def test_build_vertex_schema_clears_empty_strings_from_an_enum_on_a_merged_anyof_branch():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {"field": {"type": "string", "anyOf": [{"enum": ["", "a"]}, {"maxLength": 3}]}},
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [{"type": "string", "enum": [None, "a"]}, {"type": "string", "maxLength": 3}]
    }


@pytest.mark.parametrize(
    "type_list, branches, expected",
    [
        (
            ["string", "null"],
            [{"enum": ["a", 1, True]}, {"enum": [1, 2]}, {"maxLength": 2}],
            [{"type": "string", "enum": ["a"], "nullable": True}, {"type": "string", "maxLength": 2, "nullable": True}],
        ),
        (
            ["integer", "null"],
            [{"enum": [1.0]}, {"enum": [2.5]}, {"maximum": 0}],
            [{"type": "integer", "nullable": True}, {"type": "integer", "maximum": 0, "nullable": True}],
        ),
    ],
    ids=["string", "integer_valued_float"],
)
def test_build_vertex_schema_keeps_only_the_enum_values_a_merged_branch_type_can_hold(
    type_list: list[str], branches: list[JsonValue], expected: list[JsonValue]
):
    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"field": {"type": type_list, "anyOf": branches}}}
    )

    assert built["properties"]["field"] == {"anyOf": expected}


def test_build_vertex_schema_keeps_a_nested_required_list_to_the_properties_it_names():
    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                "field": {
                    "type": ["object", "null"],
                    "properties": {
                        "inner": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
                    },
                    "anyOf": [{"properties": {"inner": {"required": ["y"]}}}],
                }
            },
        }
    )

    assert built["properties"]["field"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"inner": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}},
                "nullable": True,
            }
        ]
    }


@pytest.mark.parametrize(
    ("field", "sent"),
    [
        ({"type": "string", "anyOf": [True, {"maxLength": 3}]}, {"anyOf": [{"type": "string"}]}),
        (
            {"type": ["string", "null"], "anyOf": [True, {"maxLength": 3}]},
            {"anyOf": [{"type": "string", "nullable": True}]},
        ),
        (
            {"type": ["string", "null"], "anyOf": [False, {"maxLength": 3}]},
            {"anyOf": [{"type": "string", "maxLength": 3, "nullable": True}]},
        ),
    ],
    ids=["true_next_to_a_type", "true_next_to_a_type_list", "false_next_to_a_type_list"],
)
def test_build_vertex_schema_sends_no_boolean_anyof_branch(
    field: dict[str, JsonValue], sent: dict[str, JsonValue]
) -> None:
    built: Final = build_vertex_schema({"type": "object", "properties": {"field": field}})

    assert built["properties"]["field"] == sent


def test_build_vertex_schema_counts_anyof_merge_growth_past_the_branches_a_single_type_sends() -> None:
    entry: Final[JsonValue] = {
        "type": "object",
        "properties": {f"field_{i}": {"type": "string"} for i in range(1_000)},
        "anyOf": [{"required": ["field_1"]}],
    }

    built: Final = build_vertex_schema({"type": "object", "properties": {"entry": entry}})

    assert len(json.dumps(built)) < MAX_ANYOF_MERGE_GROWTH_BYTES


def test_build_vertex_schema_skips_anyof_merges_that_copy_enums_past_the_gemini_limit() -> None:
    built: Final = build_vertex_schema(
        {"type": "object", "properties": {"mode": {"const": "v2-strict"}, "entry": _catalog_entry(50)}}
    )

    assert enums_fit(TypeAdapter(JsonValue).validate_python(built))
    assert built["properties"]["mode"] == {"type": "string", "enum": ["v2-strict"]}


@pytest.mark.timeout(10)
def test_build_vertex_schema_stops_merging_nested_anyof_branches_once_they_pass_the_growth_budget():
    leaf: Final[dict[str, JsonValue]] = {"type": "string"}
    nested: Final = reduce(
        lambda inner, _: {
            "type": "object",
            "properties": {"a": inner, "b": {"type": "string"}},
            "anyOf": [{"minProperties": 1}, {"minProperties": 2}, {"minProperties": 3}],
        },
        range(20),
        leaf,
    )

    built: Final = build_vertex_schema({"type": "object", "properties": {"field": nested}})

    assert built["properties"]["field"]["anyOf"][0]["properties"]["b"] == {"type": "string"}
    assert len(repr(built)) < 1_000_000


def test_build_vertex_schema_still_merges_a_small_anyof_after_a_large_one_is_left_unmerged():
    large_branches: Final[JsonValue] = {
        "type": ["object", "null"],
        "anyOf": [
            {"properties": {f"p{side}_{i}": {"type": "string", "description": "x" * 40} for i in range(50)}}
            for side in ("a", "b")
        ],
    }
    ticket_items: Final[JsonValue] = {
        "type": ["object", "null"],
        "anyOf": [_named_branch("People"), _named_branch("Email")],
        "required": ["name"],
    }

    built: Final = build_vertex_schema(
        {
            "type": "object",
            "properties": {
                **{f"large_{k}": copy.deepcopy(large_branches) for k in range(30)},
                "capabilities": ticket_items,
            },
        }
    )

    assert built["properties"]["large_29"] == {"anyOf": [{"type": "object", "nullable": True}]}
    assert built["properties"]["capabilities"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": [value]}},
                "required": ["name"],
                "nullable": True,
            }
            for value in ("People", "Email")
        ]
    }


def test_build_vertex_schema_keeps_todays_output_when_a_merge_would_copy_many_properties_into_each_branch():
    properties: Final[dict[str, JsonValue]] = {
        "kind": {"type": "string"},
        **{f"field_{i}": {"type": "string", "description": "x" * 60} for i in range(39)},
    }
    entry: Final[JsonValue] = {
        "type": ["object", "null"],
        "properties": properties,
        "anyOf": [{"properties": {"kind": {"const": f"kind_{i}"}}} for i in range(12)],
    }

    built: Final = build_vertex_schema({"type": "object", "properties": {"entry": entry}})

    assert built["properties"]["entry"] == {"anyOf": [{"type": "object", "properties": properties, "nullable": True}]}


def test_build_vertex_schema_gives_up_on_a_wide_anyof_merge_without_building_every_branch():
    wide: Final[JsonValue] = {
        "type": ["string", "null"],
        "enum": [f"v{i:04d}" for i in range(2_000)],
        "anyOf": [{"minLength": i} for i in range(1_000)],
    }
    tracemalloc.start()
    try:
        built: Final = build_vertex_schema({"type": "object", "properties": {"field": wide}})
        peak: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert built["properties"]["field"] == {"anyOf": [{"type": "string", "nullable": True}]}
    assert peak < 4 * 1024 * 1024


@pytest.mark.timeout(10)
def test_const_and_enum_walks_end_on_a_schema_that_contains_itself() -> None:
    node: Final[dict[str, JsonValue]] = {"type": "object"}
    node["properties"] = {  # rebind-ok: a schema that contains itself needs a store after it exists
        "left": node,
        "right": node,
        "kind": {"type": "string", "enum": ["x" * 2001]},
    }

    assert has_const(node) is False
    assert enums_fit(node) is False


def test_const_and_enum_walks_keep_memory_flat_on_a_deep_schema_with_many_branches() -> None:
    wide: Final[JsonValue] = {"anyOf": [{"not": {}} for _ in range(20_000)]}
    schema: Final = reduce(lambda inner, _: {"not": inner}, range(64), wide)
    tracemalloc.start()
    try:
        answers: Final = (has_const(schema), enums_fit(schema))
        peak: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert answers == (False, True)
    assert peak < 8 * 1024 * 1024


@pytest.mark.timeout(10)
def test_enum_budget_answers_fast_when_one_huge_enum_value_repeats_across_branches() -> None:
    huge: Final = "x" * (8 * 1024 * 1024)

    assert enums_fit({"anyOf": [{"type": "string", "enum": [huge]} for _ in range(20_000)]}) is False


def test_an_alias_still_inherits_the_flags_that_predate_the_gemini_row_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
    from litellm.llms.vertex_ai.common_utils import _gemini_catalog_flag

    target, alias = "gemini/gemini-3-custom", "gemini/custom-latest"
    row: Final = AliasedCostEntry({"supports_explicit_context_caching": False}, (target, alias))
    monkeypatch.setitem(litellm.model_cost, target, row)
    monkeypatch.setitem(litellm.model_cost, alias, row)

    assert _gemini_catalog_flag(alias, "supports_explicit_context_caching", "gemini") is False


@pytest.mark.parametrize("key", ["gemini_supports_media_resolution", "gemini_supports_global_media_resolution"])
@pytest.mark.parametrize("row_value", [True, False])
def test_an_alias_inherits_the_media_resolution_flags_of_the_row_it_serves(
    monkeypatch: pytest.MonkeyPatch, key: str, row_value: bool
) -> None:
    from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
    from litellm.llms.vertex_ai.common_utils import _gemini_catalog_flag

    target, alias = "gemini/gemini-nano-banana-custom", "gemini/nano-banana-custom-latest"
    row: Final = AliasedCostEntry({"mode": "image_generation", key: row_value}, (target, alias))
    monkeypatch.setitem(litellm.model_cost, target, row)
    monkeypatch.setitem(litellm.model_cost, alias, row)

    assert _gemini_catalog_flag(alias, key, "gemini") is row_value


@pytest.mark.parametrize(
    "with_boolean_subschemas, equivalent",
    [
        pytest.param(
            {"type": "object", "properties": {"anything": True, "name": {"type": "string"}}, "required": ["anything"]},
            {"type": "object", "properties": {"anything": {}, "name": {"type": "string"}}, "required": ["anything"]},
            id="a true property accepts any value like an empty schema",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"blocked": False, "name": {"type": "string"}},
                "required": ["blocked", "name"],
            },
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            id="a false property is dropped along with its required entry",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"blocked": False, "name": {"type": "string"}, "age": {"type": "integer"}},
                "propertyOrdering": ["blocked", "name", "age"],
            },
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "propertyOrdering": ["name", "age"],
            },
            id="a false property is dropped from an explicit property ordering",
        ),
        pytest.param(
            {"type": "object", "properties": {"tags": {"type": "array", "items": True}}},
            {"type": "object", "properties": {"tags": {"type": "array", "items": {}}}},
            id="true items accept any value like an empty schema",
        ),
        pytest.param(
            {"type": "object", "properties": {"source": {"anyOf": [{"type": "string"}, True, False]}}},
            {"type": "object", "properties": {"source": {"anyOf": [{"type": "string"}, {}]}}},
            id="a true branch stays as an empty schema and a false branch is dropped",
        ),
        pytest.param(
            {"type": "object", "properties": {"source": {"description": "where", "anyOf": [False]}}},
            {"type": "object", "properties": {"source": {"description": "where"}}},
            id="a union left with no branches is dropped",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "source": {"oneOf": [{"type": "string"}, {"type": "object", "properties": {"evidence": True}}]}
                },
            },
            {
                "type": "object",
                "properties": {
                    "source": {"oneOf": [{"type": "string"}, {"type": "object", "properties": {"evidence": {}}}]}
                },
            },
            id="a true property nested in a oneOf branch",
        ),
    ],
)
def test_build_vertex_schema_treats_boolean_subschemas_as_their_object_form(
    with_boolean_subschemas: dict[str, object], equivalent: dict[str, object]
) -> None:
    assert build_vertex_schema(with_boolean_subschemas) == build_vertex_schema(equivalent)


def test_build_vertex_schema_sends_a_union_written_with_no_branches_as_written() -> None:
    source: Final = {"description": "where", "anyOf": []}

    built: Final = build_vertex_schema({"type": "object", "properties": {"source": source}})

    assert built["properties"]["source"] == source


def test_gemini_tool_mapping_keeps_a_true_property_nested_in_an_anyof_branch() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {
            "source": {"anyOf": [{"type": "string"}, {"type": "object", "properties": {"evidence": True}}]}
        },
    }
    tools: Final = [{"type": "function", "function": {"name": "browse", "parameters": parameters}}]

    mapped: Final = litellm.GoogleAIStudioGeminiConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gemini-2.5-flash", drop_params=False
    )

    declared: Final = mapped["tools"][0]["function_declarations"][0]["parameters"]
    object_branch: Final = declared["properties"]["source"]["anyOf"][1]
    assert "evidence" in object_branch["properties"]


_NAME_BRANCHES: Final = ({"properties": {"name": {"const": "People"}}}, {"properties": {"name": {"const": "Email"}}})
_NAME_AS_ENUMS: Final = {"enum": ["People", "Email"], "type": "string"}
_UNION: Final = {"type": ["object", "null"], "anyOf": list(_NAME_BRANCHES), "required": ["name"]}
_OTHER_FIELD_BRANCHES: Final = ({"properties": {"y": {"type": "string"}}}, {"properties": {"z": {"type": "string"}}})


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_build_json_schema_declares_a_required_name_from_every_alternatives_keyword(keyword: str) -> None:
    schema: Final = {"type": "object", keyword: list(_NAME_BRANCHES), "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False) == {**schema, "properties": {"name": _NAME_AS_ENUMS}}


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "any_of"])
def test_build_json_schema_leaves_an_untyped_node_gemini_reads_through_its_alternatives_as_sent(keyword: str) -> None:
    schema: Final = {keyword: list(_NAME_BRANCHES), "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False) == schema


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": ["object", "null"], "oneOf": list(_NAME_BRANCHES), "required": ["name"]}, id="null"),
        pytest.param({"type": ["object", "string"], "oneOf": list(_NAME_BRANCHES), "required": ["name"]}, id="string"),
        pytest.param(
            {"type": ["object", "null"], "oneOf": [_NAME_BRANCHES[0], {"type": "null"}], "required": ["name"]},
            id="null-alternative",
        ),
        pytest.param(
            {"type": ["object", "integer"], "oneOf": [_NAME_BRANCHES[0], {"type": "number"}], "required": ["name"]},
            id="integer-matches-number",
        ),
        pytest.param(
            {"type": ["object", "number"], "oneOf": [_NAME_BRANCHES[0], {"type": "integer"}], "required": ["name"]},
            id="number-matches-integer",
        ),
    ],
)
def test_build_json_schema_leaves_a_one_of_a_non_object_value_matches_twice_as_sent(
    schema: dict[str, JsonValue],
) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_leaves_a_definition_only_the_copied_node_alternatives_reach_as_sent() -> None:
    schema: Final = {
        "$defs": {"Item": {"type": "object", "anyOf": list(_NAME_BRANCHES), "required": ["name"]}},
        "type": "object",
        "anyOf": [{"$ref": "#/$defs/Item"}],
        "required": ["name"],
    }

    built: Final = build_json_schema(schema, pin_consts=False)

    assert built["properties"] == {"name": _NAME_AS_ENUMS}
    assert built["$defs"] == schema["$defs"]


def test_build_json_schema_declares_a_one_of_name_on_a_nullable_node_when_null_matches_one_alternative() -> None:
    schema: Final = {"type": ["object", "null"], "oneOf": [_NAME_BRANCHES[0], {"type": "string"}], "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People"], "type": "string"}}


@pytest.mark.parametrize(
    ("schema", "path"),
    [
        (_UNION, ()),
        ({"properties": {"item": _UNION}}, ("properties", "item")),
        ({"items": _UNION}, ("items",)),
        ({"items": [_UNION]}, ("items", 0)),
        ({"prefixItems": [_UNION]}, ("prefixItems", 0)),
        ({"additionalProperties": _UNION}, ("additionalProperties",)),
        ({"$defs": {"Item": _UNION}, "items": {"$ref": "#/$defs/Item"}}, ("$defs", "Item")),
        ({"definitions": {"Item": _UNION}, "items": {"$ref": "#/definitions/Item"}}, ("definitions", "Item")),
        (
            {"$defs": {"Item": _UNION, "List": {"items": {"$ref": "#/$defs/Item"}}}, "$ref": "#/$defs/List"},
            ("$defs", "Item"),
        ),
        ({"properties": {"name": {"type": "string"}, "item": _UNION}}, ("properties", "item")),
        ({"anyOf": [_UNION]}, ("anyOf", 0)),
        ({"oneOf": [_UNION]}, ("oneOf", 0)),
        ({"type": "object", "anyOf": [_UNION]}, ("anyOf", 0)),
        ({"$defs": {"Item": _UNION}, "anyOf": [{"properties": {"x": {"$ref": "#/$defs/Item"}}}]}, ("$defs", "Item")),
        ({"properties": {"name": {"type": "string"}}, "anyOf": [_UNION]}, ("anyOf", 0)),
        (
            {"properties": {"a": {"items": {"properties": {"b": _UNION}}}}},
            ("properties", "a", "items", "properties", "b"),
        ),
    ],
)
def test_build_json_schema_reaches_every_schema_position(
    schema: dict[str, JsonValue], path: tuple[str | int, ...]
) -> None:
    assert reduce(getitem, path, build_json_schema(schema, pin_consts=False))["properties"] == {"name": _NAME_AS_ENUMS}


def test_build_json_schema_keeps_declared_properties_and_their_definitions() -> None:
    schema: Final = {
        "properties": {"other": {"type": "integer"}, "name": {"type": "string"}, "extra": {"type": "boolean"}},
        "anyOf": [{"properties": {"name": {"const": "People"}, "extra": {"const": True}, "unasked": {"const": 1}}}],
        "required": ["name", "other"],
    }

    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_merges_hoisted_names_into_declared_properties() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"other": {"type": "integer"}},
        "anyOf": [{"properties": {"name": {"const": "People"}, "unasked": {"const": 1}}}],
        "required": ["name", "other"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "other": {"type": "integer"},
        "name": {"enum": ["People"], "type": "string"},
        "unasked": {"enum": [1], "type": "integer"},
    }


def test_build_json_schema_finds_names_through_nested_branches() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [{"oneOf": [{"allOf": [{"properties": {"name": {"type": "string"}}}]}]}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"type": "string"}}


def test_build_json_schema_declares_names_an_all_of_spreads_across_its_branches() -> None:
    schema: Final = {
        "$defs": {"Base": {"properties": {"id": {"type": "string"}}}},
        "allOf": [{"$ref": "#/$defs/Base"}, {"properties": {"x": {"type": "integer"}}}],
        "required": ["id", "x"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "id": {"type": "string"},
        "x": {"type": "integer"},
    }


def test_build_json_schema_declares_alternatives_inside_a_single_all_of_wrapper() -> None:
    schema: Final = {
        "$defs": {"Kind": {"anyOf": list(_NAME_BRANCHES)}},
        "allOf": [{"$ref": "#/$defs/Kind"}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": _NAME_AS_ENUMS}


def test_build_json_schema_declares_alternatives_beside_an_all_of_branch_that_defines_other_names() -> None:
    schema: Final = {
        "allOf": [{"anyOf": list(_NAME_BRANCHES)}, {"properties": {"id": {"type": "string"}}}],
        "required": ["name", "id"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "name": _NAME_AS_ENUMS,
        "id": {"type": "string"},
    }


def test_build_json_schema_leaves_the_branches_of_a_node_it_declares_as_sent() -> None:
    branch: Final = {"anyOf": list(_NAME_BRANCHES), "required": ["name"]}

    built: Final = build_json_schema({"type": "object", "anyOf": [branch], "required": ["name"]}, pin_consts=False)

    assert built["properties"] == {"name": _NAME_AS_ENUMS}
    assert built["anyOf"] == [branch]


@pytest.mark.parametrize("defs_keyword", ["$defs", "definitions"])
def test_build_json_schema_follows_local_refs_into_branches(defs_keyword: str) -> None:
    schema: Final = {
        "type": "object",
        defs_keyword: {"People": _NAME_BRANCHES[0], "Email": _NAME_BRANCHES[1]},
        "anyOf": [{"$ref": f"#/{defs_keyword}/People"}, {"$ref": f"#/{defs_keyword}/Email"}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": _NAME_AS_ENUMS}


@pytest.mark.parametrize(
    ("definition_name", "ref"),
    [("kind/a~b", "#/$defs/kind~1a~0b"), ("kind é", "#/$defs/kind%20%C3%A9")],
    ids=["pointer-escapes", "percent-encoding"],
)
def test_build_json_schema_follows_refs_to_definition_names_with_escaped_characters(
    definition_name: str, ref: str
) -> None:
    schema: Final = {
        "type": "object",
        "$defs": {definition_name: _NAME_BRANCHES[0]},
        "anyOf": [{"$ref": ref}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People"], "type": "string"}}


def test_build_json_schema_stops_at_a_ref_cycle() -> None:
    schema: Final = {
        "$defs": {
            "A": {"anyOf": [{"$ref": "#/$defs/B"}, {"$ref": "#/$defs/A"}]},
            "B": {"anyOf": [{"$ref": "#/$defs/A"}, {"properties": {"name": {"type": "string"}}}]},
        },
        "type": "object",
        "anyOf": [{"$ref": "#/$defs/A"}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"type": "string"}}


def test_build_json_schema_merges_a_ref_two_branches_share_into_one_definition() -> None:
    schema: Final = {
        "$defs": {"Named": {"properties": {"name": {"type": "string"}}}},
        "type": "object",
        "anyOf": [{"allOf": [{"$ref": "#/$defs/Named"}]}, {"allOf": [{"$ref": "#/$defs/Named"}]}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"type": "string"}}


def test_build_json_schema_copies_number_values_gemini_enforces() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [{"properties": {"name": {"const": 1}}}, {"properties": {"name": {"enum": [1.5, "People"]}}}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "name": {"anyOf": [{"enum": [1], "type": "integer"}, {"enum": [1.5, "People"]}]}
    }


def test_build_json_schema_declares_hoisted_names_in_required_order() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"z": {"type": "string"}},
        "anyOf": [{"properties": {"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}}],
        "required": ["c", "z", "a", "c", "b"],
    }

    assert list(build_json_schema(schema, pin_consts=False)["properties"]) == ["z", "c", "a", "b"]


def test_build_json_schema_treats_definitions_with_reordered_keys_as_one() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [
            {"properties": {"name": {"type": "string", "description": "the kind"}}},
            {"properties": {"name": {"description": "the kind", "type": "string"}}},
        ],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "name": {"type": "string", "description": "the kind"}
    }


_KIND_AND_VALUE_BRANCHES: Final = (
    {"properties": {"kind": {"const": "text"}, "value": {"type": "string"}}},
    {"properties": {"kind": {"const": "count"}, "value": {"type": "integer"}}},
)


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {"type": "object", "anyOf": list(_KIND_AND_VALUE_BRANCHES), "required": ["kind", "value"]},
            id="one-branch-pairs-two-names",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [
                    {
                        "properties": {"kind": {"const": "text"}},
                        "anyOf": [{"properties": {"value": {"type": "string"}}}],
                    },
                    {
                        "properties": {"kind": {"const": "count"}},
                        "anyOf": [{"properties": {"value": {"type": "integer"}}}],
                    },
                ],
                "required": ["kind", "value"],
            },
            id="a-nested-branch-pairs-two-names",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"value": {}},
                "anyOf": list(_KIND_AND_VALUE_BRANCHES),
                "required": ["kind", "value"],
            },
            id="pairs-a-name-with-one-the-node-declares",
        ),
    ],
)
def test_build_json_schema_leaves_names_whose_branches_pair_their_values_as_sent(schema: dict[str, JsonValue]) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


_CONTACT_BRANCHES: Final = (
    {"properties": {"kind": {"const": "email"}, "address": {"type": "string"}}, "required": ["address"]},
    {"properties": {"kind": {"const": "phone"}, "number": {"type": "string"}}, "required": ["number"]},
)


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "object", "anyOf": list(_CONTACT_BRANCHES), "required": ["kind"]}, id="inline-branches"),
        pytest.param(
            {
                "type": "object",
                "$defs": {"Email": _CONTACT_BRANCHES[0], "Phone": _CONTACT_BRANCHES[1]},
                "anyOf": [{"$ref": "#/$defs/Email"}, {"$ref": "#/$defs/Phone"}],
                "required": ["kind"],
            },
            id="ref-branches",
        ),
    ],
)
def test_build_json_schema_leaves_a_node_whose_branches_require_other_names_as_sent(
    schema: dict[str, JsonValue],
) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


@pytest.mark.parametrize(
    "branch_rule",
    [
        pytest.param({"additionalProperties": False}, id="closed-branch"),
        pytest.param({"maxProperties": 1}, id="max-properties"),
        pytest.param({"not": {"properties": {"name": {"const": "People"}}}}, id="not"),
        pytest.param({"dependentRequired": {"name": ["note"]}}, id="dependent-required"),
    ],
)
def test_build_json_schema_leaves_a_node_whose_branch_carries_another_rule_as_sent(
    branch_rule: dict[str, JsonValue],
) -> None:
    schema: Final = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "anyOf": [{**_NAME_BRANCHES[0], **branch_rule}, _NAME_BRANCHES[1]],
        "required": ["id", "name"],
    }

    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_leaves_one_of_alternatives_no_value_tells_apart_as_sent() -> None:
    schema: Final = {
        "type": "object",
        "oneOf": [
            {"properties": {"name": {"type": "string"}, "a": {"type": "string"}}},
            {"properties": {"name": {"type": "string"}, "b": {"type": "string"}}},
        ],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_copies_nothing_from_a_branch_an_all_of_arm_keeps_from_being_an_object() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [{**_NAME_BRANCHES[0], "allOf": [{"type": "null"}]}, _NAME_BRANCHES[1]],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["Email"], "type": "string"}}


def test_build_json_schema_keeps_values_of_different_types_as_separate_alternatives() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [{"properties": {"name": {"const": 1}}}, {"properties": {"name": {"const": "People"}}}],
        "required": ["name"],
    }

    assert build_json_schema(schema)["properties"] == {
        "name": {"anyOf": [{"enum": [1], "type": "integer"}, {"enum": ["People"], "type": "string"}]}
    }


def test_build_json_schema_pins_a_const_nested_inside_the_copied_definition() -> None:
    payload: Final = {"type": "object", "properties": {"name": {"const": "People"}}, "required": ["name"]}
    schema: Final = {"type": "object", "anyOf": [{"properties": {"payload": payload}}], "required": ["payload"]}

    copied: Final = build_json_schema(schema, pin_consts=False)["properties"]["payload"]

    assert copied["properties"]["name"] == {"enum": ["People"], "type": "string"}


def _tag_branches(branch_type: JsonValue) -> list[JsonValue]:
    return [{"type": branch_type, "properties": {"tag": {"const": tag}}} for tag in ("a", "b")]


def test_build_json_schema_leaves_a_nullable_node_whose_branches_only_take_objects_as_sent() -> None:
    schema: Final = {"type": ["object", "null"], "anyOf": _tag_branches("object"), "required": ["tag"]}

    assert build_json_schema(schema, pin_consts=False) == schema


@pytest.mark.parametrize(
    ("node_type", "branch_type"),
    [("object", "object"), (["object", "null"], ["object", "null"])],
    ids=["object-node", "nullable-branches"],
)
def test_build_json_schema_declares_a_name_when_branches_take_every_type_the_node_takes(
    node_type: JsonValue, branch_type: JsonValue
) -> None:
    schema: Final = {"type": node_type, "anyOf": _tag_branches(branch_type), "required": ["tag"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"tag": {"enum": ["a", "b"], "type": "string"}}


def test_build_json_schema_reads_the_google_genai_sdk_any_of_as_alternatives() -> None:
    schema: Final = {
        "type": "OBJECT",
        "any_of": [{"properties": {"name": {"enum": ["People"]}}}, {"properties": {"name": {"enum": ["Email"]}}}],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People", "Email"]}}


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {
                "type": "object",
                "properties": {"x": {"properties": {"name": {"const": "a"}}}},
                "anyOf": [{"$ref": "#/properties/x", "properties": {"name": {"type": "string"}}}],
                "required": ["name"],
            },
            id="ref-into-properties",
        ),
        pytest.param(
            {
                "type": "object",
                "$defs": {"Base": {"allOf": [{"properties": {"name": {"const": "a"}}}]}},
                "anyOf": [{"$ref": "#/$defs/Base/allOf/0", "properties": {"name": {"type": "string"}}}],
                "required": ["name"],
            },
            id="ref-below-a-definition",
        ),
    ],
)
def test_build_json_schema_leaves_a_node_whose_branch_points_where_the_copy_cannot_follow_as_sent(
    schema: dict[str, JsonValue],
) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"check": {"type": "object", "properties": {"passed": {"const": True}}}}}],
                "required": ["check"],
            },
            id="nested-in-the-definition",
        ),
        pytest.param(
            {
                "$defs": {"Check": {"type": "object", "properties": {"passed": {"const": True}}}},
                "type": "object",
                "anyOf": [{"properties": {"check": {"$ref": "#/$defs/Check"}}}],
                "required": ["check"],
            },
            id="behind-a-ref-in-the-definition",
        ),
        pytest.param(
            {
                "$defs": {
                    "Check": {"type": "object", "properties": {"result": {"$ref": "#/$defs/Result"}}},
                    "Result": {"type": "object", "properties": {"passed": {"const": True}}},
                },
                "type": "object",
                "anyOf": [{"properties": {"check": {"$ref": "#/$defs/Check"}}}],
                "required": ["check"],
            },
            id="two-refs-deep",
        ),
        pytest.param(
            {
                "$defs": {
                    **{f"Link{index}": {"$ref": f"#/$defs/Link{index + 1}"} for index in range(60)},
                    "Link60": {"type": "object", "properties": {"passed": {"const": True}}},
                },
                "type": "object",
                "anyOf": [{"properties": {"check": {"$ref": "#/$defs/Link0"}}}],
                "required": ["check"],
            },
            id="a-long-ref-chain",
        ),
    ],
)
@pytest.mark.parametrize("pin_consts", [True, False], ids=["pinned", "unpinned"])
def test_build_json_schema_copies_no_definition_holding_a_boolean_value_anywhere(
    schema: dict[str, JsonValue], pin_consts: bool
) -> None:
    assert "properties" not in build_json_schema(schema, pin_consts=pin_consts)


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {"type": "object", "anyOf": list(_NAME_BRANCHES), "not": {"required": ["other"]}, "required": ["name"]},
            id="node-not",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": list(_NAME_BRANCHES),
                "if": {"required": ["name"]},
                "then": {"required": ["why"]},
                "required": ["name"],
            },
            id="node-if",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"name": {"type": "boolean", "not": {"const": False}}}}],
                "required": ["name"],
            },
            id="not-in-the-copy",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"name": {"type": "string", "pattern": "^P"}}}],
                "required": ["name"],
            },
            id="pattern-in-the-copy",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [
                    {"properties": {"name": {"type": "string", "anyOf": [{"enum": ["People"]}, {"enum": ["Email"]}]}}}
                ],
                "required": ["name"],
            },
            id="typed-union-in-the-copy",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"name": {"type": "string", "enum": []}}}, _NAME_BRANCHES[1]],
                "required": ["name"],
            },
            id="empty-enum-in-the-copy",
        ),
    ],
)
def test_build_json_schema_copies_nothing_gemini_would_not_enforce(schema: dict[str, JsonValue]) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_declares_optional_names_only_some_branches_define() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [
            {"properties": {"kind": {"const": "email"}, "address": {"type": "string"}}},
            {"properties": {"kind": {"const": "phone"}, "number": {"type": "string"}}},
        ],
        "required": ["kind"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "kind": {"enum": ["email", "phone"], "type": "string"},
        "address": {"type": "string"},
        "number": {"type": "string"},
    }


def test_build_json_schema_leaves_an_optional_name_whose_value_pairs_with_a_required_one_as_sent() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [
            {"properties": {"kind": {"const": "word"}, "detail": {"type": "string"}}},
            {"properties": {"kind": {"const": "number"}, "detail": {"type": "integer"}}},
        ],
        "required": ["kind"],
    }

    assert build_json_schema(schema, pin_consts=False) == schema


def _long_name_branches(count: int) -> list[JsonValue]:
    return [{"properties": {"name": {"const": f"name-{index:03d}-" + "x" * 20}}} for index in range(count)]


def test_build_json_schema_keeps_the_pinned_schema_when_copies_would_pass_the_enum_budget() -> None:
    schema: Final = {"type": "object", "anyOf": _long_name_branches(40), "required": ["name"]}

    built: Final = build_json_schema(schema)

    assert "properties" not in built
    assert enums_fit(built)
    assert built["anyOf"][0]["properties"]["name"]["enum"] == ["name-000-" + "x" * 20]


_PICK_DEFINITION: Final = {"type": "object", "anyOf": list(_NAME_BRANCHES), "required": ["name"]}


def test_build_json_schema_leaves_a_definition_only_ignored_alternatives_reach_as_sent() -> None:
    schema: Final = {
        "$defs": {"Pick": _PICK_DEFINITION},
        "type": "object",
        "properties": {
            "item": {"type": "object", "properties": {"name": {"type": "string"}}, "anyOf": [{"$ref": "#/$defs/Pick"}]}
        },
        "required": ["item"],
    }

    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_declares_names_in_a_definition_a_checked_position_reaches() -> None:
    schema: Final = {
        "$defs": {"Pick": _PICK_DEFINITION},
        "type": "object",
        "properties": {
            "declared": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "anyOf": [{"$ref": "#/$defs/Pick"}],
            },
            "plain": {"$ref": "#/$defs/Pick"},
        },
    }

    assert build_json_schema(schema, pin_consts=False)["$defs"]["Pick"]["properties"] == {"name": _NAME_AS_ENUMS}


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {
                "type": "object",
                "anyOf": [
                    {"properties": {"kind": {"const": "email"}, "address": {"type": "string"}, "number": False}},
                    {"properties": {"kind": {"const": "phone"}, "number": {"type": "string"}, "address": False}},
                ],
                "required": ["kind"],
            },
            id="variant-forbids-a-field",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"tracking": {"type": "string"}},
                "oneOf": [
                    {"properties": {"method": {"const": "pickup"}, "tracking": False}},
                    {"properties": {"method": {"const": "ship"}}},
                ],
                "required": ["method"],
            },
            id="variant-forbids-a-declared-field",
        ),
        pytest.param(
            {
                "type": "object",
                "oneOf": [{"type": "string"}],
                "allOf": [{"properties": {"kind": {"const": "A"}}}],
                "required": ["kind"],
            },
            id="alternatives-admit-no-object",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [_NAME_BRANCHES[0], {**_NAME_BRANCHES[1], "anyOf": [{"type": "null"}, {"type": "string"}]}],
                "required": ["name"],
            },
            id="nested-alternatives-rule-out-objects",
        ),
        pytest.param(
            {
                "$defs": {"Nothing": {"type": "null"}},
                "type": "object",
                "anyOf": [_NAME_BRANCHES[0], {**_NAME_BRANCHES[1], "$ref": "#/$defs/Nothing"}],
                "required": ["name"],
            },
            id="ref-rules-out-objects",
        ),
        pytest.param(
            {
                "$defs": {"Nothing": {"type": "null"}},
                "type": "object",
                "anyOf": [_NAME_BRANCHES[0], {**_NAME_BRANCHES[1], "allOf": [{"$ref": "#/$defs/Nothing"}]}],
                "required": ["name"],
            },
            id="all-of-ref-rules-out-objects",
        ),
        pytest.param(
            {
                "$defs": {"Nothing": {"type": "null"}},
                "type": "object",
                "anyOf": [
                    _NAME_BRANCHES[0],
                    {**_NAME_BRANCHES[1], "anyOf": [{"type": "object"}], "$ref": "#/$defs/Nothing"},
                ],
                "required": ["name"],
            },
            id="one-of-two-groups-rules-out-objects",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{**_NAME_BRANCHES[0], "allOf": [False]}, _NAME_BRANCHES[1]],
                "required": ["name"],
            },
            id="a-branch-that-matches-nothing",
        ),
    ],
)
def test_build_json_schema_leaves_a_node_no_copy_can_match_exactly_as_sent(schema: dict[str, JsonValue]) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


def test_build_json_schema_copies_only_alternatives_other_than_false() -> None:
    schema: Final = {"type": "object", "anyOf": [_NAME_BRANCHES[0], False], "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People"], "type": "string"}}


@pytest.mark.parametrize(("references", "declared"), [(1, True), (3, False)])
def test_build_json_schema_stops_copying_once_branch_properties_read_pass_the_read_budget(
    references: int, declared: bool
) -> None:
    wide: Final = {
        "properties": {
            "x": {"type": "string"},
            **{f"p{index}": {"type": "string"} for index in range(_JSON_SCHEMA_READ_BUDGET // 2)},
        },
        "not": {"required": ["p0"]},
    }
    schema: Final = {
        "$defs": {"Wide": wide},
        "type": "object",
        "properties": {
            "wide": {"type": "object", "anyOf": [{"$ref": "#/$defs/Wide"}] * references, "required": ["x"]},
            "fixable": _UNION,
        },
    }

    assert ("properties" in build_json_schema(schema, pin_consts=False)["properties"]["fixable"]) is declared


def test_build_json_schema_stops_copying_once_refused_copies_spent_the_copy_budget() -> None:
    shared: Final = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            **{f"field{index}": {"type": "string", "pattern": "x" * 400} for index in range(400)},
        },
    }
    refused: Final = {"type": "object", "anyOf": [{"$ref": "#/$defs/Shared"}], "required": ["name"]}
    schema: Final = {
        "$defs": {"Shared": shared},
        "type": "object",
        "properties": {**{f"refused{index}": refused for index in range(3)}, "fixable": _UNION},
    }

    assert "properties" not in build_json_schema(schema, pin_consts=False)["properties"]["fixable"]


def test_build_json_schema_declares_a_name_its_branches_also_require() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [{**branch, "required": ["name"]} for branch in _NAME_BRANCHES],
        "required": ["name"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": _NAME_AS_ENUMS}


def test_build_json_schema_declares_names_that_vary_in_separate_branch_groups() -> None:
    schema: Final = {
        "allOf": [
            {"anyOf": [{"properties": {"kind": {"const": "text"}}}, {"properties": {"kind": {"const": "count"}}}]},
            {"anyOf": [{"properties": {"value": {"type": "string"}}}, {"properties": {"value": {"type": "integer"}}}]},
        ],
        "required": ["kind", "value"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "kind": {"enum": ["text", "count"], "type": "string"},
        "value": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    }


def test_build_json_schema_declares_a_varying_name_beside_one_every_branch_defines_alike() -> None:
    schema: Final = {
        "type": "object",
        "anyOf": [
            {"properties": {"kind": {"const": "text"}, "value": {"type": "string"}}},
            {"properties": {"kind": {"const": "count"}, "value": {"type": "string"}}},
        ],
        "required": ["kind", "value"],
    }

    assert build_json_schema(schema, pin_consts=False)["properties"] == {
        "kind": {"enum": ["text", "count"], "type": "string"},
        "value": {"type": "string"},
    }


@pytest.mark.parametrize(
    "other",
    [{"type": "null"}, {"type": ["string", "integer"]}, {"type": "NULL"}, {"type": ["STRING", 1]}],
    ids=["null", "type-list", "uppercase", "uppercase-type-list"],
)
def test_build_json_schema_declares_a_name_beside_alternatives_that_cannot_be_objects(other: JsonValue) -> None:
    schema: Final = {"type": ["object", "null"], "anyOf": [_NAME_BRANCHES[0], other], "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People"], "type": "string"}}


@pytest.mark.parametrize("node_type", ["OBJECT", ["OBJECT", "NULL"]], ids=["uppercase", "uppercase-type-list"])
def test_build_json_schema_declares_names_on_nodes_typed_in_uppercase(node_type: JsonValue) -> None:
    schema: Final = {"type": node_type, "anyOf": list(_NAME_BRANCHES), "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": _NAME_AS_ENUMS}


@pytest.mark.parametrize(
    "other",
    [
        {"type": "string", "properties": {"name": {"type": "integer"}}},
        {"type": "string", "anyOf": [{"properties": {"name": {"type": "integer"}}}]},
    ],
    ids=["own-properties", "nested-branch"],
)
def test_build_json_schema_copies_no_definition_from_alternatives_that_cannot_be_objects(other: JsonValue) -> None:
    schema: Final = {"type": "object", "anyOf": [_NAME_BRANCHES[0], other], "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"] == {"name": {"enum": ["People"], "type": "string"}}


def test_build_json_schema_keeps_a_const_definitions_other_keywords() -> None:
    definition: Final = {"type": "string", "description": "the kind", "const": "People"}
    schema: Final = {"type": "object", "anyOf": [{"properties": {"name": definition}}], "required": ["name"]}

    assert build_json_schema(schema, pin_consts=False)["properties"]["name"] == {
        "type": "string",
        "description": "the kind",
        "enum": ["People"],
    }


def test_build_json_schema_declares_names_inside_the_hoisted_copy() -> None:
    schema: Final = {"type": "object", "anyOf": [{"properties": {"item": _UNION}}], "required": ["item"]}

    built: Final = build_json_schema(schema, pin_consts=False)

    assert built["properties"]["item"]["properties"] == {"name": _NAME_AS_ENUMS}
    assert built["anyOf"] == schema["anyOf"]


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, id="plain"),
        pytest.param(
            {
                "properties": {"name": {"type": "string"}},
                "anyOf": [{"required": ["name"]}, {"required": ["other"]}],
            },
            id="required-only-branches",
        ),
        pytest.param(
            {"$defs": {"N": _NAME_BRANCHES[0]}, "properties": {"item": {"$ref": "#/$defs/N", "required": ["name"]}}},
            id="ref-with-sibling-required",
        ),
        pytest.param({"$ref": "#/$defs/N", "anyOf": list(_NAME_BRANCHES), "required": ["name"]}, id="ref-node"),
        pytest.param({"type": "object", "required": ["name"]}, id="declared-nowhere"),
        pytest.param(
            {"type": "object", "anyOf": list(_NAME_BRANCHES), "required": ["unknown"]}, id="not-in-any-branch"
        ),
        pytest.param(
            {"type": "object", "additionalProperties": False, "anyOf": list(_NAME_BRANCHES), "required": ["name"]},
            id="closed-node",
        ),
        pytest.param(
            {
                "type": "object",
                "additionalProperties": {"type": "integer"},
                "anyOf": [{"properties": {"name": {"type": "number"}}}],
                "required": ["name"],
            },
            id="constrained-extra-properties",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": {"name": True}}], "required": ["name"]}, id="boolean-definition"
        ),
        pytest.param({"allOf": list(_NAME_BRANCHES), "required": ["name"]}, id="all-of-unlike-definitions"),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"name": {"type": "string"}}, "anyOf": [_NAME_BRANCHES[0]]}],
                "required": ["name"],
            },
            id="unlike-definitions-on-one-path",
        ),
        pytest.param(
            {
                "type": "object",
                "$defs": {"N": _NAME_BRANCHES[0]},
                "anyOf": [{"$ref": "#/$defs/N", "properties": {"name": {"type": "string"}}}],
                "required": ["name"],
            },
            id="unlike-definitions-beside-a-ref",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"allOf": list(_NAME_BRANCHES)}, _NAME_BRANCHES[0]], "required": ["name"]},
            id="unlike-definitions-under-one-alternative",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [_NAME_BRANCHES[0], {"properties": {"other": {"type": "string"}}}],
                "required": ["name"],
            },
            id="one-alternative-defines-the-name",
        ),
        pytest.param(
            {
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["name"],
                        "anyOf": [_NAME_BRANCHES[0], {"properties": {"other": {}}}],
                    }
                ],
            },
            id="one-nested-alternative-defines-the-name",
        ),
        pytest.param(
            {"type": "object", "anyOf": [_NAME_BRANCHES[0], {"$ref": "#/$defs/Missing"}], "required": ["name"]},
            id="an-alternative-is-a-missing-def",
        ),
        pytest.param(
            {"type": "object", "anyOf": [_NAME_BRANCHES[0], True], "required": ["name"]},
            id="an-alternative-is-not-a-schema",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [
                    reduce(lambda inner, _: {"anyOf": [inner]}, range(DEFAULT_MAX_RECURSE_DEPTH), _NAME_BRANCHES[1]),
                    _NAME_BRANCHES[0],
                ],
                "required": ["name"],
            },
            id="an-alternative-past-the-search-depth",
        ),
        pytest.param({"type": "string", "anyOf": list(_NAME_BRANCHES), "required": ["name"]}, id="node-not-an-object"),
        pytest.param(
            {"type": "STRING", "anyOf": list(_NAME_BRANCHES), "required": ["name"]}, id="node-not-an-object-uppercase"
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [_NAME_BRANCHES[0], {"properties": {"name": {"const": True}}}],
                "required": ["name"],
            },
            id="boolean-const",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": {"name": {"const": None}}}], "required": ["name"]},
            id="null-const",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": {"name": {"const": {"x": 1}}}}], "required": ["name"]},
            id="object-const",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": {"name": {"const": [1]}}}], "required": ["name"]},
            id="array-const",
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": {"name": {"enum": ["People", None]}}}], "required": ["name"]},
            id="enum-with-null",
        ),
        *(
            pytest.param(
                {"type": "object", "properties": {"a": {}}, keyword: [_UNION]}, id=f"{keyword}-of-a-declared-node"
            )
            for keyword in ("anyOf", "oneOf", "any_of")
        ),
        pytest.param({"type": "object", "allOf": [_UNION]}, id="all-of-part"),
        *(
            pytest.param({"anyOf": list(_OTHER_FIELD_BRANCHES), keyword: value}, id=f"{keyword}-of-an-untyped-union")
            for keyword, value in (
                ("properties", {"x": _UNION}),
                ("items", _UNION),
                ("additionalProperties", _UNION),
            )
        ),
        pytest.param(
            {
                "$defs": {"Item": _UNION},
                "anyOf": list(_OTHER_FIELD_BRANCHES),
                "properties": {"x": {"$ref": "#/$defs/Item"}},
            },
            id="def-used-only-under-an-untyped-union",
        ),
        pytest.param({"type": "object", "properties": {"item": {"allOf": [_UNION]}}}, id="all-of-part-of-a-property"),
        pytest.param(
            {
                "$defs": {"Item": _UNION},
                "type": "object",
                "properties": {"a": {}},
                "anyOf": [{"properties": {"item": {"$ref": "#/$defs/Item"}}}],
            },
            id="def-used-only-in-alternatives-a-declared-node-drops",
        ),
        pytest.param(
            {
                "$defs": {"Item": _UNION},
                "type": "object",
                "allOf": [{"properties": {"item": {"$ref": "#/$defs/Item"}}}],
            },
            id="def-used-only-in-an-all-of-part",
        ),
        pytest.param({"$defs": {"Item": _UNION}}, id="unreferenced-def"),
        pytest.param({"definitions": {"Item": _UNION}}, id="unreferenced-definition"),
        pytest.param(
            {"$defs": {"Item": _UNION, "Unused": {"items": {"$ref": "#/$defs/Item"}}}},
            id="def-referenced-only-from-an-unreferenced-def",
        ),
        pytest.param(
            {"type": ["string", "null"], "anyOf": list(_NAME_BRANCHES), "required": ["name"]},
            id="node-types-without-object",
        ),
        pytest.param(
            {"type": "object", "anyOf": list(_NAME_BRANCHES), "required": [{"name": 1}]}, id="non-string-name"
        ),
        pytest.param({"type": "object", "anyOf": list(_NAME_BRANCHES), "required": True}, id="required-not-a-list"),
        pytest.param({"type": "object", "anyOf": 1, "required": ["name"]}, id="anyof-not-a-list"),
        pytest.param({"type": "object", "anyOf": ["name"], "required": ["name"]}, id="branch-not-a-schema"),
        pytest.param(
            {"type": "object", "anyOf": [{"properties": "name"}], "required": ["name"]}, id="properties-not-a-map"
        ),
        pytest.param(
            {"type": "object", "anyOf": [{"$ref": "#/$defs/Missing"}], "required": ["name"]}, id="missing-def"
        ),
        pytest.param({"type": "object", "anyOf": [{"$ref": "#"}], "required": ["name"]}, id="root-ref"),
        pytest.param({"type": "object", "anyOf": [{"$ref": {}}], "required": ["name"]}, id="ref-not-a-string"),
        pytest.param(
            {"type": "object", "anyOf": [{"$ref": "https://example.com/s.json"}], "required": ["name"]}, id="remote-ref"
        ),
        pytest.param(
            {"type": "object", "$defs": [], "anyOf": [{"$ref": "#/$defs/N"}], "required": ["name"]}, id="defs-not-a-map"
        ),
        pytest.param(
            {"type": "object", "$defs": {"N": True}, "anyOf": [{"$ref": "#/$defs/N"}], "required": ["name"]},
            id="def-not-a-schema",
        ),
        pytest.param(
            {
                "properties": {
                    "required": {"type": "array", "items": {"type": "string"}},
                    "anyOf": {"type": "string"},
                },
                "required": ["required", "anyOf"],
            },
            id="properties-named-like-keywords",
        ),
        pytest.param(
            {
                "properties": {"item": {"type": "object"}},
                "default": {"anyOf": list(_NAME_BRANCHES), "required": ["name"]},
                "enum": [{"anyOf": list(_NAME_BRANCHES), "required": ["name"]}],
            },
            id="values-shaped-like-schemas",
        ),
        pytest.param(
            {"properties": [1, 2], "anyOf": list(_NAME_BRANCHES), "required": ["name"]},
            id="properties-that-are-not-a-map",
        ),
        pytest.param(
            {
                "type": "object",
                "$defs": {"Name": {"type": "integer"}},
                "anyOf": [
                    {
                        "$id": "https://example.com/people",
                        "$defs": {"Name": {"type": "string"}},
                        "properties": {"name": {"$ref": "#/$defs/Name"}},
                    },
                    {"properties": {"name": {"type": "string"}}},
                ],
                "required": ["name"],
            },
            id="branch-with-its-own-id",
        ),
        pytest.param(
            {
                "type": "object",
                "anyOf": [{"properties": {"name": {"$anchor": "name", "type": "string"}}}],
                "required": ["name"],
            },
            id="definition-with-an-anchor",
        ),
    ],
)
def test_build_json_schema_leaves_schemas_with_nothing_to_hoist_as_sent(schema: dict[str, JsonValue]) -> None:
    assert build_json_schema(schema, pin_consts=False) == schema


@pytest.mark.parametrize("additional_properties", [True, {}], ids=["true", "empty-schema"])
def test_build_json_schema_declares_names_beside_open_additional_properties(additional_properties: JsonValue) -> None:
    built: Final = build_json_schema(
        {
            "type": "object",
            "additionalProperties": additional_properties,
            "anyOf": list(_NAME_BRANCHES),
            "required": ["name"],
        },
        pin_consts=False,
    )

    assert built["properties"] == {"name": _NAME_AS_ENUMS}
    assert built["additionalProperties"] == additional_properties


def test_build_json_schema_returns_a_schema_that_shares_nothing_with_its_input() -> None:
    schema: Final = {
        "type": "object",
        "properties": {"item": {"type": "object", "properties": {"a": {"type": "string"}}}},
    }
    sent: Final = copy.deepcopy(schema)

    built: Final = build_json_schema(schema, pin_consts=False)
    built["properties"]["item"]["properties"]["a"]["type"] = "integer"

    assert schema == sent


def test_build_json_schema_keeps_copies_that_add_no_enum_values_beside_a_large_enum_of_its_own() -> None:
    countries: Final = {"type": "string", "enum": [f"country-{index:03d}-" + "x" * 20 for index in range(100)]}
    item: Final = {
        "type": "object",
        "anyOf": [{"properties": {"name": {"type": "string"}}}, {"properties": {"name": {"type": "string"}}}],
        "required": ["name"],
    }
    schema: Final = {"type": "object", "properties": {"country": countries, "item": item}}

    built: Final = build_json_schema(schema)

    assert not enums_fit(schema)
    assert built["properties"]["item"]["properties"] == {"name": {"type": "string"}}


def test_build_json_schema_does_not_change_its_input() -> None:
    schema: Final = {"properties": {"item": copy.deepcopy(_UNION)}}
    sent: Final = copy.deepcopy(schema)

    build_json_schema(schema, pin_consts=False)

    assert schema == sent


_REWRITE_DEPTH: Final = min(DEFAULT_MAX_RECURSE_DEPTH, _GEMINI_MAX_JSON_SCHEMA_DEPTH)


@pytest.mark.parametrize(("levels", "declared"), [(_REWRITE_DEPTH, True), (_REWRITE_DEPTH + 1, False)])
def test_build_json_schema_stops_descending_at_the_gemini_depth_limit(levels: int, declared: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"properties": {"item": inner}}, range(levels), _UNION)

    built: Final = build_json_schema(nested, pin_consts=False)

    assert ("properties" in reduce(getitem, ("properties", "item") * levels, built)) is declared


def _nested_hoists(levels: int) -> dict[str, JsonValue]:
    innermost: Final[dict[str, JsonValue]] = {
        "type": "object",
        "anyOf": [{"properties": {"x": {"type": "string"}}}],
        "required": ["x"],
    }
    return reduce(
        lambda inner, _: {"type": "object", "anyOf": [{"properties": {"x": inner}}], "required": ["x"]},
        range(levels - 1),
        innermost,
    )


@pytest.mark.parametrize(
    ("levels", "declared"), [(_MAX_JSON_SCHEMA_HOISTS_PER_PATH, True), (_MAX_JSON_SCHEMA_HOISTS_PER_PATH + 1, False)]
)
def test_build_json_schema_hoists_up_to_the_limit_on_one_path(levels: int, declared: bool) -> None:
    built: Final = build_json_schema(_nested_hoists(levels), pin_consts=False)

    assert ("properties" in reduce(getitem, ("properties", "x") * (levels - 1), built)) is declared


def _recursive_fan_out(names: int) -> dict[str, JsonValue]:
    required: Final = [f"p{index}" for index in range(names)]
    node_property: Final = {"type": "object", "anyOf": [{"$ref": "#/$defs/Node"}], "required": required}
    return {
        "$defs": {"Node": {"properties": {name: node_property for name in required}, "required": required}},
        "$ref": "#/$defs/Node",
    }


def test_build_json_schema_output_stays_within_the_budget_on_a_recursive_fan_out() -> None:
    schema: Final = _recursive_fan_out(6)

    assert (
        len(json.dumps(build_json_schema(schema, pin_consts=False)))
        < len(json.dumps(schema)) + 2 * _JSON_SCHEMA_HOIST_BUDGET
    )


def _union_with_description(size: int) -> dict[str, JsonValue]:
    return {"type": "object", "anyOf": [{"properties": {"name": {"description": "x" * size}}}], "required": ["name"]}


def test_build_json_schema_shares_one_copy_budget_across_the_schema() -> None:
    node: Final = {"type": "object", "anyOf": [{"$ref": "#/$defs/Long"}], "required": ["name"]}
    schema: Final = {
        "$defs": {"Long": {"properties": {"name": {"description": "x" * (_JSON_SCHEMA_HOIST_BUDGET * 3 // 4)}}}},
        "properties": {"first": node, "second": node, "third": node},
    }

    built: Final = build_json_schema(schema, pin_consts=False)

    assert tuple("properties" in built["properties"][name] for name in ("first", "second", "third")) == (
        True,
        True,
        False,
    )


def test_build_json_schema_declares_names_after_a_copy_larger_than_the_fixed_budget() -> None:
    built: Final = build_json_schema(
        {
            "$defs": {"Notes": _union_with_description(_JSON_SCHEMA_HOIST_BUDGET)},
            "properties": {"notes": {"$ref": "#/$defs/Notes"}, "item": _UNION},
        },
        pin_consts=False,
    )

    assert "properties" in built["$defs"]["Notes"]
    assert built["properties"]["item"]["properties"] == {"name": _NAME_AS_ENUMS}


@pytest.mark.parametrize(
    ("branches", "declared"), [(_JSON_SCHEMA_SEARCH_BUDGET, True), (_JSON_SCHEMA_SEARCH_BUDGET + 1, False)]
)
def test_build_json_schema_stops_searching_branches_past_the_budget(branches: int, declared: bool) -> None:
    schema: Final = {"type": "object", "anyOf": [_NAME_BRANCHES[0]] * branches, "required": ["name"]}

    assert ("properties" in build_json_schema(schema, pin_consts=False)) is declared


def _ref_diamond(levels: int) -> dict[str, JsonValue]:
    fan_out: Final = {f"L{level}": {"anyOf": [{"$ref": f"#/$defs/L{level + 1}"}] * 2} for level in range(levels)}
    return {
        "$defs": {**fan_out, f"L{levels}": _NAME_BRANCHES[0]},
        "type": "object",
        "anyOf": [{"$ref": "#/$defs/L0"}],
        "required": ["name"],
    }


@pytest.mark.parametrize(("levels", "declared"), [(2, True), (12, False)])
def test_build_json_schema_stops_searching_a_ref_diamond_past_the_budget(levels: int, declared: bool) -> None:
    assert ("properties" in build_json_schema(_ref_diamond(levels), pin_consts=False)) is declared


@pytest.mark.parametrize(
    ("entries", "declared"), [(_JSON_SCHEMA_SEARCH_BUDGET - 1, True), (_JSON_SCHEMA_SEARCH_BUDGET, False)]
)
def test_build_json_schema_counts_entries_that_are_not_schemas_against_the_budget(entries: int, declared: bool) -> None:
    schema: Final = {"allOf": [*(0 for _ in range(entries)), _NAME_BRANCHES[0]], "required": ["name"]}

    assert ("properties" in build_json_schema(schema, pin_consts=False)) is declared


@pytest.mark.parametrize(
    ("levels", "declared"), [(DEFAULT_MAX_RECURSE_DEPTH, True), (DEFAULT_MAX_RECURSE_DEPTH + 1, False)]
)
def test_build_json_schema_searches_branches_down_to_the_recursion_limit(levels: int, declared: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"anyOf": [inner]}, range(levels - 1), _NAME_BRANCHES[0])

    schema: Final = {"type": "object", "anyOf": [nested], "required": ["name"]}

    assert ("properties" in build_json_schema(schema, pin_consts=False)) is declared
