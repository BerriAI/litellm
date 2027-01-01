import json
from collections.abc import Mapping
from itertools import chain
from typing import Final

import pytest

from litellm.litellm_core_utils.prompt_templates.common_utils import defs_unpacked
from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt, anthropic_messages_pt

LONG_RUN_OF_EMPTY_CACHED_USER_MESSAGES: Final[tuple[Mapping[str, object], ...]] = (
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    *({"role": "user", "content": [], "cache_control": {"type": "ephemeral"}} for _ in range(1_000)),
)


@pytest.mark.benchmark
def test_anthropic_messages_pt_long_run_of_empty_cached_user_messages() -> None:
    result: Final = anthropic_messages_pt(
        messages=list(LONG_RUN_OF_EMPTY_CACHED_USER_MESSAGES), model="claude-opus-5", llm_provider="vertex_ai"
    )

    assert len(result[-1]["content"]) == 1_000


CHAINED_DEFS_LENGTH: Final = 2_000


@pytest.mark.benchmark
def test_bedrock_tools_pt_claude_tool_with_a_long_chain_of_defs() -> None:
    chained_defs: Final = {
        f"Step{i}": {"type": "object", "properties": {"next": {"$ref": f"#/$defs/Step{i + 1}"}}}
        for i in range(CHAINED_DEFS_LENGTH)
    }
    defs: Final = {**chained_defs, f"Step{CHAINED_DEFS_LENGTH}": {"type": "string"}}
    parameters: Final = {"type": "object", "properties": {"start": {"$ref": "#/$defs/Step0"}}, "$defs": defs}

    sent: Final = _bedrock_tools_pt(
        [{"type": "function", "function": {"name": "walk", "parameters": parameters}}],
        model="us.anthropic.claude-sonnet-5-5",
    )[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["$defs"] == defs


REF_CHAIN_LINKS: Final = 2_000
NESTED_REF_CHAIN_LINKS: Final = 600


def _ref_chain_link(ref: str | None, own_defs: Mapping[str, object] | None) -> dict[str, object]:
    return {
        **({"$ref": ref} if ref is not None else {"type": "string"}),
        **({"$defs": own_defs} if own_defs is not None else {}),
    }


@pytest.mark.benchmark
@pytest.mark.parametrize("own_defs", [None, {"Local": {"type": "string"}}], ids=["plain", "with-own-defs"])
def test_defs_unpacked_with_a_long_ref_chain(own_defs: Mapping[str, object] | None) -> None:
    schema: Final = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/T0"}},
        "$defs": {
            **{f"T{i}": _ref_chain_link(f"#/$defs/T{i + 1}", own_defs) for i in range(REF_CHAIN_LINKS)},
            f"T{REF_CHAIN_LINKS}": _ref_chain_link(None, own_defs),
        },
    }

    assert defs_unpacked(schema)["properties"] == {"x": _ref_chain_link(None, own_defs)}


@pytest.mark.benchmark
def test_defs_unpacked_with_a_long_ref_chain_inside_a_nested_defs_block() -> None:
    chained: Final = {f"T{i}": {"$ref": f"#/$defs/T{i + 1}"} for i in range(NESTED_REF_CHAIN_LINKS)}
    schema: Final = {
        "type": "object",
        "properties": {
            "x": {
                "type": "object",
                "properties": {"y": {"$ref": "#/$defs/T0"}},
                "$defs": {**chained, f"T{NESTED_REF_CHAIN_LINKS}": {"type": "string"}},
            },
            "z": {"$ref": "#/$defs/Z"},
        },
        "$defs": {"Z": {"type": "integer"}},
    }

    assert defs_unpacked(schema)["properties"]["x"]["properties"] == {"y": {"type": "string"}}


NESTED_DEFS_BLOCKS: Final = 2_000


@pytest.mark.benchmark
def test_defs_unpacked_with_many_nested_defs_blocks_pointing_back_at_a_large_definition() -> None:
    large: Final = {
        "type": "object",
        "properties": {
            f"n{i}": {"type": "object", "$defs": {"L": {"type": "string"}}, "properties": {"r": {"$ref": "#/$defs/B"}}}
            for i in range(NESTED_DEFS_BLOCKS)
        },
        "enum": [{"v": i} for i in range(10 * NESTED_DEFS_BLOCKS)],
    }
    schema: Final = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/A"}},
        "$defs": {"A": {"$ref": "#/$defs/T"}, "B": {"$ref": "#/$defs/T"}, "T": large},
    }

    assert defs_unpacked(schema)["properties"]["x"]["properties"]["n0"]["properties"] == {"r": {"$ref": "#/$defs/T"}}


SCOPES_ON_ONE_CHAIN: Final = 200


@pytest.mark.benchmark
def test_defs_unpacked_with_many_nested_defs_blocks_pointing_at_one_long_ref_chain() -> None:
    schema: Final = {
        "type": "object",
        "properties": {
            f"p{i}": {"type": "object", "$defs": {"L": {"type": "string"}}, "properties": {"r": {"$ref": "#/$defs/T0"}}}
            for i in range(SCOPES_ON_ONE_CHAIN)
        },
        "$defs": {
            **{f"T{i}": {"$ref": f"#/$defs/T{i + 1}"} for i in range(REF_CHAIN_LINKS)},
            f"T{REF_CHAIN_LINKS}": {"type": "string"},
        },
    }

    assert defs_unpacked(schema)["properties"]["p0"]["properties"] == {"r": {"type": "string"}}


CHAINED_CODE_RUNS: Final = 2_000


def _code_result(code_run: int) -> dict[str, object]:
    return {
        "type": "code_execution_tool_result",
        "tool_use_id": f"srvtoolu_{code_run:05d}",
        "content": {
            "type": "code_execution_result",
            "stdout": "sunny\n",
            "stderr": "",
            "return_code": 0,
            "content": [],
        },
    }


def _chained_code_run(code_run: int) -> tuple[dict[str, object], dict[str, object]]:
    code_run_id: Final = f"srvtoolu_{code_run:05d}"
    tool_call_id: Final = f"toolu_{code_run:05d}"
    code_call: Final = {
        "id": code_run_id,
        "type": "function",
        "function": {"name": "code_execution", "arguments": json.dumps({"code": "print(get_weather('Paris'))"})},
    }
    weather_call: Final = {
        "id": tool_call_id,
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
        "caller": {"type": "code_execution_20260120", "tool_id": code_run_id},
    }
    previous_result: Final = {"tool_results": [_code_result(code_run - 1)]} if code_run else {}
    assistant: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": [weather_call],
        "provider_specific_fields": {
            "server_tool_calls": [code_call],
            "container": {"id": "container_01"},
            **previous_result,
        },
    }
    return assistant, {"role": "tool", "tool_call_id": tool_call_id, "content": "sunny"}


@pytest.mark.benchmark
def test_anthropic_messages_pt_long_chain_of_programmatic_code_runs() -> None:
    messages: Final = [
        {"role": "user", "content": "Check the weather in Paris every hour."},
        *chain.from_iterable(map(_chained_code_run, range(CHAINED_CODE_RUNS))),
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-5-5", llm_provider="anthropic")

    blocks: Final = chain.from_iterable(message["content"] for message in result)
    assert [block["tool_use_id"] for block in blocks if block["type"] == "code_execution_tool_result"] == [
        f"srvtoolu_{code_run:05d}" for code_run in range(CHAINED_CODE_RUNS - 1)
    ]


MCP_CONNECTOR_TURNS: Final = 2_000


def _mcp_connector_turn(turn: int) -> tuple[dict[str, object], dict[str, object]]:
    connector_result: Final = {
        "type": "mcp_tool_result",
        "tool_use_id": f"mcptoolu_{turn:05d}",
        "is_error": False,
        "content": [{"type": "text", "text": "in stock"}],
    }
    return (
        {"role": "user", "content": f"Is item {turn} in stock?"},
        {
            "role": "assistant",
            "content": f"Item {turn} is in stock.",
            "provider_specific_fields": {"tool_results": [connector_result]},
        },
    )


@pytest.mark.benchmark
def test_anthropic_messages_pt_long_mcp_connector_chat() -> None:
    messages: Final = [
        *chain.from_iterable(map(_mcp_connector_turn, range(MCP_CONNECTOR_TURNS))),
        {"role": "user", "content": "Thanks."},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-5-5", llm_provider="anthropic")

    assert [message["content"] for message in result if message["role"] == "assistant"] == [
        [{"type": "text", "text": f"Item {turn} is in stock."}] for turn in range(MCP_CONNECTOR_TURNS)
    ]
