import itertools
import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
    CountTokensEndpoints,
    count_input_tokens,
    count_tokens_headers,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
)

_HISTORY: Final = ({"role": "user", "content": "Hello"},)


@pytest.mark.parametrize(
    "request_data",
    [
        {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": "so far", "signature": "sig"}]}]},
        {"messages": list(_HISTORY), "compaction": {"type": "summarize"}},
    ],
    ids=["signed_compaction_block", "compaction_param"],
)
def test_count_tokens_on_a_compaction_request_sends_the_compact_beta(request_data: dict[str, object]) -> None:
    assert count_tokens_headers("token", request_data) == {
        "Authorization": "Bearer token",
        "anthropic-beta": "compact-2026-09-04",
    }


@pytest.mark.parametrize(
    "request_data",
    [
        {"messages": list(_HISTORY)},
        {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": "so far", "signature": ""}]}]},
    ],
    ids=["plain", "unsigned_compaction_block"],
)
def test_count_tokens_without_compaction_sends_no_beta(request_data: dict[str, object]) -> None:
    assert count_tokens_headers("token", request_data) == {"Authorization": "Bearer token"}


_TOOL_ADDITION: Final = {
    "role": "system",
    "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "name": "ping"}}],
}


@pytest.mark.parametrize(
    ("request_data", "expected_beta"),
    [
        ({"messages": [*_HISTORY, _TOOL_ADDITION]}, "mid-conversation-tool-changes-2026-07-01"),
        (
            {"messages": [*_HISTORY, _TOOL_ADDITION], "compaction": {"type": "summarize"}},
            "compact-2026-09-04,mid-conversation-tool-changes-2026-07-01",
        ),
    ],
    ids=["tool_addition", "tool_addition_with_compaction"],
)
def test_count_tokens_on_a_tool_change_request_sends_the_tool_change_beta(
    request_data: dict[str, object], expected_beta: str
) -> None:
    assert count_tokens_headers("token", request_data) == {
        "Authorization": "Bearer token",
        "anthropic-beta": expected_beta,
    }


@pytest.mark.parametrize(
    ("thinking", "expected_beta"),
    [
        ({"type": "adaptive", "display": "updates"}, ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER),
        (
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
        ),
    ],
    ids=["display_updates", "block_binding"],
)
def test_count_tokens_with_a_beta_thinking_field_sends_the_beta_vertex_inference_sends(
    thinking: dict[str, object], expected_beta: str
) -> None:
    assert count_tokens_headers("token", {"messages": list(_HISTORY), "thinking": thinking}) == {
        "Authorization": "Bearer token",
        "anthropic-beta": expected_beta,
    }



_SERVER_TOOL_TOKENS: Final = {"claude-haiku-5-5": 1000, "claude-opus-5-5": 2000}
_WEB_SEARCH: Final = {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
_WEATHER: Final = {"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
_PROMPT: Final = [{"role": "user", "content": "Say hi in one word."}]
_BODY: Final = TypeAdapter(dict[str, JsonValue])
_TOOLS: Final = TypeAdapter(list[dict[str, JsonValue]])
_JSON_LIST: Final = TypeAdapter(list[JsonValue])
_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])
_REPLAYED_SEARCH: Final = [
    {"role": "user", "content": "Who won the match last night?"},
    {
        "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "match result"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01",
                "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
            },
            {"type": "text", "text": "Search is unavailable right now."},
        ],
    },
    {"role": "user", "content": "Try again."},
]


def _is_server_tool(tool: Mapping[str, JsonValue]) -> bool:
    return str(tool.get("type", "")).startswith("web_search_")


def _input_tokens(model: str, body: Mapping[str, JsonValue]) -> int:
    return (
        len(json.dumps(body["messages"]))
        + sum(
            _SERVER_TOOL_TOKENS[model] if _is_server_tool(tool) else len(json.dumps(tool))
            for tool in _TOOLS.validate_python(body.get("tools", []))
        )
        + (len(json.dumps(body["tool_choice"])) if "tool_choice" in body else 0)
    )


def _blocks(message: Mapping[str, JsonValue]) -> list[JsonValue]:
    content: Final = message.get("content")
    return content if isinstance(content, list) else []


def _replayed_server_tool_names(body: Mapping[str, JsonValue]) -> frozenset[str]:
    blocks: Final = itertools.chain.from_iterable(map(_blocks, _MESSAGES.validate_python(body["messages"])))
    return frozenset(
        str(block.get("name")) for block in blocks if isinstance(block, dict) and block.get("type") == "server_tool_use"
    )


def _count_refusal(body: Mapping[str, JsonValue]) -> str | None:
    if not all(isinstance(tool, dict) for tool in _JSON_LIST.validate_python(body.get("tools", []))):
        return "tools: Input should be a valid dictionary"
    tools: Final = _TOOLS.validate_python(body.get("tools", []))
    if any(map(_is_server_tool, tools)):
        return "Server tools are not supported in the count_tokens endpoint"
    client_tool_names: Final = frozenset(str(tool.get("name")) for tool in tools)
    if _replayed_server_tool_names(body) & client_tool_names:
        return "server_tool_use block references a tool that is not defined in tools as a server tool"
    tool_choice: Final = body.get("tool_choice")
    forced: Final = tool_choice.get("name") if isinstance(tool_choice, dict) else None
    if forced is not None and forced not in {tool.get("name") for tool in tools}:
        return f"tool_choice names unknown tool {forced}"
    return None


class FakeVertexClaude:
    def __init__(self) -> None:
        self.inference_models: tuple[str, ...] = ()

    async def post(self, url: str, *, json: object, headers: Mapping[str, str], timeout: float) -> httpx.Response:
        request: Final = httpx.Request("POST", url)
        body: Final = _BODY.validate_python(json)
        if url.endswith("/count-tokens:rawPredict"):
            refusal: Final = _count_refusal(body)
            if refusal is not None:
                return httpx.Response(400, json={"error": {"message": refusal}}, request=request)
            return httpx.Response(200, json={"input_tokens": _input_tokens(str(body["model"]), body)}, request=request)
        model: Final = url.rsplit("/", 1)[-1].removesuffix(":rawPredict")
        self.inference_models = (*self.inference_models, model)
        return httpx.Response(200, json={"usage": {"input_tokens": _input_tokens(model, body)}}, request=request)


async def _count(vertex: FakeVertexClaude, model: str, body: Mapping[str, JsonValue], cache: InMemoryCache) -> int:
    return await count_input_tokens(
        client=vertex,
        endpoints=CountTokensEndpoints(
            count_url="https://vertex.test/v1/publishers/anthropic/models/count-tokens:rawPredict",
            inference_url=f"https://vertex.test/v1/publishers/anthropic/models/{model}:rawPredict",
        ),
        access_token="token",
        request_data={"model": model, **body},
        model=model,
        drop_params=None,
        server_tool_overheads=cache,
    )


@pytest.mark.parametrize("model", sorted(_SERVER_TOOL_TOKENS))
@pytest.mark.parametrize(
    "body",
    [
        {"messages": _PROMPT, "tools": [_WEB_SEARCH]},
        {"messages": _PROMPT, "tools": [_WEATHER, _WEB_SEARCH], "tool_choice": {"type": "tool", "name": "web_search"}},
        {"system": "Be terse.", "messages": _PROMPT, "tools": [_WEB_SEARCH, _WEATHER], "tool_choice": {"type": "auto"}},
        {"messages": _REPLAYED_SEARCH, "tools": [_WEB_SEARCH]},
    ],
    ids=["web_search_only", "forced_web_search_beside_a_client_tool", "system_and_auto_choice", "replayed_search_turn"],
)
async def test_count_with_the_web_search_server_tool_matches_what_vertex_inference_bills(
    model: str, body: dict[str, JsonValue]
) -> None:
    assert await _count(FakeVertexClaude(), model, body, InMemoryCache()) == _input_tokens(model, body)


async def test_web_search_overhead_is_probed_once_per_model() -> None:
    vertex: Final = FakeVertexClaude()
    cache: Final = InMemoryCache()
    longer: Final = {"messages": [*_PROMPT, {"role": "assistant", "content": "Hi."}, *_PROMPT], "tools": [_WEB_SEARCH]}
    counts: Final = (
        await _count(vertex, "claude-haiku-5-5", {"messages": _PROMPT, "tools": [_WEB_SEARCH]}, cache),
        await _count(vertex, "claude-haiku-5-5", longer, cache),
        await _count(vertex, "claude-opus-5-5", longer, cache),
    )
    assert counts == (
        _input_tokens("claude-haiku-5-5", {"messages": _PROMPT, "tools": [_WEB_SEARCH]}),
        _input_tokens("claude-haiku-5-5", longer),
        _input_tokens("claude-opus-5-5", longer),
    )
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-opus-5-5")


async def test_count_without_a_server_tool_bills_no_inference() -> None:
    vertex: Final = FakeVertexClaude()
    body: Final = {"messages": _PROMPT, "tools": [_WEATHER]}
    assert await _count(vertex, "claude-haiku-5-5", body, InMemoryCache()) == _input_tokens("claude-haiku-5-5", body)
    assert vertex.inference_models == ()


async def test_count_surfaces_the_vertex_refusal_of_a_malformed_tool_beside_web_search() -> None:
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH, "get_weather"]}
    with pytest.raises(ValueError, match=r"status 400.*valid dictionary"):
        await _count(FakeVertexClaude(), "claude-haiku-5-5", body, InMemoryCache())
