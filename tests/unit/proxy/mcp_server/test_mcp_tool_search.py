from litellm.proxy.mcp_server import operations as mcp_operations

"""
Tests for MCP tool search feature.

Covers:
- search_tools() pure function
- get_virtual_tool_definitions() shape
- list_tool_rest_api returns only virtual tools when mcp_tool_search_enabled=True
- call_tool_rest_api intercepts mcp_tool_search calls
- call_tool_rest_api intercepts mcp_tool_call calls
"""

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException
from mcp.types import CallToolResult, ListToolsResult, Tool
from pydantic import JsonValue

import litellm
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.rerank_shortlist import RERANK_SHORTLIST_SIZE, RerankScore
from litellm.proxy.common_utils.semantic_text_index import EmbeddingFailed, SemanticTextIndex, Vector
from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing
from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller
from litellm.proxy.mcp_server.tool_search import (
    AGENT_SEARCH_TOOL_NAME,
    MCP_PROXY_SEARCH_TOOL_NAME,
    MCP_TOOL_CALL_TOOL_NAME,
    MCP_TOOL_SEARCH_TOOL_NAME,
    SKILL_SEARCH_TOOL_NAME,
    SearchSettingsRefused,
    SemanticToolRanker,
    ToolSearchResult,
    coerce_top_k,
    get_virtual_tool_definitions,
    handle_mcp_proxy_tool,
    handle_mcp_tool_search,
    rank_mcp_tools,
    resolved_mcp_tool_search_settings,
    search_mcp_tools,
    search_tools,
    with_mcp_proxy_identity,
)
from litellm.types.mcp import MCPToolSearchSettings, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _make_tools(specs: list[tuple[str, str]]) -> tuple[Tool, ...]:
    return tuple(
        Tool(name=name, description=desc, inputSchema={"type": "object", "properties": {}}) for name, desc in specs
    )


def _make_perm(**kwargs: Any) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable(object_permission_id="test", **kwargs)


SAMPLE_TOOLS = _make_tools(
    [
        ("github-create_issue", "Create a new issue in a GitHub repository"),
        ("github-list_repos", "List all repositories for a GitHub user"),
        ("slack-send_message", "Send a message to a Slack channel"),
        ("slack-list_channels", "List all Slack channels in a workspace"),
        ("notion-create_page", "Create a new page in Notion"),
    ]
)


def _listing_client() -> SimpleNamespace:
    return SimpleNamespace(discovery_auth_fingerprint=AsyncMock(return_value="test-credential-hash"))


@pytest.mark.parametrize(
    ("schema", "arguments", "error"),
    (
        (
            {
                "type": "object",
                "$defs": {"amount": {"type": "number", "minimum": 0.25, "multipleOf": 0.25}},
                "properties": {"amount": {"$ref": "#/$defs/amount"}},
                "required": ["amount"],
            },
            {"amount": 0.75},
            None,
        ),
        ({"type": "object", "anyOf": [{"required": ["amount"]}, {"required": ["trace"]}]}, {"trace": "a"}, None),
        (
            {"type": "object", "properties": {"amount": {"type": "number", "minimum": 0.25}}},
            {"amount": 0.1},
            "Invalid arguments:",
        ),
        ({"$ref": "https://schemas.example.invalid/amount"}, {}, "Unable to validate"),
        ({"$ref": "#/$defs/missing"}, {}, "Unable to validate"),
        ({"$ref": "#"}, {}, "Unable to validate"),
        ({"type": "not-a-type"}, {}, "Unable to validate"),
        ({"properties": {"value": {"pattern": "["}}}, {"value": "a"}, "Unable to validate"),
    ),
)
def test_offline_schema_validation_preserves_supported_constraints(
    schema: Mapping[str, JsonValue], arguments: Mapping[str, JsonValue], error: str | None
) -> None:
    from litellm.proxy.mcp_server.tool_search import _validate_tool_arguments

    result: Final = _validate_tool_arguments(schema, arguments)
    if error is None:
        assert result is None
    else:
        assert result is not None and result.startswith(error)


@pytest.mark.parametrize(("count", "allowed"), ((4_999, True), (5_000, False)))
def test_validation_node_limit(count: int, allowed: bool) -> None:
    from litellm.proxy.mcp_server.tool_search import _validation_limit_error

    result: Final = _validation_limit_error({}, {str(index): None for index in range(count)})
    assert (result is None) is allowed


@pytest.mark.parametrize(("size", "allowed"), ((1_048_575, True), (1_048_576, False)))
def test_validation_text_limit(size: int, allowed: bool) -> None:
    from litellm.proxy.mcp_server.tool_search import _validation_limit_error

    assert (_validation_limit_error({}, {"x": "a" * size}) is None) is allowed


@pytest.mark.parametrize(("depth", "allowed"), ((64, True), (65, False)))
def test_validation_depth_limit(depth: int, allowed: bool) -> None:
    from functools import reduce

    from litellm.proxy.mcp_server.tool_search import _validation_limit_error

    nested: Final = reduce(lambda value, _: {"x": value}, range(depth), {})
    assert (_validation_limit_error({}, nested) is None) is allowed


@pytest.mark.asyncio
async def test_oversized_arguments_are_rejected_before_worker_submission() -> None:
    from litellm.proxy.mcp_server.tool_search import _tool_argument_validation_error

    with patch("anyio.to_process.run_sync", new_callable=AsyncMock) as submit:
        result: Final = await _tool_argument_validation_error({}, {"value": "x" * 1_048_576})
    assert result == "Tool schema or arguments exceed validation size or depth limits"
    submit.assert_not_called()


@pytest.mark.asyncio
async def test_failed_validation_worker_returns_tool_error() -> None:
    from anyio import BrokenWorkerProcess

    from litellm.proxy.mcp_server.tool_search import _tool_argument_validation_error

    with patch("anyio.to_process.run_sync", side_effect=BrokenWorkerProcess):
        result: Final = await _tool_argument_validation_error({}, {})
    assert result == "Tool argument validation worker failed"


FX_TOOL = Tool(
    name="treasury-get_rates",
    description="Get foreign exchange rates for a currency pair",
    inputSchema={"type": "object", "properties": {}},
)
WEATHER_TOOL = Tool(
    name="weather-forecast",
    description="Get the weather forecast for a city",
    inputSchema={"type": "object", "properties": {}},
)
CALENDAR_TOOL = Tool(
    name="calendar-create_event",
    description="Create a calendar event",
    inputSchema={"type": "object", "properties": {}},
)
CATALOG = (FX_TOOL, WEATHER_TOOL, CALENDAR_TOOL)

# A stand-in embedding space: "FX" sits next to the foreign-exchange tool and far from the rest.
FAKE_VECTORS: dict[str, Vector] = {
    "FX": (1.0, 0.0),
    f"{FX_TOOL.name}\n{FX_TOOL.description}": (0.9, 0.1),
    f"{WEATHER_TOOL.name}\n{WEATHER_TOOL.description}": (0.3, 1.0),
    f"{CALENDAR_TOOL.name}\n{CALENDAR_TOOL.description}": (0.0, 1.0),
}


def _paged_params():
    from mcp.types import PaginatedRequestParams

    return PaginatedRequestParams()


class RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(tuple(texts))
        return tuple(FAKE_VECTORS[text] for text in texts)


class OversizedRecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []  # mutable-ok: test spy recording embed inputs

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(tuple(texts))
        if any("OVERSIZED" in text for text in texts):
            raise litellm.ContextWindowExceededError(
                message="input is too long", model="text-embedding-3-large", llm_provider="openai"
            )
        return tuple((1.0, 0.0) if "weather" in text.lower() else (0.0, 1.0) for text in texts)


def _ranker(embedder: RecordingEmbedder | None = None) -> SemanticToolRanker:
    return SemanticToolRanker(embed=embedder or RecordingEmbedder(), embedding_model="emb", index=SemanticTextIndex())


def _names(results: Sequence[ToolSearchResult] | EmbeddingFailed) -> list[str]:
    assert not isinstance(results, EmbeddingFailed)
    return [tool["name"] for tool in results]


def _scored(tool: Tool, score: float) -> ToolSearchResult:
    return {"name": tool.name, "description": tool.description or "", "inputSchema": tool.input_schema, "score": score}


RERANK_SCORES: Final = {FX_TOOL.name: 0.2, WEATHER_TOOL.name: 0.9, CALENDAR_TOOL.name: 0.95}


def _rerank_score(document: str, scores: Mapping[str, float] = RERANK_SCORES) -> float:
    return scores[document.split("\n")[0]]


class ScriptedReranker:
    def __init__(
        self,
        answer: Sequence[RerankScore] | None = None,
        error: Exception | None = None,
        scores: Mapping[str, float] = RERANK_SCORES,
    ) -> None:
        self.answer: Final = answer
        self.error: Final = error
        self.scores: Final = scores
        self.calls: list[tuple[str, tuple[str, ...]]] = []  # mutable-ok: test spy recording rerank inputs

    async def __call__(self, query: str, documents: Sequence[str]) -> Sequence[RerankScore]:
        self.calls.append((query, tuple(documents)))
        if self.error is not None:
            raise self.error
        if self.answer is not None:
            return self.answer
        return tuple(RerankScore(index, _rerank_score(text, self.scores)) for index, text in enumerate(documents))


def _text(tool: Tool) -> str:
    return f"{tool.name}\n{tool.description}"


class TestSearchMcpTools:
    @pytest.mark.asyncio
    async def test_rank_mcp_tools_omits_oversized_description(self) -> None:
        tools: Final = _make_tools(
            [
                ("get_weather", "Get the current weather forecast for a city"),
                ("send_email", "Send an email to a recipient"),
                ("list_files", "List files in a directory"),
                ("huge_tool", "OVERSIZED description"),
            ]
        )
        embedder = OversizedRecordingEmbedder()
        ranker = SemanticToolRanker(embed=embedder, embedding_model="emb", index=SemanticTextIndex())

        hits: Final = await rank_mcp_tools("weather", tools, 5, MCPToolSearchSettings(embedding_model="emb"), ranker)

        assert not isinstance(hits, EmbeddingFailed)
        names: Final = [hit.tool.name for hit in hits]
        assert names[0] == "get_weather"
        assert "huge_tool" not in names

    @pytest.mark.asyncio
    async def test_semantic_mode_finds_foreign_exchange_tool_for_fx(self) -> None:
        keyword_only = await search_mcp_tools("FX", CATALOG, 5, MCPToolSearchSettings(), ranker=None)
        assert _names(keyword_only) == []

        results = await search_mcp_tools("FX", CATALOG, 5, MCPToolSearchSettings(embedding_model="emb"), _ranker())
        assert _names(results) == [FX_TOOL.name, WEATHER_TOOL.name, CALENDAR_TOOL.name]
        assert not isinstance(results, EmbeddingFailed)
        assert results[0]["score"] > results[1]["score"] > results[2]["score"]
        assert results[0]["inputSchema"] == FX_TOOL.input_schema

    @pytest.mark.asyncio
    async def test_similarity_threshold_drops_weak_matches(self) -> None:
        settings = MCPToolSearchSettings(embedding_model="emb", similarity_threshold=0.5)
        results = await search_mcp_tools("FX", CATALOG, 5, settings, _ranker())
        assert _names(results) == [FX_TOOL.name]

    @pytest.mark.asyncio
    async def test_request_top_k_limits_semantic_results(self) -> None:
        results = await search_mcp_tools("FX", CATALOG, 2, MCPToolSearchSettings(embedding_model="emb"), _ranker())
        assert _names(results) == [FX_TOOL.name, WEATHER_TOOL.name]

    @pytest.mark.asyncio
    async def test_configured_top_k_caps_request_top_k(self) -> None:
        settings = MCPToolSearchSettings(embedding_model="emb", top_k=1)
        assert _names(await search_mcp_tools("FX", CATALOG, 50, settings, _ranker())) == [FX_TOOL.name]
        assert _names(await search_mcp_tools("weather", CATALOG, 50, MCPToolSearchSettings(top_k=1), None)) == [
            WEATHER_TOOL.name
        ]

    @pytest.mark.asyncio
    async def test_core_tools_lead_and_do_not_consume_top_k(self) -> None:
        settings = MCPToolSearchSettings(embedding_model="emb", top_k=1, core_tools=(CALENDAR_TOOL.name,))
        results = await search_mcp_tools("FX", CATALOG, 1, settings, _ranker())
        assert _names(results) == [CALENDAR_TOOL.name, FX_TOOL.name]
        assert not isinstance(results, EmbeddingFailed)
        assert "score" not in results[0]

    @pytest.mark.asyncio
    async def test_core_tools_apply_in_keyword_mode_too(self) -> None:
        settings = MCPToolSearchSettings(core_tools=(CALENDAR_TOOL.name,))
        assert _names(await search_mcp_tools("weather", CATALOG, 5, settings, None)) == [
            CALENDAR_TOOL.name,
            WEATHER_TOOL.name,
        ]

    @pytest.mark.asyncio
    async def test_core_tools_outside_the_callers_catalog_are_not_returned(self) -> None:
        settings = MCPToolSearchSettings(embedding_model="emb", core_tools=("payroll-run", CALENDAR_TOOL.name))
        results = await search_mcp_tools("FX", (FX_TOOL, WEATHER_TOOL), 5, settings, _ranker())
        assert _names(results) == [FX_TOOL.name, WEATHER_TOOL.name]

    @pytest.mark.asyncio
    async def test_core_tools_are_listed_once_and_never_embedded(self) -> None:
        embedder = RecordingEmbedder()
        settings = MCPToolSearchSettings(embedding_model="emb", core_tools=(FX_TOOL.name, FX_TOOL.name))
        results = await search_mcp_tools("FX", CATALOG, 5, settings, _ranker(embedder))
        assert _names(results) == [FX_TOOL.name, WEATHER_TOOL.name, CALENDAR_TOOL.name]
        assert all(FX_TOOL.description not in text for call in embedder.calls for text in call)

    @pytest.mark.asyncio
    async def test_empty_query_returns_only_core_tools_without_embedding(self) -> None:
        embedder = RecordingEmbedder()
        settings = MCPToolSearchSettings(embedding_model="emb", core_tools=(CALENDAR_TOOL.name,))
        assert _names(await search_mcp_tools("", CATALOG, 5, settings, _ranker(embedder))) == [CALENDAR_TOOL.name]
        assert embedder.calls == []

    @pytest.mark.asyncio
    async def test_repeat_searches_only_embed_the_query(self) -> None:
        embedder = RecordingEmbedder()
        ranker = _ranker(embedder)
        settings = MCPToolSearchSettings(embedding_model="emb")
        await search_mcp_tools("FX", CATALOG, 5, settings, ranker)
        await search_mcp_tools("FX", CATALOG, 5, settings, ranker)
        assert [len(call) for call in embedder.calls] == [4, 1]

    @pytest.mark.asyncio
    async def test_embedding_failure_is_reported_not_raised(self) -> None:
        async def failing(texts: Sequence[str]) -> Sequence[Vector]:
            raise ValueError("embedding model is down")

        ranker = SemanticToolRanker(embed=failing, embedding_model="emb", index=SemanticTextIndex())
        result = await search_mcp_tools("FX", CATALOG, 5, MCPToolSearchSettings(embedding_model="emb"), ranker)
        assert isinstance(result, EmbeddingFailed)
        assert "embedding model is down" in result.reason


class TestRerankedMcpToolSearch:
    @pytest.mark.asyncio
    async def test_keyword_mode_reranks_the_whole_catalog_so_a_tool_sharing_no_query_word_can_lead(self) -> None:
        reranker = ScriptedReranker()
        results = await search_mcp_tools("get", CATALOG, 5, MCPToolSearchSettings(), None, reranker)
        assert results == (_scored(CALENDAR_TOOL, 0.95), _scored(WEATHER_TOOL, 0.9), _scored(FX_TOOL, 0.2))
        assert reranker.calls == [("get", (_text(FX_TOOL), _text(WEATHER_TOOL), _text(CALENDAR_TOOL)))]

    @pytest.mark.asyncio
    async def test_rerank_promotes_a_tool_the_embedding_order_ranked_below_top_k(self) -> None:
        reranker = ScriptedReranker()
        settings = MCPToolSearchSettings(embedding_model="emb")
        results = await search_mcp_tools("FX", CATALOG, 1, settings, _ranker(), reranker)
        assert results == (_scored(CALENDAR_TOOL, 0.95),)
        assert reranker.calls == [("FX", (_text(FX_TOOL), _text(WEATHER_TOOL), _text(CALENDAR_TOOL)))]

    @pytest.mark.asyncio
    async def test_rerank_sees_at_most_the_shortlist_size_best_base_matches(self) -> None:
        tools = _make_tools([(f"tool-{index}", "matches the query") for index in range(RERANK_SHORTLIST_SIZE + 10)])
        reranker = ScriptedReranker(scores={tool.name: float(index) for index, tool in enumerate(tools)})
        results = await search_mcp_tools("query", tools, 3, MCPToolSearchSettings(), None, reranker)
        assert reranker.calls == [("query", tuple(_text(tool) for tool in tools[:RERANK_SHORTLIST_SIZE]))]
        assert _names(results) == [f"tool-{RERANK_SHORTLIST_SIZE - 1 - offset}" for offset in range(3)]

    @pytest.mark.asyncio
    async def test_a_top_k_above_the_shortlist_size_reranks_every_tool_it_returns(self) -> None:
        tools = _make_tools([(f"tool-{index}", "matches the query") for index in range(RERANK_SHORTLIST_SIZE + 20)])
        reranker = ScriptedReranker(scores={tool.name: float(index) for index, tool in enumerate(tools)})
        limit = RERANK_SHORTLIST_SIZE + 10
        results = await search_mcp_tools("query", tools, limit, MCPToolSearchSettings(top_k=limit), None, reranker)
        assert reranker.calls == [("query", tuple(_text(tool) for tool in tools[:limit]))]
        assert _names(results) == [f"tool-{limit - 1 - offset}" for offset in range(limit)]

    @pytest.mark.asyncio
    async def test_core_tools_lead_and_are_never_reranked(self) -> None:
        reranker = ScriptedReranker()
        settings = MCPToolSearchSettings(embedding_model="emb", core_tools=(CALENDAR_TOOL.name,))
        results = await search_mcp_tools("FX", CATALOG, 5, settings, _ranker(), reranker)
        assert _names(results) == [CALENDAR_TOOL.name, WEATHER_TOOL.name, FX_TOOL.name]
        assert reranker.calls == [("FX", (_text(FX_TOOL), _text(WEATHER_TOOL)))]

    @pytest.mark.asyncio
    async def test_an_empty_query_or_a_single_candidate_makes_no_rerank_call(self) -> None:
        reranker = ScriptedReranker()
        assert await search_mcp_tools("", CATALOG, 5, MCPToolSearchSettings(), None, reranker) == ()
        assert _names(await search_mcp_tools("foreign", (FX_TOOL,), 5, MCPToolSearchSettings(), None, reranker)) == [
            FX_TOOL.name
        ]
        settings = MCPToolSearchSettings(embedding_model="emb", similarity_threshold=0.5)
        assert _names(await search_mcp_tools("FX", CATALOG, 5, settings, _ranker(), reranker)) == [FX_TOOL.name]
        assert reranker.calls == []

    @pytest.mark.parametrize(
        "reranker",
        (
            ScriptedReranker(error=litellm.APIConnectionError(message="down", model="rr", llm_provider="voyage")),
            ScriptedReranker(error=litellm.Timeout(message="slow", model="rr", llm_provider="voyage")),
            ScriptedReranker(error=ValueError("unparseable body")),
            ScriptedReranker(error=ProxyRateLimitError(detail="rpm exceeded")),
            ScriptedReranker(error=HTTPException(status_code=400, detail="blocked by guardrail")),
            ScriptedReranker(answer=(RerankScore(0, 0.9), RerankScore(0, 0.8), RerankScore(2, 0.1))),
            ScriptedReranker(answer=(RerankScore(0, 0.9), RerankScore(1, float("nan")), RerankScore(2, 0.1))),
            ScriptedReranker(answer=(RerankScore(2, 0.9),)),
        ),
        ids=(
            "provider-error",
            "timeout",
            "unparseable",
            "rate-limit",
            "guardrail",
            "duplicate-index",
            "nan-score",
            "partial-answer",
        ),
    )
    @pytest.mark.asyncio
    async def test_a_failed_rerank_keeps_the_base_result(self, reranker: ScriptedReranker) -> None:
        settings = MCPToolSearchSettings(embedding_model="emb")
        base = await search_mcp_tools("FX", CATALOG, 2, settings, _ranker())
        assert await search_mcp_tools("FX", CATALOG, 2, settings, _ranker(), reranker) == base
        assert len(reranker.calls) == 1

    @pytest.mark.asyncio
    async def test_a_failed_keyword_mode_rerank_returns_only_the_keyword_matches(self) -> None:
        reranker = ScriptedReranker(error=ProxyRateLimitError(detail="rpm exceeded"))
        results = await search_mcp_tools("get", CATALOG, 5, MCPToolSearchSettings(), None, reranker)
        assert results == await search_mcp_tools("get", CATALOG, 5, MCPToolSearchSettings(), None)
        assert _names(results) == [FX_TOOL.name, WEATHER_TOOL.name]
        assert len(reranker.calls) == 1


class TestMcpToolSearchSettings:
    def test_rejects_out_of_range_values(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MCPToolSearchSettings(top_k=0)
        with pytest.raises(ValidationError):
            MCPToolSearchSettings(similarity_threshold=1.5)

    def test_yaml_shape_round_trips(self) -> None:
        settings = MCPToolSearchSettings.model_validate(
            {
                "embedding_model": "emb",
                "rerank_model": "rr",
                "top_k": 3,
                "similarity_threshold": 0.2,
                "core_tools": ["a", "b"],
            }
        )
        assert settings.core_tools == ("a", "b")
        assert settings.model_dump() == {
            "embedding_model": "emb",
            "rerank_model": "rr",
            "top_k": 3,
            "similarity_threshold": 0.2,
            "core_tools": ("a", "b"),
        }


class TestCoerceTopK:
    def test_int_passthrough(self) -> None:
        assert coerce_top_k(3) == 3

    def test_numeric_string_coerced(self) -> None:
        assert coerce_top_k("7") == 7

    def test_float_truncated(self) -> None:
        assert coerce_top_k(3.9) == 3

    def test_non_numeric_string_returns_default(self) -> None:
        assert coerce_top_k("abc") == 5

    def test_none_returns_default(self) -> None:
        assert coerce_top_k(None) == 5

    def test_custom_default(self) -> None:
        assert coerce_top_k("nope", default=10) == 10


class TestSearchTools:
    def test_returns_matching_tools(self) -> None:
        results = search_tools("github issue", SAMPLE_TOOLS)
        names = [t["name"] for t in results]
        assert "github-create_issue" in names

    def test_ranks_by_relevance(self) -> None:
        results = search_tools("github", SAMPLE_TOOLS)
        names = [t["name"] for t in results]
        github_positions = [i for i, n in enumerate(names) if n.startswith("github")]
        other_positions = [i for i, n in enumerate(names) if not n.startswith("github")]
        assert all(g < o for g in github_positions for o in other_positions)

    def test_top_k_limits_results(self) -> None:
        results = search_tools("a", SAMPLE_TOOLS, top_k=2)
        assert len(results) <= 2

    def test_empty_query_returns_empty(self) -> None:
        assert search_tools("", SAMPLE_TOOLS) == ()

    def test_no_match_returns_empty(self) -> None:
        assert search_tools("xyzzy_nonexistent_zzz", SAMPLE_TOOLS) == ()

    def test_matches_description_not_just_name(self) -> None:
        results = search_tools("channel", SAMPLE_TOOLS)
        names = [t["name"] for t in results]
        assert "slack-list_channels" in names

    def test_case_insensitive(self) -> None:
        lower = [t["name"] for t in search_tools("github", SAMPLE_TOOLS)]
        upper = [t["name"] for t in search_tools("GITHUB", SAMPLE_TOOLS)]
        assert lower == upper

    def test_result_tools_have_full_schema(self) -> None:
        for tool in search_tools("github", SAMPLE_TOOLS):
            assert "name" in tool
            assert "description" in tool
            assert "inputSchema" in tool


class TestGetVirtualToolDefinitions:
    def test_returns_four_tools(self) -> None:
        assert len(get_virtual_tool_definitions()) == 4

    def test_agent_search_schema_requires_query(self) -> None:
        tools = get_virtual_tool_definitions()
        agent_tool = next(t for t in tools if t["name"] == AGENT_SEARCH_TOOL_NAME)
        props = agent_tool["inputSchema"]["properties"]
        assert set(props) == {"query", "top_k"}
        assert agent_tool["inputSchema"]["required"] == ["query"]

    def test_has_mcp_tool_search(self) -> None:
        names = [t["name"] for t in get_virtual_tool_definitions()]
        assert MCP_TOOL_SEARCH_TOOL_NAME in names

    def test_has_mcp_tool_call(self) -> None:
        names = [t["name"] for t in get_virtual_tool_definitions()]
        assert MCP_TOOL_CALL_TOOL_NAME in names

    def test_mcp_tool_search_schema_has_query(self) -> None:
        tools = get_virtual_tool_definitions()
        search_tool = next(t for t in tools if t["name"] == MCP_TOOL_SEARCH_TOOL_NAME)
        props = search_tool["inputSchema"]["properties"]
        assert "query" in props
        assert search_tool["inputSchema"]["required"] == ["query"]

    def test_mcp_tool_call_schema_has_tool_name_and_arguments(self) -> None:
        tools = get_virtual_tool_definitions()
        call_tool = next(t for t in tools if t["name"] == MCP_TOOL_CALL_TOOL_NAME)
        props = call_tool["inputSchema"]["properties"]
        assert "tool_name" in props
        assert "arguments" in props
        assert "tool_name" in call_tool["inputSchema"]["required"]

    def test_input_schemas_validate_arguments_like_the_mcp_server_does(self) -> None:
        from jsonschema import ValidationError, validate
        from mcp.types import Tool

        for definition in get_virtual_tool_definitions():
            tool = Tool.model_validate(definition)
            required_arguments = {name: "x" for name in tool.input_schema["required"]}
            validate(instance=required_arguments, schema=tool.input_schema)
            with pytest.raises(ValidationError):
                validate(instance={}, schema=tool.input_schema)

    def test_all_tools_have_description(self) -> None:
        for tool in get_virtual_tool_definitions():
            assert tool.get("description"), f"{tool['name']} missing description"

    def test_definitions_construct_mcp_protocol_tool(self) -> None:
        """The MCP protocol list_tools handler builds mcp.types.Tool(**d) from
        each definition, so the dict keys must stay valid Tool fields."""
        from mcp.types import Tool

        built = [Tool(**d) for d in get_virtual_tool_definitions()]
        assert {t.name for t in built} == {
            MCP_TOOL_SEARCH_TOOL_NAME,
            MCP_TOOL_CALL_TOOL_NAME,
            AGENT_SEARCH_TOOL_NAME,
            SKILL_SEARCH_TOOL_NAME,
        }


class TestListToolRestApiWithToolSearch:
    @pytest.mark.asyncio
    async def test_returns_only_virtual_tools_when_flag_enabled(self) -> None:
        from litellm.proxy.mcp_server.rest_endpoints import router

        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(
                mcp_tool_search_enabled=True,
                mcp_servers=["github", "slack"],
            ),
        )

        mock_request = MagicMock()
        mock_request.headers = {}

        list_fn = next(
            r.endpoint
            for r in router.routes
            if hasattr(r, "path") and r.path.endswith("/tools/list") and hasattr(r, "methods") and "GET" in r.methods
        )

        result = await list_fn(
            request=mock_request,
            server_id=None,
            include_disabled_tools=False,
            user_api_key_dict=user_api_key_dict,
        )

        assert result["error"] is None
        tool_names = [t["name"] for t in result["tools"]]
        assert set(tool_names) == {
            MCP_TOOL_SEARCH_TOOL_NAME,
            MCP_TOOL_CALL_TOOL_NAME,
            AGENT_SEARCH_TOOL_NAME,
            SKILL_SEARCH_TOOL_NAME,
        }

    @pytest.mark.asyncio
    async def test_returns_full_catalog_when_flag_disabled(self) -> None:
        from litellm.proxy.mcp_server.rest_endpoints import router

        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(
                mcp_tool_search_enabled=False,
                mcp_servers=["github"],
            ),
        )

        mock_request = MagicMock()
        mock_request.headers = {}

        fake_tools = [
            {
                "name": "github-create_issue",
                "description": "Create issue",
                "inputSchema": {"type": "object"},
            }
        ]

        list_fn = next(
            r.endpoint
            for r in router.routes
            if hasattr(r, "path") and r.path.endswith("/tools/list") and hasattr(r, "methods") and "GET" in r.methods
        )

        with (
            patch(
                "litellm.proxy.mcp_server.rest_endpoints.build_effective_auth_contexts",
                new_callable=AsyncMock,
                return_value=[user_api_key_dict],
            ),
            patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager,
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server",
                new_callable=AsyncMock,
                return_value=fake_tools,
            ),
            patch("litellm.proxy.mcp_server.rest_endpoints.IPAddressUtils"),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._prefetch_user_oauth_creds",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._v1_resolved_oauth2_server_ids",
                return_value=[],
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_server_auth_header",
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_user_oauth_extra_headers",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["github"])
            mock_manager.filter_server_ids_by_ip_with_info = MagicMock(return_value=(["github"], 0))
            mock_manager.get_mcp_server_by_id = MagicMock(return_value=MagicMock(name="github", server_id="github"))
            result = await list_fn(
                request=mock_request,
                server_id=None,
                include_disabled_tools=False,
                user_api_key_dict=user_api_key_dict,
            )

        tool_names = [t["name"] for t in result["tools"]]
        assert MCP_TOOL_SEARCH_TOOL_NAME not in tool_names
        assert "github-create_issue" in tool_names

    @pytest.mark.asyncio
    async def test_admin_include_disabled_tools_bypasses_virtual_catalog(self) -> None:
        """Regression: an admin listing with include_disabled_tools must see the
        real catalog (to configure allowlists) even when mcp_tool_search_enabled is
        set, instead of the two virtual tools."""
        from litellm.proxy.mcp_server.rest_endpoints import router

        user_api_key_dict = UserAPIKeyAuth(
            api_key="admin_key",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            object_permission=_make_perm(
                mcp_tool_search_enabled=True,
                mcp_servers=["github"],
            ),
        )

        mock_request = MagicMock()
        mock_request.headers = {}

        fake_tools = [
            {
                "name": "github-create_issue",
                "description": "Create issue",
                "inputSchema": {"type": "object"},
            }
        ]

        list_fn = next(
            r.endpoint
            for r in router.routes
            if hasattr(r, "path") and r.path.endswith("/tools/list") and hasattr(r, "methods") and "GET" in r.methods
        )

        with (
            patch(
                "litellm.proxy.mcp_server.rest_endpoints.build_effective_auth_contexts",
                new_callable=AsyncMock,
                return_value=[user_api_key_dict],
            ),
            patch("litellm.proxy.mcp_server.rest_endpoints.global_mcp_server_manager") as mock_manager,
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_tools_for_single_server",
                new_callable=AsyncMock,
                return_value=fake_tools,
            ),
            patch("litellm.proxy.mcp_server.rest_endpoints.IPAddressUtils"),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._prefetch_user_oauth_creds",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._v1_resolved_oauth2_server_ids",
                return_value=[],
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_server_auth_header",
                return_value=None,
            ),
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._get_user_oauth_extra_headers",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            mock_manager.get_allowed_mcp_servers = AsyncMock(return_value=["github"])
            mock_manager.filter_server_ids_by_ip_with_info = MagicMock(return_value=(["github"], 0))
            mock_manager.get_mcp_server_by_id = MagicMock(return_value=MagicMock(name="github", server_id="github"))
            result = await list_fn(
                request=mock_request,
                server_id=None,
                include_disabled_tools=True,
                user_api_key_dict=user_api_key_dict,
            )

        tool_names = [t["name"] for t in result["tools"]]
        assert MCP_TOOL_SEARCH_TOOL_NAME not in tool_names
        assert "github-create_issue" in tool_names


class TestCallToolRestApiVirtualTools:
    def _make_request(self, body: dict[str, Any]) -> MagicMock:
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value=body)
        mock_request.headers = {}
        mock_request.url = MagicMock()
        mock_request.url.path = "/mcp-rest/tools/call"
        return mock_request

    def _get_call_fn(self) -> Any:
        from litellm.proxy.mcp_server.rest_endpoints import router

        return next(
            r.endpoint
            for r in router.routes
            if hasattr(r, "path") and r.path.endswith("/tools/call") and hasattr(r, "methods") and "POST" in r.methods
        )

    @pytest.mark.asyncio
    async def test_mcp_tool_search_call_returns_tool_defs(self) -> None:
        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(
                mcp_tool_search_enabled=True,
                mcp_servers=["github"],
            ),
        )

        request = self._make_request({"name": MCP_TOOL_SEARCH_TOOL_NAME, "arguments": {"query": "create issue"}})

        mock_tool = MagicMock()
        mock_tool.name = "github-create_issue"
        mock_tool.description = "Create a GitHub issue"
        mock_tool.input_schema = {"type": "object", "properties": {}}

        with patch(
            "litellm.proxy.mcp_server.operations._list_mcp_tools",
            new_callable=AsyncMock,
            return_value=AggregateToolListing(tools=[mock_tool], outcomes={}),
        ):
            result = await self._get_call_fn()(
                request=request,
                user_api_key_dict=user_api_key_dict,
            )

        assert result.content
        assert result.content[0].type == "text"
        returned_tools = json.loads(result.content[0].text)
        assert isinstance(returned_tools, list)
        assert any(t["name"] == "github-create_issue" for t in returned_tools)

    @pytest.mark.asyncio
    async def test_mcp_tool_call_executes_discovered_tool(self) -> None:
        from mcp.types import CallToolResult, TextContent

        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(
                mcp_tool_search_enabled=True,
                mcp_servers=["github"],
            ),
        )

        request = self._make_request(
            {
                "name": MCP_TOOL_CALL_TOOL_NAME,
                "arguments": {
                    "tool_name": "github-create_issue",
                    "arguments": {"title": "bug", "repo": "myrepo"},
                },
            }
        )

        fake_result = CallToolResult(
            content=[TextContent(type="text", text="Issue created")],
            isError=False,
        )

        with (
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[MagicMock()],
            ),
            patch(
                "litellm.proxy.mcp_server.operations.execute_mcp_tool",
                new_callable=AsyncMock,
                return_value=fake_result,
            ) as mock_execute,
            patch(
                "litellm.proxy.mcp_server.rest_endpoints._fire_mcp_tool_call_logging",
                new_callable=AsyncMock,
                side_effect=RuntimeError("logging failed"),
            ) as mock_fire_logging,
        ):
            result = await self._get_call_fn()(
                request=request,
                user_api_key_dict=user_api_key_dict,
            )

        mock_execute.assert_awaited_once()
        mock_fire_logging.assert_awaited_once()
        assert mock_execute.await_args.kwargs["name"] == "github-create_issue"

        assert result.is_error is False
        assert result.content[0].text == "Issue created"

    @pytest.mark.asyncio
    async def test_mcp_tool_call_forwards_client_ip_for_ip_filtering(self) -> None:
        """Regression: the virtual call path must resolve allowed servers with the
        request's client IP so IP-restricted servers (available_on_public_internet:
        false) cannot be reached from a public IP."""
        from mcp.types import CallToolResult, TextContent

        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(mcp_tool_search_enabled=True, mcp_servers=["github"]),
        )
        request = self._make_request(
            {
                "name": MCP_TOOL_CALL_TOOL_NAME,
                "arguments": {"tool_name": "github-create_issue", "arguments": {}},
            }
        )

        fake_result = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)

        with (
            patch(
                "litellm.proxy.mcp_server.rest_endpoints.IPAddressUtils.get_mcp_client_ip",
                return_value="203.0.113.7",
            ),
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[MagicMock()],
            ) as mock_allowed,
            patch(
                "litellm.proxy.mcp_server.operations.execute_mcp_tool",
                new_callable=AsyncMock,
                return_value=fake_result,
            ),
        ):
            await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        mock_allowed.assert_awaited_once()
        assert mock_allowed.await_args.kwargs["client_ip"] == "203.0.113.7"

    @pytest.mark.asyncio
    async def test_mcp_tool_search_forwards_client_ip_for_ip_filtering(self) -> None:
        """Search must list tools through the IP-filtered catalog, not the raw one."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(mcp_tool_search_enabled=True, mcp_servers=["github"]),
        )
        request = self._make_request({"name": MCP_TOOL_SEARCH_TOOL_NAME, "arguments": {"query": "issue"}})

        with (
            patch(
                "litellm.proxy.mcp_server.rest_endpoints.IPAddressUtils.get_mcp_client_ip",
                return_value="203.0.113.7",
            ),
            patch(
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=[], outcomes={}),
            ) as mock_list,
        ):
            await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        mock_list.assert_awaited_once()
        assert mock_list.await_args.kwargs["client_ip"] == "203.0.113.7"

    @pytest.mark.asyncio
    async def test_agent_search_call_ranks_accessible_agents(self) -> None:
        from litellm.proxy.agent_endpoints.agent_search import AgentSearchHit, AgentSearchHits
        from litellm.types.agents import AgentResponse

        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        request = self._make_request(
            {"name": AGENT_SEARCH_TOOL_NAME, "arguments": {"query": "translate a document", "top_k": "1"}}
        )
        translator = AgentResponse(
            agent_id="translator",
            agent_name="document-translator",
            agent_card_params={"description": "Translates files", "skills": [{"id": "t", "name": "Translate"}]},
        )
        with (
            patch(  # test-quality-ok: the tool resolves agent access through proxy_server globals, no injection seam
                "litellm.proxy.agent_endpoints.auth.agent_permission_handler.accessible_agents",
                new_callable=AsyncMock,
                return_value=(translator,),
            ),
            patch(  # test-quality-ok: the embedding router only resolves via proxy_server globals, no injection seam
                "litellm.proxy.agent_endpoints.agent_search.search_agents",
                new_callable=AsyncMock,
                return_value=AgentSearchHits(hits=(AgentSearchHit(agent=translator, score=0.91),)),
            ) as mock_search,
        ):
            result = await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        assert result.is_error is False
        assert mock_search.await_args.kwargs["user_api_key_dict"] is user_api_key_dict
        assert json.loads(result.content[0].text) == [
            {
                "agent_id": "translator",
                "agent_name": "document-translator",
                "description": "Translates files",
                "skills": [{"name": "Translate", "description": "", "tags": []}],
                "score": 0.91,
            }
        ]
        assert mock_search.await_args.kwargs["query"] == "translate a document"
        assert mock_search.await_args.kwargs["top_k"] == 1
        assert mock_search.await_args.kwargs["agents"] == (translator,)

    @pytest.mark.asyncio
    async def test_skill_search_call_tolerates_malformed_top_k(self) -> None:
        """Regression: a caller-supplied non-numeric top_k must be coerced to the default,
        the same as agent_search, instead of raising a pydantic ValidationError that the
        endpoint's catch-all turns into an HTTP 500."""
        from mcp.types import CallToolResult, TextContent

        from litellm.llms.litellm_proxy.skills.skill_search import DEFAULT_SKILL_SEARCH_TOP_K

        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        request = self._make_request(
            {"name": SKILL_SEARCH_TOOL_NAME, "arguments": {"query": "translate a document", "top_k": "not-a-number"}}
        )
        fake_result = CallToolResult(content=[TextContent(type="text", text="[]")], isError=False)
        with patch(  # test-quality-ok: the embedding router only resolves via proxy_server globals, no injection seam
            "litellm.proxy.mcp_server.tool_search.handle_skill_search",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as mock_search:
            result = await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        assert result.is_error is False
        assert mock_search.await_args.kwargs["top_k"] == DEFAULT_SKILL_SEARCH_TOP_K
        assert mock_search.await_args.kwargs["query"] == "translate a document"

    @pytest.mark.asyncio
    async def test_agent_search_call_reports_missing_embedding_model_as_tool_error(self) -> None:
        from litellm.proxy.agent_endpoints.agent_search import AgentSearchNotConfigured

        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        request = self._make_request({"name": AGENT_SEARCH_TOOL_NAME, "arguments": {"query": "anything"}})
        with (
            patch(  # test-quality-ok: the tool resolves agent access through proxy_server globals, no injection seam
                "litellm.proxy.agent_endpoints.auth.agent_permission_handler.accessible_agents",
                new_callable=AsyncMock,
                return_value=(),
            ),
            patch(  # test-quality-ok: the embedding router only resolves via proxy_server globals, no injection seam
                "litellm.proxy.agent_endpoints.agent_search.search_agents",
                new_callable=AsyncMock,
                return_value=AgentSearchNotConfigured(reason="set agent_search_embedding_model"),
            ),
        ):
            result = await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        assert result.is_error is True
        assert result.content[0].text == "set agent_search_embedding_model"

    def _semantic_request(self, query: str = "FX") -> MagicMock:
        return self._make_request({"name": MCP_TOOL_SEARCH_TOOL_NAME, "arguments": {"query": query}})

    @pytest.mark.asyncio
    async def test_mcp_tool_search_ranks_the_callers_catalog_with_the_configured_embedding_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"embedding_model": "emb", "similarity_threshold": 0.5})
        user_api_key_dict = UserAPIKeyAuth(
            api_key="k", team_id="team-1", object_permission=_make_perm(mcp_tool_search_enabled=True)
        )

        async def fake_aembedding(model: str, input: list[str], metadata: dict[str, Any]) -> MagicMock:
            assert model == "emb"
            assert metadata["user_api_key"] == "k"
            assert metadata["user_api_key_team_id"] == "team-1"
            response = MagicMock()
            response.model_dump.return_value = {"data": [{"embedding": list(FAKE_VECTORS[t])} for t in input]}
            return response

        router = MagicMock()
        router.aembedding = AsyncMock(side_effect=fake_aembedding)
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
        with (
            patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
                "litellm.proxy.proxy_server.llm_router", router
            ),
            patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
                "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
            ),
            patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=list(CATALOG), outcomes={}),
            ) as mock_list,
        ):
            result = await self._get_call_fn()(request=self._semantic_request(), user_api_key_dict=user_api_key_dict)

        assert mock_list.await_args.kwargs["user_api_key_auth"] is user_api_key_dict
        assert key_limits.pre_call_hook.await_args.kwargs["call_type"] == "aembedding"
        assert key_limits.pre_call_hook.await_args.kwargs["data"]["model"] == "emb"
        assert result.is_error is False
        assert [t["name"] for t in json.loads(result.content[0].text)] == [FX_TOOL.name]

    @pytest.mark.asyncio
    async def test_mcp_tool_search_reports_missing_router_as_tool_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"embedding_model": "emb"})
        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", None
        ):
            result = await self._get_call_fn()(request=self._semantic_request(), user_api_key_dict=user_api_key_dict)
        assert result.is_error is True
        assert "mcp_tool_search.embedding_model" in result.content[0].text

    @staticmethod
    def _rerank_router(
        monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ) -> tuple[litellm.Router, respx.Route]:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

        def score_each_document(request: httpx.Request) -> httpx.Response:
            documents: Final = json.loads(request.content)["documents"]
            return httpx.Response(
                200,
                json={
                    "id": "rerank-1",
                    "results": [
                        {"index": index, "relevance_score": _rerank_score(text)} for index, text in enumerate(documents)
                    ],
                },
            )

        provider: Final = respx_mock.post(host="rerank.test").mock(side_effect=score_each_document)
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "rr",
                    "litellm_params": {
                        "model": "cohere/rerank-v3.5",
                        "api_key": "test-key",
                        "api_base": "https://rerank.test",
                    },
                }
            ]
        )
        return router, provider

    @pytest.mark.asyncio
    async def test_mcp_tool_search_reranks_with_the_configured_rerank_model(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"rerank_model": "rr"})
        user_api_key_dict = UserAPIKeyAuth(
            api_key="k", team_id="team-1", object_permission=_make_perm(mcp_tool_search_enabled=True)
        )
        router, provider = self._rerank_router(monkeypatch, respx_mock)
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
        request = self._semantic_request("get")
        request.headers = {"x-litellm-enable-message-redaction": "true", "litellm-disable-message-redaction": "true"}
        with (
            patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
                "litellm.proxy.proxy_server.llm_router", router
            ),
            patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the rerank call runs them like /rerank does
                "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
            ),
            patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=list(CATALOG), outcomes={}),
            ),
        ):
            result = await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)

        assert result.is_error is False
        assert json.loads(result.content[0].text) == [
            _scored(CALENDAR_TOOL, 0.95),
            _scored(WEATHER_TOOL, 0.9),
            _scored(FX_TOOL, 0.2),
        ]
        checked = key_limits.pre_call_hook.await_args.kwargs
        assert checked["call_type"] == "arerank"
        assert checked["data"]["metadata"]["user_api_key_team_id"] == "team-1"
        assert checked["data"]["metadata"]["headers"] == {"x-litellm-enable-message-redaction": "true"}
        assert json.loads(provider.calls.last.request.content)["query"] == "get"

    @pytest.mark.asyncio
    async def test_a_key_not_allowed_the_rerank_model_gets_the_keyword_order_without_a_rerank_call(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"rerank_model": "rr"})
        user_api_key_dict = UserAPIKeyAuth(
            api_key="k", models=["text-embedding-3-small"], object_permission=_make_perm(mcp_tool_search_enabled=True)
        )
        router, provider = self._rerank_router(monkeypatch, respx_mock)
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
        with (
            patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
                "litellm.proxy.proxy_server.llm_router", router
            ),
            patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the rerank call runs them like /rerank does
                "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
            ),
            patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=list(CATALOG), outcomes={}),
            ),
        ):
            result = await self._get_call_fn()(
                request=self._semantic_request("get"), user_api_key_dict=user_api_key_dict
            )

        assert result.is_error is False
        hits = json.loads(result.content[0].text)
        assert [hit["name"] for hit in hits] == [FX_TOOL.name, WEATHER_TOOL.name]
        assert all("score" not in hit for hit in hits)
        assert not provider.calls
        key_limits.pre_call_hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rerank_model_without_a_router_is_a_tool_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"rerank_model": "rr"})
        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", None
        ):
            result = await self._get_call_fn()(request=self._semantic_request(), user_api_key_dict=user_api_key_dict)
        assert result.is_error is True
        assert (
            result.content[0].text
            == "litellm_settings.mcp_tool_search.rerank_model needs a model_list so it can be called"
        )

    @pytest.mark.asyncio
    async def test_proxy_search_tools_reranks_with_the_configured_rerank_model(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"rerank_model": "rr"})
        listed = tuple(with_mcp_proxy_identity(tool, "srv") for tool in CATALOG)
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
        with (
            patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
                "litellm.proxy.proxy_server.llm_router", self._rerank_router(monkeypatch, respx_mock)[0]
            ),
            patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the rerank call runs them like /rerank does
                "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
            ),
            patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=list(listed), outcomes={}),
            ),
        ):
            result = await handle_mcp_proxy_tool(
                name=MCP_PROXY_SEARCH_TOOL_NAME,
                arguments={"query": "get"},
                user_api_key_dict=UserAPIKeyAuth(api_key="k"),
            )

        assert result.is_error is False
        assert [(hit["name"], hit["score"]) for hit in json.loads(result.content[0].text)] == [
            (CALENDAR_TOOL.name, 0.95),
            (WEATHER_TOOL.name, 0.9),
            (FX_TOOL.name, 0.2),
        ]

    @pytest.mark.asyncio
    async def test_proxy_search_tools_reports_rerank_model_without_a_router(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"rerank_model": "rr"})
        with (
            patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
                "litellm.proxy.proxy_server.llm_router", None
            ),
            patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
                "litellm.proxy.mcp_server.operations._list_mcp_tools",
                new_callable=AsyncMock,
                return_value=AggregateToolListing(tools=list(CATALOG), outcomes={}),
            ),
        ):
            result = await handle_mcp_proxy_tool(
                name=MCP_PROXY_SEARCH_TOOL_NAME,
                arguments={"query": "get"},
                user_api_key_dict=UserAPIKeyAuth(api_key="k"),
            )
        assert result.is_error is True
        assert (
            result.content[0].text
            == "litellm_settings.mcp_tool_search.rerank_model needs a model_list so it can be called"
        )

    @pytest.mark.asyncio
    async def test_mcp_tool_search_reports_invalid_settings_as_tool_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 0})
        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        result = await self._get_call_fn()(request=self._semantic_request(), user_api_key_dict=user_api_key_dict)
        assert result.is_error is True
        assert "top_k" in result.content[0].text

    @pytest.mark.asyncio
    async def test_agent_search_requires_flag_enabled(self) -> None:
        from fastapi import HTTPException

        user_api_key_dict = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=False))
        request = self._make_request({"name": AGENT_SEARCH_TOOL_NAME, "arguments": {"query": "anything"}})
        with pytest.raises(HTTPException) as exc_info:
            await self._get_call_fn()(request=request, user_api_key_dict=user_api_key_dict)
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_mcp_tool_search_requires_flag_enabled(self) -> None:
        from fastapi import HTTPException

        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            object_permission=_make_perm(mcp_tool_search_enabled=False),
        )

        request = self._make_request({"name": MCP_TOOL_SEARCH_TOOL_NAME, "arguments": {"query": "create issue"}})

        with pytest.raises(HTTPException) as exc_info:
            await self._get_call_fn()(
                request=request,
                user_api_key_dict=user_api_key_dict,
            )

        assert exc_info.value.status_code in (400, 403, 404)


class TestDispatchVirtualMcpTool:
    """Covers the SSE/protocol-path interception helper in server.py."""

    @pytest.mark.asyncio
    async def test_returns_none_for_non_virtual_tool(self) -> None:
        from litellm.proxy.mcp_server.server import (
            _dispatch_virtual_mcp_tool,
        )

        result = await _dispatch_virtual_mcp_tool(
            name="github-create_issue",
            arguments={},
            user_api_key_auth=UserAPIKeyAuth(api_key="k"),
            client_ip=None,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_rejects_when_flag_disabled(self) -> None:
        from litellm.proxy.mcp_server.server import (
            _dispatch_virtual_mcp_tool,
        )

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=False))
        result = await _dispatch_virtual_mcp_tool(
            name=MCP_TOOL_SEARCH_TOOL_NAME,
            arguments={"query": "x"},
            user_api_key_auth=uak,
            client_ip=None,
        )
        assert result is not None
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_routes_search_with_client_ip(self) -> None:
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(
            "litellm.proxy.mcp_server.tool_search.handle_mcp_tool_search",
            new_callable=AsyncMock,
            return_value="SEARCH_RESULT",
        ) as mock_search:
            result = await mcp_operations._dispatch_virtual_mcp_tool(
                name=MCP_TOOL_SEARCH_TOOL_NAME,
                arguments={"query": "q", "top_k": 3},
                user_api_key_auth=uak,
                client_ip="203.0.113.9",
            )

        assert result == "SEARCH_RESULT"
        assert mock_search.await_args.kwargs["client_ip"] == "203.0.113.9"
        assert mock_search.await_args.kwargs["query"] == "q"
        assert mock_search.await_args.kwargs["top_k"] == 3

    @pytest.mark.asyncio
    async def test_routes_agent_search_to_its_handler(self) -> None:
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(  # test-quality-ok: dispatch routing is the subject; the handler is faked like its siblings here
            "litellm.proxy.mcp_server.tool_search.handle_agent_search",
            new_callable=AsyncMock,
            return_value="AGENT_RESULT",
        ) as mock_agent_search:
            result = await mcp_operations._dispatch_virtual_mcp_tool(
                name=AGENT_SEARCH_TOOL_NAME,
                arguments={"query": "translate a document", "top_k": "2"},
                user_api_key_auth=uak,
                client_ip=None,
            )

        assert result == "AGENT_RESULT"
        assert mock_agent_search.await_args.kwargs == {
            "query": "translate a document",
            "top_k": 2,
            "user_api_key_dict": uak,
        }

    @pytest.mark.asyncio
    async def test_agent_search_rejected_when_flag_disabled(self) -> None:
        from litellm.proxy.mcp_server.server import _dispatch_virtual_mcp_tool

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=False))
        result = await _dispatch_virtual_mcp_tool(
            name=AGENT_SEARCH_TOOL_NAME, arguments={"query": "x"}, user_api_key_auth=uak, client_ip=None
        )
        assert result is not None
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_routes_call_with_client_ip(self) -> None:
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(
            "litellm.proxy.mcp_server.tool_search.handle_mcp_tool_call",
            new_callable=AsyncMock,
            return_value="CALL_RESULT",
        ) as mock_call:
            result = await mcp_operations._dispatch_virtual_mcp_tool(
                name=MCP_TOOL_CALL_TOOL_NAME,
                arguments={"tool_name": "math-add", "arguments": {"a": 1, "b": 2}},
                user_api_key_auth=uak,
                client_ip="203.0.113.9",
                mcp_auth_header="bearer-xyz",
                mcp_server_auth_headers={"github": {"Authorization": "Bearer gh"}},
                oauth2_headers={"Authorization": "Bearer oauth"},
                raw_headers={"x-mcp-auth": "tok"},
            )

        assert result == "CALL_RESULT"
        kw = mock_call.await_args.kwargs
        assert kw["tool_name"] == "math-add"
        assert kw["client_ip"] == "203.0.113.9"
        assert kw["mcp_auth_header"] == "bearer-xyz"
        assert kw["mcp_server_auth_headers"] == {"github": {"Authorization": "Bearer gh"}}
        assert kw["oauth2_headers"] == {"Authorization": "Bearer oauth"}
        assert kw["raw_headers"] == {"x-mcp-auth": "tok"}

    @pytest.mark.asyncio
    async def test_call_builds_and_forwards_logging_obj(self) -> None:
        """Regression: the SSE dispatch must run the pre-call pipeline and forward
        the resulting logging object to handle_mcp_tool_call, otherwise mcp_tool_call
        over /mcp/ skips spend logging and guardrails (unlike the REST path)."""
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        sentinel_logging_obj = object()
        with (
            patch.object(
                mcp_operations,
                "_build_virtual_call_logging_obj",
                new_callable=AsyncMock,
                return_value=sentinel_logging_obj,
            ) as mock_build,
            patch(
                "litellm.proxy.mcp_server.tool_search.handle_mcp_tool_call",
                new_callable=AsyncMock,
                return_value="CALL_RESULT",
            ) as mock_call,
        ):
            await mcp_operations._dispatch_virtual_mcp_tool(
                name=MCP_TOOL_CALL_TOOL_NAME,
                arguments={"tool_name": "math-add", "arguments": {"a": 1}},
                user_api_key_auth=uak,
                client_ip=None,
            )

        assert mock_build.await_count == 1
        assert mock_call.await_args.kwargs["litellm_logging_obj"] is sentinel_logging_obj

    @pytest.mark.asyncio
    async def test_search_coerces_non_int_top_k(self) -> None:
        """Regression: a non-integer top_k from an MCP client must not raise; it
        falls back to the default instead of ValueError propagating out."""
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(
            "litellm.proxy.mcp_server.tool_search.handle_mcp_tool_search",
            new_callable=AsyncMock,
            return_value="SEARCH_RESULT",
        ) as mock_search:
            await mcp_operations._dispatch_virtual_mcp_tool(
                name=MCP_TOOL_SEARCH_TOOL_NAME,
                arguments={"query": "issue", "top_k": "not-a-number"},
                user_api_key_auth=uak,
                client_ip=None,
            )

        assert mock_search.await_args.kwargs["top_k"] == 5

    @pytest.mark.asyncio
    async def test_call_handler_forwards_auth_headers_to_execute(self) -> None:
        """Regression: per-request auth headers must reach execute_mcp_tool so
        upstream MCP servers needing pass-through auth can be called."""
        from mcp.types import CallToolResult, TextContent

        from litellm.proxy.mcp_server.tool_search import (
            handle_mcp_tool_call,
        )

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        fake = CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)
        with (
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[MagicMock()],
            ) as mock_allowed,
            patch(
                "litellm.proxy.mcp_server.operations.execute_mcp_tool",
                new_callable=AsyncMock,
                return_value=fake,
            ) as mock_exec,
        ):
            sentinel_logging_obj = object()
            await handle_mcp_tool_call(
                tool_name="github-create_issue",
                arguments={},
                user_api_key_dict=uak,
                mcp_servers=["github"],
                mcp_auth_header="bearer-xyz",
                mcp_server_auth_headers={"github": {"Authorization": "Bearer gh"}},
                oauth2_headers={"Authorization": "Bearer oauth"},
                raw_headers={"x-mcp-auth": "tok"},
                litellm_logging_obj=sentinel_logging_obj,
            )

        kw = mock_exec.await_args.kwargs
        assert kw["mcp_auth_header"] == "bearer-xyz"
        assert kw["mcp_server_auth_headers"] == {"github": {"Authorization": "Bearer gh"}}
        assert kw["oauth2_headers"] == {"Authorization": "Bearer oauth"}
        assert kw["raw_headers"] == {"x-mcp-auth": "tok"}
        # Spend logging: the logging object must reach execute_mcp_tool
        assert kw["litellm_logging_obj"] is sentinel_logging_obj
        # Scoped session: the requested mcp_servers scope must reach server resolution
        assert mock_allowed.await_args.kwargs["mcp_servers"] == ["github"]

    @pytest.mark.asyncio
    async def test_call_rejected_when_no_accessible_servers(self) -> None:
        """Regression: a key with no accessible MCP servers must not reach
        execute_mcp_tool, where an unprefixed local tool name would otherwise
        run via the local registry without a server permission check."""
        from fastapi import HTTPException

        from litellm.proxy.mcp_server.tool_search import (
            handle_mcp_tool_call,
        )

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with (
            patch(
                "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "litellm.proxy.mcp_server.operations.execute_mcp_tool",
                new_callable=AsyncMock,
            ) as mock_exec,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await handle_mcp_tool_call(
                    tool_name="local_secret_tool",
                    arguments={},
                    user_api_key_dict=uak,
                )

        assert exc_info.value.status_code == 403
        mock_exec.assert_not_awaited()


class TestCaptureHostProgressCallback:
    @pytest.mark.parametrize("meta", [None, {}, {"traceparent": "trace"}])
    def test_returns_none_without_progress(self, _mcp_request_ctx, meta) -> None:
        from litellm.proxy.mcp_server.server import _capture_host_progress_callback

        assert _capture_host_progress_callback(_mcp_request_ctx(meta=meta)) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("token", ["tok12345", 12345, 0])
    @pytest.mark.parametrize("message", [None, "halfway"])
    @pytest.mark.parametrize("delivery_error", [None, RuntimeError("request stream closed")])
    async def test_forwards_progress_on_originating_request(
        self, _mcp_request_ctx, token, message, delivery_error
    ) -> None:
        from mcp.server.connection import Connection
        from mcp.server.session import ServerSession
        from mcp.shared.dispatcher import DispatchContext
        from mcp.types import CallToolRequestParams

        from litellm.proxy.mcp_server.server import _capture_host_progress_callback

        params = CallToolRequestParams.model_validate(
            {"name": "tool", "_meta": {"progressToken": token}}, by_name=False
        )
        channel = AsyncMock(spec=DispatchContext, progress=AsyncMock(side_effect=delivery_error))
        connection = MagicMock(spec=Connection, protocol_version="2025-11-25", outbound=AsyncMock())
        session = ServerSession(channel, connection, request_meta=params.meta)
        callback = _capture_host_progress_callback(_mcp_request_ctx(meta=params.meta, session=session))
        assert callback is not None
        await callback(0.5, 1.0, message)
        channel.progress.assert_awaited_once_with(0.5, 1.0, message)
        connection.outbound.notify.assert_not_awaited()


class TestHandleListToolsVirtual:
    """Covers the protocol list_tools early-return when the flag is enabled."""

    @pytest.mark.asyncio
    async def test_returns_virtual_tools_when_flag_enabled(self, _mcp_request_ctx) -> None:
        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with patch(
            "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
            new_callable=AsyncMock,
            return_value=(uak, None, None, None, None, None, None),
        ):
            result = await srv.handle_list_tools(_mcp_request_ctx(), _paged_params())

        assert {t.name for t in result.tools} == {
            MCP_TOOL_SEARCH_TOOL_NAME,
            MCP_TOOL_CALL_TOOL_NAME,
            AGENT_SEARCH_TOOL_NAME,
            SKILL_SEARCH_TOOL_NAME,
        }


class TestMcpServerToolCallErrorHandling:
    """The protocol tool-call handler must convert virtual-tool errors to an
    isError CallToolResult instead of letting them raise out of the handler."""

    @pytest.mark.asyncio
    async def test_virtual_tool_error_returns_iserror_not_raised(self, _mcp_request_ctx) -> None:
        from fastapi import HTTPException

        from litellm.proxy.mcp_server import server as srv

        uak = UserAPIKeyAuth(api_key="k", object_permission=_make_perm(mcp_tool_search_enabled=True))
        with (
            patch(
                "litellm.proxy.mcp_server.server.get_or_extract_auth_context",
                new_callable=AsyncMock,
                return_value=(uak, None, None, None, None, None, None),
            ),
            patch(
                "litellm.proxy.mcp_server.operations._dispatch_virtual_mcp_tool",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=403, detail="User not allowed to call this tool"),
            ),
        ):
            from mcp.types import CallToolRequestParams

            result = await srv.mcp_server_tool_call(
                _mcp_request_ctx(),
                CallToolRequestParams(
                    name=MCP_TOOL_CALL_TOOL_NAME,
                    arguments={"tool_name": "other-server-tool", "arguments": {}},
                ),
            )

        assert result.is_error is True
        assert "User not allowed to call this tool" in result.content[0].text


@pytest.mark.asyncio
async def test_handle_mcp_tool_call_scoped_denial_names_the_binding_agent() -> None:
    from fastapi import HTTPException

    from litellm.proxy.mcp_server.tool_search import handle_mcp_tool_call

    agent_bound_key = UserAPIKeyAuth(api_key="test_key", agent_id="agent-123")

    async def resolve(user_api_key_auth, mcp_servers, client_ip=None):
        if user_api_key_auth.agent_id:
            return []
        return [
            SimpleNamespace(
                server_id="srv-github", server_name="github", alias=None, short_prefix=None, access_groups=[]
            )
        ]

    with patch(  # test-quality-ok: the permission resolver is a module-level function; the suite's only seam
        "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
        new=AsyncMock(side_effect=resolve),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await handle_mcp_tool_call(
                tool_name="github-create_issue",
                arguments={},
                user_api_key_dict=agent_bound_key,
                mcp_servers=["github"],
            )

    assert exc_info.value.status_code == 403
    assert "MCP server 'github'" in exc_info.value.detail["error"]
    assert "agent 'agent-123'" in exc_info.value.detail["error"]


@pytest.mark.asyncio
async def test_mcp_tool_search_leaves_the_listed_tools_slot_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search lists the whole catalog but serves only its hits, so the listing must not fill the
    caller's listed-tools slot: a later call to a tool the search never returned is not a listed tool."""
    monkeypatch.setattr(litellm, "mcp_tool_search", None)
    manager = mcp_operations.global_mcp_server_manager
    server = MCPServer(server_id="search-slot", name="search-slot", transport=MCPTransport.http, url="http://slot")
    user = UserAPIKeyAuth(api_key="sk-search-slot", user_id="searcher")
    upstream = [
        Tool(name="echo", description="Echo text back", inputSchema={"type": "object"}),
        Tool(name="delete_note", description="Delete a note", inputSchema={"type": "object"}),
    ]
    with (
        patch.dict(manager.tool_name_to_mcp_server_name_mapping),
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(manager, "create_mcp_client", AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", AsyncMock(return_value=ListToolsResult(tools=upstream))),
    ):
        try:
            result = await handle_mcp_tool_search(query="echo", top_k=1, user_api_key_dict=user)
            caller = ListedToolsCaller(user_api_key_auth=user)
            listed = [manager.get_listed_tool(server, tool.name, caller) for tool in upstream]
        finally:
            manager._drop_listed_tools(server.server_id)

    assert result.is_error is False
    assert [hit["name"] for hit in json.loads(result.content[0].text)] == ["search-slot-echo"]
    assert listed == [None, None]


@pytest.mark.asyncio
async def test_cold_concurrent_schema_validation_accepts_valid_arguments() -> None:
    import psutil

    from litellm.proxy.mcp_server.tool_search import (
        _MAX_VALIDATION_WORKERS,
        _tool_argument_validation_error,
    )

    schema: Final = {
        "type": "object",
        "$defs": {"amount": {"type": "number", "multipleOf": 0.25}},
        "properties": {"amount": {"$ref": "#/$defs/amount"}},
    }
    original_affinity: Final = os.sched_getaffinity(0) if sys.platform == "linux" else None
    existing_children: Final = frozenset(child.pid for child in psutil.Process().children())
    try:
        if original_affinity is not None:
            os.sched_setaffinity(0, {min(original_affinity)})
        for _ in range(2):
            results: Final = await asyncio.gather(
                *(_tool_argument_validation_error(schema, {"amount": 0.75}, timeout_seconds=90.0) for _ in range(8))
            )
            assert results == [None] * 8, "Cold and warm workers must accept valid concurrent tool arguments"
        workers: Final = tuple(
            child
            for child in psutil.Process().children()
            if child.pid not in existing_children and "anyio.to_process" in child.cmdline()
        )
        assert 1 <= len(workers) <= (1 if original_affinity is not None else _MAX_VALIDATION_WORKERS), (
            "Validation must not start more cold workers than the CPUs it can run on"
        )
    finally:
        if original_affinity is not None:
            os.sched_setaffinity(0, original_affinity)


_PROXY_KEYWORD: Final = MCPToolSearchSettings()
_PROXY_EMBEDDING: Final = MCPToolSearchSettings(embedding_model="proxy-emb", top_k=10, similarity_threshold=0.5)


def _ranking(ranking: str | None = None, model: str | None = None) -> LiteLLM_ObjectPermissionTable:
    return _make_perm(
        mcp_tool_search_enabled=True, mcp_tool_search_ranking=ranking, mcp_tool_search_embedding_model=model
    )


def _caller(
    key: LiteLLM_ObjectPermissionTable | None = None, team: LiteLLM_ObjectPermissionTable | None = None
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="k", object_permission=key, team_object_permission=team)


@pytest.mark.parametrize(
    ("proxy", "key", "team", "embedding_model"),
    [
        pytest.param(_PROXY_KEYWORD, None, None, None, id="no_override_keeps_proxy_keyword"),
        pytest.param(_PROXY_EMBEDDING, None, None, "proxy-emb", id="no_override_keeps_proxy_embedding"),
        pytest.param(_PROXY_EMBEDDING, _ranking("keyword"), None, None, id="key_keyword_beats_proxy_embedding"),
        pytest.param(_PROXY_KEYWORD, _ranking("embedding", "key-emb"), None, "key-emb", id="key_embedding_own_model"),
        pytest.param(_PROXY_EMBEDDING, _ranking("embedding"), None, "proxy-emb", id="key_embedding_proxy_model"),
        pytest.param(
            _PROXY_KEYWORD, _ranking(), _ranking("embedding", "team-emb"), "team-emb", id="key_inherits_team_embedding"
        ),
        pytest.param(
            _PROXY_KEYWORD, _ranking("keyword"), _ranking("embedding", "team-emb"), None, id="key_keyword_beats_team"
        ),
        pytest.param(_PROXY_KEYWORD, _ranking(model="key-emb"), None, None, id="model_alone_keeps_keyword"),
        pytest.param(
            _PROXY_EMBEDDING, _ranking(model="key-emb"), None, "key-emb", id="key_model_under_proxy_embedding"
        ),
        pytest.param(
            _PROXY_KEYWORD,
            _ranking(model="key-emb"),
            _ranking("embedding", "team-emb"),
            "key-emb",
            id="key_model_beats_team_model",
        ),
        pytest.param(
            _PROXY_EMBEDDING, _ranking(model="key-emb"), _ranking("keyword"), None, id="team_keyword_beats_proxy"
        ),
        pytest.param(
            _PROXY_EMBEDDING, _ranking("embedding", "   "), None, "proxy-emb", id="blank_key_model_falls_back_to_proxy"
        ),
    ],
)
def test_ranking_resolves_key_then_team_then_proxy(
    proxy: MCPToolSearchSettings,
    key: LiteLLM_ObjectPermissionTable | None,
    team: LiteLLM_ObjectPermissionTable | None,
    embedding_model: str | None,
) -> None:
    assert resolved_mcp_tool_search_settings(_caller(key, team), proxy) == proxy.model_copy(
        update={"embedding_model": embedding_model}
    )


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        pytest.param(
            _ranking("embedding"),
            "mcp_tool_search_ranking is embedding but no mcp_tool_search_embedding_model is set "
            "on the key, its team or litellm_settings.mcp_tool_search",
            id="embedding_without_any_model",
        ),
        pytest.param(
            _ranking("Keyword"),
            "mcp_tool_search_ranking 'Keyword' is not 'keyword' or 'embedding'",
            id="stored_value_outside_the_literal",
        ),
    ],
)
def test_an_unresolvable_ranking_is_reported_instead_of_picking_a_mode(
    key: LiteLLM_ObjectPermissionTable, reason: str
) -> None:
    assert resolved_mcp_tool_search_settings(_caller(key), _PROXY_KEYWORD) == SearchSettingsRefused(reason)


async def _native_search(caller: UserAPIKeyAuth, query: str) -> CallToolResult:
    return await handle_mcp_tool_search(query=query, top_k=5, user_api_key_dict=caller)


async def _proxy_search(caller: UserAPIKeyAuth, query: str) -> CallToolResult:
    return await handle_mcp_proxy_tool(
        name=MCP_PROXY_SEARCH_TOOL_NAME, arguments={"query": query}, user_api_key_dict=caller
    )


def _catalog_for(
    **kwargs: object,
) -> AggregateToolListing:  # kwargs-ok: stands in for _list_mcp_tools, which both routes call with many keywords
    tools: Final = (
        [with_mcp_proxy_identity(tool, "treasury") for tool in CATALOG] if kwargs.get("mcp_proxy_mode") else CATALOG
    )
    return AggregateToolListing(tools=list(tools), outcomes={})


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_a_key_set_to_keyword_never_embeds_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "mcp_tool_search", {"embedding_model": "proxy-emb"})
    router: Final = MagicMock()
    router.aembedding = AsyncMock()
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(_caller(_ranking("keyword")), "foreign")

    router.aembedding.assert_not_awaited()
    assert (result.is_error, [hit["name"] for hit in json.loads(result.content[0].text)]) == (False, [FX_TOOL.name])


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_a_key_embedding_model_the_router_refuses_is_a_tool_error_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "mcp_tool_search", {})

    async def refuse(model: str, input: Sequence[str], metadata: Mapping[str, object]) -> None:
        raise litellm.BadRequestError(message=f"no healthy deployments for {model}", model=model, llm_provider="openai")

    router: Final = MagicMock()
    router.aembedding = AsyncMock(side_effect=refuse)
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(_caller(_ranking("embedding", "key-emb"), _ranking("keyword")), "FX")

    assert (result.is_error, "no healthy deployments for key-emb" in result.content[0].text) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
@pytest.mark.parametrize(
    "proxy_setting, key_permission, team_permission, key_models, agent_models, expected",
    [
        pytest.param(
            {"embedding_model": "proxy-emb"},
            _ranking(),
            None,
            ["gpt-4o"],
            None,
            (False, FX_TOOL.name),
            id="proxy_model_is_not_checked",
        ),
        pytest.param(
            {},
            _ranking("embedding", "key-emb"),
            None,
            ["gpt-4o"],
            None,
            (True, "mcp_tool_search_embedding_model 'key-emb' is not a model this key can call"),
            id="override_outside_the_key_models_is_refused",
        ),
        pytest.param(
            {},
            _ranking("embedding", "key-emb"),
            None,
            ["key-emb"],
            None,
            (False, FX_TOOL.name),
            id="override_inside_the_key_models",
        ),
        pytest.param(
            {"embedding_model": "proxy-emb"},
            _ranking("keyword", "key-emb"),
            None,
            ["gpt-4o"],
            None,
            (False, FX_TOOL.name),
            id="override_model_under_keyword_ranking_is_not_checked",
        ),
        pytest.param(
            {},
            _ranking(),
            _ranking("embedding", "key-emb"),
            ["gpt-4o"],
            None,
            (True, "mcp_tool_search_embedding_model 'key-emb' is not a model this key can call"),
            id="team_override_outside_the_key_models_is_refused",
        ),
        pytest.param(
            {},
            _ranking(),
            _ranking("embedding", "key-emb"),
            ["key-emb"],
            None,
            (False, FX_TOOL.name),
            id="team_override_inside_the_key_models",
        ),
        pytest.param(
            {},
            _ranking("embedding", "key-emb"),
            None,
            ["key-emb"],
            ["gpt-4o"],
            (True, "mcp_tool_search_embedding_model 'key-emb' is not a model this key can call"),
            id="override_outside_the_managed_agents_model_grants_is_refused",
        ),
        pytest.param(
            {},
            _ranking("embedding", "key-emb"),
            None,
            ["key-emb"],
            ["key-emb"],
            (False, FX_TOOL.name),
            id="override_inside_the_managed_agents_model_grants",
        ),
    ],
)
async def test_only_a_key_or_team_embedding_model_is_checked_against_the_key_models(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]],
    proxy_setting: Mapping[str, str],
    key_permission: LiteLLM_ObjectPermissionTable,
    team_permission: LiteLLM_ObjectPermissionTable | None,
    key_models: Sequence[str],
    agent_models: Sequence[str] | None,
    expected: tuple[bool, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.agents import AgentResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", dict(proxy_setting))

    async def embed(model: str, input: Sequence[str], metadata: Mapping[str, object]) -> MagicMock:
        response: Final = MagicMock()
        response.model_dump.return_value = {
            "data": [{"embedding": [1.0, 0.0] if "foreign" in t.lower() or t == "FX" else [0.0, 1.0]} for t in input]
        }
        return response

    router: Final = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "stub"}}
            for name in ("proxy-emb", "key-emb", "gpt-4o")
        ]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    key: Final = UserAPIKeyAuth(
        api_key="k", models=list(key_models), object_permission=key_permission, team_object_permission=team_permission
    )
    agent: Final = (
        None
        if agent_models is None
        else AgentResponse(
            agent_id="agent-1",
            agent_name="agent",
            agent_card_params={},
            object_permission={"models": list(agent_models)},
        )
    )
    caller: Final = (
        key if agent is None else key.model_copy(update={"agent_id": "agent-1", "managed_agent_policy": agent})
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; the router's model access lookups stay real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX" if key_permission.mcp_tool_search_ranking != "keyword" else "foreign")

    text: Final = result.content[0].text
    assert (result.is_error, text if result.is_error else json.loads(text)[0]["name"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_invalid_proxy_settings_are_a_tool_error_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 0})
    with patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the settings check under test stays real
        "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
    ):
        result: Final = await search(_caller(_ranking("keyword")), "FX")

    assert (result.is_error, "top_k" in result.content[0].text) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_an_unresolvable_ranking_is_a_tool_error_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "mcp_tool_search", {})
    list_tools: Final = AsyncMock(side_effect=_catalog_for)
    with patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
        "litellm.proxy.mcp_server.operations._list_mcp_tools", list_tools
    ):
        result: Final = await search(_caller(_ranking("embedding")), "FX")

    list_tools.assert_not_awaited()
    assert (result.is_error, result.content[0].text) == (
        True,
        "mcp_tool_search_ranking is embedding but no mcp_tool_search_embedding_model is set "
        "on the key, its team or litellm_settings.mcp_tool_search",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_key_access_group_override_is_allowed_outside_team_models_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {"model_name": "chat-model", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "group-emb", "litellm_params": {"model": "openai/text-embedding-3-large"}},
        ]
    )
    auth_cache: Final = UserApiKeyCache()
    auth_cache.set_cache(
        key=AuthObject.access_group("emb-group"),
        value=LiteLLM_AccessGroupTable(
            access_group_id="emb-group",
            access_group_name="emb-group",
            access_model_names=["group-emb"],
            assigned_team_ids=["team-1"],
        ),
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        team_id="team-1",
        team_models=["chat-model"],
        models=[],
        access_group_ids=["emb-group"],
        object_permission=_ranking("embedding", "group-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: prisma_client is a module global; non-None enables the real cache-backed access-group lookup
            "litellm.proxy.proxy_server.prisma_client", object()
        ),
        patch(  # test-quality-ok: user_api_key_cache is a module global; the real DualCache serves the access group
            "litellm.proxy.proxy_server.user_api_key_cache", auth_cache
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; the router's access-group lookups stay real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert json.loads(result.content[0].text)[0]["name"] == "treasury-get_rates"
    assert called_models and set(called_models) == {"group-emb"}


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_key_alias_override_calls_resolved_target_model_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {"model_name": "forbidden-emb", "litellm_params": {"model": "openai/text-embedding-3-large"}},
            {"model_name": "allowed-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
        ]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["allowed-emb"],
        aliases={"forbidden-emb": "allowed-emb"},
        object_permission=_ranking("embedding", "forbidden-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; the router's model access lookups stay real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert json.loads(result.content[0].text)[0]["name"] == "treasury-get_rates"
    assert called_models and set(called_models) == {"allowed-emb"}


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_saved_model_group_alias_override_allows_and_dispatches_target_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "allowed-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["allowed-emb"],
        router_settings={"model_group_alias": {"saved-emb": "allowed-emb"}},
        object_permission=_ranking("embedding", "saved-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; the router's model access lookups stay real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert json.loads(result.content[0].text)[0]["name"] == "treasury-get_rates"
    assert called_models and set(called_models) == {"allowed-emb"}


@pytest.mark.asyncio
async def test_team_alias_override_cannot_bypass_project_model_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.router import Router

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    router: Final = Router(
        model_list=[
            {"model_name": "allowed-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
            {"model_name": "forbidden-emb", "litellm_params": {"model": "openai/text-embedding-3-large"}},
        ]
    )
    auth_cache: Final = UserApiKeyCache()
    auth_cache.set_cache(
        key=AuthObject.project("proj-1"),
        value=LiteLLM_ProjectTableCachedObj(
            project_id="proj-1",
            models=["team-emb"],
            created_by="admin",
            updated_by="admin",
        ),
    )
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        team_id="team-1",
        project_id="proj-1",
        team_models=["team-emb", "forbidden-emb"],
        team_model_aliases={"team-emb": "forbidden-emb"},
        models=["team-emb", "forbidden-emb"],
        object_permission=_ranking("embedding", "team-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: prisma_client is a module global; non-None enables the real cache-backed project lookup
            "litellm.proxy.proxy_server.prisma_client", object()
        ),
        patch(  # test-quality-ok: user_api_key_cache is a module global; the real DualCache serves the project allowlist
            "litellm.proxy.proxy_server.user_api_key_cache", auth_cache
        ),
        patch.object(  # test-quality-ok: the embedding provider must not be called when project access denies the resolved target
            router, "aembedding", new_callable=AsyncMock
        ) as mock_embed,
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is True
    assert "not a model this key can call" in result.content[0].text
    mock_embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_stale_team_alias_with_key_alias_to_forbidden_model_is_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.router import Router

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    router: Final = Router(
        model_list=[
            {"model_name": "allowed-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
            {"model_name": "forbidden-emb", "litellm_params": {"model": "openai/text-embedding-3-large"}},
        ]
    )
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        team_id="team-1",
        team_models=["allowed-emb"],
        team_model_aliases={"stale-emb": "model_name_team-1_deleted"},
        models=["allowed-emb"],
        aliases={"stale-emb": "forbidden-emb"},
        object_permission=_ranking("embedding", "stale-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider must not be called when the key alias target is denied
            router, "aembedding", new_callable=AsyncMock
        ) as mock_embed,
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is True
    assert "not a model this key can call" in result.content[0].text
    mock_embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_personal_key_override_tolerates_missing_owner_and_enforces_cached_owner_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "allowed-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    auth_cache: Final = UserApiKeyCache()
    auth_cache.set_cache(
        key=AuthObject.user("restricted-owner"),
        value=LiteLLM_UserTable(user_id="restricted-owner", models=["other-model"]),
    )
    unregistered_caller: Final = UserAPIKeyAuth(
        api_key="k1",
        user_id="missing-owner",
        models=["allowed-emb"],
        object_permission=_ranking("embedding", "allowed-emb"),
    )
    restricted_caller: Final = UserAPIKeyAuth(
        api_key="k2",
        user_id="restricted-owner",
        models=["allowed-emb"],
        object_permission=_ranking("embedding", "allowed-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: prisma_client is None to verify cached owner enforcement and missing-owner tolerance without DB
            "litellm.proxy.proxy_server.prisma_client", None
        ),
        patch(  # test-quality-ok: user_api_key_cache is a module global; the real DualCache serves the owner row
            "litellm.proxy.proxy_server.user_api_key_cache", auth_cache
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; personal-key owner auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        allowed_result: Final = await _native_search(unregistered_caller, "FX")
        denied_result: Final = await _native_search(restricted_caller, "FX")

    assert allowed_result.is_error is False, allowed_result.content[0].text
    assert called_models and set(called_models) == {"allowed-emb"}
    assert denied_result.is_error is True
    assert "not a model this key can call" in denied_result.content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_global_alias_only_grant_override_allows_and_dispatches_target_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    monkeypatch.setitem(litellm.model_alias_map, "friendly-emb", "actual-emb")
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "actual-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["friendly-emb"],
        object_permission=_ranking("embedding", "friendly-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; global alias auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert json.loads(result.content[0].text)[0]["name"] == "treasury-get_rates"
    assert called_models and set(called_models) == {"actual-emb"}


@pytest.mark.asyncio
async def test_chained_key_aliases_cannot_bypass_model_allowlist_on_dispatched_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    router: Final = Router(
        model_list=[
            {"model_name": "c", "litellm_params": {"model": "openai/text-embedding-3-large"}},
            {"model_name": "d", "litellm_params": {"model": "openai/text-embedding-3-small"}},
        ]
    )
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["d"],
        aliases={"a": "b", "b": "c", "c": "d"},
        object_permission=_ranking("embedding", "a"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider must not be called when the dispatched model is forbidden
            router, "aembedding", new_callable=AsyncMock
        ) as mock_embed,
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is True
    assert "not a model this key can call" in result.content[0].text
    mock_embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_key_alias_to_global_alias_requires_dispatched_model_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    monkeypatch.setitem(litellm.model_alias_map, "global-emb", "forbidden-emb")
    router: Final = Router(
        model_list=[{"model_name": "forbidden-emb", "litellm_params": {"model": "openai/text-embedding-3-large"}}]
    )
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["global-emb"],
        aliases={"key-emb": "global-emb"},
        object_permission=_ranking("embedding", "key-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider must not be called when the dispatched target is forbidden
            router, "aembedding", new_callable=AsyncMock
        ) as mock_embed,
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is True
    assert "not a model this key can call" in result.content[0].text
    mock_embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_team_deployment_grant_and_global_to_router_alias_target_are_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    monkeypatch.setitem(litellm.model_alias_map, "friendly-emb", "router-emb")
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {
                "model_name": "model_name_team-1_legacy_emb",
                "litellm_params": {"model": "openai/text-embedding-3-small"},
                "model_info": {"team_id": "team-1"},
            },
            {"model_name": "actual-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
        ],
        model_group_alias={"router-emb": "actual-emb"},
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    legacy_caller: Final = UserAPIKeyAuth(
        api_key="k-legacy",
        team_id="team-1",
        models=["team-emb"],
        team_models=["team-emb"],
        team_model_aliases={"team-emb": "model_name_team-1_legacy_emb"},
        object_permission=_ranking("embedding", "team-emb"),
    )
    router_alias_caller: Final = UserAPIKeyAuth(
        api_key="k-router",
        models=["actual-emb"],
        object_permission=_ranking("embedding", "friendly-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; legacy team and router-alias auth stay real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        legacy_result: Final = await _native_search(legacy_caller, "FX")
        router_result: Final = await _proxy_search(router_alias_caller, "FX")

    assert legacy_result.is_error is False, legacy_result.content[0].text
    assert router_result.is_error is False, router_result.content[0].text
    assert "model_name_team-1_legacy_emb" in called_models
    assert "router-emb" in called_models


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [_native_search, _proxy_search], ids=["mcp_tool_search", "mcp_proxy_search_tools"])
async def test_key_alias_to_router_alias_honors_router_alias_only_grant_on_either_search_route(
    search: Callable[[UserAPIKeyAuth, str], Awaitable[CallToolResult]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "actual-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}}],
        model_group_alias={"public-emb": "actual-emb"},
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k",
        models=["public-emb"],
        aliases={"short-emb": "public-emb"},
        object_permission=_ranking("embedding", "short-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; key-to-router alias auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert called_models and set(called_models) == {"public-emb"}


@pytest.mark.asyncio
async def test_saved_model_group_alias_takes_precedence_and_feeds_key_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {"model_name": "dedicated-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
            {"model_name": "final-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}},
        ]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    shadowed_caller: Final = UserAPIKeyAuth(
        api_key="k-shadow",
        models=["dedicated-emb"],
        aliases={"search-emb": "shared-emb"},
        router_settings={"model_group_alias": {"search-emb": "dedicated-emb"}},
        object_permission=_ranking("embedding", "search-emb"),
    )
    chained_caller: Final = UserAPIKeyAuth(
        api_key="k-chain",
        models=["final-emb"],
        aliases={"mid-emb": "final-emb"},
        router_settings={"model_group_alias": {"search-emb": "mid-emb"}},
        object_permission=_ranking("embedding", "search-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; saved-alias precedence stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        shadowed_result: Final = await _native_search(shadowed_caller, "FX")
        chained_result: Final = await _proxy_search(chained_caller, "FX")

    assert shadowed_result.is_error is False, shadowed_result.content[0].text
    assert chained_result.is_error is False, chained_result.content[0].text
    assert "dedicated-emb" in called_models
    assert "final-emb" in called_models


@pytest.mark.asyncio
async def test_standard_team_model_alias_allows_public_name_and_dispatches_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "emb-team-1", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k-team-alias",
        team_id="team-1",
        models=["public-emb"],
        team_models=["public-emb"],
        team_model_aliases={"public-emb": "emb-team-1"},
        object_permission=_ranking("embedding", "public-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; standard team-alias auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert called_models and set(called_models) == {"emb-team-1"}


@pytest.mark.asyncio
async def test_team_alias_allows_project_grant_on_embedding_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_ProjectTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "team-embedding", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    auth_cache: Final = UserApiKeyCache()
    await auth_cache.async_set_cache(
        key=AuthObject.project("proj-target"),
        value=LiteLLM_ProjectTable(project_id="proj-target", models=["team-embedding"]),
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k-proj-target",
        team_id="team-1",
        project_id="proj-target",
        models=["team-embedding"],
        team_models=["team-embedding"],
        team_model_aliases={"public-emb": "team-embedding"},
        object_permission=_ranking("embedding", "public-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch(  # test-quality-ok: non-None prisma_client enables cache-backed project lookup without a database
            "litellm.proxy.proxy_server.prisma_client", object()
        ),
        patch(  # test-quality-ok: the auth cache is a module global; project model access reads from it in production
            "litellm.proxy.proxy_server.user_api_key_cache", auth_cache
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; project target grant auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert called_models and set(called_models) == {"team-embedding"}


@pytest.mark.asyncio
async def test_chained_router_model_group_alias_does_not_double_hop_to_forbidden_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {"model_name": "group-b", "litellm_params": {"model": "openai/text-embedding-3-small"}},
            {"model_name": "group-c", "litellm_params": {"model": "openai/text-embedding-3-large"}},
        ],
        model_group_alias={"group-a": "group-b", "group-b": "group-c"},
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k-router-chain",
        models=["group-a"],
        object_permission=_ranking("embedding", "group-a"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; router alias dispatch stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert called_models and set(called_models) == {"group-a"}
    selected: Final = router.get_available_deployment(called_models[0])
    assert selected["model_name"] == "group-b"

    second_hop_only_caller: Final = UserAPIKeyAuth(
        api_key="k-router-second-hop",
        models=["group-c"],
        object_permission=_ranking("embedding", "group-a"),
    )
    called_models.clear()
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; second-hop denial stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        denied_result: Final = await _native_search(second_hop_only_caller, "FX")

    assert denied_result.is_error is True
    assert "not a model this key can call" in denied_result.content[0].text
    assert called_models == []


@pytest.mark.asyncio
async def test_retargeting_router_model_group_alias_reembeds_tool_descriptions_with_same_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    embed_batches: list[tuple[str, int]] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        embed_batches.append((model, len(input)))
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[
            {"model_name": "embedding-a", "litellm_params": {"model": "openai/text-embedding-3-small"}},
            {"model_name": "embedding-b", "litellm_params": {"model": "openai/text-embedding-3-small"}},
        ],
        model_group_alias={"search-emb": "embedding-a"},
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k-retarget",
        models=["search-emb"],
        object_permission=_ranking("embedding", "search-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; index keying on alias retarget stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        first: Final = await _native_search(caller, "FX")
        assert first.is_error is False, first.content[0].text
        # Warm cache hit under embedding-a embeds only the query (batch size 1).
        embed_batches.clear()
        warm: Final = await _native_search(caller, "FX")
        assert warm.is_error is False, warm.content[0].text
        assert embed_batches == [("search-emb", 1)]

        # Retarget alias to embedding-b with identical 2-d vectors: tool descriptions must be re-embedded.
        router.model_group_alias = {"search-emb": "embedding-b"}
        embed_batches.clear()
        retargeted: Final = await _native_search(caller, "FX")
        assert retargeted.is_error is False, retargeted.content[0].text
        assert embed_batches == [("search-emb", 4)]


@pytest.mark.asyncio
async def test_saved_model_group_alias_chain_continues_after_key_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.router import Router
    from litellm.types.utils import EmbeddingResponse

    monkeypatch.setattr(litellm, "mcp_tool_search", {"top_k": 5})
    called_models: list[str] = []

    async def embed(model: str, input: list[str], **kwargs: Any) -> EmbeddingResponse:
        called_models.append(model)
        return EmbeddingResponse(
            data=[{"embedding": [1.0, 0.0] if ("FX" in text or "foreign" in text) else [0.0, 1.0]} for text in input]
        )

    router: Final = Router(
        model_list=[{"model_name": "final-emb", "litellm_params": {"model": "openai/text-embedding-3-small"}}]
    )
    key_limits: Final = MagicMock()
    key_limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    caller: Final = UserAPIKeyAuth(
        api_key="k-group-key-group",
        models=["final-emb"],
        aliases={"mid-emb": "key-target"},
        router_settings={"model_group_alias": {"search-emb": "mid-emb", "key-target": "final-emb"}},
        object_permission=_ranking("embedding", "search-emb"),
    )
    with (
        patch(  # test-quality-ok: the proxy's router is a module global; the handler reaches it the way production does
            "litellm.proxy.proxy_server.llm_router", router
        ),
        patch.object(  # test-quality-ok: the embedding provider is not ours; saved-to-key-to-saved alias auth stays real
            router, "aembedding", new_callable=AsyncMock, side_effect=embed
        ),
        patch(  # test-quality-ok: the proxy's key-limit hooks are a module global; the embedding call runs them like /embeddings does
            "litellm.proxy.proxy_server.proxy_logging_obj", key_limits
        ),
        patch(  # test-quality-ok: the authorized catalog is the seam every virtual tool shares; the ranking under test stays real
            "litellm.proxy.mcp_server.operations._list_mcp_tools", new_callable=AsyncMock, side_effect=_catalog_for
        ),
    ):
        result: Final = await _native_search(caller, "FX")

    assert result.is_error is False, result.content[0].text
    assert called_models and set(called_models) == {"final-emb"}
