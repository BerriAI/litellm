"""
Tests for Anthropic-native ``web_search_tool_result`` block emission.

Covers the path that lets Claude Desktop / Anthropic SDK clients render
citations when their request used a native ``web_search_*`` tool against a
provider (e.g. Bedrock) that can't run web search natively.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
    Timeout,
)
from litellm.integrations.websearch_interception.handler import (
    WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY,
    WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY,
    WebSearchInterceptionLogger,
)
from litellm.integrations.websearch_interception.tools import (
    is_anthropic_native_web_search_tool,
    is_web_search_tool,
)
from litellm.integrations.websearch_interception.transformation import (
    WebSearchTransformation,
)
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.types.integrations.custom_logger import (
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
)
from litellm.types.integrations.websearch_interception import (
    SearchFailed,
    SearchSucceeded,
)


def _make_search_response() -> SearchResponse:
    return SearchResponse(
        results=[
            SearchResult(
                title="LiteLLM Docs",
                url="https://docs.litellm.ai/",
                snippet="Unified interface for LLMs.",
                date="2025-01-15",
            ),
            SearchResult(
                title="Bedrock Pricing",
                url="https://aws.amazon.com/bedrock/pricing/",
                snippet="Pay-per-use pricing model.",
                date=None,
            ),
        ]
    )


def _succeeded_outcome() -> SearchSucceeded:
    return SearchSucceeded(text="Title: LiteLLM Docs\nURL: https://docs.litellm.ai/", response=_make_search_response())


class TestIsAnthropicNativeWebSearchTool:
    """The detector must match native tools without catching look-alikes."""

    def test_matches_web_search_20250305(self):
        assert is_anthropic_native_web_search_tool(
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
        )

    def test_matches_future_dated_variant(self):
        assert is_anthropic_native_web_search_tool(
            {"type": "web_search_20260101", "name": "web_search"}
        )

    def test_rejects_litellm_standard(self):
        assert not is_anthropic_native_web_search_tool(
            {"name": "litellm_web_search", "input_schema": {}}
        )

    def test_rejects_openai_function_shape(self):
        assert not is_anthropic_native_web_search_tool(
            {"type": "function", "function": {"name": "litellm_web_search"}}
        )

    def test_rejects_claude_desktop_builtin(self):
        # Claude Desktop's builtin client-side ``WebSearch`` tool must not be
        # misidentified — that's the collision PR #25242 introduced.
        assert not is_anthropic_native_web_search_tool({"name": "WebSearch"})

    def test_rejects_unrelated_tool(self):
        assert not is_anthropic_native_web_search_tool(
            {"type": "function", "function": {"name": "calculator"}}
        )

    def test_handles_missing_type(self):
        assert not is_anthropic_native_web_search_tool({"name": "web_search"})


class TestLegacyWebSearchNameGate:
    """The bare ``WebSearch`` name is a legacy interception marker. Real
    client-side ``WebSearch`` tools (Cowork, Claude Desktop) carry an
    ``input_schema`` and must pass through untouched — otherwise the proxy
    hijacks them server-side and the client's own tool handler never fires,
    which means the separate ``web_search_20250305`` sub-request (where
    citations actually flow) is never made."""

    def test_bare_legacy_name_still_matched(self):
        # Caller deliberately uses the bare-name interception marker —
        # back-compat for anyone relying on the old shape.
        assert is_web_search_tool({"name": "WebSearch"})

    def test_real_client_tool_passes_through(self):
        # Cowork's client-side WebSearch tool ships with input_schema.
        cowork_tool = {
            "name": "WebSearch",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
        assert not is_web_search_tool(cowork_tool)

    def test_real_client_tool_with_description_passes_through(self):
        # description-only client tools (no schema) are not valid Anthropic
        # tools; only the schema-bearing shape is the disambiguator. This
        # case stays matched on the assumption it's a legacy marker.
        assert is_web_search_tool({"name": "WebSearch", "description": "search"})


CLIENT_WEB_SEARCH_TOOL = {
    "type": "custom",
    "name": "web_search",
    "description": "Search with the client's own backend",
    "input_schema": {
        "type": "object",
        "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
        "required": ["queries"],
    },
}


class TestClientDefinedWebSearchToolGate:
    """A client tool named ``web_search`` with its own ``input_schema`` is
    run by the client, so interception must leave it, and the request's
    streaming mode, untouched. Hosted tools carry no schema and stay
    intercepted."""

    def test_client_tool_with_schema_passes_through(self):
        assert not is_web_search_tool(CLIENT_WEB_SEARCH_TOOL)

    def test_schema_less_web_search_marker_still_matched(self):
        assert is_web_search_tool({"name": "web_search", "type": "custom"})

    def test_hosted_tool_still_matched(self):
        assert is_web_search_tool({"type": "web_search_20250305", "name": "web_search"})

    @pytest.mark.asyncio
    async def test_pre_request_hook_leaves_client_tool_and_stream_alone(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["anthropic"])
        kwargs = {
            "tools": [dict(CLIENT_WEB_SEARCH_TOOL)],
            "stream": True,
            "litellm_params": {"custom_llm_provider": "anthropic"},
        }
        out = await logger.async_pre_request_hook(model="anthropic/claude", messages=[], kwargs=kwargs)
        assert out is None
        assert kwargs["stream"] is True
        assert kwargs["tools"] == [CLIENT_WEB_SEARCH_TOOL]

    @pytest.mark.asyncio
    async def test_pre_request_hook_still_converts_hosted_tool(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["anthropic"])
        kwargs = {
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "stream": True,
            "litellm_params": {"custom_llm_provider": "anthropic"},
        }
        out = await logger.async_pre_request_hook(model="anthropic/claude", messages=[], kwargs=kwargs)
        assert out is not None
        assert [tool["name"] for tool in out["tools"]] == ["litellm_web_search"]
        assert out["stream"] is False

    @pytest.mark.asyncio
    async def test_client_tool_use_is_not_intercepted_beside_litellm_tool(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["anthropic"])
        tools = [
            {"name": "litellm_web_search", "input_schema": {"type": "object"}},
            dict(CLIENT_WEB_SEARCH_TOOL),
        ]
        response = {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_client",
                    "name": "web_search",
                    "input": {"queries": ["nobel"]},
                }
            ]
        }
        should_run, _ = await logger.async_should_run_agentic_loop(
            response=response,
            model="anthropic/claude",
            messages=[],
            tools=tools,
            stream=False,
            custom_llm_provider="anthropic",
            kwargs={},
        )
        assert should_run is False

    @pytest.mark.asyncio
    async def test_litellm_tool_use_still_intercepted_beside_client_tool(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["anthropic"])
        tools = [
            {"name": "litellm_web_search", "input_schema": {"type": "object"}},
            dict(CLIENT_WEB_SEARCH_TOOL),
        ]
        response = {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_litellm",
                    "name": "litellm_web_search",
                    "input": {"query": "nobel"},
                }
            ]
        }
        should_run, tools_dict = await logger.async_should_run_agentic_loop(
            response=response,
            model="anthropic/claude",
            messages=[],
            tools=tools,
            stream=False,
            custom_llm_provider="anthropic",
            kwargs={},
        )
        assert should_run is True
        assert [call["name"] for call in tools_dict["tool_calls"]] == ["litellm_web_search"]


class TestBuildWebSearchToolResultBlock:
    """The block-builder must produce the Anthropic-native shape exactly."""

    def test_shape_with_results(self):
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_abc",
            search_response=_make_search_response(),
        )
        assert block["type"] == "web_search_tool_result"
        assert block["tool_use_id"] == "toolu_abc"
        assert len(block["content"]) == 2
        first = block["content"][0]
        assert first["type"] == "web_search_result"
        assert first["url"] == "https://docs.litellm.ai/"
        assert first["title"] == "LiteLLM Docs"
        assert first["page_age"] == "2025-01-15"
        assert first["encrypted_content"] == ""
        assert first["snippet"] == "Unified interface for LLMs."

    def test_snippet_carried_for_every_result(self):
        # The snippet is the only field carrying page text. Losing it leaves the
        # client and the model with nothing to answer from, forcing a fetch per
        # result.
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_abc",
            search_response=_make_search_response(),
        )
        assert [r["snippet"] for r in block["content"]] == [
            "Unified interface for LLMs.",
            "Pay-per-use pricing model.",
        ]

    def test_missing_snippet_degrades_to_empty_string(self):
        response = SearchResponse(
            results=[SearchResult(title="T", url="https://x/", snippet="")]
        )
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_abc",
            search_response=response,
        )
        assert block["content"][0]["snippet"] == ""

    def test_handles_none_search_response(self):
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_abc",
            search_response=None,
        )
        assert block["type"] == "web_search_tool_result"
        assert block["tool_use_id"] == "toolu_abc"
        assert block["content"] == []

    def test_handles_empty_results(self):
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_xyz",
            search_response=SearchResponse(results=[]),
        )
        assert block["content"] == []


class TestPreRequestHookFlagsNativeTools:
    """The pre-request hook must mark the request when a native tool is used."""

    @pytest.mark.asyncio
    async def test_native_tool_sets_flag(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        kwargs = {
            "tools": [
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
            ],
            "litellm_params": {"custom_llm_provider": "bedrock"},
        }
        out = await logger.async_pre_request_hook(
            model="bedrock/claude", messages=[], kwargs=kwargs
        )
        assert out is not None
        assert out.get(WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY) is True

    @pytest.mark.asyncio
    async def test_litellm_standard_tool_does_not_set_flag(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        kwargs = {
            "tools": [{"name": "litellm_web_search", "input_schema": {}}],
            "litellm_params": {"custom_llm_provider": "bedrock"},
        }
        out = await logger.async_pre_request_hook(
            model="bedrock/claude", messages=[], kwargs=kwargs
        )
        assert out is not None
        assert WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY not in out


class TestBuildPlanAttachesBlocks:
    """async_build_agentic_loop_plan must put pre-built blocks on metadata."""

    @pytest.mark.asyncio
    async def test_metadata_carries_blocks_when_flag_set(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {
                "id": "toolu_one",
                "type": "tool_use",
                "name": "litellm_web_search",
                "input": {"query": "what is litellm"},
            }
        ]
        patch_obj = AgenticLoopRequestPatch(
            model="bedrock/claude",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1024,
        )
        with patch.object(
            logger,
            "_build_anthropic_request_patch",
            new=AsyncMock(return_value=(patch_obj, (_succeeded_outcome(),))),
        ):
            plan = await logger.async_build_agentic_loop_plan(
                tools={"tool_calls": tool_calls, "thinking_blocks": []},
                model="bedrock/claude",
                messages=[],
                response=MagicMock(),
                anthropic_messages_provider_config=None,
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY: True},
            )

        blocks = plan.metadata.get(WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY)
        assert isinstance(blocks, tuple)
        assert [b["type"] for b in blocks] == [
            "server_tool_use",
            "web_search_tool_result",
        ]
        assert blocks[0]["id"].startswith("srvtoolu_")
        assert blocks[0]["input"] == {"query": "what is litellm"}
        assert blocks[1]["tool_use_id"] == blocks[0]["id"]
        assert blocks[1]["content"][0]["url"] == "https://docs.litellm.ai/"

    @pytest.mark.asyncio
    async def test_metadata_does_not_carry_blocks_when_flag_absent(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {
                "id": "toolu_one",
                "type": "tool_use",
                "name": "litellm_web_search",
                "input": {"query": "what is litellm"},
            }
        ]
        patch_obj = AgenticLoopRequestPatch(
            model="bedrock/claude",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1024,
        )

        with patch.object(
            logger,
            "_build_anthropic_request_patch",
            new=AsyncMock(return_value=(patch_obj, (_succeeded_outcome(),))),
        ):
            plan = await logger.async_build_agentic_loop_plan(
                tools={"tool_calls": tool_calls, "thinking_blocks": []},
                model="bedrock/claude",
                messages=[],
                response=MagicMock(),
                anthropic_messages_provider_config=None,
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={},
            )

        assert WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY not in plan.metadata


class TestFailedSearchOutcome:
    """A search that raises becomes a ``web_search_tool_result_error`` block, coded by exception type."""

    @pytest.mark.parametrize(
        ("error", "expected_code"),
        [
            (RateLimitError("slow down", llm_provider="tavily", model="tavily"), "too_many_requests"),
            (BadRequestError("bad query", model="tavily", llm_provider="tavily"), "invalid_tool_input"),
            (AuthenticationError("401 Unauthorized", llm_provider="tavily", model="tavily"), "unavailable"),
            (APIConnectionError("connection refused", llm_provider="tavily", model="tavily"), "unavailable"),
            (Timeout("timed out", model="tavily", llm_provider="tavily"), "unavailable"),
            (RuntimeError("boom"), "unavailable"),
        ],
    )
    def test_error_block_carries_the_mapped_error_code(self, error, expected_code):
        outcome = WebSearchTransformation.search_outcome(error)

        assert outcome == SearchFailed(error_code=expected_code, message=str(error))
        assert WebSearchTransformation.build_web_search_outcome_block("srvtoolu_x", outcome) == {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_x",
            "content": {"type": "web_search_tool_result_error", "error_code": expected_code},
        }
        assert WebSearchTransformation.search_outcome_text(outcome) == f"Search failed: {error}"

    def test_succeeded_outcome_still_yields_result_items(self):
        outcome = WebSearchTransformation.search_outcome(("Title: x", _make_search_response()))

        assert outcome == SearchSucceeded(text="Title: x", response=_make_search_response())
        block = WebSearchTransformation.build_web_search_outcome_block("srvtoolu_x", outcome)
        assert [item["type"] for item in block["content"]] == ["web_search_result", "web_search_result"]
        assert block["content"][0]["url"] == "https://docs.litellm.ai/"
        assert WebSearchTransformation.search_outcome_text(outcome) == "Title: x"

    @pytest.mark.asyncio
    async def test_all_failed_iteration_terminates_when_native_blocks_are_emitted(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {"id": "toolu_one", "type": "tool_use", "name": "litellm_web_search", "input": {"query": "q1"}},
            {"id": "toolu_two", "type": "tool_use", "name": "litellm_web_search", "input": {"query": "q2"}},
        ]

        with patch.object(
            logger,
            "_execute_search",
            side_effect=AuthenticationError("401 Unauthorized", llm_provider="tavily", model="tavily"),
        ):
            plan = await logger.async_build_agentic_loop_plan(
                tools={"tool_calls": tool_calls, "thinking_blocks": []},
                model="bedrock/claude",
                messages=[{"role": "user", "content": "hi"}],
                response=MagicMock(),
                anthropic_messages_provider_config=None,
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY: True},
            )

        assert plan.run_agentic_loop is False
        assert plan.terminate is True
        assert plan.stop_reason == "web_search_failed"
        blocks = plan.metadata[WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY]
        assert [b["type"] for b in blocks] == [
            "server_tool_use",
            "web_search_tool_result",
            "server_tool_use",
            "web_search_tool_result",
        ]
        assert blocks[1]["tool_use_id"] == blocks[0]["id"]
        assert blocks[1]["content"] == {"type": "web_search_tool_result_error", "error_code": "unavailable"}
        assert blocks[3]["tool_use_id"] == blocks[2]["id"]
        assert blocks[3]["content"] == {"type": "web_search_tool_result_error", "error_code": "unavailable"}

    @pytest.mark.asyncio
    async def test_all_failed_iteration_keeps_the_follow_up_without_native_blocks(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {"id": "toolu_one", "type": "tool_use", "name": "litellm_web_search", "input": {"query": "q1"}},
        ]

        with patch.object(
            logger,
            "_execute_search",
            side_effect=AuthenticationError("401 Unauthorized", llm_provider="tavily", model="tavily"),
        ):
            plan = await logger.async_build_agentic_loop_plan(
                tools={"tool_calls": tool_calls, "thinking_blocks": []},
                model="bedrock/claude",
                messages=[{"role": "user", "content": "hi"}],
                response=MagicMock(),
                anthropic_messages_provider_config=None,
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={},
            )

        assert plan.run_agentic_loop is True
        assert plan.terminate is False
        assert plan.request_patch is not None
        tool_results = plan.request_patch.messages[-1]["content"]
        assert "Search failed: litellm.AuthenticationError: 401 Unauthorized" in tool_results[0]["content"]

    @pytest.mark.asyncio
    async def test_mixed_iteration_keeps_the_follow_up_and_pairs_each_block(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {"id": "toolu_one", "type": "tool_use", "name": "litellm_web_search", "input": {"query": "fails"}},
            {"id": "toolu_two", "type": "tool_use", "name": "litellm_web_search", "input": {"query": "works"}},
        ]

        async def search(query, kwargs=None, rich=None):
            if query == "fails":
                raise RateLimitError("slow down", llm_provider="tavily", model="tavily")
            return ("Title: x", _make_search_response())

        with patch.object(logger, "_execute_search", side_effect=search):
            plan = await logger.async_build_agentic_loop_plan(
                tools={"tool_calls": tool_calls, "thinking_blocks": []},
                model="bedrock/claude",
                messages=[{"role": "user", "content": "hi"}],
                response=MagicMock(),
                anthropic_messages_provider_config=None,
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY: True},
            )

        assert plan.run_agentic_loop is True
        assert plan.terminate is False
        blocks = plan.metadata[WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY]
        assert blocks[0]["input"] == {"query": "fails"}
        assert blocks[1]["content"] == {"type": "web_search_tool_result_error", "error_code": "too_many_requests"}
        assert blocks[2]["input"] == {"query": "works"}
        assert blocks[3]["content"][0]["url"] == "https://docs.litellm.ai/"


class TestPostHookInjectsBlocks:
    """The post-hook must prepend blocks; absent metadata is a no-op."""

    @pytest.mark.asyncio
    async def test_injects_when_metadata_present(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_abc",
            search_response=_make_search_response(),
        )
        plan = AgenticLoopPlan(
            run_agentic_loop=True,
            metadata={WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY: [block]},
        )
        response = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Based on the search..."}],
            "stop_reason": "end_turn",
        }

        out = await logger.async_post_agentic_loop_response_hook(
            response=response, plan=plan, kwargs={}
        )

        # Native block must be first so the client can pair it with the
        # tool_use before reading the assistant text.
        assert out["content"][0]["type"] == "web_search_tool_result"
        assert out["content"][0]["tool_use_id"] == "toolu_abc"
        assert out["content"][1]["type"] == "text"

    @pytest.mark.asyncio
    async def test_noop_when_metadata_absent(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        plan = AgenticLoopPlan(run_agentic_loop=True, metadata={})
        response = {
            "id": "msg_1",
            "content": [{"type": "text", "text": "answer"}],
        }
        out = await logger.async_post_agentic_loop_response_hook(
            response=response, plan=plan, kwargs={}
        )
        assert out == response

    @pytest.mark.asyncio
    async def test_handles_object_style_response(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        block = WebSearchTransformation.build_web_search_tool_result_block(
            tool_use_id="toolu_obj",
            search_response=_make_search_response(),
        )
        plan = AgenticLoopPlan(
            run_agentic_loop=True,
            metadata={WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY: [block]},
        )

        class _Resp:
            def __init__(self):
                self.content = [{"type": "text", "text": "ok"}]

        resp = _Resp()
        out = await logger.async_post_agentic_loop_response_hook(
            response=resp, plan=plan, kwargs={}
        )
        assert out.content[0]["type"] == "web_search_tool_result"
        assert out.content[1]["type"] == "text"


class TestShortCircuitEmitsNativeBlocks:
    """Standalone /v1/messages sub-requests (Cowork's separate search call)
    hit ``try_short_circuit_search``, which builds a synthetic response and
    never enters the agentic loop. The native-block emission must happen
    here too, otherwise the citations panel stays empty."""

    @pytest.mark.asyncio
    async def test_native_tool_short_circuit_emits_blocks(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["github_copilot"])

        with patch.object(
            logger,
            "_execute_search",
            new=AsyncMock(return_value=("Title: x\nURL: y", _make_search_response())),
        ):
            result = await logger.try_short_circuit_search(
                model="github_copilot/claude-sonnet-5.5",
                messages=[{"role": "user", "content": "search query"}],
                tools=[
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 3,
                    }
                ],
                custom_llm_provider="github_copilot",
            )

        assert result is not None
        block_types = [b["type"] for b in result["content"]]
        # Order matters: native clients expect tool_use before tool_result.
        assert block_types == ["server_tool_use", "web_search_tool_result", "text"]
        server_use, tool_result, _ = result["content"]
        assert server_use["name"] == "web_search"
        assert server_use["input"] == {"query": "search query"}
        # tool_use_id must match between the server_tool_use and the
        # web_search_tool_result block so the client can pair them.
        assert server_use["id"].startswith("srvtoolu_")
        assert tool_result["tool_use_id"] == server_use["id"]
        # The actual search results carry through (urls + titles).
        assert len(tool_result["content"]) == 2
        assert tool_result["content"][0]["url"] == "https://docs.litellm.ai/"

    @pytest.mark.asyncio
    async def test_litellm_standard_tool_short_circuit_stays_text_only(self):
        """Non-native tool → existing text-only short-circuit, no regression."""
        logger = WebSearchInterceptionLogger(enabled_providers=["github_copilot"])

        with patch.object(
            logger,
            "_execute_search",
            new=AsyncMock(return_value=("Title: x\nURL: y", _make_search_response())),
        ):
            result = await logger.try_short_circuit_search(
                model="github_copilot/claude-sonnet-5.5",
                messages=[{"role": "user", "content": "search query"}],
                tools=[
                    {
                        "name": "litellm_web_search",
                        "input_schema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    }
                ],
                custom_llm_provider="github_copilot",
            )

        assert result is not None
        block_types = [b["type"] for b in result["content"]]
        assert block_types == ["text"]

    @pytest.mark.asyncio
    async def test_native_short_circuit_failure_emits_the_error_block(self):
        """Search failure on native path: the tool result carries Anthropic's
        error object (rendered as "Web search error: <code>" by the client)
        next to the legacy text-error block."""
        logger = WebSearchInterceptionLogger(enabled_providers=["github_copilot"])

        with patch.object(
            logger,
            "_execute_search",
            side_effect=RateLimitError("slow down", llm_provider="tavily", model="tavily"),
        ):
            result = await logger.try_short_circuit_search(
                model="github_copilot/claude-sonnet-5.5",
                messages=[{"role": "user", "content": "search query"}],
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
                custom_llm_provider="github_copilot",
            )

        assert result is not None
        block_types = [b["type"] for b in result["content"]]
        assert block_types == ["server_tool_use", "web_search_tool_result", "text"]
        tool_result = result["content"][1]
        assert tool_result["tool_use_id"] == result["content"][0]["id"]
        assert tool_result["content"] == {"type": "web_search_tool_result_error", "error_code": "too_many_requests"}
        text_block = result["content"][2]
        assert text_block["text"] == "Search failed: litellm.RateLimitError: slow down"


class TestLegacyPathMatchesNewPath:
    """The legacy ``_execute_agentic_loop`` must inject blocks too."""

    @pytest.mark.asyncio
    async def test_legacy_path_injects_when_flag_set(self):
        logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
        tool_calls = [
            {
                "id": "toolu_legacy",
                "type": "tool_use",
                "name": "litellm_web_search",
                "input": {"query": "q"},
            }
        ]
        patch_obj = AgenticLoopRequestPatch(
            model="bedrock/claude",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1024,
            optional_params={},
        )
        followup_response = {
            "id": "msg_followup",
            "content": [{"type": "text", "text": "final answer"}],
        }

        with (
            patch.object(
                logger,
                "_build_anthropic_request_patch",
                new=AsyncMock(return_value=(patch_obj, (_succeeded_outcome(),))),
            ),
            patch(
                "litellm.integrations.websearch_interception.handler.anthropic_messages.acreate",
                new=AsyncMock(return_value=followup_response),
            ),
        ):
            out = await logger._execute_agentic_loop(
                model="bedrock/claude",
                messages=[],
                tool_calls=tool_calls,
                thinking_blocks=[],
                anthropic_messages_optional_request_params={},
                logging_obj=MagicMock(model_call_details={}),
                stream=False,
                kwargs={WEBSEARCH_EMIT_NATIVE_BLOCKS_KEY: True},
            )

        assert [b["type"] for b in out["content"]] == [
            "server_tool_use",
            "web_search_tool_result",
            "text",
        ]
        assert out["content"][1]["tool_use_id"] == out["content"][0]["id"]


@pytest.mark.parametrize(
    ("response", "expected_text"),
    [
        (SearchResponse(results=[], object="search"), "results=[] object='search'"),
        (
            SearchResponse.model_validate(
                {
                    "results": [],
                    "object": "search",
                    "provider_metadata": {"requestId": "exa-request", "costDollars": {"total": 0.005}},
                }
            ),
            "results=[] object='search'",
        ),
        (
            SearchResponse.model_validate(
                {
                    "results": [],
                    "object": "search",
                    "search_id": "search-1",
                    "provider_metadata": {"requestId": "exa-request"},
                }
            ),
            "results=[] object='search' search_id='search-1'",
        ),
        (
            SearchResponse.model_validate({"results": [], "object": "search", "query": "q", "cls": 1}),
            "results=[] object='search' query='q' cls=1",
        ),
        (
            SearchResponse.model_validate(
                {
                    "results": [
                        SearchResult.model_validate(
                            {
                                "title": "T",
                                "url": "https://example.com",
                                "snippet": "S",
                                "highlights": ["S"],
                                "highlight_scores": [0.5],
                                "score": 0.9,
                            }
                        )
                    ],
                    "object": "search",
                    "provider_metadata": {"requestId": "exa-request"},
                }
            ),
            "Title: T\nURL: https://example.com\nSnippet: S",
        ),
    ],
)
def test_format_search_response_keeps_the_provider_metadata_out_of_the_model_text(
    response: SearchResponse, expected_text: str
):
    assert WebSearchTransformation.format_search_response(response) == expected_text
