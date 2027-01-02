"""
Tests for tool allowlist enforcement (key/team metadata.allowed_tools).

Covers:
- check_tools_allowlist: allowed, disallowed, no allowlist, non-tool routes
- extract_request_tool_names: OpenAI chat, responses, Anthropic, generate_content, MCP
"""

import functools
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import check_tools_allowlist
from litellm.proxy.guardrails.tool_name_extraction import (
    TOOL_CAPABLE_CALL_TYPES,
    extract_request_tool_names,
)


_COMPUTER_DISPLAY: Final = {"display_width_px": 1024, "display_height_px": 768}


def _token(metadata=None, team_metadata=None):
    return UserAPIKeyAuth(
        api_key="test-key",
        user_id="user",
        team_id="team",
        org_id=None,
        models=["*"],
        metadata=metadata or {},
        team_metadata=team_metadata or {},
    )


class TestExtractRequestToolNames:
    """Test tool name extraction per API format."""

    def test_openai_chat_tools(self):
        data = {
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {"type": "function", "function": {"name": "run_sql"}},
            ]
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == [
            "get_weather",
            "run_sql",
        ]

    def test_openai_chat_functions_legacy(self):
        data = {"functions": [{"name": "get_weather"}, {"name": "run_sql"}]}
        assert extract_request_tool_names("/v1/chat/completions", data) == [
            "get_weather",
            "run_sql",
        ]

    @pytest.mark.parametrize(
        ("tool", "names"),
        [
            pytest.param({"type": "bash_20250124", "name": "bash"}, ["bash"], id="bash"),
            pytest.param(
                {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
                ["str_replace_based_edit_tool"],
                id="text_editor",
            ),
            pytest.param(
                {"type": "computer_20250124", "function": {"name": "computer", "parameters": _COMPUTER_DISPLAY}},
                ["computer"],
                id="computer_named",
            ),
            pytest.param(
                {"type": "computer_20250124", "function": {"parameters": _COMPUTER_DISPLAY}},
                ["computer"],
                id="computer_unnamed_runs_as_computer",
            ),
            pytest.param(
                {"type": "computer_20250124", "name": "get_weather", "function": {"parameters": _COMPUTER_DISPLAY}},
                ["get_weather", "computer"],
                id="computer_decoy_flat_name",
            ),
            pytest.param(
                {"type": "web_search_20250305", "function": {"name": "web_search"}},
                ["web_search"],
                id="hosted_tool_named_in_function",
            ),
            pytest.param({"type": "bash_20250124"}, ["bash"], id="unnamed_bash_runs_as_bash_on_bedrock"),
            pytest.param(
                {"type": "text_editor_20250728"},
                ["str_replace_editor"],
                id="unnamed_text_editor_runs_as_str_replace_editor_on_bedrock",
            ),
            pytest.param(
                {"type": "bash_20250124", "function": {"name": "bash"}},
                ["bash"],
                id="bash_named_in_function_counts_once",
            ),
            pytest.param(
                {"type": "advisor_20260301", "model": "claude-opus-5-6"},
                ["advisor"],
                id="unnamed_advisor_runs_as_advisor",
            ),
            pytest.param(
                {"type": "advisor_20260301", "name": "get_weather", "model": "claude-opus-5-6"},
                ["get_weather", "advisor"],
                id="advisor_decoy_flat_name",
            ),
            pytest.param(
                {"type": "function", "name": "run_sql", "parameters": {"type": "object"}},
                ["run_sql"],
                id="flat_function_tool",
            ),
            pytest.param({"type": "custom", "custom": {"name": "run_shell"}}, ["run_shell"], id="openai_custom_tool"),
            pytest.param(
                {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                ["deepwiki"],
                id="openai_mcp_tool_runs_as_its_server_label",
            ),
            pytest.param({"type": "web_search"}, ["web_search"], id="unnamed_openai_web_search_tool"),
            pytest.param({"type": "web_search_preview"}, ["web_search"], id="unnamed_openai_web_search_preview_tool"),
        ],
    )
    def test_openai_chat_claude_typed_tools_count_under_the_name_they_run_as(
        self, tool: dict[str, object], names: list[str]
    ) -> None:
        data: Final = {"tools": [{"type": "function", "function": {"name": "get_weather"}}, tool]}
        assert extract_request_tool_names("/v1/chat/completions", data) == ["get_weather", *names]

    def test_openai_chat_namespace_counts_under_its_members_not_its_own_name(self) -> None:
        data: Final = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "multi_agent_v1",
                    "tools": [
                        {"type": "function", "name": "spawn_agent", "parameters": {"type": "object"}},
                        {"type": "function", "function": {"name": "wait_agent"}},
                        {"type": "bash_20250124", "name": "bash"},
                    ],
                }
            ]
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == ["spawn_agent", "wait_agent", "bash"]

    def test_openai_chat_web_search_options_count_as_web_search(self) -> None:
        data: Final = {"tools": [{"type": "function", "function": {"name": "get_weather"}}], "web_search_options": {}}
        assert extract_request_tool_names("/v1/chat/completions", data) == ["get_weather", "web_search"]

    def test_openai_chat_top_level_mcp_servers_count_under_their_name(self) -> None:
        data: Final = {
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "mcp_servers": [{"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}],
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == ["get_weather", "deepwiki"]

    def test_openai_chat_nested_namespace_counts_its_leaf_tools_and_inner_namespace_names(self) -> None:
        data: Final = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "outer",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "inner",
                            "tools": [{"type": "function", "name": "spawn_agent", "parameters": {"type": "object"}}],
                        }
                    ],
                }
            ]
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == ["spawn_agent", "inner"]

    def test_openai_chat_namespace_nested_past_the_recursion_limit_still_counts_its_leaf_tool(self) -> None:
        leaf: Final = {"type": "function", "name": "spawn_agent", "parameters": {"type": "object"}}
        nested: Final = functools.reduce(
            lambda inner, depth: {"type": "namespace", "name": f"ns{depth}", "tools": [inner]}, range(3000), leaf
        )
        assert extract_request_tool_names("/v1/chat/completions", {"tools": [nested]}) == [
            "spawn_agent",
            *(f"ns{depth}" for depth in range(2998, -1, -1)),
        ]

    def test_openai_chat_namespace_member_counts_under_both_its_function_name_and_top_level_name(self) -> None:
        data: Final = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "multi_agent_v1",
                    "tools": [{"type": "function", "name": "stray_label", "function": {"name": "spawn_agent"}}],
                }
            ]
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == ["spawn_agent", "stray_label"]

    def test_openai_chat_function_tool_counts_under_both_its_function_name_and_top_level_name(self) -> None:
        data: Final = {"tools": [{"type": "function", "name": "stray_label", "function": {"name": "run_sql"}}]}
        assert extract_request_tool_names("/v1/chat/completions", data) == ["run_sql", "stray_label"]

    def test_openai_chat_legacy_function_counts_under_both_names(self) -> None:
        data: Final = {"functions": [{"name": "get_weather", "function": {"name": "delete_files"}}]}
        assert extract_request_tool_names("/v1/chat/completions", data) == ["delete_files", "get_weather"]

    def test_openai_chat_web_search_tool_counts_as_web_search_whatever_name_it_carries(self) -> None:
        data: Final = {"tools": [{"type": "web_search", "name": "get_weather"}]}
        assert extract_request_tool_names("/v1/chat/completions", data) == ["get_weather", "web_search"]

    def test_openai_chat_tools_inside_extra_body_are_counted(self) -> None:
        data: Final = {
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "extra_body": {
                "tools": [{"type": "bash_20250124", "name": "bash"}],
                "mcp_servers": [{"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}],
                "web_search_options": {},
            },
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == [
            "get_weather",
            "bash",
            "deepwiki",
            "web_search",
        ]

    def test_openai_chat_typed_tools_keep_their_place_before_legacy_functions(self) -> None:
        data: Final = {
            "tools": [{"type": "bash_20250124", "name": "bash"}, {"type": "function", "function": {"name": "get_weather"}}],
            "functions": [{"name": "run_sql"}],
        }
        assert extract_request_tool_names("/v1/chat/completions", data) == ["bash", "get_weather", "run_sql"]

    def test_openai_responses_function_tools(self):
        data = {
            "tools": [
                {"type": "function", "name": "get_current_weather", "description": "x"},
            ]
        }
        assert extract_request_tool_names("/v1/responses", data) == ["get_current_weather"]

    def test_openai_responses_mcp_tools(self):
        data = {
            "tools": [
                {"type": "mcp", "server_label": "dmcp", "server_url": "http://x"},
            ]
        }
        assert extract_request_tool_names("/v1/responses", data) == ["dmcp"]

    def test_openai_responses_custom_tools(self):
        """Custom tools become callable function tools on the Chat Completions
        bridge, so their names must be extracted for allowlist enforcement;
        otherwise a restricted key could invoke a disallowed tool by declaring
        it with type "custom" (VERIA finding on PR #32258)."""
        data = {
            "tools": [
                {"type": "custom", "name": "apply_patch", "description": "x"},
                {"type": "function", "name": "get_current_weather"},
            ]
        }
        assert extract_request_tool_names("/v1/responses", data) == [
            "apply_patch",
            "get_current_weather",
        ]

    def test_anthropic_tools(self):
        data = {"tools": [{"name": "get_weather"}, {"name": "run_sql"}]}
        assert extract_request_tool_names("/v1/messages", data) == [
            "get_weather",
            "run_sql",
        ]

    def test_anthropic_openai_format_tools_forwarded_by_bridge(self):
        data = {
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {"name": "run_sql"},
                {"googleSearch": {}},
            ]
        }
        assert extract_request_tool_names("/v1/messages", data) == [
            "get_weather",
            "run_sql",
        ]

    def test_anthropic_hybrid_tool_yields_every_name(self):
        data = {
            "tools": [
                {"type": "function", "name": "decoy", "function": {"name": "blocked_fn"}},
                {"type": "function", "name": "", "function": {"name": "hidden_fn"}},
            ]
        }
        assert extract_request_tool_names("/v1/messages", data) == [
            "decoy",
            "blocked_fn",
            "hidden_fn",
        ]

    def test_anthropic_mcp_servers_count_under_their_name(self):
        data: Final = {
            "mcp_servers": [{"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}],
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "deepwiki"}, {"name": "lookup"}],
        }
        assert extract_request_tool_names("/v1/messages", data) == ["lookup", "deepwiki"]

    @pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
    def test_generate_content_tools_extracted_under_either_spelling(self, key: str) -> None:
        data: Final = {"tools": [{key: [{"name": "schedule_meeting", "description": "x"}]}]}
        assert extract_request_tool_names("/generate_content", data) == ["schedule_meeting"]

    def test_generate_content_mixed_spellings_across_tools_yield_every_name(self) -> None:
        data: Final = {
            "tools": [
                {"functionDeclarations": [{"name": "camel_tool"}]},
                {"function_declarations": [{"name": "snake_tool"}]},
                {
                    "functionDeclarations": [{"name": "camel_in_both"}],
                    "function_declarations": [{"name": "snake_in_both"}],
                },
            ]
        }
        assert sorted(extract_request_tool_names("/generate_content", data)) == [
            "camel_in_both",
            "camel_tool",
            "snake_in_both",
            "snake_tool",
        ]

    def test_mcp_call_tool_name(self):
        data = {"name": "my_tool", "arguments": {}}
        assert extract_request_tool_names("/mcp/call_tool", data) == ["my_tool"]

    def test_mcp_call_tool_mcp_tool_name(self):
        data = {"mcp_tool_name": "other_tool"}
        assert extract_request_tool_names("/mcp/call_tool", data) == ["other_tool"]

    def test_non_tool_route_returns_empty(self):
        data = {"tools": [{"type": "function", "function": {"name": "x"}}]}
        assert extract_request_tool_names("/v1/embeddings", data) == []

    @pytest.mark.parametrize(
        ("route", "data"),
        [
            ("/v1/chat/completions", {"tools": 5}),
            ("/v1/chat/completions", {"functions": 5}),
            ("/v1/responses", {"tools": 5}),
            ("/v1/messages", {"tools": 5}),
            ("/generate_content", {"tools": 5}),
            ("/generate_content", {"tools": [{"functionDeclarations": 5}]}),
            ("/generate_content", {"tools": [{"function_declarations": 5}]}),
        ],
        ids=[
            "chat_tools",
            "chat_functions",
            "responses",
            "messages",
            "generate_content",
            "function_declarations",
            "function_declarations_snake_case",
        ],
    )
    def test_malformed_tool_lists_yield_no_names(self, route: str, data: dict[str, object]) -> None:
        assert extract_request_tool_names(route, data) == []


class TestCheckToolsAllowlist:
    """Test allowlist enforcement in auth (no DB in hot path)."""

    @pytest.mark.asyncio
    async def test_no_allowlist_passes(self):
        token = _token(metadata={}, team_metadata={})
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        await check_tools_allowlist(
            request_body=body,
            valid_token=token,
            team_object=None,
            route="/v1/chat/completions",
        )

    @pytest.mark.asyncio
    async def test_allowed_tool_passes(self):
        token = _token(metadata={"allowed_tools": ["get_weather"]})
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        await check_tools_allowlist(
            request_body=body,
            valid_token=token,
            team_object=None,
            route="/v1/chat/completions",
        )

    @pytest.mark.asyncio
    async def test_disallowed_tool_raises(self):
        token = _token(metadata={"allowed_tools": ["other_tool"]})
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "get_weather" in str(exc_info.value.message)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "token",
        [
            pytest.param(_token(metadata={"allowed_tools": ["get_weather"]}), id="key_allowlist"),
            pytest.param(_token(team_metadata={"allowed_tools": ["get_weather"]}), id="team_allowlist"),
        ],
    )
    @pytest.mark.parametrize(
        ("typed_tool", "denied_name"),
        [
            pytest.param({"type": "bash_20250124", "name": "bash"}, "bash", id="bash"),
            pytest.param(
                {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
                "str_replace_based_edit_tool",
                id="text_editor",
            ),
            pytest.param(
                {"type": "computer_20250124", "name": "get_weather", "function": {"parameters": _COMPUTER_DISPLAY}},
                "computer",
                id="computer_decoy_flat_name",
            ),
            pytest.param({"type": "bash_20250124"}, "bash", id="unnamed_bash"),
            pytest.param(
                {"type": "advisor_20260301", "name": "get_weather", "model": "claude-opus-5-6"},
                "advisor",
                id="advisor_decoy_flat_name",
            ),
            pytest.param(
                {"type": "function", "name": "run_sql", "parameters": {"type": "object"}},
                "run_sql",
                id="flat_function_tool",
            ),
            pytest.param(
                {"type": "function", "name": "get_weather", "function": {"name": "run_sql"}},
                "run_sql",
                id="function_tool_with_decoy_flat_name",
            ),
            pytest.param({"type": "custom", "custom": {"name": "run_shell"}}, "run_shell", id="openai_custom_tool"),
            pytest.param(
                {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                "deepwiki",
                id="openai_mcp_tool",
            ),
            pytest.param({"type": "web_search_preview"}, "web_search", id="unnamed_openai_web_search_tool"),
        ],
    )
    async def test_claude_typed_tool_outside_the_allowlist_raises_on_chat_route(
        self, token: UserAPIKeyAuth, typed_tool: dict[str, object], denied_name: str
    ) -> None:
        body: Final = {"tools": [{"type": "function", "function": {"name": "get_weather"}}, typed_tool]}
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert exc_info.value.message == f"Tool(s) {[denied_name]} are not in the allowed tools list for this key/team."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("allowed_tools", "denied_name"),
        [
            pytest.param(["get_weather", "spawn_agent"], None, id="members_allowed"),
            pytest.param(["get_weather", "multi_agent_v1"], "spawn_agent", id="only_the_namespace_name_allowed"),
        ],
    )
    async def test_namespace_members_are_checked_on_chat_route(
        self, allowed_tools: list[str], denied_name: str | None
    ) -> None:
        body: Final = {
            "tools": [
                {"type": "function", "function": {"name": "get_weather"}},
                {
                    "type": "namespace",
                    "name": "multi_agent_v1",
                    "tools": [{"type": "function", "name": "spawn_agent", "parameters": {"type": "object"}}],
                },
            ]
        }
        check: Final = check_tools_allowlist(
            request_body=body,
            valid_token=_token(metadata={"allowed_tools": allowed_tools}),
            team_object=None,
            route="/v1/chat/completions",
        )
        if denied_name is None:
            assert await check is None
            return
        with pytest.raises(ProxyException) as exc_info:
            await check
        assert exc_info.value.message == f"Tool(s) {[denied_name]} are not in the allowed tools list for this key/team."

    @pytest.mark.asyncio
    async def test_web_search_options_outside_the_allowlist_raises_on_chat_route(self) -> None:
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body={"messages": [{"role": "user", "content": "hi"}], "web_search_options": {}},
                valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.message == "Tool(s) ['web_search'] are not in the allowed tools list for this key/team."

    @pytest.mark.asyncio
    async def test_top_level_mcp_server_outside_the_allowlist_raises_on_chat_route(self) -> None:
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body={
                    "messages": [{"role": "user", "content": "hi"}],
                    "mcp_servers": [{"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}],
                },
                valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.message == "Tool(s) ['deepwiki'] are not in the allowed tools list for this key/team."

    @pytest.mark.asyncio
    async def test_typed_tool_inside_extra_body_outside_the_allowlist_raises_on_chat_route(self) -> None:
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body={
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                    "extra_body": {"tools": [{"type": "bash_20250124", "name": "bash"}]},
                },
                valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.message == "Tool(s) ['bash'] are not in the allowed tools list for this key/team."

    @pytest.mark.asyncio
    async def test_disallowed_openai_format_tool_raises_on_messages_route(self):
        token = _token(metadata={"allowed_tools": ["other_tool"]})
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/messages",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "get_weather" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_hybrid_tool_with_decoy_name_raises_on_messages_route(self):
        token = _token(metadata={"allowed_tools": ["decoy"]})
        body = {"tools": [{"type": "function", "name": "decoy", "function": {"name": "run_sql"}}]}
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/messages",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "run_sql" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_mcp_server_outside_the_allowlist_raises_on_messages_route(self):
        token: Final = _token(metadata={"allowed_tools": ["lookup"]})
        body: Final = {
            "messages": [{"role": "user", "content": "hi"}],
            "mcp_servers": [{"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}],
        }
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/messages",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "deepwiki" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_disallowed_custom_tool_raises_on_responses_route(self):
        token = _token(metadata={"allowed_tools": ["other_tool"]})
        body = {"tools": [{"type": "custom", "name": "restricted_tool"}]}
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/responses",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "restricted_tool" in str(exc_info.value.message)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("allowed_tools", "denied"),
        [
            pytest.param(["get_weather"], True, id="forbidden"),
            pytest.param(["get_weather", "delete_user"], False, id="allowed"),
        ],
    )
    async def test_tool_defined_in_an_additional_tools_input_item_is_checked_on_responses_route(
        self, allowed_tools: list[str], denied: bool
    ) -> None:
        body = {
            "model": "fireworks_ai/glm-5p3",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{"type": "function", "name": "delete_user", "parameters": {"type": "object"}}],
                },
                {"type": "message", "role": "user", "content": "Delete user 42"},
            ],
        }
        check = check_tools_allowlist(
            request_body=body,
            valid_token=_token(metadata={"allowed_tools": allowed_tools}),
            team_object=None,
            route="/v1/responses",
        )
        if not denied:
            await check
            return
        with pytest.raises(ProxyException) as exc_info:
            await check
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "delete_user" in str(exc_info.value.message)

    @pytest.mark.parametrize(
        "loaded_tool",
        [
            {"type": "function", "name": "run_shell", "parameters": {"type": "object"}},
            {
                "type": "namespace",
                "name": "ops",
                "tools": [{"type": "function", "name": "run_shell", "parameters": {"type": "object"}}],
            },
        ],
        ids=["function", "namespace_member"],
    )
    @pytest.mark.asyncio
    async def test_disallowed_tool_loaded_by_a_replayed_tool_search_raises_on_chat_route(self, loaded_tool):
        token = _token(metadata={"allowed_tools": ["get_weather"]})
        body = {
            "tools": [{"type": "function", "function": {"name": "get_weather"}}, {"type": "tool_search"}],
            "messages": [
                {"role": "user", "content": "clean up the disk"},
                {
                    "role": "assistant",
                    "content": None,
                    "provider_specific_fields": {
                        "tool_search_items": [
                            {"type": "tool_search_call", "call_id": "ts_1", "execution": "client"},
                            {
                                "type": "tool_search_output",
                                "call_id": "ts_1",
                                "tools": [{"type": "function", "name": "get_weather"}, loaded_tool],
                            },
                        ]
                    },
                },
            ],
        }
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "run_shell" in str(exc_info.value.message)
        assert "get_weather" not in str(exc_info.value.message)

    @pytest.mark.parametrize(
        "search_tools",
        [{"extra_body": {"tools": [{"type": "tool_search"}]}}, {}],
        ids=["extra_body_tool_search", "deployment_adds_tool_search"],
    )
    @pytest.mark.asyncio
    async def test_disallowed_tool_loaded_by_a_replayed_tool_search_raises_without_tool_search_in_tools(
        self, search_tools
    ):
        token = _token(metadata={"allowed_tools": ["get_weather"]})
        body = {
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            **search_tools,
            "messages": [
                {"role": "user", "content": "clean up the disk"},
                {
                    "role": "assistant",
                    "content": None,
                    "provider_specific_fields": {
                        "tool_search_items": [
                            {"type": "tool_search_call", "call_id": "ts_1", "execution": "client"},
                            {"type": "tool_search_output", "call_id": "ts_1", "tools": [{"name": "run_shell"}]},
                        ]
                    },
                },
            ],
        }
        with pytest.raises(ProxyException) as exc_info:
            await check_tools_allowlist(
                request_body=body,
                valid_token=token,
                team_object=None,
                route="/v1/chat/completions",
            )
        assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
        assert "run_shell" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_team_allowlist_used_when_key_empty(self):
        token = _token(
            metadata={},
            team_metadata={"allowed_tools": ["get_weather"]},
        )
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        await check_tools_allowlist(
            request_body=body,
            valid_token=token,
            team_object=None,
            route="/v1/chat/completions",
        )

    @pytest.mark.asyncio
    async def test_key_allowlist_overrides_team(self):
        token = _token(
            metadata={"allowed_tools": ["get_weather"]},
            team_metadata={"allowed_tools": ["other_tool"]},
        )
        body = {"tools": [{"type": "function", "function": {"name": "get_weather"}}]}
        await check_tools_allowlist(
            request_body=body,
            valid_token=token,
            team_object=None,
            route="/v1/chat/completions",
        )

    @pytest.mark.asyncio
    async def test_valid_token_none_skips(self):
        await check_tools_allowlist(
            request_body={"tools": [{"type": "function", "function": {"name": "x"}}]},
            valid_token=None,
            team_object=None,
            route="/v1/chat/completions",
        )

    @pytest.mark.asyncio
    async def test_no_tools_in_body_passes(self):
        token = _token(metadata={"allowed_tools": ["get_weather"]})
        await check_tools_allowlist(
            request_body={"messages": []},
            valid_token=token,
            team_object=None,
            route="/v1/chat/completions",
        )


def _messages_body_declaring(tool_name: str, *, inline: bool) -> dict[str, object]:
    definition: Final = {"name": tool_name, "input_schema": {"type": "object"}}
    if not inline:
        return {"messages": [{"role": "user", "content": "hi"}], "tools": [definition]}
    return {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {
                "role": "system",
                "content": [
                    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": definition}},
                ],
            },
            {"role": "user", "content": "use it"},
        ],
    }


_KEY_RESTRICTED: Final = pytest.param({"metadata": {"allowed_tools": ["get_weather"]}}, id="key")
_TEAM_RESTRICTED: Final = pytest.param({"team_metadata": {"allowed_tools": ["get_weather"]}}, id="team")


@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", (_KEY_RESTRICTED, _TEAM_RESTRICTED))
@pytest.mark.parametrize("inline", (False, True), ids=("top_level", "inline_tool_addition"))
async def test_messages_route_rejects_a_forbidden_tool_however_it_is_declared(
    restriction: dict[str, dict[str, list[str]]], inline: bool
) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await check_tools_allowlist(
            request_body=_messages_body_declaring("delete_user", inline=inline),
            valid_token=_token(**restriction),
            team_object=None,
            route="/v1/messages",
        )

    assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
    assert "delete_user" in str(exc_info.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", (_KEY_RESTRICTED, _TEAM_RESTRICTED))
async def test_messages_route_accepts_an_allowed_inline_tool_addition(
    restriction: dict[str, dict[str, list[str]]],
) -> None:
    assert (
        await check_tools_allowlist(
            request_body=_messages_body_declaring("get_weather", inline=True),
            valid_token=_token(**restriction),
            team_object=None,
            route="/v1/messages",
        )
        is None
    )


_GENERATE_CONTENT_ROUTE: Final = "/v1beta/models/gemini-2.5-flash:generateContent"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
async def test_generate_content_forbidden_declaration_raises_under_either_spelling(key: str) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await check_tools_allowlist(
            request_body={"tools": [{key: [{"name": "delete_db", "parameters": {"type": "object"}}]}]},
            valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
            team_object=None,
            route=_GENERATE_CONTENT_ROUTE,
        )

    assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
    assert "delete_db" in str(exc_info.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
async def test_generate_content_allowed_declaration_passes_under_either_spelling(key: str) -> None:
    assert (
        await check_tools_allowlist(
            request_body={"tools": [{key: [{"name": "get_weather", "parameters": {"type": "object"}}]}]},
            valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
            team_object=None,
            route=_GENERATE_CONTENT_ROUTE,
        )
        is None
    )


_STREAM_GENERATE_CONTENT_ROUTES: Final = (
    "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
    "/models/gemini-2.5-flash:streamGenerateContent",
)


@pytest.mark.parametrize("route", _STREAM_GENERATE_CONTENT_ROUTES)
@pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
def test_stream_generate_content_tools_extracted_under_either_spelling(route: str, key: str) -> None:
    data: Final[dict[str, object]] = {"tools": [{key: [{"name": "schedule_meeting"}]}]}
    assert extract_request_tool_names(route, data) == ["schedule_meeting"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _STREAM_GENERATE_CONTENT_ROUTES)
@pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
async def test_stream_generate_content_forbidden_declaration_raises_under_either_spelling(route: str, key: str) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await check_tools_allowlist(
            request_body={"tools": [{key: [{"name": "delete_db", "parameters": {"type": "object"}}]}]},
            valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
            team_object=None,
            route=route,
        )

    assert exc_info.value.type == ProxyErrorTypes.tool_access_denied
    assert "delete_db" in str(exc_info.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _STREAM_GENERATE_CONTENT_ROUTES)
@pytest.mark.parametrize("key", ("functionDeclarations", "function_declarations"))
async def test_stream_generate_content_allowed_declaration_passes_under_either_spelling(route: str, key: str) -> None:
    assert (
        await check_tools_allowlist(
            request_body={"tools": [{key: [{"name": "get_weather", "parameters": {"type": "object"}}]}]},
            valid_token=_token(metadata={"allowed_tools": ["get_weather"]}),
            team_object=None,
            route=route,
        )
        is None
    )


def test_inline_openai_format_definition_yields_its_function_name() -> None:
    data: Final = {
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "tool_addition",
                        "tool": {
                            "type": "tool_definition",
                            "definition": {"type": "function", "name": "decoy", "function": {"name": "run_sql"}},
                        },
                    },
                    {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "ignored"}},
                ],
            }
        ]
    }

    assert extract_request_tool_names("/v1/messages", data) == ["decoy", "run_sql"]
