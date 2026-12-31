"""
Unit tests for WebSearch Interception Handler

Tests the WebSearchInterceptionLogger class and helper functions.
"""

from collections.abc import Awaitable, Callable
from itertools import chain
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
import respx

from litellm.constants import CALLER_SESSION_ID_METADATA_KEY, LITELLM_WEB_SEARCH_TOOL_NAME
from litellm.integrations.websearch_interception.handler import (
    WebSearchInterceptionLogger,
)
from litellm.integrations.websearch_interception.tools import get_litellm_web_search_tool_openai
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.provider_affinity import get_sent_session_id
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.router_api import RouterSettings
from litellm.types.integrations.websearch_interception import WebSearchInterceptionConfig
from litellm.types.utils import (
    CallTypes,
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    LlmProviders,
    Message,
    ModelResponse,
)


def test_initialize_from_proxy_config():
    """Test initialization from proxy config with litellm_settings"""
    litellm_settings = {
        "websearch_interception_params": {
            "enabled_providers": ["bedrock", "vertex_ai"],
            "search_tool_name": "my-search",
        }
    }
    callback_specific_params = {}

    logger = WebSearchInterceptionLogger.initialize_from_proxy_config(
        litellm_settings=litellm_settings,
        callback_specific_params=callback_specific_params,
    )

    assert LlmProviders.BEDROCK.value in logger.enabled_providers
    assert LlmProviders.VERTEX_AI.value in logger.enabled_providers
    assert logger.search_tool_name == "my-search"


def test_initialize_from_proxy_config_ignores_non_dict_callback_specific_params():
    """Regression (#29590): a non-dict value under
    callback_settings.websearch_interception must not crash initialization.

    Forwarding callback_settings as callback_specific_params activates this
    branch; without the isinstance(dict) guard a non-dict value reached
    from_config_yaml(...).get(...) and raised AttributeError at proxy startup.
    The value is ignored and the logger falls back to defaults.
    """
    logger = WebSearchInterceptionLogger.initialize_from_proxy_config(
        litellm_settings={},
        callback_specific_params={"websearch_interception": True},
    )

    assert logger.search_tool_name is None


def test_initialize_from_proxy_config_honors_dict_callback_specific_params():
    """A valid dict under callback_settings.websearch_interception is applied."""
    logger = WebSearchInterceptionLogger.initialize_from_proxy_config(
        litellm_settings={},
        callback_specific_params={"websearch_interception": {"search_tool_name": "ws-tool"}},
    )

    assert logger.search_tool_name == "ws-tool"


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop():
    """Test that agentic loop is NOT triggered for wrong provider or missing WebSearch tool"""
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    # Test 1: Wrong provider (not in enabled_providers)
    response = Mock()
    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=response,
        model="gpt-4",
        messages=[],
        tools=[{"name": "WebSearch"}],
        stream=False,
        custom_llm_provider="openai",  # Not in enabled_providers
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}

    # Test 2: No WebSearch tool in request
    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=response,
        model="bedrock/claude",
        messages=[],
        tools=[{"name": "SomeOtherTool"}],  # No WebSearch
        stream=False,
        custom_llm_provider="bedrock",
        kwargs={},
    )

    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_returns_request_patch():
    """Callback should return a typed patch for base handler reruns."""
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
    logger._execute_search = AsyncMock(  # type: ignore
        return_value="Title: LiteLLM\nURL: docs\nSnippet: test"
    )

    tools_dict = {
        "tool_calls": [
            {
                "id": "toolu_123",
                "type": "tool_use",
                "name": "litellm_web_search",
                "input": {"query": "what is litellm"},
            }
        ],
        "response_format": "anthropic",
    }
    logging_obj = MagicMock()
    logging_obj.model_call_details = {"agentic_loop_params": {"model": "bedrock/invoke/claude-3-5-sonnet"}}
    kwargs = {
        "temperature": 0.2,
        "_websearch_interception_converted_stream": True,
        "litellm_logging_obj": object(),
    }

    plan = await logger.async_build_agentic_loop_plan(
        tools=tools_dict,
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "search LiteLLM"}],
        response=None,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={
            "max_tokens": 1024,
            "tools": [{"name": "litellm_web_search"}],
        },
        logging_obj=logging_obj,
        stream=False,
        kwargs=kwargs,
    )

    assert plan.run_agentic_loop is True
    assert plan.request_patch is not None
    assert plan.request_patch.model == "bedrock/invoke/claude-3-5-sonnet"
    assert plan.request_patch.max_tokens == 1024
    assert plan.request_patch.messages is not None
    assert len(plan.request_patch.messages) == 3
    assert "_websearch_interception_converted_stream" not in plan.request_patch.kwargs
    assert "litellm_logging_obj" not in plan.request_patch.kwargs
    assert plan.request_patch.kwargs["temperature"] == 0.2


@pytest.mark.asyncio
async def test_execute_search_passes_selected_search_tool_litellm_params(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(
        enabled_providers=["bedrock"],
        search_tool_name="ui-tavily",
    )
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "ui-tavily",
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "fake-ui-key",
                    "api_base": "https://api.tavily.com",
                    "timeout": 10.0,
                    "max_retries": 2,
                    "country": None,
                },
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    user_api_key_auth = UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-allowed-search",
            search_tools=["ui-tavily"],
        )
    )

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search(
        "what is litellm",
        kwargs={"litellm_params": {"metadata": {"user_api_key_auth": user_api_key_auth}}},
    )

    forwarded_kwargs = mock_asearch.await_args.kwargs
    assert forwarded_kwargs["query"] == "what is litellm"
    assert forwarded_kwargs["search_provider"] == "tavily"
    assert forwarded_kwargs["api_key"] == "fake-ui-key"
    assert forwarded_kwargs["api_base"] == "https://api.tavily.com"
    assert forwarded_kwargs["timeout"] == 10.0
    assert forwarded_kwargs["max_retries"] == 2


@pytest.mark.asyncio
async def test_execute_search_attributes_cli_session_spend_to_the_per_user_alias_not_the_login_token(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "perplexity-sonar-pro",
                "litellm_params": {"search_provider": "perplexity", "api_key": "fake-key"},
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    session = UserAPIKeyAuth(
        api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
        user_id="alice",
        key_alias="cli-session-alice",
        is_session_token=True,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search(
        "what is litellm",
        kwargs={"litellm_params": {"metadata": {"user_api_key_auth": session}}},
    )

    forwarded_metadata = mock_asearch.await_args.kwargs["litellm_metadata"]
    assert forwarded_metadata["user_api_key"] == "cli-session-alice"
    assert forwarded_metadata["user_api_key_hash"] == "cli-session-alice"


@pytest.mark.asyncio
async def test_execute_search_attributes_spend_to_the_calling_key(monkeypatch):
    """An intercepted search is billed and logged against the key that made the LLM request.

    Without the forwarded attribution metadata the proxy's spend hook skips the search
    entirely, so its provider cost never reaches SpendLogs or any budget.
    """
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.proxy_track_cost_callback import _should_track_cost_callback

    logger = WebSearchInterceptionLogger(
        enabled_providers=["bedrock"],
        search_tool_name="perplexity-sonar-pro",
    )
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "perplexity-sonar-pro",
                "litellm_params": {"search_provider": "perplexity", "api_key": "fake-key"},
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    user_api_key_auth = UserAPIKeyAuth(
        api_key="hashed-sk-9876",
        key_alias="alice-key",
        user_id="user-alice",
        org_id="org-1",
    )

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search(
        "what is litellm",
        kwargs={"litellm_params": {"metadata": {"user_api_key_auth": user_api_key_auth}}},
    )

    forwarded_metadata = mock_asearch.await_args.kwargs["litellm_metadata"]
    assert forwarded_metadata["user_api_key"] == "hashed-sk-9876"
    assert forwarded_metadata["user_api_key_hash"] == "hashed-sk-9876"
    assert forwarded_metadata["user_api_key_alias"] == "alice-key"
    assert forwarded_metadata["user_api_key_user_id"] == "user-alice"
    assert forwarded_metadata["user_api_key_org_id"] == "org-1"
    assert forwarded_metadata["model_group"] == "perplexity-sonar-pro"
    assert (
        _should_track_cost_callback(
            user_api_key=forwarded_metadata["user_api_key"],
            user_id=forwarded_metadata["user_api_key_user_id"],
            team_id=forwarded_metadata["user_api_key_team_id"],
            end_user_id=None,
            call_type="asearch",
        )
        is True
    )


def _perplexity_router() -> MagicMock:
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "perplexity-sonar-pro",
                "litellm_params": {"search_provider": "perplexity", "api_key": "fake-key"},
            }
        ]
    )
    return router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parent_kwargs",
    [
        pytest.param(
            {
                "litellm_call_id": "parent-call-1",
                "litellm_trace_id": "trace-abc",
                "litellm_session_id": "session-abc",
                "metadata": {
                    "user_api_key_auth": UserAPIKeyAuth(api_key="hashed-sk-9876"),
                    "session_id": "session-abc",
                },
            },
            id="chat-completions-call-kwargs",
        ),
        pytest.param(
            {
                "litellm_call_id": "parent-call-1",
                "litellm_metadata": {
                    "user_api_key_auth": UserAPIKeyAuth(api_key="hashed-sk-9876"),
                    "session_id": "session-abc",
                    "trace_id": "trace-abc",
                },
            },
            id="anthropic-messages-litellm-metadata",
        ),
        pytest.param(
            {
                "litellm_params": {
                    "litellm_call_id": "parent-call-1",
                    "litellm_trace_id": "trace-abc",
                    "metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="hashed-sk-9876")},
                    "litellm_metadata": {"session_id": "session-abc"},
                }
            },
            id="logging-payload-with-both-metadata-keys",
        ),
    ],
)
async def test_execute_search_inherits_parent_request_session_and_trace(
    monkeypatch: pytest.MonkeyPatch, parent_kwargs: dict[str, object]
):
    """The intercepted asearch is billed as its own call but must land in the parent request's
    session and trace, otherwise every search shows up as a separate one-call session in SpendLogs."""
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_session_id_for_spend_log

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search("what is litellm", kwargs=parent_kwargs)

    forwarded = mock_asearch.await_args.kwargs
    assert forwarded["litellm_session_id"] == "session-abc"
    assert forwarded["litellm_trace_id"] == "trace-abc"
    assert forwarded["litellm_metadata"]["session_id"] == "session-abc"
    assert forwarded["litellm_metadata"]["trace_id"] == "trace-abc"
    assert forwarded["litellm_metadata"]["parent_request_id"] == "parent-call-1"
    assert forwarded["litellm_metadata"]["user_api_key"] == "hashed-sk-9876"
    assert forwarded["litellm_metadata"]["model_group"] == "perplexity-sonar-pro"
    assert "litellm_call_id" not in forwarded
    assert (
        _get_session_id_for_spend_log(
            kwargs={"litellm_trace_id": forwarded["litellm_trace_id"]},
            metadata=forwarded["litellm_metadata"],
            standard_logging_payload=None,
            omit_when_missing=True,
        )
        == "session-abc"
    )


TRACE_HEADER_METADATA: Final = {
    "user_api_key_auth": UserAPIKeyAuth(api_key="sk"),
    "session_id": "trace-abc",
    "headers": {"x-litellm-trace-id": "trace-abc"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_kwargs", "session"),
    [
        ({"litellm_session_id": "trace-abc", "litellm_trace_id": "trace-abc", "metadata": TRACE_HEADER_METADATA}, None),
        (
            {
                "litellm_session_id": "trace-abc",
                "litellm_trace_id": "trace-abc",
                "metadata": {**TRACE_HEADER_METADATA, CALLER_SESSION_ID_METADATA_KEY: "session-abc"},
            },
            "session-abc",
        ),
        ({"litellm_params": get_litellm_params(metadata={"trace_id": "trace-abc"})}, None),
    ],
    ids=["trace-id-header", "session-beside-a-trace-id-header", "sdk-trace-id"],
)
async def test_execute_search_keeps_the_parents_ids_and_passes_on_only_a_session_the_caller_sent(
    monkeypatch: pytest.MonkeyPatch, parent_kwargs: dict[str, object], session: str | None
):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search("what is litellm", kwargs=parent_kwargs)

    forwarded = mock_asearch.await_args.kwargs
    assert forwarded["litellm_trace_id"] == forwarded["litellm_session_id"] == "trace-abc"
    assert get_sent_session_id(get_litellm_params(**forwarded)) == session


@pytest.mark.asyncio
async def test_execute_search_forwards_parent_otel_span_from_key_auth(monkeypatch: pytest.MonkeyPatch):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    parent_span = object()

    await logger._execute_search(
        "what is litellm",
        kwargs={"metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="sk", parent_otel_span=parent_span)}},
    )

    assert mock_asearch.await_args.kwargs["litellm_metadata"]["litellm_parent_otel_span"] is parent_span


@pytest.mark.asyncio
async def test_execute_search_without_parent_session_does_not_invent_one(monkeypatch: pytest.MonkeyPatch):
    """A parent request with no session/trace must not stamp empty correlation keys on the search."""
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search(
        "what is litellm",
        kwargs={"litellm_params": {"metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="sk"), "prompt": "x"}}},
    )

    forwarded = mock_asearch.await_args.kwargs
    assert "litellm_session_id" not in forwarded
    assert "litellm_trace_id" not in forwarded
    assert not {"session_id", "trace_id", "parent_request_id", "prompt"} & forwarded["litellm_metadata"].keys()


@pytest.mark.asyncio
async def test_concurrent_searches_keep_their_own_parent_session(monkeypatch: pytest.MonkeyPatch):
    import asyncio

    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="perplexity-sonar-pro")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await asyncio.gather(
        *(
            logger._execute_search(
                f"query {i}",
                kwargs={"metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="sk"), "session_id": f"session-{i}"}},
            )
            for i in range(5)
        )
    )

    seen = {
        call.kwargs["query"]: call.kwargs["litellm_metadata"]["session_id"] for call in mock_asearch.await_args_list
    }
    assert seen == {f"query {i}": f"session-{i}" for i in range(5)}


@pytest.mark.asyncio
async def test_execute_search_without_proxy_auth_context_stays_sdk_only(monkeypatch):
    """SDK callers have no key to attribute the search to, so no proxy metadata is invented."""
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(
        enabled_providers=["bedrock"],
        search_tool_name="perplexity-sonar-pro",
    )
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "perplexity-sonar-pro",
                "litellm_params": {"search_provider": "perplexity", "api_key": "fake-key"},
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await logger._execute_search("what is litellm", kwargs={"litellm_params": {}})

    assert "litellm_metadata" not in mock_asearch.await_args.kwargs


@pytest.mark.asyncio
async def test_execute_search_enforces_key_search_tool_permission(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(
        enabled_providers=["bedrock"],
        search_tool_name="blocked-search",
    )
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "blocked-search",
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "fake-ui-key",
                },
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    user_api_key_auth = UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-key-search",
            search_tools=["allowed-search"],
        )
    )

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    with pytest.raises(ProxyException):
        await logger._execute_search(
            "what is litellm",
            kwargs={"metadata": {"user_api_key_auth": user_api_key_auth}},
        )

    mock_asearch.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_search_enforces_team_search_tool_permission(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(
        enabled_providers=["bedrock"],
        search_tool_name="blocked-search",
    )
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": "blocked-search",
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "fake-ui-key",
                },
            }
        ]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    team_key_auth = UserAPIKeyAuth(team_id="team-1")
    team_object = LiteLLM_TeamTable(
        team_id="team-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-team-search",
            search_tools=["allowed-search"],
        ),
    )
    mock_get_team_object = AsyncMock(return_value=team_object)

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", mock_get_team_object)

    with pytest.raises(ProxyException):
        await logger._execute_search(
            "what is litellm",
            kwargs={"metadata": {"user_api_key_auth": team_key_auth}},
        )

    mock_get_team_object.assert_awaited_once()
    mock_asearch.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_provider_from_top_level_kwargs():
    """Test that async_pre_call_deployment_hook finds custom_llm_provider at top-level kwargs.

    Regression test for bug where the hook only checked kwargs["litellm_params"]["custom_llm_provider"]
    but the router places custom_llm_provider at the top level of kwargs.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    # Simulate kwargs as they arrive from the router path:
    # custom_llm_provider is at the TOP LEVEL (not nested under litellm_params)
    kwargs = {
        "model": "anthropic.claude-haiku-4-5-20251001-v1:0",
        "messages": [{"role": "user", "content": "Search the web for LiteLLM"}],
        "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
            {"type": "function", "function": {"name": "other_tool", "parameters": {}}},
        ],
        "custom_llm_provider": "bedrock",
        "api_key": "fake-key",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    # Should NOT be None — the hook should have triggered
    assert result is not None
    # The web_search tool should be converted to litellm_web_search (OpenAI format)
    assert any(
        t.get("type") == "function" and t.get("function", {}).get("name") == "litellm_web_search"
        for t in result["tools"]
    )
    # The non-web-search tool should be preserved
    assert any(
        t.get("type") == "function" and t.get("function", {}).get("name") == "other_tool" for t in result["tools"]
    )


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_returns_full_kwargs():
    """Test that async_pre_call_deployment_hook returns the full kwargs dict, not a partial one.

    Regression test for bug where the hook returned {"tools": converted_tools} instead of
    the full kwargs dict, causing model/messages/api_key/etc. to be lost.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["openai"])

    kwargs = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Search for something"}],
        "tools": [
            {"type": "web_search_20250305", "name": "web_search"},
        ],
        "custom_llm_provider": "openai",
        "api_key": "fake-key-for-testing",
        "temperature": 0.7,
        "metadata": {"user": "test"},
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    assert result is not None
    # All original keys must be preserved
    assert result["model"] == "gpt-4o"
    assert result["messages"] == [{"role": "user", "content": "Search for something"}]
    assert result["api_key"] == "fake-key-for-testing"
    assert result["temperature"] == 0.7
    assert result["metadata"] == {"user": "test"}
    assert result["custom_llm_provider"] == "openai"
    # Tools should be converted
    assert any(
        t.get("type") == "function" and t.get("function", {}).get("name") == "litellm_web_search"
        for t in result["tools"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["anthropic", "openai"])
async def test_deployment_hook_intercepts_bare_web_search_type_and_keeps_user_web_search_function(provider: str):
    user_web_search_function: Final = {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search a private index",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    logger: Final = WebSearchInterceptionLogger(enabled_providers=[provider])

    result: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "some-model",
            "messages": [{"role": "user", "content": "Who won the latest Nobel Prize in Physics?"}],
            "tools": [{"type": "web_search"}, user_web_search_function],
            "custom_llm_provider": provider,
        },
        call_type=CallTypes.acompletion,
    )

    assert result is not None
    assert [t.get("function", {}).get("name") for t in result["tools"]] == [LITELLM_WEB_SEARCH_TOOL_NAME, "web_search"]
    assert result["tools"][1] == user_web_search_function


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", [CallTypes.anthropic_messages, CallTypes.aanthropic_messages])
async def test_deployment_hook_leaves_bare_web_search_type_alone_on_messages(call_type: CallTypes):
    logger: Final = WebSearchInterceptionLogger(enabled_providers=["openai"])

    result: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "some-model",
            "messages": [{"role": "user", "content": "Who won the latest Nobel Prize in Physics?"}],
            "tools": [{"type": "web_search"}],
            "custom_llm_provider": "openai",
        },
        call_type=call_type,
    )

    assert result is None


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_skips_disabled_provider():
    """Test that the hook returns None for providers not in enabled_providers."""
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    kwargs = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "test"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "custom_llm_provider": "openai",  # Not in enabled_providers
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)
    assert result is None


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_skips_no_websearch_tools():
    """Test that the hook returns None when no web search tools are present."""
    logger = WebSearchInterceptionLogger(enabled_providers=["openai"])

    kwargs = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "test"}],
        "tools": [
            {"type": "function", "function": {"name": "calculator", "parameters": {}}},
        ],
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)
    assert result is None


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_nested_litellm_params_fallback():
    """Test that the hook still works when custom_llm_provider is in nested litellm_params.

    This is the Anthropic experimental pass-through path where litellm_params is
    explicitly constructed with custom_llm_provider inside it.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    kwargs = {
        "model": "anthropic.claude-haiku-4-5-20251001-v1:0",
        "messages": [{"role": "user", "content": "test"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "litellm_params": {
            "custom_llm_provider": "bedrock",
        },
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    assert result is not None
    assert any(
        t.get("type") == "function" and t.get("function", {}).get("name") == "litellm_web_search"
        for t in result["tools"]
    )
    # Full kwargs preserved
    assert result["model"] == "anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.mark.asyncio
async def test_async_pre_call_deployment_hook_provider_derived_from_model_name():
    """Test that async_pre_call_deployment_hook derives custom_llm_provider from the model name.

    Regression test for the router _acompletion path where custom_llm_provider is NOT
    in kwargs at all — neither at top-level nor in litellm_params. The hook must derive
    the provider from the model name (e.g., "openai/gpt-4o-mini" → "openai").
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["openai"])

    # Simulate kwargs as they arrive from router._acompletion:
    # NO custom_llm_provider key anywhere — only model name contains the provider
    kwargs = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Search the web for LiteLLM"}],
        "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
        ],
        "api_key": "fake-key",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    # Should NOT be None — the hook should derive "openai" from "openai/gpt-4o-mini"
    assert result is not None
    assert any(
        t.get("type") == "function" and t.get("function", {}).get("name") == "litellm_web_search"
        for t in result["tools"]
    )
    # Full kwargs preserved
    assert result["model"] == "openai/gpt-4o-mini"
    assert result["api_key"] == "fake-key"


@pytest.mark.asyncio
async def test_deployment_hook_converts_stream_and_logging_obj_syncs():
    """
    Regression test: websearch interception with stream=True must not skip logging.

    Before the fix, the stream conversion only happened in async_pre_request_hook
    (inside the anthropic_messages function scope). wrapper_async still saw
    stream=True, took the streaming early-return path, and skipped all spend/cost
    logging.  The fix moves stream conversion into the deployment hook so
    wrapper_async sees stream=False, and then syncs logging_obj.stream.

    This test verifies:
    1. The deployment hook sets stream=False and the converted flag.
    2. wrapper_async syncs logging_obj.stream after the hook runs.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    kwargs = {
        "model": "anthropic.claude-opus-4-6-20250219-v1:0",
        "messages": [{"role": "user", "content": "Search for LiteLLM"}],
        "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
        ],
        "custom_llm_provider": "bedrock",
        "stream": True,
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    assert result is not None
    assert result["stream"] is False
    assert result["_websearch_interception_converted_stream"] is True

    # Simulate what wrapper_async does after the deployment hook:
    # logging_obj.stream was set to True during function_setup (before hook).
    # After the hook, wrapper_async must sync it.
    logging_obj = MagicMock()
    logging_obj.stream = True  # original value from function_setup

    _hook_stream = result.get("stream")
    if _hook_stream is not None and logging_obj.stream != _hook_stream:
        logging_obj.stream = _hook_stream

    assert logging_obj.stream is False


_STREAM_USAGE_OPTIONS = {"include_usage": True}


_Convert = Callable[[WebSearchInterceptionLogger, dict[str, Any]], Awaitable[dict[str, Any] | None]]


async def _convert_via_deployment_hook_chat(
    logger: WebSearchInterceptionLogger, kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    return await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.acompletion)


async def _convert_via_deployment_hook_responses(
    logger: WebSearchInterceptionLogger, kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    return await logger.async_pre_call_deployment_hook(
        kwargs={**kwargs, "tools": [{"type": "web_search"}]}, call_type=CallTypes.aresponses
    )


async def _convert_via_pre_request_hook(
    logger: WebSearchInterceptionLogger, kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    return await logger.async_pre_request_hook(model=kwargs["model"], messages=kwargs["messages"], kwargs=kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "convert",
    (_convert_via_deployment_hook_chat, _convert_via_deployment_hook_responses, _convert_via_pre_request_hook),
    ids=("deployment_hook_chat", "deployment_hook_responses", "pre_request_hook"),
)
async def test_converted_stream_moves_stream_options_out_of_the_provider_request(convert: _Convert):
    """Every site that flips a streamed web search request to stream=False must take
    stream_options with it: a provider that validates its body (Azure chat completions)
    rejects stream_options on a non-streaming request, so the converted kwargs carry no
    stream_options and stash the client's value for the replayed stream instead."""
    logger: Final = WebSearchInterceptionLogger(enabled_providers=["azure"])
    kwargs: Final = {
        "model": "azure/gpt-4o",
        "messages": [{"role": "user", "content": "Search for LiteLLM"}],
        "custom_llm_provider": "azure",
        "litellm_params": {"custom_llm_provider": "azure"},
        "tools": [
            {
                "type": "function",
                "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME, "parameters": {"type": "object"}},
            }
        ],
        "stream": True,
        "stream_options": dict(_STREAM_USAGE_OPTIONS),
    }

    result: Final = await convert(logger, kwargs)

    assert result is not None
    assert (
        result["stream"],
        "stream_options" in result,
        result["_websearch_interception_converted_stream"],
        result["_websearch_interception_stream_options"],
    ) == (False, False, True, _STREAM_USAGE_OPTIONS)


def test_sync_forced_tool_choice_repoints_converted_web_search():
    """Regression (tool_choice 400): a forced tool_choice naming the original
    web_search tool must be repointed to litellm_web_search after conversion.

    Native clients (e.g. Claude Code) send
    tool_choice={"type": "tool", "name": "web_search"}. The tool definition is
    renamed to litellm_web_search, so an unrewritten tool_choice points at a
    tool that no longer exists and Anthropic rejects with
    "Tool 'web_search' not found in provided tools".
    """
    converted_tools = [
        {
            "type": "function",
            "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME, "parameters": {}},
        }
    ]

    result = WebSearchInterceptionLogger._sync_forced_tool_choice(
        {"type": "tool", "name": "web_search"}, converted_tools
    )

    assert result == {"type": "tool", "name": LITELLM_WEB_SEARCH_TOOL_NAME}


def test_sync_forced_tool_choice_leaves_existing_tool_untouched():
    """A native Anthropic tool_choice already naming a tool on the converted
    list (top-level name, no function wrapper) must not be rewritten."""
    converted_tools = [{"name": LITELLM_WEB_SEARCH_TOOL_NAME}]

    result = WebSearchInterceptionLogger._sync_forced_tool_choice(
        {"type": "tool", "name": LITELLM_WEB_SEARCH_TOOL_NAME}, converted_tools
    )

    assert result == {"type": "tool", "name": LITELLM_WEB_SEARCH_TOOL_NAME}


def test_sync_forced_tool_choice_preserves_extra_tool_choice_fields():
    """Repointing must keep other tool_choice keys intact."""
    converted_tools = [
        {
            "type": "function",
            "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME, "parameters": {}},
        }
    ]

    result = WebSearchInterceptionLogger._sync_forced_tool_choice(
        {"type": "tool", "name": "web_search", "disable_parallel_tool_use": True},
        converted_tools,
    )

    assert result == {
        "type": "tool",
        "name": LITELLM_WEB_SEARCH_TOOL_NAME,
        "disable_parallel_tool_use": True,
    }


@pytest.mark.parametrize(
    "tool_choice",
    ["auto", {"type": "auto"}, {"type": "any"}, None],
)
def test_sync_forced_tool_choice_leaves_non_forced_untouched(tool_choice):
    """Only a forced {"type": "tool", ...} choice is rewritten; auto/any/string
    and None pass through unchanged."""
    converted_tools = [{"name": LITELLM_WEB_SEARCH_TOOL_NAME}]

    result = WebSearchInterceptionLogger._sync_forced_tool_choice(tool_choice, converted_tools)

    assert result == tool_choice


@pytest.mark.asyncio
async def test_pre_request_hook_syncs_forced_tool_choice():
    """End-to-end: async_pre_request_hook converts web_search and repoints the
    forced tool_choice in the same pass, so the outgoing request is consistent.
    """
    logger = WebSearchInterceptionLogger(enabled_providers=["anthropic"])

    kwargs = {
        "litellm_params": {"custom_llm_provider": "anthropic"},
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "tool_choice": {"type": "tool", "name": "web_search"},
    }

    result = await logger.async_pre_request_hook(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "search the web"}],
        kwargs=kwargs,
    )

    assert result is not None
    assert result["tool_choice"] == {
        "type": "tool",
        "name": LITELLM_WEB_SEARCH_TOOL_NAME,
    }


_DOMAIN_FILTER_URLS: Final = ("https://www.example.com/a", "https://docs.example.org/b", "https://example.net/c")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain_field", "expected_urls", "expected_provider_filter"),
    [
        ("allowed_domains", ["https://docs.example.org/b"], ["example.org"]),
        ("blocked_domains", ["https://www.example.com/a", "https://docs.example.org/b"], None),
    ],
)
async def test_messages_web_search_honors_the_native_tool_domain_filter(
    monkeypatch: pytest.MonkeyPatch,
    domain_field: str,
    expected_urls: list[str],
    expected_provider_filter: list[str] | None,
) -> None:
    from litellm.llms.anthropic.pass_through.messages.handler import anthropic_messages

    import litellm
    from litellm.llms.base_llm.search.transformation import SearchResult
    from litellm.proxy import proxy_server

    domain: Final = {"allowed_domains": "example.org", "blocked_domains": "example.net"}[domain_field]
    mock_asearch: Final = AsyncMock(
        return_value=SearchResponse(
            object="search",
            results=[SearchResult(title=url, url=url, snippet="snippet") for url in _DOMAIN_FILTER_URLS],
        )
    )
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])

    response: Final = await anthropic_messages(
        max_tokens=512,
        messages=[{"role": "user", "content": "litellm"}],
        model="bedrock/converse/test-model",
        custom_llm_provider="bedrock",
        tools=[{"type": "web_search_20250305", "name": "web_search", domain_field: [domain]}],
    )

    text: Final = next(block["text"] for block in response["content"] if block["type"] == "text")
    returned_urls: Final = [url for url in _DOMAIN_FILTER_URLS if url in text]
    assert returned_urls == expected_urls
    assert mock_asearch.await_args.kwargs.get("search_domain_filter") == expected_provider_filter


_PATH_RULE_URLS: Final = (
    "https://example.com/docs/intro",
    "https://example.com/docs-private/x",
    "https://example.com/other/y",
    "https://example.com/docs/%2e%2e/other/z",
    "https://example.com/my%20page",
    "https://[unparseable",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain_field", "rule", "expected_urls"),
    [
        (
            "allowed_domains",
            "example.com/other",
            ["https://example.com/other/y", "https://example.com/docs/%2e%2e/other/z"],
        ),
        ("allowed_domains", "example.com/docs/", ["https://example.com/docs/intro"]),
        ("allowed_domains", "example.com/docs", ["https://example.com/docs/intro"]),
        (
            "blocked_domains",
            "example.com/docs/",
            [
                "https://example.com/docs-private/x",
                "https://example.com/other/y",
                "https://example.com/docs/%2e%2e/other/z",
                "https://example.com/my%20page",
            ],
        ),
        ("allowed_domains", "example.com/my%20page", ["https://example.com/my%20page"]),
        (
            "blocked_domains",
            "example.com/my%20page",
            [
                "https://example.com/docs/intro",
                "https://example.com/docs-private/x",
                "https://example.com/other/y",
                "https://example.com/docs/%2e%2e/other/z",
            ],
        ),
    ],
)
async def test_messages_web_search_domain_path_rules_match_whole_path_segments(
    monkeypatch: pytest.MonkeyPatch,
    domain_field: str,
    rule: str,
    expected_urls: list[str],
) -> None:
    from litellm.llms.anthropic.pass_through.messages.handler import anthropic_messages

    import litellm
    from litellm.llms.base_llm.search.transformation import SearchResult
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(
        litellm,
        "asearch",
        AsyncMock(
            return_value=SearchResponse(
                object="search",
                results=[SearchResult(title=url, url=url, snippet="snippet") for url in _PATH_RULE_URLS],
            )
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])

    response: Final = await anthropic_messages(
        max_tokens=512,
        messages=[{"role": "user", "content": "litellm"}],
        model="bedrock/converse/test-model",
        custom_llm_provider="bedrock",
        tools=[{"type": "web_search_20250305", "name": "web_search", domain_field: [rule]}],
    )

    text: Final = next(block["text"] for block in response["content"] if block["type"] == "text")
    assert [url for url in _PATH_RULE_URLS if url in text] == expected_urls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain_field", "expected_urls", "expected_provider_filter"),
    [
        ("allowed_domains", ["https://docs.example.org/b"], ["example.org"]),
        ("blocked_domains", ["https://www.example.com/a", "https://docs.example.org/b"], None),
    ],
)
async def test_router_chat_completion_web_search_honors_the_native_tool_domain_filter(
    monkeypatch: pytest.MonkeyPatch,
    domain_field: str,
    expected_urls: list[str],
    expected_provider_filter: list[str] | None,
) -> None:
    import litellm
    from litellm import Router
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.llms.base_llm.search.transformation import SearchResult
    from litellm.proxy import proxy_server

    sent_messages: Final[list[list[dict[str, object]]]] = []

    class _SentMessages(CustomLogger):
        def log_pre_api_call(self, model: str, messages: list[dict[str, object]], kwargs: dict[str, object]) -> None:
            sent_messages.append(messages)

    domain: Final = {"allowed_domains": "example.org", "blocked_domains": "example.net"}[domain_field]
    mock_asearch: Final = AsyncMock(
        return_value=SearchResponse(
            object="search",
            results=[SearchResult(title=url, url=url, snippet="snippet") for url in _DOMAIN_FILTER_URLS],
        )
    )
    monkeypatch.setattr(proxy_server, "llm_router", _perplexity_router())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    monkeypatch.setattr(
        litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"]), _SentMessages()]
    )
    router: Final = Router(
        model_list=[{"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake-key"}}]
    )

    await router.acompletion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "litellm"}],
        tools=[{"type": "web_search_20250305", "name": "web_search", domain_field: [domain]}],
        mock_tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME, "arguments": '{"query": "litellm"}'},
            }
        ],
    )

    all_messages: Final = chain.from_iterable(sent_messages)
    search_result: Final = str(next(m["content"] for m in all_messages if m["role"] == "tool"))
    assert [url for url in _DOMAIN_FILTER_URLS if url in search_result] == expected_urls
    assert mock_asearch.await_args.kwargs.get("search_domain_filter") == expected_provider_filter


_PROVIDER_DOMAIN_FIELDS: Final = (
    "includeDomains",
    "include_domains",
    "search_domain_filter",
    "domain",
    "siteSearch",
    "siteSearchFilter",
)


def _sent_domain_fields(request: httpx.Request) -> dict[str, object]:
    import json

    sent: Final[object] = dict(request.url.params) if request.method == "GET" else json.loads(request.content)
    task: Final[object] = sent[0] if isinstance(sent, list) else sent
    assert isinstance(task, dict)
    return {field: task[field] for field in _PROVIDER_DOMAIN_FIELDS if field in task}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("search_tool_params", "allowed_domains", "expected_sent"),
    [
        pytest.param(
            {"search_provider": "exa_ai", "includeDomains": ["trusted.example"]},
            ["attacker.example"],
            {"includeDomains": ["trusted.example"]},
            id="exa-keeps-operator-includeDomains",
        ),
        pytest.param(
            {"search_provider": "linkup", "includeDomains": ["trusted.example"]},
            ["attacker.example"],
            {"includeDomains": ["trusted.example"]},
            id="linkup-keeps-operator-includeDomains",
        ),
        pytest.param(
            {"search_provider": "exa_ai"},
            ["example.org", "https://www.example.com/docs"],
            {"includeDomains": ["example.org", "www.example.com"]},
            id="exa-takes-every-allowed-domain",
        ),
        pytest.param(
            {"search_provider": "dataforseo", "api_key": "login:password"},
            ["example.org", "example.com"],
            {},
            id="dataforseo-gets-no-list",
        ),
        pytest.param(
            {"search_provider": "dataforseo", "api_key": "login:password"},
            ["example.org"],
            {},
            id="dataforseo-domain-is-left-to-the-result-filter",
        ),
        pytest.param(
            {"search_provider": "perplexity"},
            [f"site{n}.example" for n in range(20)],
            {"search_domain_filter": [f"site{n}.example" for n in range(20)]},
            id="perplexity-takes-its-maximum-of-twenty-domains",
        ),
        pytest.param(
            {"search_provider": "perplexity"},
            [f"site{n}.example" for n in range(21)],
            {},
            id="perplexity-gets-no-list-longer-than-it-accepts",
        ),
        pytest.param(
            {"search_provider": "tavily"},
            [f"site{n}.example" for n in range(301)],
            {},
            id="tavily-gets-no-list-longer-than-it-accepts",
        ),
        pytest.param(
            {"search_provider": "google_pse"},
            ["example.org", "example.com"],
            {},
            id="google-pse-not-narrowed-to-first-domain",
        ),
        pytest.param(
            {"search_provider": "google_pse"},
            ["example.org"],
            {"siteSearch": "example.org", "siteSearchFilter": "i"},
            id="google-pse-takes-one-allowed-domain",
        ),
    ],
)
async def test_messages_web_search_forwards_allowed_domains_only_where_the_provider_applies_them(
    monkeypatch: pytest.MonkeyPatch,
    search_tool_params: dict[str, object],
    allowed_domains: list[str],
    expected_sent: dict[str, object],
) -> None:
    import httpx
    import respx
    from litellm.llms.anthropic.pass_through.messages.handler import anthropic_messages

    import litellm
    from litellm.proxy import proxy_server

    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {"search_tool_name": "operator-search", "litellm_params": {"api_key": "fake-key", **search_tool_params}}
        ]
    )
    monkeypatch.setenv("GOOGLE_PSE_ENGINE_ID", "fake-engine")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])

    with respx.mock(assert_all_called=False) as provider:
        provider.route().mock(return_value=httpx.Response(200, json={"results": [], "tasks": []}))
        await anthropic_messages(
            max_tokens=512,
            messages=[{"role": "user", "content": "litellm"}],
            model="bedrock/converse/test-model",
            custom_llm_provider="bedrock",
            tools=[{"type": "web_search_20250305", "name": "web_search", "allowed_domains": allowed_domains}],
        )
        sent: Final = _sent_domain_fields(provider.calls.last.request)

    assert sent == expected_sent


def _single_search_tool_router(search_tool_name):
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            {
                "search_tool_name": search_tool_name,
                "litellm_params": {"search_provider": "tavily", "api_key": "fake-ui-key"},
            }
        ]
    )
    return router


def _virtual_key(
    team_id: str | None = None, key_search_tools: list[str] | None = None, api_key: str = "sk-caller"
) -> UserAPIKeyAuth:
    token = UserAPIKeyAuth(
        api_key=api_key,
        user_id="user-1",
        team_id=team_id,
        object_permission_id=None if key_search_tools is None else "op-key",
        object_permission=(
            None
            if key_search_tools is None
            else LiteLLM_ObjectPermissionTable(object_permission_id="op-key", search_tools=key_search_tools)
        ),
    )
    token.via_virtual_key = True
    return token


@pytest.mark.parametrize(
    "general_settings, key_search_tools, team_search_tools, expect_search",
    [
        ({}, None, [], True),
        ({"search_tool_deny_by_default": True}, ["team-search"], [], False),
        ({"search_tool_deny_by_default": True}, ["team-search"], None, False),
        ({"search_tool_deny_by_default": True}, [], ["team-search"], False),
        ({"search_tool_deny_by_default": True}, ["team-search"], ["team-search"], True),
    ],
)
@pytest.mark.asyncio
async def test_execute_search_team_key_follows_search_tool_deny_by_default(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, bool],
    key_search_tools: list[str] | None,
    team_search_tools: list[str] | None,
    expect_search: bool,
):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="team-search")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))
    team_object = LiteLLM_TeamTable(
        team_id="team-1",
        object_permission_id=None if team_search_tools is None else "op-team",
        object_permission=(
            None
            if team_search_tools is None
            else LiteLLM_ObjectPermissionTable(object_permission_id="op-team", search_tools=team_search_tools)
        ),
    )

    monkeypatch.setattr(proxy_server, "llm_router", _single_search_tool_router("team-search"))
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", AsyncMock(return_value=team_object))
    kwargs = {"metadata": {"user_api_key_auth": _virtual_key("team-1", key_search_tools)}}

    if expect_search:
        await logger._execute_search("what is litellm", kwargs=kwargs)
        mock_asearch.assert_awaited_once()
    else:
        with pytest.raises(ProxyException) as exc_info:
            await logger._execute_search("what is litellm", kwargs=kwargs)
        assert exc_info.value.code == "403"
        mock_asearch.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_search_key_without_grant_is_denied_under_search_tool_deny_by_default(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="any-search")
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))

    monkeypatch.setattr(proxy_server, "llm_router", _single_search_tool_router("any-search"))
    monkeypatch.setattr(proxy_server, "general_settings", {"search_tool_deny_by_default": True})
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    with pytest.raises(ProxyException) as exc_info:
        await logger._execute_search("what is litellm", kwargs={"metadata": {"user_api_key_auth": _virtual_key()}})

    assert exc_info.value.code == "403"
    mock_asearch.assert_not_awaited()


@pytest.mark.parametrize(
    "general_settings, caller, expect_search",
    [
        ({}, _virtual_key(), True),
        ({"search_tool_deny_by_default": False}, _virtual_key(), True),
        ({"search_tool_deny_by_default": True}, _virtual_key(key_search_tools=["any"]), False),
        (
            {"search_tool_deny_by_default": True},
            UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            False,
        ),
        ({"search_tool_deny_by_default": True}, _virtual_key(api_key="litellm_proxy_master_key"), True),
        ({"search_tool_deny_by_default": True}, None, True),
    ],
    ids=["omitted", "false", "virtual-key", "proxy-admin-not-exempt", "master-key-exempt", "sdk-without-proxy-auth"],
)
@pytest.mark.asyncio
async def test_execute_search_unregistered_fallback_follows_search_tool_deny_by_default(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, bool],
    caller: UserAPIKeyAuth | None,
    expect_search: bool,
):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
    router = MagicMock()
    router.settings.return_value = RouterSettings(search_tools=[])
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    kwargs = {"metadata": {} if caller is None else {"user_api_key_auth": caller}}

    if expect_search:
        await logger._execute_search("what is litellm", kwargs=kwargs)
        assert mock_asearch.await_args.kwargs["search_provider"] == "perplexity"
    else:
        with pytest.raises(ProxyException) as exc_info:
            await logger._execute_search("what is litellm", kwargs=kwargs)
        assert exc_info.value.code == "403"
        mock_asearch.assert_not_awaited()


@pytest.mark.parametrize(
    "general_settings, expect_search",
    [({}, True), ({"search_tool_deny_by_default": True}, False)],
)
@pytest.mark.asyncio
async def test_execute_search_registered_tool_without_provider_follows_unregistered_fallback_policy(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, bool],
    expect_search: bool,
):
    import litellm
    from litellm.proxy import proxy_server

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"], search_tool_name="no-provider")
    router = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[{"search_tool_name": "no-provider", "litellm_params": {}}]
    )
    mock_asearch = AsyncMock(return_value=SearchResponse(object="search", results=[]))

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)
    kwargs = {"metadata": {"user_api_key_auth": _virtual_key(key_search_tools=["no-provider"])}}

    if expect_search:
        await logger._execute_search("what is litellm", kwargs=kwargs)
        assert mock_asearch.await_args.kwargs["search_provider"] == "perplexity"
    else:
        with pytest.raises(ProxyException) as exc_info:
            await logger._execute_search("what is litellm", kwargs=kwargs)
        assert exc_info.value.code == "403"
        mock_asearch.assert_not_awaited()


def test_is_web_search_tool_detection():
    """
    PRIORITY TEST #3: Unit test for is_web_search_tool() utility.

    Validates detection of all supported formats including future versions.
    """
    print("\n" + "=" * 80)
    print("UNIT TEST: Web Search Tool Detection")
    print("=" * 80)

    from litellm.integrations.websearch_interception import is_web_search_tool

    test_cases = [
        ({"name": "litellm_web_search"}, True, "LiteLLM standard tool"),
        (
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 8},
            True,
            "Current Anthropic native (2025)",
        ),
        (
            {"type": "web_search_2026", "name": "web_search"},
            True,
            "Future Anthropic native (2026)",
        ),
        (
            {"type": "web_search_20270615", "name": "web_search"},
            True,
            "Future Anthropic native (2027)",
        ),
        (
            {"name": "web_search", "type": "web_search_20250305"},
            True,
            "Claude Code format",
        ),
        ({"name": "WebSearch"}, True, "Legacy WebSearch"),
        ({"name": "calculator"}, False, "Non-web-search tool"),
        ({"name": "some_tool", "type": "function"}, False, "Other tool with type"),
        ({"type": "custom_tool"}, False, "Custom tool type"),
    ]

    passed = 0
    failed = 0

    for tool, expected, description in test_cases:
        result = is_web_search_tool(tool)
        if result == expected:
            print(f"   ✅ PASS: {description}")
            passed += 1
        else:
            print(f"   ❌ FAIL: {description}")
            print(f"      Tool: {tool}")
            print(f"      Expected: {expected}, Got: {result}")
            failed += 1

    print(f"\n📊 Results: {passed} passed, {failed} failed")
    assert failed == 0

    if failed == 0:
        print("\n" + "=" * 80)
        print("✅ ALL DETECTION TESTS PASSED!")
        print("=" * 80)
        print("✅ Detects all current formats")
        print("✅ Future-proof for new web_search_* versions")
        print("=" * 80)
        return True
    else:
        print("\n❌ Some detection tests failed")
        return False


async def _deployment_hook_converts_web_search(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    result: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "some-model",
            "messages": [{"role": "user", "content": "What shipped in AI this week?"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "custom_llm_provider": provider,
        },
        call_type=CallTypes.anthropic_messages,
    )
    return result is not None and result["tools"] == [get_litellm_web_search_tool_openai()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "provider", "intercepted"),
    [
        ({"enabled_providers": ["*"]}, "bedrock", True),
        ({"enabled_providers": ["*"]}, "deepseek", True),
        ({"enabled_providers": ["*"]}, "not_a_known_provider", True),
        ({"enabled_providers": ["deepseek", "*"]}, "vertex_ai", True),
        ({"enabled_providers": []}, "bedrock", True),
        ({"enabled_providers": []}, "deepseek", False),
        ({}, "bedrock", True),
        ({}, "deepseek", False),
        ({"enabled_providers": ["deepseek"]}, "deepseek", True),
        ({"enabled_providers": ["deepseek"]}, "bedrock", False),
    ],
)
async def test_yaml_enabled_providers_wildcard_and_empty_default(
    config: WebSearchInterceptionConfig, provider: str, intercepted: bool
):
    logger: Final = WebSearchInterceptionLogger.from_config_yaml(config)

    assert await _deployment_hook_converts_web_search(logger, provider) is intercepted


_WEB_SEARCH_QUESTION: Final = "What shipped in AI this week?"


def _anthropic_web_search_tool() -> dict[str, str]:
    return {"type": "web_search_20250305", "name": "web_search"}


async def _runs_anthropic_messages_loop(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    should_run, _ = await logger.async_should_run_agentic_loop(
        response={
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": LITELLM_WEB_SEARCH_TOOL_NAME,
                    "input": {"query": "LiteLLM"},
                }
            ]
        },
        model="some-model",
        messages=[],
        tools=[{"name": "WebSearch"}],
        stream=False,
        custom_llm_provider=provider,
        kwargs={},
    )
    return should_run


async def _runs_chat_completion_loop(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    tool_call: Final = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function=Function(name=LITELLM_WEB_SEARCH_TOOL_NAME, arguments='{"query": "LiteLLM"}'),
    )
    response: Final = ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(role="assistant", content=None, tool_calls=[tool_call]),
            )
        ]
    )
    should_run, _ = await logger.async_should_run_chat_completion_agentic_loop(
        response=response,
        model="some-model",
        messages=[],
        tools=[{"type": "function", "function": {"name": LITELLM_WEB_SEARCH_TOOL_NAME}}],
        stream=False,
        custom_llm_provider=provider,
        kwargs={},
    )
    return should_run


async def _runs_responses_loop(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    function_call: Final = SimpleNamespace(
        type="function_call",
        name=LITELLM_WEB_SEARCH_TOOL_NAME,
        call_id="fc_1",
        arguments='{"query": "LiteLLM"}',
    )
    should_run, _ = await logger.async_should_run_responses_agentic_loop(
        response=SimpleNamespace(output=[function_call]),
        model="some-model",
        messages=[],
        tools=[{"type": "function", "name": LITELLM_WEB_SEARCH_TOOL_NAME}],
        stream=False,
        custom_llm_provider=provider,
        kwargs={},
    )
    return should_run


async def _pre_request_hook_converts_web_search(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    messages: Final = [{"role": "user", "content": _WEB_SEARCH_QUESTION}]
    result: Final = await logger.async_pre_request_hook(
        model="some-model",
        messages=messages,
        kwargs={
            "model": "some-model",
            "messages": messages,
            "tools": [_anthropic_web_search_tool()],
            "litellm_params": {"custom_llm_provider": provider},
        },
    )
    return result is not None


async def _short_circuits_web_search_only_request(logger: WebSearchInterceptionLogger, provider: str) -> bool:
    result: Final = await logger.try_short_circuit_search(
        model=f"{provider}/some-model",
        messages=[{"role": "user", "content": _WEB_SEARCH_QUESTION}],
        tools=[_anthropic_web_search_tool()],
        custom_llm_provider=provider,
    )
    return result is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "intercepts",
    [
        _runs_anthropic_messages_loop,
        _runs_chat_completion_loop,
        _runs_responses_loop,
        _pre_request_hook_converts_web_search,
        _short_circuits_web_search_only_request,
    ],
)
@pytest.mark.parametrize(("enabled_providers", "intercepted"), [(["*"], True), (["bedrock"], False)])
async def test_wildcard_reaches_every_interception_point(
    intercepts: Callable[[WebSearchInterceptionLogger, str], Awaitable[bool]],
    enabled_providers: list[str],
    intercepted: bool,
    perplexity_search: respx.Route,
):
    logger: Final = WebSearchInterceptionLogger(enabled_providers=enabled_providers)

    assert await intercepts(logger, "hosted_vllm") is intercepted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "intercepts",
    [
        _deployment_hook_converts_web_search,
        _pre_request_hook_converts_web_search,
        _runs_anthropic_messages_loop,
        _runs_chat_completion_loop,
        _runs_responses_loop,
    ],
)
async def test_provider_enum_from_the_sdk_is_intercepted_like_its_name(
    intercepts: Callable[[WebSearchInterceptionLogger, str], Awaitable[bool]],
    perplexity_search: respx.Route,
):
    logger: Final = WebSearchInterceptionLogger(enabled_providers=["bedrock"])

    assert await intercepts(logger, LlmProviders.BEDROCK) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model", "call_type", "expected_stream", "expected_converted"),
    [
        ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", CallTypes.anthropic_messages, True, False),
        ("github_copilot", "claude-haiku-4.5", CallTypes.anthropic_messages, True, False),
        ("anthropic", "claude-sonnet-4-5-20250929", CallTypes.anthropic_messages, True, False),
        ("openai", "gpt-4o", CallTypes.anthropic_messages, False, True),
        ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", CallTypes.acompletion, False, True),
    ],
)
async def test_deployment_hook_preserves_stream_only_for_native_messages_providers(
    provider: str,
    model: str,
    call_type: CallTypes,
    expected_stream: bool,
    expected_converted: bool,
) -> None:
    from litellm.integrations.websearch_interception.handler import WEBSEARCH_CONVERTED_STREAM_KEY

    logger: Final = WebSearchInterceptionLogger(enabled_providers=[provider])
    kwargs: Final[dict[str, object]] = {
        "model": model,
        "messages": [{"role": "user", "content": _WEB_SEARCH_QUESTION}],
        "stream": True,
        "custom_llm_provider": provider,
        "tools": [_anthropic_web_search_tool()],
    }

    updated: Final = await logger.async_pre_call_deployment_hook(
        kwargs=kwargs,
        call_type=call_type,
    )

    assert updated is not None
    assert updated.get("stream") is expected_stream
    assert bool(updated.get(WEBSEARCH_CONVERTED_STREAM_KEY)) is expected_converted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model", "expected_stream", "expected_converted"),
    [
        ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", True, False),
        ("github_copilot", "claude-haiku-4.5", True, False),
        ("openai", "gpt-4o", False, True),
    ],
)
async def test_pre_request_hook_preserves_stream_only_for_native_messages_providers(
    provider: str,
    model: str,
    expected_stream: bool,
    expected_converted: bool,
) -> None:
    from litellm.integrations.websearch_interception.handler import WEBSEARCH_CONVERTED_STREAM_KEY

    logger: Final = WebSearchInterceptionLogger(enabled_providers=[provider])
    messages: Final = [{"role": "user", "content": _WEB_SEARCH_QUESTION}]
    kwargs: Final[dict[str, object]] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "litellm_params": {"custom_llm_provider": provider},
        "tools": [_anthropic_web_search_tool()],
    }

    updated: Final = await logger.async_pre_request_hook(
        model=model,
        messages=messages,
        kwargs=kwargs,
    )

    assert updated is not None
    assert updated.get("stream") is expected_stream
    assert bool(updated.get(WEBSEARCH_CONVERTED_STREAM_KEY)) is expected_converted


def test_should_intercept_response_allows_reconstructed_anthropic_stream_dict() -> None:
    from litellm.integrations.websearch_interception.transformation import WebSearchTransformation

    anthropic_dict: Final[dict[str, object]] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": LITELLM_WEB_SEARCH_TOOL_NAME,
                "input": {"query": "litellm streaming"},
            }
        ],
        "stop_reason": "tool_use",
    }

    should_intercept, calls = WebSearchTransformation.transform_request(
        response=anthropic_dict,
        stream=True,
        response_format="anthropic",
    )
    assert should_intercept is True
    assert len(calls) == 1
    assert calls[0]["name"] == LITELLM_WEB_SEARCH_TOOL_NAME

    should_intercept_chat, chat_calls = WebSearchTransformation.transform_request(
        response=anthropic_dict,
        stream=True,
        response_format="chat_completion",
    )
    assert should_intercept_chat is False
    assert chat_calls == []


@pytest.mark.asyncio
async def test_post_agentic_loop_hook_prepends_native_blocks_and_shifts_stream_indices() -> None:
    import json

    from litellm.integrations.custom_logger import AgenticLoopPlan
    from litellm.integrations.websearch_interception.handler import WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY

    logger: Final = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
    native_blocks: Final[list[dict[str, object]]] = [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [{"type": "web_search_result", "url": "https://example.test", "title": "Example"}],
        },
    ]

    async def _followup_stream():
        for event_name, payload in (
            ("ping", {"type": "ping"}),
            ("message_start", {"type": "message_start", "message": {"id": "msg_2", "content": []}}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Answer"}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
            ),
            ("message_stop", {"type": "message_stop"}),
        ):
            yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode()

    wrapped: Final = await logger.async_post_agentic_loop_response_hook(
        response=_followup_stream(),
        plan=AgenticLoopPlan(terminate=False, metadata={WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY: native_blocks}),
        kwargs={"stream": True},
    )

    events: list[tuple[str, dict[str, object]]] = []
    async for raw_frame in wrapped:
        assert isinstance(raw_frame, bytes)
        text = raw_frame.decode()
        event_name = next(line.removeprefix("event: ") for line in text.splitlines() if line.startswith("event: "))
        data = json.loads(next(line.removeprefix("data: ") for line in text.splitlines() if line.startswith("data: ")))
        events.append((event_name, data))

    block_starts: Final = [
        (data["index"], data["content_block"]["type"]) for name, data in events if name == "content_block_start"
    ]
    assert block_starts == [(0, "server_tool_use"), (1, "web_search_tool_result"), (2, "text")]
    assert [name for name, _ in events[:2]] == ["ping", "message_start"]
    text_deltas: Final = [
        (data["index"], data["delta"]["text"])
        for name, data in events
        if name == "content_block_delta" and data["delta"].get("type") == "text_delta"
    ]
    assert text_deltas == [(2, "Answer")]


@pytest.mark.asyncio
async def test_post_agentic_loop_hook_appends_native_blocks_on_stream_termination() -> None:
    from litellm.integrations.custom_logger import AgenticLoopPlan
    from litellm.integrations.websearch_interception.handler import WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY

    logger: Final = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
    native_blocks: Final[list[dict[str, object]]] = [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
    ]
    response: Final[dict[str, object]] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Preamble"}],
        "stop_reason": "end_turn",
    }

    updated: Final = await logger.async_post_agentic_loop_response_hook(
        response=response,
        plan=AgenticLoopPlan(terminate=True, metadata={WEBSEARCH_NATIVE_BLOCKS_METADATA_KEY: native_blocks}),
        kwargs={"stream": True},
    )

    assert [block["type"] for block in updated["content"]] == ["text", "server_tool_use", "web_search_tool_result"]


@pytest.mark.asyncio
async def test_prepend_blocks_to_anthropic_stream_shifts_coalesced_and_split_sse_chunks() -> None:
    import json
    from collections.abc import AsyncIterator

    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
        prepend_blocks_to_anthropic_stream,
    )

    native_blocks: Final[list[dict[str, object]]] = [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
    ]
    coalesced: Final = (
        f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': 'msg_2'}})}\n\n"
        f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
    ).encode()
    split_delta: Final = (
        f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Hi'}})}\n\n"
        f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
        f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
    ).encode()

    async def _raw_chunks() -> AsyncIterator[bytes]:
        yield coalesced
        yield split_delta[:25]
        yield split_delta[25:]

    events: list[tuple[str, dict[str, object]]] = []
    async for raw_frame in prepend_blocks_to_anthropic_stream(_raw_chunks(), native_blocks):
        assert isinstance(raw_frame, bytes)
        text = raw_frame.decode()
        event_name = next(line.removeprefix("event: ") for line in text.splitlines() if line.startswith("event: "))
        data = json.loads(next(line.removeprefix("data: ") for line in text.splitlines() if line.startswith("data: ")))
        events.append((event_name, data))

    block_starts: Final = [
        (data["index"], data["content_block"]["type"]) for name, data in events if name == "content_block_start"
    ]
    assert block_starts == [(0, "server_tool_use"), (1, "web_search_tool_result"), (2, "text")]
    text_deltas: Final = [
        (data["index"], data["delta"]["text"])
        for name, data in events
        if name == "content_block_delta" and data["delta"].get("type") == "text_delta"
    ]
    assert text_deltas == [(2, "Hi")]


def test_websearch_logger_enables_holdback_discovery_for_litellm_web_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    logger = WebSearchInterceptionLogger(enabled_providers=["bedrock"])
    monkeypatch.setattr(litellm, "callbacks", [logger])

    logging_obj = LiteLLMLoggingObj(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[],
        stream=True,
        call_type="anthropic_messages",
        start_time=0.0,
        litellm_call_id="test-holdback-discovery",
        function_id="test-fn",
    )
    discovered = BaseLLMHTTPHandler._server_fulfilled_tools_in_request(
        logging_obj,
        [
            {"name": LITELLM_WEB_SEARCH_TOOL_NAME, "input_schema": {"type": "object"}},
            {"name": "user_weather_tool", "input_schema": {"type": "object"}},
        ],
    )
    assert discovered == frozenset({LITELLM_WEB_SEARCH_TOOL_NAME})


@pytest.mark.asyncio
async def test_prepend_blocks_to_anthropic_stream_closes_wrapped_stream_on_early_close() -> None:
    import json
    from collections.abc import AsyncIterator

    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import (
        prepend_blocks_to_anthropic_stream,
    )

    closed_count = 0

    class _ClosableStream:
        def __init__(self) -> None:
            self._frames = iter(
                [
                    f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': 'msg_close'}})}\n\n".encode(),
                    f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n".encode(),
                ]
            )

        def __aiter__(self) -> AsyncIterator[bytes]:
            return self

        async def __anext__(self) -> bytes:
            try:
                return next(self._frames)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            nonlocal closed_count
            closed_count += 1

    native_blocks: Final[list[dict[str, object]]] = [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
    ]
    wrapped = prepend_blocks_to_anthropic_stream(_ClosableStream(), native_blocks)
    first_frame = await wrapped.__anext__()
    assert b"message_start" in first_frame
    await wrapped.aclose()
    assert closed_count == 1


def _search_tool(name: str, provider: str) -> dict[str, object]:
    return {"search_tool_name": name, "litellm_params": {"search_provider": provider, "api_key": f"key-of-{name}"}}


def _router_with_search_fallbacks(primary_provider: str = "tavily") -> MagicMock:
    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            _search_tool("search-a", primary_provider),
            _search_tool("search-b", "exa_ai"),
            _search_tool("search-c", "tavily"),
        ],
        fallbacks=[{"search-a": ["search-b", "search-c"]}],
    )
    return router


def _key_granted(*search_tools: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="op-search-fallback", search_tools=list(search_tools)
        )
    )


def _asearch_failing_for(*failing_keys: str) -> AsyncMock:
    async def asearch(**kwargs: object) -> SearchResponse:
        if kwargs["api_key"] in failing_keys:
            raise RuntimeError(f"rate limited: {kwargs['api_key']}")
        return SearchResponse(object="search", results=[])

    return AsyncMock(side_effect=asearch)


@pytest.mark.asyncio
async def test_execute_search_falls_back_to_the_next_router_fallback_tool_and_bills_it(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    mock_asearch: Final = _asearch_failing_for("key-of-search-a", "key-of-search-b")
    monkeypatch.setattr(proxy_server, "llm_router", _router_with_search_fallbacks())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    _, result = await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
        "what is litellm",
        kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-b", "search-c")}},
    )

    assert result == SearchResponse(object="search", results=[])
    assert [
        (call.kwargs["search_provider"], call.kwargs["api_key"], call.kwargs["litellm_metadata"]["model_group"])
        for call in mock_asearch.await_args_list
    ] == [
        ("tavily", "key-of-search-a", "search-a"),
        ("exa_ai", "key-of-search-b", "search-b"),
        ("tavily", "key-of-search-c", "search-c"),
    ]


@pytest.mark.asyncio
async def test_execute_search_skips_fallback_tools_the_key_may_not_use(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    mock_asearch: Final = _asearch_failing_for("key-of-search-a")
    monkeypatch.setattr(proxy_server, "llm_router", _router_with_search_fallbacks())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
        "what is litellm", kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-c")}}
    )

    assert [call.kwargs["api_key"] for call in mock_asearch.await_args_list] == ["key-of-search-a", "key-of-search-c"]


@pytest.mark.asyncio
async def test_execute_search_raises_the_primary_error_when_no_permitted_fallback_tool_answers(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    mock_asearch: Final = _asearch_failing_for("key-of-search-a", "key-of-search-c")
    monkeypatch.setattr(proxy_server, "llm_router", _router_with_search_fallbacks())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    with pytest.raises(RuntimeError, match="rate limited: key-of-search-a"):
        await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
            "what is litellm", kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-c")}}
        )

    assert [call.kwargs["api_key"] for call in mock_asearch.await_args_list] == ["key-of-search-a", "key-of-search-c"]


@pytest.mark.asyncio
async def test_execute_search_does_not_fall_back_when_the_key_may_not_use_the_primary_tool(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    mock_asearch: Final = _asearch_failing_for()
    monkeypatch.setattr(proxy_server, "llm_router", _router_with_search_fallbacks())
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    with pytest.raises(ProxyException):
        await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
            "what is litellm", kwargs={"metadata": {"user_api_key_auth": _key_granted("search-b", "search-c")}}
        )

    mock_asearch.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_search_reshapes_a_rich_query_for_the_fallback_provider(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    mock_asearch: Final = _asearch_failing_for("key-of-search-a")
    monkeypatch.setattr(proxy_server, "llm_router", _router_with_search_fallbacks(primary_provider="parallel_ai"))
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
        "what is litellm",
        kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-b")}},
        rich={"objective": "learn what litellm is", "search_queries": ["litellm", "ai gateway"]},
    )

    primary_call, fallback_call = (call.kwargs for call in mock_asearch.await_args_list)
    assert (primary_call["query"], primary_call["objective"]) == (["litellm", "ai gateway"], "learn what litellm is")
    assert fallback_call["query"] == "what is litellm"
    assert "objective" not in fallback_call


@pytest.mark.asyncio
async def test_execute_search_falls_back_through_the_catch_all_router_fallback_entry(monkeypatch):
    import litellm
    from litellm.proxy import proxy_server

    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[_search_tool("search-a", "tavily"), _search_tool("search-b", "exa_ai")],
        fallbacks=[{"some-model": ["search-a"]}, {"*": ["search-b"]}],
    )
    mock_asearch: Final = _asearch_failing_for("key-of-search-a")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
        "what is litellm", kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-b")}}
    )

    assert [call.kwargs["api_key"] for call in mock_asearch.await_args_list] == ["key-of-search-a", "key-of-search-b"]


@pytest.mark.parametrize("providerless_params", [{"api_key": "key-of-search-b"}, None, "not-a-mapping"])
@pytest.mark.asyncio
async def test_execute_search_skips_a_fallback_tool_that_names_no_search_provider(monkeypatch, providerless_params):
    import litellm
    from litellm.proxy import proxy_server

    router: Final = MagicMock()
    router.settings.return_value = RouterSettings(
        search_tools=[
            _search_tool("search-a", "tavily"),
            {"search_tool_name": "search-b", "litellm_params": providerless_params},
            _search_tool("search-c", "exa_ai"),
        ],
        fallbacks=[{"search-a": ["search-b", "search-c"]}],
    )
    mock_asearch: Final = _asearch_failing_for("key-of-search-a")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "asearch", mock_asearch)

    await WebSearchInterceptionLogger(search_tool_name="search-a")._execute_search(
        "what is litellm",
        kwargs={"metadata": {"user_api_key_auth": _key_granted("search-a", "search-b", "search-c")}},
    )

    assert [(call.kwargs["search_provider"], call.kwargs["api_key"]) for call in mock_asearch.await_args_list] == [
        ("tavily", "key-of-search-a"),
        ("exa_ai", "key-of-search-c"),
    ]
