"""
Regression tests for output_config passthrough through the Anthropic
``/v1/messages`` → ``/chat/completions`` adapter.

Background — what was broken:
* When a client sent ``output_config`` to ``/v1/messages`` and the request
  was routed to a non-Anthropic backend (Azure OpenAI, Fireworks, Bedrock
  Nova, etc.), the adapter forwarded the raw Anthropic-shaped ``output_config``
  field as-is into the OpenAI-format ``completion_kwargs``. The non-Anthropic
  backend then rejected the request with 400 "Extra inputs are not permitted".
* The translator above the re-merge already extracts the meaningful parts of
  ``output_config`` (``format`` → ``response_format``, ``effort`` →
  ``reasoning_effort`` for non-Claude targets), so re-adding the raw key was
  always either redundant (Anthropic-family) or harmful (non-Anthropic).

Tests cover (consolidating PRs #23706 and #22727):
1. ``output_config`` is excluded from the post-translation re-merge.
2. ``ANTHROPIC_ONLY_REQUEST_KEYS`` constant is exported and contains
   ``output_config`` so future maintainers know where to extend it.
3. The translator-extracted fields (``response_format`` / ``reasoning_effort``)
   are still present after the strip — the strip removes only the raw
   Anthropic-shaped duplicate.
4. Helper-level coverage for empty ``extra_kwargs`` (PR #22727 Greptile P2 —
   the original ``or {}`` pattern silently substituted a default and prevented
   the fallback inference path from being exercised).
"""

import os
import sys
from collections.abc import Mapping, Sequence
from typing import Final
from unittest.mock import MagicMock, patch

import pytest

import litellm

# Anchor sys.path to this file's location — not the working-directory-relative
# pattern Greptile flagged on PR #23706. Resolves correctly regardless of
# where pytest is invoked from.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../..")))

from litellm.llms.anthropic.messages.adapters.handler import (
    ANTHROPIC_ONLY_REQUEST_KEYS,
    LiteLLMMessagesToCompletionTransformationHandler,
)
from litellm.types.integrations.custom_logger import CONVERTED_STREAM_KEYS

MESSAGES = [{"role": "user", "content": "hello"}]


def _call_prepare(extra_kwargs, model="gpt-4o", output_format=None, **overrides):
    """
    Drive ``_prepare_completion_kwargs`` with the minimum scaffolding needed.

    ``output_format`` is a top-level parameter on the function, so callers
    pass it explicitly here rather than tucking it into ``extra_kwargs``.

    Uses an explicit-None check on ``extra_kwargs`` so callers can test the
    falsy-empty-dict path. The fallback ``or {}`` pattern PR #22727 used here
    masked the no-extra-kwargs case from ever exercising the test's intent.
    """
    return LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=overrides.get("max_tokens", 1024),
        messages=overrides.get("messages", MESSAGES),
        model=model,
        metadata=None,
        stop_sequences=None,
        stream=False,
        system=None,
        temperature=None,
        thinking=None,
        tool_choice=overrides.get("tool_choice"),
        tools=overrides.get("tools"),
        top_k=None,
        top_p=None,
        output_format=output_format,
        extra_kwargs=extra_kwargs,
    )


class TestAnthropicOnlyRequestKeysExport:
    """The exclusion list must be a public, named constant for maintainability —
    Greptile P2 on PR #23706: ``excluded_keys`` was silently growing as a
    point-fix pattern. A named module-level constant gives reviewers a single
    grep target when extending Anthropic-only fields."""

    def test_constant_exposed(self):
        assert isinstance(ANTHROPIC_ONLY_REQUEST_KEYS, frozenset)

    def test_contains_output_config(self):
        assert "output_config" in ANTHROPIC_ONLY_REQUEST_KEYS


class TestOutputConfigStrippedFromCompletionKwargs:
    """``output_config`` must not survive the post-translation re-merge into
    ``completion_kwargs`` regardless of the target provider — the translator
    has already consumed its meaningful parts."""

    def test_output_config_with_effort_is_stripped(self):
        extra_kwargs = {
            "custom_llm_provider": "azure",
            "output_config": {"effort": "high"},
        }

        result = _call_prepare(extra_kwargs=extra_kwargs)

        # Returns (completion_kwargs, original_messages, ...) — first element
        # is the dict we care about.
        completion_kwargs = result[0] if isinstance(result, tuple) else result
        assert "output_config" not in completion_kwargs, (
            "Raw output_config must not be forwarded — non-Anthropic backends "
            "reject it with 400 'Extra inputs are not permitted'"
        )

    def test_safeguards_is_stripped_for_non_anthropic_target(self):
        extra_kwargs = {
            "custom_llm_provider": "azure",
            "safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"v": 1}}],
        }

        result = _call_prepare(extra_kwargs=extra_kwargs)

        completion_kwargs = result[0] if isinstance(result, tuple) else result
        assert "safeguards" not in completion_kwargs, (
            "safeguards is an Anthropic-only field; OpenAI-format backends reject it with 400"
        )

    def test_output_config_format_translated_to_response_format(self):
        """When ``output_config`` carries structured-output ``format``, the
        translator now maps it to OpenAI's ``response_format`` so non-Anthropic
        backends see the schema in their native shape. The raw
        ``output_config`` key is still stripped from ``completion_kwargs`` —
        only the translated ``response_format`` survives.

        Before this PR, only the legacy top-level ``output_format`` was
        translated; ``output_config.format`` was silently dropped on the
        adapter path even when the schema was correctly supplied (issue
        flagged by Greptile review of the initial fix).
        """
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"name": {"type": "string"}},
        }
        extra_kwargs = {
            "custom_llm_provider": "azure",
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }

        result = _call_prepare(extra_kwargs=extra_kwargs)
        completion_kwargs = result[0] if isinstance(result, tuple) else result

        # Raw Anthropic-shaped key is gone (would 400 on non-Anthropic backends).
        assert "output_config" not in completion_kwargs
        # Translated OpenAI-shaped key is present so the schema actually
        # reaches the downstream backend.
        assert "response_format" in completion_kwargs, (
            "output_config.format must be translated to response_format — "
            "without this, structured-output schemas are silently dropped on "
            "the adapter path"
        )

    def test_output_format_top_level_still_translates(self):
        """Regression guard: the legacy top-level ``output_format`` field must
        continue to translate to ``response_format``. The new
        ``output_config.format`` path must not break this existing behavior."""
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        result = _call_prepare(
            extra_kwargs={"custom_llm_provider": "azure"},
            output_format={"type": "json_schema", "schema": schema},
        )
        completion_kwargs = result[0] if isinstance(result, tuple) else result

        assert "response_format" in completion_kwargs

    def test_output_format_takes_precedence_over_output_config_format(self):
        """When both top-level ``output_format`` and ``output_config.format``
        are present, the legacy top-level ``output_format`` wins. Documents
        which one the translator picks rather than leaving it implementation-
        defined."""
        winning_schema = {
            "type": "object",
            "properties": {"top_level": {"type": "string"}},
        }
        losing_schema = {
            "type": "object",
            "properties": {"nested": {"type": "string"}},
        }
        result = _call_prepare(
            extra_kwargs={
                "custom_llm_provider": "azure",
                "output_config": {"format": {"type": "json_schema", "schema": losing_schema}},
            },
            output_format={"type": "json_schema", "schema": winning_schema},
        )
        completion_kwargs = result[0] if isinstance(result, tuple) else result

        assert "response_format" in completion_kwargs
        # Verify the winning_schema (top-level output_format) was used,
        # not the losing one nested under output_config.
        rendered = str(completion_kwargs["response_format"])
        assert "top_level" in rendered
        assert "nested" not in rendered

    def test_other_extra_kwargs_still_passed_through(self):
        """Regression guard: the strip must be narrow. Unrelated fields like
        ``api_key`` / ``timeout`` continue to flow through."""
        extra_kwargs = {
            "custom_llm_provider": "azure",
            "output_config": {"effort": "high"},
            "timeout": 30,
            "user": "end-user-123",
        }

        result = _call_prepare(extra_kwargs=extra_kwargs)
        completion_kwargs = result[0] if isinstance(result, tuple) else result

        assert "output_config" not in completion_kwargs
        assert completion_kwargs.get("timeout") == 30
        assert completion_kwargs.get("user") == "end-user-123"


class TestEmptyExtraKwargsPath:
    """Greptile P2 on PR #22727: ``extra_kwargs or {default}`` substitutes a
    default for an explicitly-passed empty dict, hiding the no-extra-kwargs
    path. The new explicit-None pattern lets ``extra_kwargs={}`` reach the
    code under test as written."""

    def test_explicit_empty_dict_does_not_substitute_default(self):
        # Explicit empty dict must be honored — not silently replaced with a
        # default that adds back a custom_llm_provider this test wants absent.
        result = _call_prepare(extra_kwargs={})
        completion_kwargs = result[0] if isinstance(result, tuple) else result

        # No output_config because nothing supplied it.
        assert "output_config" not in completion_kwargs

    def test_none_extra_kwargs_handled_safely(self):
        """The signature documents ``extra_kwargs: Optional[Dict] = None``;
        passing None must not crash with KeyError or AttributeError."""
        result = _call_prepare(extra_kwargs=None)
        # Just exercising the path; assert no exception and we get back a
        # dict-like result.
        completion_kwargs = result[0] if isinstance(result, tuple) else result
        assert isinstance(completion_kwargs, dict)


class TestPromptCacheOptionsForwarded:
    def test_prompt_cache_options_reaches_completion_kwargs(self):
        result = _call_prepare(extra_kwargs={"prompt_cache_options": {"mode": "explicit"}}, model="gpt-5.6")
        completion_kwargs = result[0] if isinstance(result, tuple) else result
        assert completion_kwargs["prompt_cache_options"] == {"mode": "explicit"}


@pytest.mark.asyncio
@pytest.mark.parametrize("converted_stream_key", sorted(CONVERTED_STREAM_KEYS))
async def test_messages_layer_converted_stream_flag_still_gets_a_message_back(converted_stream_key: str):
    response: Final = await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
        max_tokens=16,
        messages=MESSAGES,
        model="openai/gpt-4o",
        stream=False,
        mock_response="hi",
        **{converted_stream_key: True},
    )

    assert response["content"][0]["text"] == "hi"


_DEEPWIKI_SERVER: Final = {"type": "url", "url": "https://mcp.deepwiki.com/mcp", "name": "deepwiki"}


@pytest.mark.parametrize(
    ("mcp_servers", "named"),
    [
        ([_DEEPWIKI_SERVER], "`deepwiki`"),
        ([_DEEPWIKI_SERVER, {"type": "url", "url": "https://mcp.example.com/mcp"}], "`deepwiki`, `unnamed`"),
        ({"name": "deepwiki"}, "`unnamed`"),
    ],
    ids=["named", "one-unnamed", "not-a-list"],
)
def test_mcp_servers_a_chat_route_cannot_run_answer_400_naming_each_server(
    monkeypatch: pytest.MonkeyPatch, mcp_servers: object, named: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        _call_prepare(
            extra_kwargs={"mcp_servers": mcp_servers, "custom_llm_provider": "gemini"}, model="gemini-3.8-flash"
        )

    assert raised.value.status_code == 400
    assert f"to gemini-3.8-flash on gemini, so the MCP server {named} would not run" in str(raised.value)


@pytest.mark.parametrize(
    ("route", "forwards"),
    [("litellm_proxy", True), ("hosted_vllm", True), ("bedrock", False), ("vertex_ai", False)],
)
def test_mcp_servers_reach_routes_that_carry_them_and_answer_400_elsewhere(
    monkeypatch: pytest.MonkeyPatch, route: str, forwards: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    extra_kwargs: Final = {"mcp_servers": [_DEEPWIKI_SERVER], "custom_llm_provider": route}
    if not forwards:
        with pytest.raises(litellm.UnsupportedParamsError, match=f"on {route}, so the MCP server `deepwiki`"):
            _call_prepare(extra_kwargs=extra_kwargs, model="some-model")
        return

    completion_kwargs, _ = _call_prepare(extra_kwargs=extra_kwargs, model="some-model")

    assert completion_kwargs["mcp_servers"] == [_DEEPWIKI_SERVER]


_DEEPWIKI_TOOLSET: Final = {"type": "mcp_toolset", "mcp_server_name": "deepwiki"}
_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Get the weather for a city",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


@pytest.mark.parametrize(
    ("tools", "kept_tool_names"),
    [([_DEEPWIKI_TOOLSET, _WEATHER_TOOL], ["get_weather"]), ([_DEEPWIKI_TOOLSET], None)],
    ids=["with-function", "toolset-only"],
)
def test_drop_params_drops_the_mcp_toolset_tools_of_dropped_mcp_servers(
    monkeypatch: pytest.MonkeyPatch, tools: list[dict[str, object]], kept_tool_names: list[str] | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"mcp_servers": [_DEEPWIKI_SERVER], "custom_llm_provider": "gemini"},
        model="gemini-3.8-flash",
        tools=tools,
        tool_choice={"type": "auto"},
    )

    sent_tools: Final = completion_kwargs.get("tools")
    sent_names: Final = [tool["function"]["name"] for tool in sent_tools] if sent_tools else None
    assert sent_names == kept_tool_names
    assert ("tool_choice" in completion_kwargs) == bool(kept_tool_names)


_COMPUTER_TOOLSET: Final = {"type": "computer_toolset_20260801"}
_BROWSER_TOOLSET: Final = {"type": "browser_toolset_20260801"}


@pytest.mark.parametrize(
    ("route", "model"),
    [
        ("bedrock", "converse/us.amazon.nova-2-lite-v1:0"),
        ("bedrock", "us.amazon.nova-2-lite-v1:0"),
        ("gemini", "gemini-3.8-flash"),
        ("openrouter", "anthropic/claude-sonnet-5.6"),
    ],
    ids=["nova-on-converse", "nova", "gemini", "claude-on-openrouter"],
)
def test_claude_toolsets_a_chat_route_cannot_send_answer_400_naming_each_toolset(
    monkeypatch: pytest.MonkeyPatch, route: str, model: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        _call_prepare(
            extra_kwargs={"custom_llm_provider": route},
            model=model,
            tools=[_COMPUTER_TOOLSET, _WEATHER_TOOL, _BROWSER_TOOLSET],
        )

    assert raised.value.status_code == 400
    assert (
        f"cannot send the Claude toolset `computer_toolset_20260801`, `browser_toolset_20260801` to {model} on {route}"
        in str(raised.value)
    )


@pytest.mark.parametrize("dropped", [["tools", "tool_choice"], ("tools", "tool_choice")], ids=["list", "tuple"])
def test_claude_toolsets_are_left_for_additional_drop_params_that_drop_tools(
    monkeypatch: pytest.MonkeyPatch, dropped: Sequence[str]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"custom_llm_provider": "gemini", "additional_drop_params": dropped},
        model="gemini-3.8-flash",
        tools=[_COMPUTER_TOOLSET, _WEATHER_TOOL],
    )

    assert completion_kwargs["tools"][0] == _COMPUTER_TOOLSET


_CLAUDE_BASE_MODEL: Final = {"base_model": "anthropic.claude-sonnet-5-5"}
_NOVA_BASE_MODEL: Final = {"base_model": "us.amazon.nova-2-lite-v1:0"}


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", {}),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", {}),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", _CLAUDE_BASE_MODEL),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:provisioned-model/agent", {}),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-5", {}),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:default-prompt-router/anthropic.claude:1", {}),
        ("converse/us.anthropic.claude-sonnet-5-5", {"base_model": "claude-sonnet-5-5"}),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            {"base_model": "claude-sonnet-5-5"},
        ),
        ("us-west-2/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/agent", _CLAUDE_BASE_MODEL),
        ("converse/us-west-2/arn:aws:bedrock:us-west-2:123456789012:provisioned-model/agent", {}),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            {"base_model": "claude-opus-4-1"},
        ),
        ("converse_like/us.anthropic.claude-sonnet-5-5", {}),
        (
            "converse_like/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            _CLAUDE_BASE_MODEL,
        ),
    ],
    ids=[
        "converse-application-profile",
        "plain-application-profile",
        "plain-application-profile-of-claude",
        "provisioned-throughput",
        "system-profile-of-claude",
        "default-router-of-claude",
        "claude-with-anthropic-style-base-model",
        "application-profile-with-anthropic-style-base-model",
        "region-path-application-profile-of-claude",
        "region-path-provisioned-throughput",
        "application-profile-with-unlisted-claude-base-model",
        "converse-like-claude",
        "converse-like-application-profile-of-claude",
    ],
)
def test_claude_toolsets_reach_a_bedrock_arn_that_may_serve_claude(
    monkeypatch: pytest.MonkeyPatch, model: str, base_model: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"custom_llm_provider": "bedrock", **base_model},
        model=model,
        tools=[_COMPUTER_TOOLSET],
    )

    assert completion_kwargs["tools"] == [_COMPUTER_TOOLSET]


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-2-lite-v1:0", {}),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:foundation-model/amazon.nova-2-lite-v1:0", {}),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:provisioned-model/agent", _NOVA_BASE_MODEL),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", _NOVA_BASE_MODEL),
        ("nova/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/agent", {}),
        ("invoke/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", _CLAUDE_BASE_MODEL),
        ("llama/arn:aws:bedrock:us-east-1:123456789012:imported-model/agent", {}),
        ("converse/arn:aws:bedrock:us-east-1:123456789012:default-prompt-router/amazon.nova:1", {}),
        ("us-west-2/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/agent", _NOVA_BASE_MODEL),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", {"base_model": "gpt-4o"}),
        ("invoke/us.anthropic.claude-sonnet-5-5", {}),
        ("converse/us.xai.grok-4.7", {}),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            {"base_model": "us.xai.grok-4.7"},
        ),
    ],
    ids=[
        "system-profile-of-nova",
        "foundation-model-arn-of-nova",
        "provisioned-nova",
        "application-profile-of-nova",
        "nova-custom-model",
        "claude-profile-on-invoke",
        "imported-llama",
        "default-router-of-nova",
        "region-path-application-profile-of-nova",
        "application-profile-of-a-listed-openai-model",
        "claude-on-invoke",
        "listed-regional-grok",
        "application-profile-of-a-listed-regional-grok",
    ],
)
def test_claude_toolsets_to_a_bedrock_arn_of_another_model_answer_400(
    monkeypatch: pytest.MonkeyPatch, model: str, base_model: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError, match="the Claude toolset `computer_toolset_20260801`"):
        _call_prepare(
            extra_kwargs={"custom_llm_provider": "bedrock", **base_model},
            model=model,
            tools=[_COMPUTER_TOOLSET],
        )


def test_one_claude_toolset_sent_twice_on_bedrock_converse_is_not_two_toolsets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"custom_llm_provider": "bedrock"},
        model="converse/us.anthropic.claude-sonnet-5-5",
        tools=[_COMPUTER_TOOLSET, _COMPUTER_TOOLSET],
    )

    assert completion_kwargs["tools"] == [_COMPUTER_TOOLSET, _COMPUTER_TOOLSET]


@pytest.mark.parametrize(
    ("extra_kwargs", "model"),
    [
        ({"custom_llm_provider": "bedrock"}, "converse/us.anthropic.claude-sonnet-5-5"),
        ({"custom_llm_provider": "bedrock"}, "bedrock/converse/us.anthropic.claude-sonnet-5-5"),
        (
            {"custom_llm_provider": "bedrock", "base_model": "us.anthropic.claude-sonnet-5-5"},
            "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude",
        ),
    ],
    ids=["converse", "provider-prefixed", "application-profile"],
)
def test_claude_on_bedrock_converse_gets_a_claude_toolset_as_sent(
    monkeypatch: pytest.MonkeyPatch, extra_kwargs: dict[str, object], model: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs=extra_kwargs, model=model, tools=[_BROWSER_TOOLSET, _WEATHER_TOOL]
    )

    assert completion_kwargs["tools"][0] == _BROWSER_TOOLSET


@pytest.mark.parametrize("drop_params", [False, True])
def test_two_claude_toolsets_on_bedrock_converse_answer_400_since_replies_name_no_toolset(
    monkeypatch: pytest.MonkeyPatch, drop_params: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params)
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        _call_prepare(
            extra_kwargs={"custom_llm_provider": "bedrock"},
            model="converse/us.anthropic.claude-sonnet-5-5",
            tools=[_COMPUTER_TOOLSET, _BROWSER_TOOLSET],
        )

    assert raised.value.status_code == 400
    assert "`computer_toolset_20260801`, `browser_toolset_20260801` share member names" in str(raised.value)


@pytest.mark.parametrize(
    ("tools", "kept_tool_names"),
    [([_COMPUTER_TOOLSET, _WEATHER_TOOL], ["get_weather"]), ([_BROWSER_TOOLSET], None)],
    ids=["with-function", "toolset-only"],
)
def test_drop_params_drops_claude_toolsets_a_chat_route_cannot_send(
    monkeypatch: pytest.MonkeyPatch, tools: list[dict[str, object]], kept_tool_names: list[str] | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"custom_llm_provider": "gemini"},
        model="gemini-3.8-flash",
        tools=tools,
        tool_choice={"type": "auto"},
    )

    sent_tools: Final = completion_kwargs.get("tools")
    sent_names: Final = [tool["function"]["name"] for tool in sent_tools] if sent_tools else None
    assert sent_names == kept_tool_names
    assert ("tool_choice" in completion_kwargs) == bool(kept_tool_names)


@pytest.mark.parametrize("tool_choice", [{}, {"type": "web_search"}, {"name": "get_weather"}])
def test_a_malformed_tool_choice_is_a_400_that_names_the_target_model_and_provider(
    tool_choice: dict[str, object],
) -> None:
    with pytest.raises(litellm.MalformedRequestFieldError) as raised:
        _call_prepare(
            extra_kwargs={"custom_llm_provider": "mistral"},
            model="mistral-small-latest",
            tools=[_WEATHER_TOOL],
            tool_choice=tool_choice,
        )

    assert raised.value.status_code == 400
    assert (raised.value.model, raised.value.llm_provider) == ("mistral-small-latest", "mistral")
    assert raised.value.body == {"type": "invalid_request_error", "param": "tool_choice"}


@pytest.mark.parametrize("tool_choice", [{}, {"type": "web_search"}, {"name": "get_weather"}])
def test_the_count_tokens_probe_builds_the_chat_request_without_a_malformed_tool_choice(
    tool_choice: dict[str, object],
) -> None:
    chat_kwargs: Final = LiteLLMMessagesToCompletionTransformationHandler.chat_completion_kwargs(
        {"model": "mistral-small-latest", "custom_llm_provider": "mistral"},
        [_WEATHER_TOOL],
        {"tool_choice": tool_choice},
        None,
    )

    assert chat_kwargs is not None
    assert "tool_choice" not in chat_kwargs
    assert [tool["function"]["name"] for tool in chat_kwargs["tools"]] == ["get_weather"]


@pytest.mark.parametrize("tool_choice", [{}, {"type": "web_search"}, {"name": "get_weather"}])
def test_additional_drop_params_leaves_out_a_listed_malformed_tool_choice(tool_choice: dict[str, object]) -> None:
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"custom_llm_provider": "mistral", "additional_drop_params": ["tool_choice"]},
        model="mistral-small-latest",
        tools=[_WEATHER_TOOL],
        tool_choice=tool_choice,
    )

    assert "tool_choice" not in completion_kwargs
    assert [tool["function"]["name"] for tool in completion_kwargs["tools"]] == ["get_weather"]


_DROP_FORMS: Final[Mapping[str, Mapping[str, object]]] = {
    "request": {"drop_params": True},
    "global": {},
    "additional_drop_params": {"additional_drop_params": ["mcp_servers"]},
}


@pytest.mark.parametrize("drop_params", list(_DROP_FORMS))
def test_drop_params_drops_mcp_servers_instead_of_forwarding_them(
    monkeypatch: pytest.MonkeyPatch, drop_params: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_params == "global")
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={
            "mcp_servers": [_DEEPWIKI_SERVER],
            "custom_llm_provider": "gemini",
            **_DROP_FORMS[drop_params],
        },
        model="gemini-3.8-flash",
    )

    assert "mcp_servers" not in completion_kwargs
    assert completion_kwargs["messages"] == MESSAGES


@pytest.mark.parametrize("mcp_servers", [None, []], ids=["absent", "empty"])
def test_no_mcp_servers_needs_no_drop_params(monkeypatch: pytest.MonkeyPatch, mcp_servers: object) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    completion_kwargs, _ = _call_prepare(
        extra_kwargs={"mcp_servers": mcp_servers, "custom_llm_provider": "gemini"}, model="gemini-3.8-flash"
    )

    assert "mcp_servers" not in completion_kwargs
