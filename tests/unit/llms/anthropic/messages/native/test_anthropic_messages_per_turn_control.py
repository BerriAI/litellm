import pytest

from litellm import anthropic_beta_headers_manager
from litellm.anthropic_beta_headers_manager import update_headers_with_filtered_beta
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from litellm.llms.openai_like.messages.transformation import (
    JSONProviderAnthropicMessagesConfig,
)

PER_TURN_CONTROL = "per-turn-control-2026-07-01"

CLAUDE_CODE_BETAS = (
    "claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,"
    "per-turn-control-2026-07-01,effort-2025-11-24"
)


def _claude_code_turn(system_output_config):
    return [
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
        {
            "role": "system",
            "content": [{"type": "text", "text": "# Environment"}],
            "output_config": system_output_config,
        },
    ]


def _betas(headers):
    return {beta for beta in headers.get("anthropic-beta", "").split(",") if beta}


def _validate(messages, headers=None, optional_params=None):
    validated, _ = AnthropicMessagesConfig().validate_anthropic_messages_environment(
        headers=dict(headers or {}),
        model="claude-fable-5-1",
        messages=messages,
        optional_params=dict(optional_params or {"max_tokens": 64000, "output_config": {"effort": "high"}}),
        litellm_params={},
        api_key="sk-ant-test",
    )
    return validated


@pytest.fixture(autouse=True)
def bundled_beta_allowlist(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    yield
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)


def test_per_message_output_config_adds_per_turn_control_beta():
    headers = _validate(_claude_code_turn({"effort": "high"}))

    assert PER_TURN_CONTROL in _betas(headers)


def test_top_level_output_config_alone_does_not_add_per_turn_control_beta():
    headers = _validate([{"role": "user", "content": "Hello"}])

    assert PER_TURN_CONTROL not in _betas(headers)


def test_string_messages_are_skipped_when_scanning_for_output_config():
    headers = _validate(["not a message dict", {"role": "user", "content": "Hello"}])

    assert PER_TURN_CONTROL not in _betas(headers)


def test_forwarded_client_betas_survive_alongside_the_added_one():
    headers = _validate(_claude_code_turn({"effort": "low"}), headers={"anthropic-beta": CLAUDE_CODE_BETAS})

    assert _betas(headers) >= set(CLAUDE_CODE_BETAS.split(","))
    assert PER_TURN_CONTROL in _betas(headers)


def test_case_variant_client_beta_header_is_merged():
    headers = _validate(
        _claude_code_turn({"effort": "low"}), headers={"Anthropic-Beta": "interleaved-thinking-2025-05-14"}
    )

    assert [key for key in headers if key.lower() == "anthropic-beta"] == ["anthropic-beta"]
    assert _betas(headers) == {"interleaved-thinking-2025-05-14", PER_TURN_CONTROL}


def test_added_per_turn_control_beta_survives_the_anthropic_allowlist():
    headers = _validate(_claude_code_turn({"effort": "high"}))

    filtered = update_headers_with_filtered_beta(headers=headers, provider="anthropic")

    assert PER_TURN_CONTROL in _betas(filtered)


@pytest.mark.parametrize("provider", ["bedrock", "bedrock_converse"])
def test_per_turn_control_beta_is_dropped_for_providers_without_it(provider, local_beta_headers_config):
    filtered = update_headers_with_filtered_beta(headers={"anthropic-beta": PER_TURN_CONTROL}, provider=provider)

    assert "anthropic-beta" not in filtered


@pytest.mark.parametrize("provider", ["azure_ai", "databricks", "vertex_ai"])
def test_per_turn_control_beta_is_forwarded_for_providers_with_it(provider, local_beta_headers_config):
    filtered = update_headers_with_filtered_beta(headers={"anthropic-beta": PER_TURN_CONTROL}, provider=provider)

    assert _betas(filtered) == {PER_TURN_CONTROL}


def test_json_provider_passthrough_adds_per_turn_control_beta():
    config = JSONProviderAnthropicMessagesConfig(
        SimpleProviderConfig(
            "anthropic_like",
            {
                "base_url": "https://example.invalid",
                "api_key_env": "ANTHROPIC_LIKE_API_KEY",
                "supported_endpoints": ["/v1/messages"],
            },
        )
    )
    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="claude-fable-5-1",
        messages=_claude_code_turn({"effort": "medium"}),
        optional_params={"max_tokens": 1024},
        litellm_params={},
        api_key="test",
    )

    assert PER_TURN_CONTROL in _betas(headers)


@pytest.mark.parametrize("display", (None, "summarized", "omitted", "updates"))
@pytest.mark.parametrize("explicit_beta", (False, True))
def test_native_messages_thinking_display_updates_beta(display: str | None, explicit_beta: bool) -> None:
    from typing import Final

    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER

    beta: Final = ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER
    headers, _ = AnthropicMessagesConfig().validate_anthropic_messages_environment(
        headers={"anthropic-beta": beta} if explicit_beta else {},
        model="claude-opus-5",
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params={"thinking": {"type": "adaptive", "display": display}} if display else {},
        litellm_params={},
        api_key="sk-ant-test",
    )

    assert headers.get("anthropic-beta", "").split(",").count(beta) == int(display == "updates" or explicit_beta)


@pytest.mark.parametrize("action", (None, "tool_addition", "tool_removal"))
@pytest.mark.parametrize("explicit_beta", (False, True))
def test_native_messages_tool_changes_beta(action: str | None, explicit_beta: bool) -> None:
    from typing import Final

    from litellm.types.llms.anthropic import (
        ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
        ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
    )

    beta: Final = ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER
    content: Final = (
        [{"type": action, "tool": {"type": "tool_reference", "name": "mcp__test__ping"}}]
        if action
        else "Answer briefly"
    )
    headers, _ = AnthropicMessagesConfig().validate_anthropic_messages_environment(
        headers={"anthropic-beta": beta} if explicit_beta else {},
        model="claude-fable-5-1",
        messages=["not a message dict", {"role": "user", "content": "Hello"}, {"role": "system", "content": content}],
        optional_params={"thinking": {"type": "adaptive", "display": "updates"}},
        litellm_params={},
        api_key="sk-ant-test",
    )

    assert headers.get("anthropic-beta", "").split(",").count(beta) == int(action is not None or explicit_beta)

    assert ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER in headers.get("anthropic-beta", "").split(",")


_EFFORT_ONLY_SYSTEM_TURN = {"role": "system", "content": [], "output_config": {"effort": "low"}}


@pytest.mark.parametrize(
    ("model", "litellm_params", "sent_system"),
    [
        pytest.param("claude-opus-5-5", {"drop_params": True}, [_EFFORT_ONLY_SYSTEM_TURN], id="opus_5_5_keeps_it"),
        pytest.param("claude-opus-5", {"drop_params": True}, [_EFFORT_ONLY_SYSTEM_TURN], id="opus_5_keeps_it"),
        pytest.param("claude-sonnet-5", {"drop_params": True}, [], id="sonnet_5_loses_it"),
        pytest.param("claude-sonnet-5", {}, [_EFFORT_ONLY_SYSTEM_TURN], id="without_drop_params_it_is_sent_as_is"),
        pytest.param(
            "claude-sonnet-5",
            {"drop_params": True, "model_info": {"supports_per_turn_effort": True}},
            [_EFFORT_ONLY_SYSTEM_TURN],
            id="deployment_turns_it_on",
        ),
        pytest.param(
            "claude-opus-5-5",
            {"drop_params": True, "model_info": {"supports_per_turn_effort": False}},
            [],
            id="deployment_turns_it_off",
        ),
    ],
)
def test_anthropic_sends_message_output_config_only_to_a_model_with_per_turn_effort(
    model: str, litellm_params: dict[str, object], sent_system: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic takes per-turn-control-2026-07-01 on Sonnet 5 and still answers 400 "output_config.effort
    requires a model that supports per-turn effort" (live /v1/messages calls, 2026-12-02)."""
    from typing import Final

    import litellm
    from litellm.types.router import GenericLiteLLMParams

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    monkeypatch.setattr(litellm, "drop_params", False)

    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            dict(_EFFORT_ONLY_SYSTEM_TURN),
            {"role": "user", "content": "continue"},
        ],
        anthropic_messages_optional_request_params={"max_tokens": 256, "output_config": {"effort": "high"}},
        litellm_params=GenericLiteLLMParams(**litellm_params),
        headers={"anthropic-beta": PER_TURN_CONTROL},
    )

    assert (request["messages"], request["output_config"]) == (
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            *sent_system,
            {"role": "user", "content": "continue"},
        ],
        {"effort": "high"},
    )
