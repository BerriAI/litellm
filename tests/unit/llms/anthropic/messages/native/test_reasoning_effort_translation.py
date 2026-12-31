"""Tests for ``reasoning_effort`` translation on the Anthropic /v1/messages route."""

import logging
from typing import Final

import pytest

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeMessagesConfig,
)
from litellm.llms.bigmodel.messages.transformation import BigModelMessagesConfig
from litellm.llms.claude_subscription import ClaudeSubscriptionMessagesConfig
from litellm.llms.dashscope.messages.transformation import DashScopeAnthropicMessagesConfig
from litellm.llms.databricks.messages.transformation import DatabricksAnthropicMessagesConfig
from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
from litellm.llms.edenai.messages.transformation import EdenAIAnthropicMessagesConfig
from litellm.llms.github_copilot.messages.transformation import GithubCopilotAnthropicMessagesConfig
from litellm.llms.minimax.messages.transformation import MinimaxMessagesConfig
from litellm.llms.opencode.messages.transformation import OpenCodeMessagesConfig
from litellm.llms.tencent.messages.transformation import TencentAnthropicMessagesConfig
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation import (
    VertexAIPartnerModelsAnthropicMessagesConfig,
)
from litellm.types.router import GenericLiteLLMParams


@pytest.mark.parametrize(
    "reasoning_effort,expected_effort",
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
def test_reasoning_effort_maps_to_output_config_for_adaptive_model(
    reasoning_effort, expected_effort
):
    config = AnthropicMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": reasoning_effort}

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "reasoning_effort" not in result
    assert result.get("thinking") == {"type": "adaptive", "display": "summarized"}
    assert result.get("output_config") == {"effort": expected_effort}


def _reasoning_effort_drop_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage() for record in caplog.records if "Dropping reasoning_effort=" in record.getMessage()
    )


@pytest.mark.parametrize("reasoning_effort", [5, {"effort": "high"}])
def test_reasoning_effort_that_is_not_a_string_is_dropped_with_one_warning(
    reasoning_effort: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params={"max_tokens": 1024, "reasoning_effort": reasoning_effort},
            litellm_params={},
            headers={},
        )

    warnings: Final = _reasoning_effort_drop_warnings(caplog)
    assert "reasoning_effort" not in result
    assert "output_config" not in result
    assert len(warnings) == 1
    assert f"reasoning_effort={reasoning_effort!r}" in warnings[0]
    assert "claude-opus-4-7" in warnings[0]


@pytest.mark.parametrize("reasoning_effort", ["high", {"summary": "concise"}])
def test_reasoning_effort_that_is_a_string_or_names_no_level_logs_no_drop(
    reasoning_effort: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        AnthropicMessagesConfig().transform_anthropic_messages_request(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params={"max_tokens": 1024, "reasoning_effort": reasoning_effort},
            litellm_params={},
            headers={},
        )

    assert _reasoning_effort_drop_warnings(caplog) == ()


def test_reasoning_effort_none_clears_thinking_and_output_config():
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "reasoning_effort": "none",
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "reasoning_effort" not in result
    assert "thinking" not in result
    assert "output_config" not in result


def test_reasoning_effort_on_non_adaptive_model_uses_thinking_budget():
    config = AnthropicMessagesConfig()
    optional_params = {"max_tokens": 8192, "reasoning_effort": "high"}

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "reasoning_effort" not in result
    assert "output_config" not in result
    thinking = result.get("thinking")
    assert isinstance(thinking, dict)
    assert thinking.get("type") == "enabled"
    assert isinstance(thinking.get("budget_tokens"), int)
    assert 1024 <= thinking["budget_tokens"] < result["max_tokens"]


@pytest.mark.parametrize("bad_effort", ["invalid", "disabled", ""])
def test_invalid_reasoning_effort_raises_400(bad_effort):
    config = AnthropicMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": bad_effort}

    with pytest.raises(AnthropicError) as exc_info:
        config.transform_anthropic_messages_request(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params=optional_params,
            litellm_params={},
            headers={},
        )

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "model,bad_effort",
    [
        ("claude-opus-4-6", "xhigh"),
        ("claude-sonnet-4-6", "xhigh"),
    ],
)
def test_reasoning_effort_unsupported_tier_raises_400_messages(model, bad_effort):
    config = AnthropicMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": bad_effort}

    with pytest.raises(AnthropicError) as exc_info:
        config.transform_anthropic_messages_request(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params=optional_params,
            litellm_params={},
            headers={},
        )

    assert exc_info.value.status_code == 400
    assert "not supported by this model" in str(exc_info.value)


@pytest.mark.parametrize(
    "model,effort,expected_effort",
    [
        ("invoke/us.anthropic.claude-opus-4-6-v1", "xhigh", "max"),
        ("invoke/us.anthropic.claude-opus-4-6-v1", "max", "max"),
        ("invoke/us.anthropic.claude-opus-4-6-v1", "high", "high"),
        ("invoke/us.anthropic.claude-opus-4-7", "xhigh", "xhigh"),
    ],
)
def test_bedrock_invoke_messages_clamps_effort_to_ceiling(
    local_model_cost_map, model, effort, expected_effort
):
    """Bedrock Invoke /v1/messages degrades effort to the model's ceiling.

    Claude Code "goal mode" sends ``xhigh``; Opus 4.6 must clamp to ``max``
    instead of raising, while Opus 4.7 (ceiling ``xhigh``) keeps ``xhigh``.
    """
    config = AmazonAnthropicClaudeMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": effort}

    result = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result["output_config"]["effort"] == expected_effort
    assert result["thinking"]["type"] == "adaptive"


def test_bedrock_invoke_messages_rejects_xhigh_without_ceiling(local_model_cost_map):
    """Sonnet 4.6 on Bedrock has no effort ceiling, so xhigh is still rejected."""
    config = AmazonAnthropicClaudeMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": "xhigh"}

    with pytest.raises(AnthropicError) as exc_info:
        config.transform_anthropic_messages_request(
            model="invoke/us.anthropic.claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params=optional_params,
            litellm_params={},
            headers={},
        )

    assert exc_info.value.status_code == 400
    assert "not supported by this model" in str(exc_info.value)


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-6",
        "bedrock/invoke/us.anthropic.claude-sonnet-4-6",
    ],
)
def test_reasoning_effort_max_accepted_on_sonnet_46_messages(
    local_model_cost_map, model
):
    config = AnthropicMessagesConfig()
    optional_params = {"max_tokens": 1024, "reasoning_effort": "max"}

    result = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    output_config = result.get("output_config")
    assert isinstance(output_config, dict) and output_config.get("effort") == "max"


def test_explicit_output_config_wins_over_reasoning_effort():
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "reasoning_effort": "low",
        "output_config": {"effort": "max"},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "reasoning_effort" not in result
    assert result.get("output_config") == {"effort": "max"}


def test_explicit_thinking_wins_over_reasoning_effort():
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "reasoning_effort": "low",
        "thinking": {"type": "enabled", "budget_tokens": 8000},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "reasoning_effort" not in result
    assert result.get("thinking") == {"type": "enabled", "budget_tokens": 8000}


def test_reasoning_effort_in_supported_params():
    config = AnthropicMessagesConfig()
    assert "reasoning_effort" in config.get_supported_anthropic_messages_params(
        "claude-opus-4-7"
    )


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-6",
        "claude-opus-4-6",
        "claude-sonnet-4-6-20260219",
        "bedrock/invoke/us.anthropic.claude-sonnet-4-6",
        "bedrock/invoke/us.anthropic.claude-opus-4-6-v1:0",
        "vertex_ai/claude-sonnet-4-6",
        "vertex_ai/claude-opus-4-6",
        "azure_ai/claude-sonnet-4-6",
    ],
)
def test_legacy_thinking_budget_preserved_verbatim_on_46(local_model_cost_map, model):
    """Regression for the passthrough silently dropping a caller's hard thinking
    budget: the 4.6 family accepts ``thinking.type=enabled`` with ``budget_tokens``
    natively, so rewriting it to ``thinking.type=adaptive`` + ``output_config.effort``
    (which carries no ceiling) let reasoning run past the requested cap. The legacy
    shape must be forwarded verbatim, in every 4.6 id shape including unmapped dated
    releases resolved by the ``claude-legacy-thinking`` fallback rule."""
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
    }

    result = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "enabled", "budget_tokens": 31999}
    assert "output_config" not in result


def test_legacy_thinking_high_budget_keeps_xhigh_when_supported():
    """Opus 4.7 advertises an ``xhigh`` tier, so the high-budget bucket keeps it."""
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive"}
    assert result.get("output_config") == {"effort": "xhigh"}


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-8",
        "bedrock/us.anthropic.claude-opus-4-8",
        "bedrock/invoke/us.anthropic.claude-opus-4-8",
    ],
)
def test_legacy_thinking_translates_to_adaptive_for_opus_48(
    model, local_model_cost_map
):
    """Regression for issue #29188: Opus 4.8 requires adaptive thinking, but the
    legacy ``thinking.type='enabled'`` shape was passed through unchanged for
    Bedrock 4.8 (its cost-map entry lacked ``supports_adaptive_thinking`` and the
    lookup didn't strip the provider prefix), so Bedrock rejected the request. The
    reporter's reproducer used ``budget_tokens=24000``, the ``xhigh`` bucket."""
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 100,
        "thinking": {"type": "enabled", "budget_tokens": 24000},
    }

    result = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive"}
    assert result.get("output_config") == {"effort": "xhigh"}


@pytest.mark.parametrize(
    "model,expected_effort",
    [
        ("claude-sonnet-5", "xhigh"),
        ("claude-opus-5", "xhigh"),
        ("claude-newfamily-6", "xhigh"),
    ],
)
def test_legacy_thinking_translates_to_adaptive_for_5_and_future_models(
    local_model_cost_map, model, expected_effort
):
    """The 5 families reject ``thinking.type=enabled``, so the adaptive translation
    stays the safe default for every adaptive model not flagged
    ``supports_legacy_thinking``, unmapped future ids included."""
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
    }

    result = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive"}
    assert result.get("output_config") == {"effort": expected_effort}


def test_legacy_thinking_clamps_the_xhigh_budget_to_high_where_the_map_does_not_grant_xhigh(
    local_model_cost_map: None,
) -> None:
    model: Final = "claude-newfamily-4-7"
    assert model not in litellm.model_cost
    result: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 1024,
            "thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET},
        },
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive"}
    assert result.get("output_config") == {"effort": "high"}


@pytest.mark.parametrize(
    "budget_tokens,expected_effort",
    [
        (DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET * 2, "xhigh"),
        (DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET, "xhigh"),
        (DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET, "high"),
        (DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET - 1, "medium"),
        (DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET, "medium"),
        (DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET - 1, "low"),
        (1, "low"),
    ],
)
def test_legacy_thinking_budget_buckets_on_opus_48(
    local_model_cost_map, budget_tokens, expected_effort
):
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"effort": expected_effort}


def test_legacy_thinking_does_not_override_explicit_output_config(local_model_cost_map):
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
        "output_config": {"effort": "low"},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive"}
    assert result.get("output_config") == {"effort": "low"}


def test_legacy_thinking_with_explicit_output_config_untouched_on_46(
    local_model_cost_map,
):
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
        "output_config": {"effort": "low"},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "enabled", "budget_tokens": 31999}
    assert result.get("output_config") == {"effort": "low"}


def test_legacy_thinking_left_untouched_on_non_adaptive_model():
    config = AnthropicMessagesConfig()
    optional_params = {
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
    }

    result = config.transform_anthropic_messages_request(
        model="claude-opus-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "enabled", "budget_tokens": 31999}
    assert "output_config" not in result


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-fable-5", None),
        ("claude-opus-5-5", None),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
        ("claude-opus-5", {"type": "disabled"}),
        ("claude-sonnet-4-5", {"type": "disabled"}),
    ],
)
def test_disabled_thinking_becomes_between_tools_or_is_omitted_messages(
    local_model_cost_map, model, expected, monkeypatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={"max_tokens": 64, "thinking": {"type": "disabled"}},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert result.get("thinking") == expected


def _transform_with_modify_params(
    monkeypatch: pytest.MonkeyPatch, modify_params: bool, model: str, params: dict[str, object]
) -> dict[str, object]:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    return AnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=params,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )


@pytest.mark.parametrize(
    ("model", "params", "expected"),
    [
        pytest.param(
            "claude-sonnet-4-6",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}},
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}},
            id="budget-above-max-tokens-is-lowered",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1500}},
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}},
            id="budget-equal-to-max-tokens-is-lowered",
        ),
        pytest.param(
            "claude-sonnet-4-6",
            {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 8000, "display": "summarized"}},
            {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 4095, "display": "summarized"}},
            id="other-thinking-keys-survive",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 8000}},
            {"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 8000}},
            id="max-tokens-at-min-budget-keeps-the-client-thinking",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {
                "max_tokens": 1000,
                "thinking": {"type": "enabled", "budget_tokens": 8000},
                "context_management": {
                    "edits": [{"type": "clear_thinking_20251015"}, {"type": "clear_tool_uses_20250919"}]
                },
            },
            {
                "max_tokens": 1000,
                "thinking": {"type": "enabled", "budget_tokens": 8000},
                "context_management": {
                    "edits": [{"type": "clear_thinking_20251015"}, {"type": "clear_tool_uses_20250919"}]
                },
            },
            id="max-tokens-below-min-budget-keeps-the-client-thinking-and-its-edits",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}},
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 1499}},
            id="budget-below-max-tokens-is-kept",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": "8000"}},
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": "8000"}},
            id="non-integer-budget-is-kept",
        ),
        pytest.param(
            "claude-opus-4-7",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}},
            {"max_tokens": 1500, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
            id="legacy-budget-translated-to-adaptive-is-untouched",
        ),
    ],
)
def test_modify_params_fits_the_client_thinking_budget_under_max_tokens(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    params: dict[str, object],
    expected: dict[str, object],
) -> None:
    result: Final = _transform_with_modify_params(monkeypatch, True, model, params)

    assert {key: result[key] for key in expected} == expected
    assert result.keys() - {"model", "messages"} == expected.keys()


@pytest.mark.parametrize("max_tokens", [1500, 1000])
def test_without_modify_params_the_client_thinking_budget_is_forwarded(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, max_tokens: int
) -> None:
    result: Final = _transform_with_modify_params(
        monkeypatch,
        False,
        "claude-sonnet-4-5",
        {"max_tokens": max_tokens, "thinking": {"type": "enabled", "budget_tokens": 8000}},
    )

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 8000}


def test_modify_params_names_the_lowered_budget_in_one_warning(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _transform_with_modify_params(
            monkeypatch,
            True,
            "claude-sonnet-4-6",
            {"max_tokens": 1500, "thinking": {"type": "enabled", "budget_tokens": 8000}},
        )

    warnings: Final = tuple(
        record.getMessage() for record in caplog.records if "thinking.budget_tokens" in record.getMessage()
    )
    assert warnings == (
        "Lowering thinking.budget_tokens from 8000 to 1499 for model=claude-sonnet-4-6 (modify_params=True): "
        "Anthropic requires budget_tokens below max_tokens=1500.",
    )


def _transform_on(
    monkeypatch: pytest.MonkeyPatch, config: AnthropicMessagesConfig, model: str, max_tokens: int
) -> dict[str, object]:
    monkeypatch.setattr(litellm, "modify_params", True)
    return config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={
            "max_tokens": max_tokens,
            "thinking": {"type": "enabled", "budget_tokens": 8000},
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )


@pytest.mark.parametrize("max_tokens", [1000, 1500])
@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(MinimaxMessagesConfig, "MiniMax-M3", id="minimax"),
        pytest.param(DeepSeekAnthropicMessagesConfig, "deepseek-v4-pro", id="deepseek"),
        pytest.param(DashScopeAnthropicMessagesConfig, "qwen3-max", id="dashscope"),
        pytest.param(TencentAnthropicMessagesConfig, "hunyuan-t1", id="tencent"),
        pytest.param(OpenCodeMessagesConfig, "minimax-m2.5", id="opencode"),
        pytest.param(GithubCopilotAnthropicMessagesConfig, "claude-sonnet-4.5", id="github-copilot"),
        pytest.param(BigModelMessagesConfig, "glm-5", id="bigmodel"),
        pytest.param(EdenAIAnthropicMessagesConfig, "anthropic/claude-sonnet-4-5", id="edenai"),
    ],
)
def test_modify_params_leaves_the_thinking_budget_of_a_provider_that_is_no_claude_host_alone(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    config: type[AnthropicMessagesConfig],
    model: str,
    max_tokens: int,
) -> None:
    result: Final = _transform_on(monkeypatch, config(), model, max_tokens)

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 8000}


@pytest.mark.parametrize(
    ("max_tokens", "expected_thinking"),
    [
        pytest.param(1500, {"type": "enabled", "budget_tokens": 1499}, id="lowered"),
        pytest.param(1024, {"type": "enabled", "budget_tokens": 8000}, id="kept-at-the-min-budget"),
        pytest.param(1000, {"type": "enabled", "budget_tokens": 8000}, id="kept-below-the-min-budget"),
    ],
)
@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(AnthropicMessagesConfig, "claude-sonnet-4-5", id="anthropic"),
        pytest.param(ClaudeSubscriptionMessagesConfig, "claude-sonnet-4-5", id="claude-subscription"),
        pytest.param(AzureAnthropicMessagesConfig, "claude-sonnet-4-5", id="azure-ai"),
        pytest.param(VertexAIPartnerModelsAnthropicMessagesConfig, "claude-sonnet-4-5", id="vertex-ai"),
        pytest.param(DatabricksAnthropicMessagesConfig, "databricks-claude-sonnet-4-5", id="databricks"),
        pytest.param(
            AmazonAnthropicClaudeMessagesConfig, "us.anthropic.claude-sonnet-4-5-20250929-v1:0", id="bedrock-invoke"
        ),
    ],
)
def test_modify_params_fits_the_client_thinking_budget_on_every_claude_host(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    config: type[AnthropicMessagesConfig],
    model: str,
    max_tokens: int,
    expected_thinking: dict[str, object] | None,
) -> None:
    result: Final = _transform_on(monkeypatch, config(), model, max_tokens)

    assert result.get("thinking") == expected_thinking
