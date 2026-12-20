import logging
from typing import Final

import pytest

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.pass_through.messages.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from litellm.llms.openai_like.messages.transformation import (
    JSONProviderAnthropicMessagesConfig,
)
from litellm.types.router import GenericLiteLLMParams


def _claude_code_payload(effort="medium", max_tokens=8192, **output_config_extra):
    """The exact adaptive-thinking shape Claude Code (claude-cli) sends."""
    output_config = {"effort": effort, **output_config_extra}
    return {
        "max_tokens": max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": output_config,
    }


def _transform(model, params, litellm_params=None):
    return AnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params=dict(params),
        litellm_params=litellm_params or {},
        headers={},
    )


def test_adaptive_thinking_only_translated_to_legacy_for_haiku_4_5():
    """The minimal autoroute repro: Claude Code sends bare ``thinking={type: adaptive}``
    (no ``output_config``) and the complexity router picks Haiku 4.5, which does not
    support adaptive thinking. Anthropic 400s with "adaptive thinking is not supported on
    this model" unless the flag is dropped, so it must be translated to the legacy extended
    thinking the model does support rather than forwarded raw."""
    result = _transform("claude-haiku-4-5", {"max_tokens": 8192, "thinking": {"type": "adaptive"}})

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    }
    assert "output_config" not in result


def test_adaptive_thinking_only_dropped_for_non_reasoning_model():
    """Bare adaptive thinking on a model with no reasoning support at all is silently
    dropped so the request still succeeds instead of being rejected."""
    result = _transform("claude-3-5-haiku-latest", {"max_tokens": 8192, "thinking": {"type": "adaptive"}})

    assert "thinking" not in result


def test_adaptive_thinking_only_preserved_for_4_6():
    """A 4.6+ model natively supports adaptive thinking, so a bare adaptive flag must not
    be rewritten even without output_config."""
    result = _transform("claude-sonnet-4-6", {"max_tokens": 8192, "thinking": {"type": "adaptive"}})

    assert result["thinking"] == {"type": "adaptive"}


def test_effort_translated_to_legacy_thinking_for_haiku_4_5():
    """Core regression: Claude Code sends adaptive thinking + effort to Haiku 4.5
    (thinking-capable, pre-4.6). Effort must be translated to legacy extended
    thinking rather than forwarded raw (which Anthropic rejects with "This model
    does not support the effort parameter")."""
    result = _transform("claude-haiku-4-5", _claude_code_payload(effort="medium"))

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    }
    assert "output_config" not in result


def test_effort_high_maps_to_high_budget_for_sonnet_4_5():
    result = _transform("claude-sonnet-4-5", _claude_code_payload(effort="high"))

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    }
    assert "output_config" not in result


def test_adaptive_effort_passes_through_untouched_for_4_6():
    """4.6+ natively supports the adaptive interface, so it must not be rewritten."""
    result = _transform("claude-sonnet-4-6", _claude_code_payload(effort="high"))

    assert result["thinking"] == {"type": "adaptive"}
    assert result["output_config"] == {"effort": "high"}


def test_thinking_and_effort_dropped_for_non_reasoning_model():
    """A model with no reasoning support cannot take thinking or effort, so both are
    silently dropped (no drop_params required) so the request still succeeds."""
    result = _transform("claude-3-5-haiku-latest", _claude_code_payload(effort="medium"))

    assert "thinking" not in result
    assert "output_config" not in result


def test_residual_output_config_preserved_after_effort_translation():
    """output_config may carry `format` (structured outputs) alongside effort. Only
    the consumed effort key is removed; the residual is left for provider subclasses
    (bedrock/vertex) to handle, and effort is translated to legacy thinking."""
    result = _transform(
        "claude-haiku-4-5",
        _claude_code_payload(effort="medium", format={"type": "json_schema"}),
    )

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    }
    assert result["output_config"] == {"format": {"type": "json_schema"}}


def test_opus_4_5_keeps_effort_but_drops_adaptive_thinking():
    """Regression: Opus 4.5 advertises supports_output_config (accepts
    output_config.effort) but is NOT adaptive, so thinking:{type:adaptive} is
    rejected by Anthropic. The effort must be kept and only the adaptive thinking
    block dropped, rather than early-returning and forwarding adaptive thinking raw."""
    result = _transform("claude-opus-4-5", _claude_code_payload(effort="medium"))

    assert result["output_config"] == {"effort": "medium"}
    assert "thinking" not in result


def test_opus_4_5_preserves_native_effort_without_adaptive_thinking():
    """A caller sending output_config.effort alone (no adaptive thinking) to Opus 4.5
    must pass through untouched, since the model supports it natively."""
    result = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-opus-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 8192,
            "output_config": {"effort": "high"},
        },
        litellm_params={},
        headers={},
    )

    assert result["output_config"] == {"effort": "high"}
    assert "thinking" not in result


def test_opus_4_5_unsupported_effort_level_translated_to_legacy_thinking():
    """Opus 4.5 accepts output_config.effort but only levels low/medium/high;
    Claude Code defaults to xhigh on newer models, and forwarding that level raw
    would be rejected with "effort='xhigh' is not supported by this model". An
    unsupported level must fall through to the legacy translation (budget-based
    thinking, effort stripped) instead of being preserved."""
    result = _transform("claude-opus-4-5", _claude_code_payload(effort="xhigh", max_tokens=64000))

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
    }
    assert "output_config" not in result


def test_opus_4_5_effort_only_unsupported_level_left_for_provider_normalization():
    """An effort-only request (no adaptive thinking) must pass through untouched even
    when the level exceeds what the model supports: provider subclasses own their
    level normalization (bedrock clamps xhigh to the model's ceiling after this base
    transform runs), so consuming the effort here breaks that contract."""
    result = _transform(
        "claude-opus-4-5",
        {"max_tokens": 4096, "output_config": {"effort": "xhigh"}},
    )

    assert result["output_config"] == {"effort": "xhigh"}
    assert "thinking" not in result


def test_budget_capped_below_max_tokens():
    """Adaptive thinking carries no budget, so the translated legacy budget must be
    capped below max_tokens (Anthropic requires max_tokens > budget_tokens). A
    high-effort budget (4096) with max_tokens=3000 must be capped to 2999."""
    result = _transform("claude-haiku-4-5", _claude_code_payload(effort="high", max_tokens=3000))

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 2999}


def test_thinking_dropped_when_max_tokens_too_small_for_min_budget():
    """When max_tokens can't fit even the minimum thinking budget, thinking is
    silently dropped so the request still succeeds rather than being rejected."""
    result = _transform("claude-haiku-4-5", _claude_code_payload(effort="medium", max_tokens=512))

    assert "thinking" not in result
    assert "output_config" not in result


def test_unrecognized_effort_raises_clean_400():
    """An unrecognized effort value (e.g. a future Anthropic tier) must surface as a
    clean AnthropicError 400, matching _translate_reasoning_effort_to_anthropic,
    rather than leaking litellm's internal BadRequestError."""
    with pytest.raises(AnthropicError) as exc_info:
        _transform("claude-haiku-4-5", _claude_code_payload(effort="turbo"))

    assert exc_info.value.status_code == 400


def test_pinned_temperature_dropped_when_adaptive_downgraded_to_enabled():
    """Regression (#33203): Claude Code's safety classifier sends adaptive thinking +
    temperature=0 to Haiku 4.5. The adaptive interface is downgraded to legacy enabled
    thinking, but Anthropic rejects "temperature may only be set to 1 when thinking is
    enabled". The pinned temperature must be dropped so the request succeeds while the
    downgraded thinking is preserved."""
    params = _claude_code_payload(effort="medium")
    params["temperature"] = 0
    result = _transform("claude-haiku-4-5", params)

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    }
    assert "temperature" not in result


def test_temperature_one_preserved_with_enabled_thinking():
    """temperature=1 is compatible with extended thinking, so it must be kept."""
    params = _claude_code_payload(effort="medium")
    params["temperature"] = 1
    result = _transform("claude-haiku-4-5", params)

    assert result["thinking"]["type"] == "enabled"
    assert result["temperature"] == 1


def test_pinned_temperature_preserved_when_thinking_dropped():
    """When thinking is dropped entirely (non-reasoning model), there is no thinking
    conflict, so a pinned temperature must survive untouched."""
    params = _claude_code_payload(effort="medium")
    params["temperature"] = 0
    result = _transform("claude-3-5-haiku-latest", params)

    assert "thinking" not in result
    assert result["temperature"] == 0


def test_pinned_temperature_preserved_for_adaptive_model():
    """Adaptive models (4.6+) own the thinking/temperature relationship natively, so
    the passthrough must not strip a pinned temperature for them."""
    params = _claude_code_payload(effort="high")
    params["temperature"] = 0
    result = _transform("claude-sonnet-4-6", params)

    assert result["thinking"] == {"type": "adaptive"}
    assert result["temperature"] == 0


def test_pinned_temperature_dropped_for_opus_4_5_effort():
    """Opus 4.5 keeps native output_config.effort (extended thinking), which is equally
    incompatible with a pinned non-1 temperature, so the temperature must be dropped."""
    params = _claude_code_payload(effort="medium")
    params["temperature"] = 0
    result = _transform("claude-opus-4-5", params)

    assert result["output_config"] == {"effort": "medium"}
    assert "temperature" not in result


def test_reasoning_effort_with_pinned_temperature_drops_temperature():
    """The reasoning_effort alias synthesizes legacy enabled thinking on a non-adaptive
    model; a co-pinned non-1 temperature must be dropped to avoid the Anthropic 400."""
    result = _transform(
        "claude-haiku-4-5",
        {"max_tokens": 8192, "reasoning_effort": "low", "temperature": 0},
    )

    assert result["thinking"] == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    }
    assert "temperature" not in result


def test_non_adaptive_request_without_effort_is_untouched():
    """A non-adaptive model receiving a request with no adaptive interface (no
    effort, no adaptive thinking) must pass through untouched."""
    result = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params={},
        headers={},
    )

    assert "thinking" not in result
    assert "output_config" not in result


def test_reasoning_effort_budget_capped_below_max_tokens():
    result = _transform("claude-haiku-4-5", {"max_tokens": 4000, "reasoning_effort": "xhigh"})

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 3999}
    assert result["max_tokens"] == 4000


def test_reasoning_effort_thinking_dropped_when_min_budget_cannot_fit():
    result = _transform("claude-haiku-4-5", {"max_tokens": 1024, "reasoning_effort": "xhigh"})

    assert "thinking" not in result
    assert result["max_tokens"] == 1024


def test_reasoning_effort_budget_capped_for_openai_like_messages_upstream():
    provider = SimpleProviderConfig(
        "meta",
        {
            "base_url": "https://api.meta.ai/v1",
            "api_key_env": "META_API_KEY",
            "supported_endpoints": ["/v1/messages"],
        },
    )

    result = JSONProviderAnthropicMessagesConfig(provider).transform_anthropic_messages_request(
        model="muse-spark-1.2",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={"max_tokens": 4000, "reasoning_effort": "xhigh"},
        litellm_params={},
        headers={},
    )

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 3999}
    assert result["max_tokens"] == 4000


CLEAR_THINKING_EDIT: Final = {"type": "clear_thinking_20251015", "keep": "all"}
CLEAR_TOOL_USES_EDIT: Final = {"type": "clear_tool_uses_20250919"}


@pytest.mark.parametrize(
    ("model", "params", "keeps_thinking"),
    [
        pytest.param("claude-sonnet-4-5", {"reasoning_effort": "none"}, False, id="reasoning-effort-none"),
        pytest.param("claude-haiku-4-5", {"reasoning_effort": "high"}, True, id="reasoning-effort-high"),
        pytest.param(
            "claude-haiku-4-5",
            {"max_tokens": 1024, "reasoning_effort": "high"},
            False,
            id="reasoning-effort-budget-cannot-fit",
        ),
        pytest.param(
            "claude-haiku-4-5",
            {"max_tokens": 1024, "reasoning_effort": "high", "thinking": {"type": "enabled", "budget_tokens": 1000}},
            True,
            id="caller-thinking-kept-when-budget-cannot-fit",
        ),
        pytest.param("claude-opus-4-5", _claude_code_payload(effort="high"), False, id="effort-model-drops-adaptive"),
        pytest.param("claude-sonnet-4-6", _claude_code_payload(effort="high"), True, id="adaptive-model"),
        pytest.param("claude-3-5-haiku-latest", _claude_code_payload(), False, id="non-reasoning-model"),
        pytest.param("claude-haiku-4-5", _claude_code_payload(), True, id="legacy-thinking-model"),
        pytest.param(
            "claude-opus-4-8", {"reasoning_effort": "none"}, False, id="adaptive-model-without-default-thinking"
        ),
    ],
)
def test_clear_thinking_edit_dropped_exactly_when_thinking_is(
    model: str, params: dict[str, object], keeps_thinking: bool
) -> None:
    result: Final = _transform(
        model,
        {
            "max_tokens": 8192,
            **params,
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        GenericLiteLLMParams(drop_params=True),
    )

    assert ("thinking" in result) is keeps_thinking
    expected_edits: Final = [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT] if keeps_thinking else [CLEAR_TOOL_USES_EDIT]
    assert result["context_management"] == {"edits": expected_edits}


@pytest.mark.parametrize(
    ("model", "keeps_edit"),
    [
        pytest.param("claude-fable-5", True, id="always-on"),
        pytest.param("claude-sonnet-5", False, id="default-thinking"),
        pytest.param("claude-opus-5", False, id="default-thinking-opus"),
        pytest.param("claude-haiku-5-5", False, id="default-thinking-haiku"),
        pytest.param("claude-sonnet-5-1", False, id="unmapped-claude-5-minor"),
        pytest.param("claude-opus-5-2-20270101", False, id="unmapped-dated-claude-5-minor"),
    ],
)
def test_reasoning_effort_none_keeps_clear_thinking_edit_exactly_when_the_model_still_thinks(
    model: str, keeps_edit: bool
) -> None:
    result: Final = _transform(
        model,
        {"max_tokens": 8192, "reasoning_effort": "none", "context_management": {"edits": [CLEAR_THINKING_EDIT]}},
        GenericLiteLLMParams(drop_params=True),
    )

    assert (result.get("thinking") == {"type": "disabled"}) is not keeps_edit
    assert result.get("context_management") == ({"edits": [CLEAR_THINKING_EDIT]} if keeps_edit else None)


@pytest.mark.parametrize(
    ("global_drop_params", "litellm_params"),
    [
        pytest.param(False, GenericLiteLLMParams(drop_params=True), id="request-drop-params"),
        pytest.param(True, GenericLiteLLMParams(), id="global-drop-params"),
    ],
)
@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"reasoning_effort": "none"}, id="reasoning-effort-none"),
        pytest.param({"thinking": {"type": "disabled"}}, id="disabled-thinking"),
    ],
)
def test_between_tools_thinking_drops_clear_thinking_edit_with_drop_params(
    params: dict[str, object],
    global_drop_params: bool,
    litellm_params: GenericLiteLLMParams,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    result: Final = _transform(
        "claude-sonnet-5-5",
        {"max_tokens": 8192, **params, "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}},
        litellm_params,
    )

    assert result["thinking"] == {"type": "between_tools"}
    assert result["context_management"] == {"edits": [CLEAR_TOOL_USES_EDIT]}


@pytest.mark.parametrize(
    ("model", "params"),
    [
        pytest.param("claude-sonnet-4-5", {"reasoning_effort": "none"}, id="reasoning-effort-none"),
        pytest.param("claude-sonnet-5", {"reasoning_effort": "none"}, id="reasoning-effort-none-disables-thinking"),
        pytest.param("claude-sonnet-5-5", {"reasoning_effort": "none"}, id="reasoning-effort-none-to-between-tools"),
        pytest.param("claude-sonnet-5-5", {"thinking": {"type": "disabled"}}, id="disabled-thinking-to-between-tools"),
        pytest.param("claude-haiku-4-5", {"thinking": {"type": "disabled"}}, id="disabled-thinking"),
    ],
)
def test_client_turning_thinking_off_keeps_clear_thinking_edit_without_drop_params(
    model: str, params: dict[str, object]
) -> None:
    result: Final = _transform(
        model,
        {"max_tokens": 8192, **params, "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}},
    )

    assert result["context_management"] == {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("claude-haiku-4-5", id="optional-thinking"),
        pytest.param("claude-sonnet-5", id="default-thinking"),
    ],
)
def test_client_disabled_thinking_drops_clear_thinking_edit_with_drop_params(model: str) -> None:
    result: Final = _transform(
        model,
        {
            "max_tokens": 8192,
            "thinking": {"type": "disabled"},
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        GenericLiteLLMParams(drop_params=True),
    )

    assert result["thinking"] == {"type": "disabled"}
    assert result["context_management"] == {"edits": [CLEAR_TOOL_USES_EDIT]}


@pytest.mark.parametrize(
    ("model", "thinking_params", "suggests_the_flag"),
    [
        pytest.param(
            "claude-sonnet-4-6",
            {"thinking": {"type": "adaptive"}, "reasoning_effort": "none"},
            False,
            id="effort-none-turns-thinking-off",
        ),
        pytest.param(
            "claude-3-5-haiku-latest",
            {"thinking": {"type": "adaptive"}},
            True,
            id="litellm-drops-unsupported-thinking",
        ),
    ],
)
def test_clear_thinking_removal_warning_suggests_thinking_on_by_default_only_without_an_effort(
    model: str,
    thinking_params: dict[str, object],
    suggests_the_flag: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = _transform(
            model,
            {
                "max_tokens": 8192,
                **thinking_params,
                "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
            },
        )

    removals: Final = tuple(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("litellm removed the clear_thinking")
    )
    assert result["context_management"] == {"edits": [CLEAR_TOOL_USES_EDIT]}
    assert len(removals) == 1, removals
    assert ("thinking_on_by_default" in removals[0]) is suggests_the_flag


def test_effort_turning_disabled_thinking_back_on_keeps_clear_thinking_edit_with_drop_params() -> None:
    result: Final = _transform(
        "claude-haiku-4-5",
        {
            "max_tokens": 8192,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        GenericLiteLLMParams(drop_params=True),
    )

    assert result["thinking"]["type"] == "enabled"
    assert result["context_management"] == {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("claude-sonnet-4-5", id="optional-thinking"),
        pytest.param("claude-sonnet-5", id="default-thinking"),
        pytest.param("claude-sonnet-5-5", id="between-tools"),
    ],
)
def test_reasoning_effort_none_overriding_requested_thinking_drops_clear_thinking_edit_without_drop_params(
    model: str,
) -> None:
    result: Final = _transform(
        model,
        {
            **_claude_code_payload(effort="high"),
            "reasoning_effort": "none",
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
    )

    assert result["context_management"] == {"edits": [CLEAR_TOOL_USES_EDIT]}
