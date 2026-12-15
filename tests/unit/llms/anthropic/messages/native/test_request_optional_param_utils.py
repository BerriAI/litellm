"""
Regression tests for the /v1/messages request-parse fast paths:

- get_requested_anthropic_messages_optional_param must still filter to the
  valid AnthropicMessagesRequestOptionalParams keys and drop None values,
  while resolving the (static) type hints only once per process.
"""

from typing import Final

import pytest

import litellm
from litellm.llms.anthropic.messages.native.utils import (
    AnthropicMessagesRequestUtils,
    anthropic_messages_optional_param_keys,
)


def test_optional_param_filtering_unchanged():
    params = {
        "temperature": 0.5,
        "top_p": None,  # None dropped
        "tools": [{"name": "x"}],
        "not_a_real_param": "drop me",  # invalid key dropped
        "stream": True,
    }
    result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(params)
    assert result == {"temperature": 0.5, "tools": [{"name": "x"}], "stream": True}
    assert "top_p" not in result
    assert "not_a_real_param" not in result


def test_valid_keys_are_memoized():
    anthropic_messages_optional_param_keys.cache_clear()
    first = anthropic_messages_optional_param_keys()
    for _ in range(50):
        AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param({"temperature": 0.1})
    info = anthropic_messages_optional_param_keys.cache_info()
    # Resolved exactly once despite many calls.
    assert info.misses == 1
    assert info.hits >= 50
    # Stable identity (frozenset) returned each call.
    assert anthropic_messages_optional_param_keys() is first
    assert isinstance(first, frozenset)
    assert "temperature" in first and "tools" in first


def test_empty_params():
    assert AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param({}) == {}


def test_drop_params_strips_speed_for_unsupported_model():
    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params={"speed": "fast", "temperature": 0.5},
            model="claude-sonnet-4-6",
        )
    finally:
        litellm.drop_params = original

    assert result == {"temperature": 0.5}
    assert "speed" not in result


def test_drop_params_keeps_speed_for_supporting_model():
    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params={"speed": "fast"},
            model="claude-opus-4-6",
        )
    finally:
        litellm.drop_params = original

    assert result == {"speed": "fast"}


def test_drop_params_strips_sampling_params_for_unsupported_model(monkeypatch):
    # claude-opus-4-7 has supports_sampling_params: false in the model map; the
    # API 400s on these rather than ignoring them.
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={"temperature": 0.3, "top_p": 0.9, "top_k": 40, "stream": True},
        model="claude-opus-4-7",
        drop_params=True,
    )

    assert result == {"stream": True}


def test_drop_params_strips_sampling_params_for_provider_prefixed_model(monkeypatch):
    # Vertex-routed ids must resolve the same capability flag.
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={"temperature": 0.3, "top_p": 0.9, "top_k": 40},
        model="vertex_ai/claude-opus-4-7",
        drop_params=True,
    )

    assert result == {}


@pytest.mark.parametrize("sampling", [{"temperature": 0.3, "top_k": 40}, {"top_p": 0.9, "top_k": 40}])
def test_sampling_params_kept_for_supporting_model(monkeypatch: pytest.MonkeyPatch, sampling: dict[str, float]) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params=dict(sampling),
        model="claude-sonnet-4-6",
        drop_params=True,
    )

    assert result == sampling


def test_temperature_1_kept_for_unsupported_model(monkeypatch):
    # temperature=1 is the one value these models still accept.
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={"temperature": 1},
        model="claude-opus-4-7",
        drop_params=True,
    )

    assert result == {"temperature": 1}


@pytest.mark.parametrize(
    ("model", "params", "refused"),
    [
        ("claude-opus-4-7", {"temperature": 0.3}, "does not support temperature"),
        ("claude-sonnet-4-6", {"speed": "fast"}, "does not support speed"),
    ],
)
def test_unsupported_param_raises_clean_400_naming_both_drop_params_settings(monkeypatch, model, params, refused):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError, match=refused) as raised:
        AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params=params,
            model=model,
            drop_params=False,
        )

    assert str(raised.value.message).endswith(
        "set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` in the proxy config."
    )


def test_the_thread_field_survives_optional_param_filtering():
    thread: Final = {"type": "continue", "previous_message_id": "msg_01previous"}
    result: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        {"max_tokens": 64, "thread": thread}
    )
    assert result == {"max_tokens": 64, "thread": thread}


@pytest.mark.parametrize(
    ("model", "param", "value"),
    [
        ("claude-opus-4-8", "temperature", 0.3),
        ("claude-opus-4-8", "top_p", 0.9),
        ("claude-opus-4-8", "top_k", 5),
        ("claude-sonnet-4-6", "speed", "fast"),
    ],
)
def test_deployment_listed_param_is_dropped_before_the_unsupported_param_gate(monkeypatch, model, param, value):
    monkeypatch.setattr(litellm, "drop_params", False)
    result: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={param: value, "stream": True},
        model=model,
        drop_params=False,
        additional_drop_params=(param,),
    )

    assert result == {"stream": True}


CLEAR_THINKING_EDIT: Final = {"type": "clear_thinking_20251015"}
CLEAR_TOOL_USES_EDIT: Final = {"type": "clear_tool_uses_20250919"}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "thinking", "kept_edits"),
    [
        pytest.param(
            "claude-sonnet-4-5",
            {"type": "enabled", "budget_tokens": 1024},
            [CLEAR_TOOL_USES_EDIT],
            id="dropped-thinking-takes-the-edit",
        ),
        pytest.param(
            "claude-sonnet-5-5",
            {"type": "adaptive"},
            [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT],
            id="model-thinking-by-default-keeps-the-edit",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            None,
            [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT],
            id="no-thinking-sent-keeps-the-edit",
        ),
    ],
)
def test_deployment_dropped_thinking_drops_the_clear_thinking_edit(
    model: str, thinking: dict[str, object] | None, kept_edits: list[dict[str, str]]
):
    result: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={"thinking": thinking, "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}},
        model=model,
        custom_llm_provider="anthropic",
        additional_drop_params=("thinking",),
    )

    assert result == {"context_management": {"edits": kept_edits}}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "effort", "kept_edits"),
    [
        pytest.param(
            "claude-sonnet-4-5",
            {"output_config": {"effort": "high"}},
            [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT],
            id="effort-mapped-to-thinking-keeps-the-edit",
        ),
        pytest.param(
            "claude-sonnet-4-5",
            {"reasoning_effort": "high"},
            [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT],
            id="reasoning-effort-keeps-the-edit",
        ),
        pytest.param(
            "claude-opus-4-5",
            {"output_config": {"effort": "high"}},
            [CLEAR_TOOL_USES_EDIT],
            id="native-effort-takes-the-edit",
        ),
        pytest.param(
            "claude-sonnet-4-6",
            {"output_config": {"effort": "high"}},
            [CLEAR_TOOL_USES_EDIT],
            id="adaptive-model-effort-takes-the-edit",
        ),
    ],
)
def test_deployment_dropped_thinking_leaves_the_edit_to_the_effort_translation(
    model: str, effort: dict[str, object], kept_edits: list[dict[str, str]]
):
    result: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={
            "thinking": {"type": "adaptive"},
            **effort,
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        model=model,
        custom_llm_provider="anthropic",
        additional_drop_params=("thinking",),
    )

    assert result == {**effort, "context_management": {"edits": kept_edits}}


def test_param_missing_from_the_drop_list_still_raises_the_unsupported_param_400(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="does not support top_p") as raised:
        AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params={"top_k": 5, "top_p": 0.9},
            model="claude-opus-4-8",
            drop_params=False,
            additional_drop_params=("top_k", "top_p.nested"),
        )

    assert raised.value.status_code == 400


@pytest.mark.parametrize(
    ("params", "drop_params", "sent"),
    [
        ({"temperature": 0.1, "top_p": 1}, True, {"temperature": 0.1}),
        ({"temperature": 1, "top_p": 0.5}, True, {"top_p": 0.5}),
        (
            {"temperature": 0.1, "top_p": 1, "thinking": {"type": "enabled", "budget_tokens": 1024}},
            True,
            {"top_p": 1},
        ),
        ({"temperature": 0.1, "top_p": 1}, False, {"temperature": 0.1, "top_p": 1}),
    ],
)
def test_messages_send_one_of_temperature_and_top_p_only_with_drop_params_when_the_model_rejects_the_pair(
    monkeypatch: pytest.MonkeyPatch, params: dict[str, object], drop_params: bool, sent: dict[str, float]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "claude-pair-9", {"supports_temperature_with_top_p": False})

    result: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
        params={**params, "max_tokens": 4096},
        model="claude-pair-9",
        drop_params=drop_params,
        custom_llm_provider="anthropic",
    )

    assert {name: result[name] for name in ("temperature", "top_p") if name in result} == sent
