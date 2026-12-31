import copy
import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.azure_ai.anthropic.transformation import AzureAnthropicConfig
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import AmazonAnthropicClaudeConfig
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig

TOOLS: Final = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]
THINKING_MODES: Final = [
    pytest.param({"reasoning_effort": "low"}, {"type": "enabled", "budget_tokens": 1024}, id="reasoning-effort"),
    pytest.param(
        {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        {"type": "enabled", "budget_tokens": 2048},
        id="explicit-thinking",
    ),
]
PROVIDERS: Final = [
    pytest.param(AnthropicConfig, "claude-sonnet-4-5", id="anthropic"),
    pytest.param(AmazonAnthropicClaudeConfig, "anthropic.claude-sonnet-4-5-20250929-v1:0", id="bedrock-invoke"),
    pytest.param(VertexAIAnthropicConfig, "claude-sonnet-4-5@20250929", id="vertex"),
    pytest.param(AzureAnthropicConfig, "claude-sonnet-4-5", id="azure"),
]
INCOMPATIBLE: Final = [
    pytest.param({"temperature": 0.2}, {"temperature": 0.2}, {}, "temperature", id="temperature"),
    pytest.param({"top_p": 0.5}, {"top_p": 0.5}, {}, "top_p", id="top-p"),
    pytest.param({"top_k": 5}, {"top_k": 5}, {}, "top_k", id="top-k"),
    pytest.param(
        {"tools": TOOLS, "tool_choice": "required"},
        {"tool_choice": {"type": "any"}},
        {"tool_choice": {"type": "auto"}},
        "tool_choice",
        id="required",
    ),
    pytest.param(
        {
            "tools": TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "parallel_tool_calls": False,
        },
        {"tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": True}},
        {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
        "tool_choice",
        id="named-tool",
    ),
]


@pytest.fixture(autouse=True)
def _disable_global_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)


def _request(
    params: Mapping[str, object],
    drop_params: bool = False,
    config_type: type[AnthropicConfig] = AnthropicConfig,
    model: str = "claude-sonnet-4-5",
    base_model: str | None = None,
) -> dict[str, object]:
    config: Final = config_type()
    request: Final = copy.deepcopy({"max_tokens": 4096, **params})
    top_k: Final = request.pop("top_k", None)
    mapped: Final = config.map_openai_params(request, {}, model, drop_params)
    if top_k is not None:
        mapped["top_k"] = top_k
    body: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        optional_params=mapped,
        litellm_params={"drop_params": drop_params, **({"base_model": base_model} if base_model else {})},
        headers={},
    )
    return {
        key: value for key, value in body.items() if key in ("thinking", "temperature", "top_p", "top_k", "tool_choice")
    }


@pytest.mark.parametrize(("config_type", "model"), PROVIDERS)
@pytest.mark.parametrize(("thinking", "sent_thinking"), THINKING_MODES)
@pytest.mark.parametrize(("params", "original", "adjusted", "name"), INCOMPATIBLE)
def test_drop_params_removes_or_adjusts_settings_incompatible_with_thinking(
    config_type: type[AnthropicConfig],
    model: str,
    thinking: Mapping[str, object],
    sent_thinking: Mapping[str, object],
    params: Mapping[str, object],
    original: Mapping[str, object],
    adjusted: Mapping[str, object],
    name: str,
) -> None:
    assert _request({**thinking, **params}, True, config_type, model) == {"thinking": sent_thinking, **adjusted}


@pytest.mark.parametrize(("config_type", "model"), PROVIDERS)
@pytest.mark.parametrize(("thinking", "sent_thinking"), THINKING_MODES)
@pytest.mark.parametrize(("params", "original", "adjusted", "name"), INCOMPATIBLE)
def test_incompatible_thinking_settings_raise_without_drop_params(
    config_type: type[AnthropicConfig],
    model: str,
    thinking: Mapping[str, object],
    sent_thinking: Mapping[str, object],
    params: Mapping[str, object],
    original: Mapping[str, object],
    adjusted: Mapping[str, object],
    name: str,
) -> None:
    with pytest.raises(UnsupportedParamsError, match=rf"{name}=.*when thinking is enabled") as error:
        _request({**thinking, **params}, False, config_type, model)
    assert error.value.status_code == 400


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "params",
    [
        {"temperature": 1},
        {"top_p": 0.95},
        {"top_p": 1},
        {"tools": TOOLS, "tool_choice": "auto"},
        {"tools": TOOLS, "tool_choice": "none"},
    ],
)
def test_compatible_settings_are_preserved_with_thinking(params: Mapping[str, object], drop_params: bool) -> None:
    expected: Final = {"tool_choice": {"type": params["tool_choice"]}} if "tool_choice" in params else dict(params)
    assert _request({"reasoning_effort": "low", **params}, drop_params) == {
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        **expected,
    }


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    ("model", "thinking"),
    [
        ("claude-sonnet-4-5", {}),
        ("claude-sonnet-4-5", {"thinking": {"type": "disabled"}}),
        ("deepseek-chat", {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
    ],
)
@pytest.mark.parametrize(("params", "original", "adjusted", "name"), INCOMPATIBLE)
def test_settings_are_unchanged_outside_claude_thinking(
    model: str,
    thinking: Mapping[str, object],
    drop_params: bool,
    params: Mapping[str, object],
    original: Mapping[str, object],
    adjusted: Mapping[str, object],
    name: str,
) -> None:
    assert _request({**thinking, **params}, drop_params, model=model) == {**thinking, **original}


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"temperature": 0}, {}),
        ({"top_p": 0.94}, {}),
        ({"top_k": 0}, {}),
        ({"tools": TOOLS, "tool_choice": "required"}, {"tool_choice": {"type": "any"}}),
    ],
)
def test_adaptive_thinking_drops_sampling_settings_but_keeps_forced_tools(
    params: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    result: Final = _request({"thinking": {"type": "adaptive"}, **params}, True, model="claude-sonnet-4-6")
    assert result == {"thinking": {"type": "adaptive"}, **expected}


def test_custom_alias_uses_claude_base_model() -> None:
    result: Final = _request(
        {"thinking": {"type": "enabled", "budget_tokens": 2048}, "temperature": 0.2},
        True,
        model="my-deployment",
        base_model="anthropic/claude-sonnet-4-5",
    )
    assert result == {"thinking": {"type": "enabled", "budget_tokens": 2048}}


@pytest.mark.parametrize("global_drop_params", [False, True])
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"temperature": 0.2}, {}),
        ({"top_p": 0.5}, {}),
        ({"top_k": 5}, {}),
        ({"tools": TOOLS, "tool_choice": "required"}, {"tool_choice": {"type": "auto"}}),
        ({"extra_body": {"temperature": 0.2, "top_p": 0.5, "top_k": 5}}, {}),
    ],
)
def test_completion_drops_settings_incompatible_with_thinking(
    global_drop_params: bool,
    params: Mapping[str, object],
    expected: Mapping[str, object],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_thinking",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    litellm.completion(
        model="anthropic/claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        api_key="test-key",
        max_tokens=4096,
        reasoning_effort="low",
        drop_params=not global_drop_params,
        **copy.deepcopy(dict(params)),
    )
    sent: Final = json.loads(route.calls.last.request.content)
    assert {
        key: value for key, value in sent.items() if key in ("thinking", "temperature", "top_p", "top_k", "tool_choice")
    } == {"thinking": {"type": "enabled", "budget_tokens": 1024}, **expected}
