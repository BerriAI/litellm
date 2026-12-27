import copy
import json
from typing import Final
from unittest.mock import patch

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.llms.vercel_ai_gateway.chat.transformation import (
    VercelAIGatewayConfig,
)
from litellm.llms.vercel_ai_gateway.common_utils import VercelAIGatewayException


def test_vercel_ai_gateway_extra_body_transformation():
    """Test that providerOptions is correctly moved to extra_body"""
    transformed_request = VercelAIGatewayConfig().transform_request(
        model="vercel_ai_gateway/openai/gpt-4o",
        messages=[{"role": "user", "content": "Hello, world!"}],
        optional_params={
            "extra_body": {
                "providerOptions": {"gateway": {"order": ["azure", "openai"]}}
            }
        },
        litellm_params={},
        headers={},
    )

    assert transformed_request["extra_body"]["providerOptions"]["gateway"]["order"] == [
        "azure",
        "openai",
    ]
    assert transformed_request["messages"] == [
        {"role": "user", "content": "Hello, world!"}
    ]


def test_vercel_ai_gateway_provider_options_mapping():
    """Test that providerOptions from non_default_params is moved to extra_body"""
    config = VercelAIGatewayConfig()

    non_default_params = {
        "providerOptions": {"gateway": {"order": ["azure", "openai"]}}
    }
    optional_params = {}
    model = "vercel_ai_gateway/openai/gpt-4o"

    result = config.map_openai_params(
        non_default_params, optional_params, model, drop_params=False
    )

    assert result["extra_body"]["providerOptions"]["gateway"]["order"] == [
        "azure",
        "openai",
    ]
    assert "providerOptions" not in result


def test_vercel_ai_gateway_get_supported_openai_params():
    """Test that extra_body is included in supported params"""
    config = VercelAIGatewayConfig()
    supported_params = config.get_supported_openai_params(
        "vercel_ai_gateway/openai/gpt-4o"
    )

    assert "extra_body" in supported_params
    assert "temperature" in supported_params
    assert "max_tokens" in supported_params
    assert "stream" in supported_params


def test_vercel_ai_gateway_get_openai_compatible_provider_info():
    """Test provider info retrieval with environment variables"""
    config = VercelAIGatewayConfig()

    with patch.dict(
        "os.environ",
        {
            "VERCEL_AI_GATEWAY_API_BASE": "https://env.vercel.sh/v1",
            "VERCEL_AI_GATEWAY_API_KEY": "env_api_key",
        },
    ):
        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == "https://env.vercel.sh/v1"
        assert api_key == "env_api_key"


def test_vercel_ai_gateway_error_class():
    """Test error class creation"""
    config = VercelAIGatewayConfig()

    error_message = "Test error"
    status_code = 400
    headers = {"Content-Type": "application/json"}

    error_class = config.get_error_class(error_message, status_code, headers)

    assert isinstance(error_class, VercelAIGatewayException)
    assert error_class.message == error_message
    assert error_class.status_code == status_code
    assert error_class.headers == headers


def test_vercel_ai_gateway_exception_inheritance():
    """Test that VercelAIGatewayException inherits from BaseLLMException"""
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    exception = VercelAIGatewayException(message="test", status_code=500, headers={})

    assert isinstance(exception, BaseLLMException)


_EXPLICIT_BREAKPOINT: Final = {"mode": "explicit"}
_EPHEMERAL: Final = {"type": "ephemeral"}
_CLAUDE: Final = "anthropic/claude-sonnet-4-5"


def _vercel_body(
    messages: list[dict[str, object]],
    *,
    model: str = _CLAUDE,
    drop_params: bool = False,
    tools: list[dict[str, object]] | None = None,
    base_model: str | None = None,
) -> dict[str, object]:
    return VercelAIGatewayConfig().transform_request(
        model=model,
        messages=messages,
        optional_params={"tools": tools} if tools is not None else {},
        litellm_params={
            "drop_params": drop_params,
            "custom_llm_provider": "vercel_ai_gateway",
            "base_model": base_model,
        },
        headers={},
    )


def _marked_text(text: str, marker: object = _EXPLICIT_BREAKPOINT) -> dict[str, object]:
    return {"type": "text", "text": text, "prompt_cache_breakpoint": marker}


@pytest.mark.parametrize(
    ("model", "base_model"),
    [(_CLAUDE, None), ("team-default", "anthropic/claude-sonnet-4-5")],
    ids=["claude_in_the_model_name", "claude_named_only_by_base_model"],
)
def test_vercel_claude_sends_prompt_cache_breakpoint_as_cache_control_on_the_marked_part(
    model: str, base_model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {"role": "system", "content": [_marked_text("You are terse.")]},
        {"role": "user", "content": [_marked_text("Hello"), {"type": "text", "text": "Bye"}]},
        {"role": "assistant", "content": [_marked_text("Hi.")]},
        {"role": "user", "content": "Go on.", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
    ]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = _vercel_body(messages, model=model, base_model=base_model)

    assert body["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello", "cache_control": _EPHEMERAL},
                {"type": "text", "text": "Bye"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Hi."}]},
        {"role": "user", "content": "Go on."},
    ]
    assert messages == messages_before


def test_vercel_claude_keeps_the_client_cache_control_on_parts_messages_and_tools() -> None:
    messages: Final = [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": "Hello", "cache_control": _EPHEMERAL},
    ]
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
            "cache_control": _EPHEMERAL,
        }
    ]

    body: Final = _vercel_body(copy.deepcopy(messages), tools=copy.deepcopy(tools))

    assert body["messages"] == messages
    assert body["tools"] == tools


@pytest.mark.parametrize("marker", [{"mode": "explicit", "ttl": "30m"}, {"mode": "explicit", "ttl": "12h"}])
def test_vercel_claude_prompt_cache_breakpoint_ttl_needs_drop_params(
    marker: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [{"role": "user", "content": [_marked_text("Hello", marker)]}]

    with pytest.raises(litellm.UnsupportedParamsError, match="drop_params") as error:
        _vercel_body(copy.deepcopy(messages))
    assert error.value.status_code == 400

    body: Final = _vercel_body(messages, drop_params=True)
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hello", "cache_control": _EPHEMERAL}]}
    ]


def test_vercel_claude_counts_a_client_tool_cache_control_toward_the_breakpoint_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [{"role": "user", "content": [_marked_text(f"part {index}") for index in range(4)]}]
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
            "cache_control": _EPHEMERAL,
        }
    ]

    with pytest.raises(litellm.UnsupportedParamsError, match="this request has 5") as error:
        _vercel_body(copy.deepcopy(messages), tools=copy.deepcopy(tools))
    assert error.value.status_code == 400

    body: Final = _vercel_body(messages, drop_params=True, tools=tools)
    assert [part.get("cache_control") for part in body["messages"][0]["content"]] == [
        _EPHEMERAL,
        _EPHEMERAL,
        None,
        _EPHEMERAL,
    ]
    assert body["tools"] == tools


@pytest.mark.parametrize("drop_params", [False, True])
def test_vercel_non_claude_model_keeps_its_cache_mark_handling(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    marked_part: Final = _marked_text("Hello")

    body: Final = _vercel_body(
        [
            {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
            {"role": "user", "content": [marked_part, {"type": "text", "text": "Bye"}]},
        ],
        model="openai/gpt-4o",
        drop_params=drop_params,
    )

    assert body["messages"][0] == {"role": "system", "content": [{"type": "text", "text": "You are terse."}]}
    assert body["messages"][1]["content"][0] == ({"type": "text", "text": "Hello"} if drop_params else marked_part)


def test_completion_lets_a_message_injection_point_replace_client_prompt_cache_breakpoints_on_vercel_claude(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://vercel.example.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": _CLAUDE,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    litellm.completion(
        model=f"vercel_ai_gateway/{_CLAUDE}",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
            {"role": "user", "content": [_marked_text("Hello")]},
        ],
        api_base="https://vercel.example.test/v1",
        api_key="fake-vercel-api-key",
        num_retries=0,
        cache_control_injection_points=[{"location": "message", "role": "system"}],
    )

    assert json.loads(upstream.calls[0].request.read())["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
    ]
