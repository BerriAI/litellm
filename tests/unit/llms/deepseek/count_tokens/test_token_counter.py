import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from pydantic import JsonValue

import litellm
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import ENCRYPTED_REASONING_SIGNATURE_PREFIX
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.deepseek.count_tokens.token_counter import DEEPSEEK_COUNT_TIMEOUT_SECONDS, DeepSeekTokenCounter
from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import TokenCountMessagesFormat, TokenCountResponse

_DEFAULT_COUNT_ROUTE: Final = "https://api.deepseek.com/anthropic/v1/messages/count_tokens"
_WEATHER_IN_SF: Final[list[dict[str, JsonValue]]] = [{"role": "user", "content": "Weather in SF?"}]
_GET_WEATHER: Final[dict[str, JsonValue]] = {
    "name": "get_weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_GET_WEATHER_FUNCTION: Final[dict[str, JsonValue]] = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": _GET_WEATHER["input_schema"]},
}
_SPAWN_AGENT_NAMESPACE: Final[dict[str, JsonValue]] = {
    "type": "namespace",
    "name": "multi_agent_v1",
    "tools": [{"type": "function", "name": "spawn_agent", "parameters": {"type": "object", "properties": {}}}],
}


@pytest.fixture(autouse=True)
def _deepseek_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEEPSEEK_API_BASE", "DEEPSEEK_ANTHROPIC_API_BASE", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


async def _count(
    reply: httpx.Response | Exception,
    count_route: str = _DEFAULT_COUNT_ROUTE,
    litellm_params: Mapping[str, JsonValue] = MappingProxyType({"api_key": "sk-deepseek-test"}),
    messages_format: TokenCountMessagesFormat = "anthropic",
    tools: list[dict[str, JsonValue]] | None = None,
    chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
    count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    messages: list[dict[str, JsonValue]] = _WEATHER_IN_SF,
    model_to_use: str = "deepseek-v4-pro",
) -> tuple[TokenCountResponse | None, respx.Route]:
    with respx.mock:
        route: Final = respx.post(count_route).mock(
            return_value=reply if isinstance(reply, httpx.Response) else None,
            side_effect=None if isinstance(reply, httpx.Response) else reply,
        )
        result: Final = await DeepSeekTokenCounter().count_tokens(
            model_to_use=model_to_use,
            messages=messages,
            contents=None,
            deployment={"litellm_params": dict(litellm_params)},
            request_model="deepseek-pro",
            tools=tools,
            messages_format=messages_format,
            chat_params=chat_params,
            count_options=count_options,
        )
    return result, route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base",
    (
        None,
        "https://api.deepseek.com",
        "https://api.deepseek.com/beta",
        "https://api.deepseek.com/anthropic/v1/messages",
    ),
)
async def test_count_posts_under_the_base_messages_inference_posts_to(api_base: str | None) -> None:
    messages_url: Final = DeepSeekAnthropicMessagesConfig().get_complete_url(
        api_base=api_base, api_key=None, model="deepseek-v4-pro", optional_params={}, litellm_params={}
    )

    result, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}),
        count_route=f"{messages_url}/count_tokens",
        litellm_params={"api_key": "sk-deepseek-test", **({} if api_base is None else {"api_base": api_base})},
    )

    assert route.calls.last.request.headers["x-api-key"] == "sk-deepseek-test"
    assert result is not None
    assert (result.total_tokens, result.error) == (91, False)


@pytest.mark.asyncio
async def test_count_without_a_key_sends_no_api_key_header() -> None:
    _, route = await _count(httpx.Response(200, json={"input_tokens": 91}), litellm_params={})

    assert "x-api-key" not in route.calls.last.request.headers


@pytest.mark.asyncio
async def test_count_waits_no_longer_than_the_deployment_timeout() -> None:
    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}),
        litellm_params={"api_key": "sk-deepseek-test", "timeout": 7},
    )

    assert route.calls.last.request.extensions["timeout"] == {"connect": 7, "read": 7, "write": 7, "pool": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment_timeout", ({}, {"timeout": 600}))
async def test_count_waits_no_longer_than_the_count_cap_when_the_deployment_allows_longer(
    deployment_timeout: Mapping[str, JsonValue],
) -> None:
    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}),
        litellm_params={"api_key": "sk-deepseek-test", **deployment_timeout},
    )

    assert set(route.calls.last.request.extensions["timeout"].values()) == {DEEPSEEK_COUNT_TIMEOUT_SECONDS}


@pytest.mark.asyncio
@pytest.mark.parametrize("messages_format", ("anthropic", "openai"))
async def test_count_sends_tools_without_the_custom_type_deepseek_refuses(
    messages_format: TokenCountMessagesFormat,
) -> None:
    tool: Final[dict[str, JsonValue]] = (
        {**_GET_WEATHER, "type": "custom"}
        if messages_format == "anthropic"
        else {
            "type": "function",
            "function": {"name": "get_weather", "parameters": _GET_WEATHER["input_schema"]},
        }
    )

    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}), messages_format=messages_format, tools=[tool]
    )

    assert json.loads(route.calls.last.request.content)["tools"] == [_GET_WEATHER]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "chat_params", "expected_tool_fields"),
    (
        ([_GET_WEATHER_FUNCTION, _SPAWN_AGENT_NAMESPACE], {}, {"tools": [_GET_WEATHER]}),
        ([_SPAWN_AGENT_NAMESPACE], {"tool_choice": "required"}, {}),
    ),
)
async def test_chat_count_leaves_out_the_tools_deepseek_chat_inference_drops(
    tools: list[dict[str, JsonValue]],
    chat_params: Mapping[str, JsonValue],
    expected_tool_fields: Mapping[str, JsonValue],
) -> None:
    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}), messages_format="openai", tools=tools, chat_params=chat_params
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert {name: sent[name] for name in ("tools", "tool_choice") if name in sent} == expected_tool_fields


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chat_params", "expected_options"),
    (
        ({}, {}),
        ({"reasoning_effort": "none"}, {"thinking": {"type": "disabled"}}),
        ({"reasoning_effort": "max"}, {"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}}),
        ({"reasoning_effort": "unlisted"}, {"thinking": {"type": "enabled"}}),
        ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, {"thinking": {"type": "enabled"}}),
    ),
)
async def test_chat_count_maps_thinking_and_effort_the_way_deepseek_chat_inference_does(
    chat_params: Mapping[str, JsonValue], expected_options: Mapping[str, JsonValue]
) -> None:
    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}), messages_format="openai", chat_params=chat_params
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert {name: sent[name] for name in ("thinking", "output_config") if name in sent} == expected_options


@pytest.mark.asyncio
async def test_messages_count_sends_the_thinking_messages_inference_sends() -> None:
    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}),
        count_options={"thinking": {"type": "disabled"}, "tool_choice": {"type": "any"}},
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent["thinking"], sent["tool_choice"]) == ({"type": "disabled"}, {"type": "any"})


@pytest.mark.asyncio
async def test_count_sends_a_history_that_echoes_a_fallback_block_as_the_history_without_it() -> None:
    fallback: Final[dict[str, JsonValue]] = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-haiku-5-5"},
    }
    hello: Final[dict[str, JsonValue]] = {"type": "text", "text": "Hello"}
    there: Final[dict[str, JsonValue]] = {"type": "text", "text": "there"}

    _, plain_route = await _count(
        httpx.Response(200, json={"input_tokens": 39}),
        messages=[*_WEATHER_IN_SF, {"role": "assistant", "content": [hello, there]}],
    )
    _, echoed_route = await _count(
        httpx.Response(200, json={"input_tokens": 39}),
        messages=[*_WEATHER_IN_SF, {"role": "assistant", "content": [hello, fallback, there]}],
    )

    assert json.loads(echoed_route.calls.last.request.content)["messages"] == json.loads(
        plain_route.calls.last.request.content
    )["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize("messages_format", ("anthropic", "openai"))
async def test_count_sends_the_text_a_fallback_block_carries_as_a_text_block(
    messages_format: TokenCountMessagesFormat,
) -> None:
    hello: Final[dict[str, JsonValue]] = {"type": "text", "text": "Hello"}
    carrying: Final[dict[str, JsonValue]] = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-haiku-5-5"},
        "text": "PINEAPPLE",
    }

    _, as_text_route = await _count(
        httpx.Response(200, json={"input_tokens": 41}),
        messages_format=messages_format,
        messages=[*_WEATHER_IN_SF, {"role": "assistant", "content": [hello, {"type": "text", "text": "PINEAPPLE"}]}],
    )
    _, carried_route = await _count(
        httpx.Response(200, json={"input_tokens": 41}),
        messages_format=messages_format,
        messages=[*_WEATHER_IN_SF, {"role": "assistant", "content": [hello, carrying]}],
    )

    assert json.loads(carried_route.calls.last.request.content)["messages"] == json.loads(
        as_text_route.calls.last.request.content
    )["messages"]


@pytest.mark.asyncio
async def test_messages_count_sends_the_effort_messages_inference_sends() -> None:
    options: Final[dict[str, JsonValue]] = {"output_config": {"effort": "max"}}
    sent_by_inference: Final = DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model="deepseek-v4-pro",
        messages=[dict(message) for message in _WEATHER_IN_SF],
        anthropic_messages_optional_request_params={**options, "max_tokens": 4096},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    _, route = await _count(httpx.Response(200, json={"input_tokens": 91}), count_options=options)

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent.get("output_config") == sent_by_inference.get("output_config") == {"effort": "max"}
    assert sent.get("thinking") == sent_by_inference.get("thinking")


_TOOL_LOOP: Final[list[dict[str, JsonValue]]] = [
    *_WEATHER_IN_SF,
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "SF"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
]

_ENCRYPTED_REASONING_TOOL_LOOP: Final[list[dict[str, JsonValue]]] = [
    *_WEATHER_IN_SF,
    {
        "role": "assistant",
        "content": [
            {
                "type": "thinking",
                "thinking": "Call the tool.",
                "signature": f"{ENCRYPTED_REASONING_SIGNATURE_PREFIX}gAAAA",
            },
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "SF"}},
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "options", "messages", "thinking_blocks"),
    (
        pytest.param("deepseek-v4-pro", {}, _TOOL_LOOP, 1, id="thinking_on_by_default"),
        pytest.param("deepseek-v4-pro", {"thinking": {"type": "disabled"}}, _TOOL_LOOP, 0, id="thinking_disabled"),
        pytest.param("deepseek-v4-pro", {"output_config": {"effort": "none"}}, _TOOL_LOOP, 0, id="effort_none"),
        pytest.param("deepseek-v4-pro", {}, _ENCRYPTED_REASONING_TOOL_LOOP, 1, id="encrypted_reasoning"),
        pytest.param("deepseek-chat", {}, _TOOL_LOOP, 0, id="model_without_reasoning"),
        pytest.param(
            "deepseek-chat",
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            _TOOL_LOOP,
            1,
            id="model_without_reasoning_thinking_enabled",
        ),
    ),
)
async def test_messages_count_sends_the_tool_loop_history_messages_inference_sends(
    model: str, options: dict[str, JsonValue], messages: list[dict[str, JsonValue]], thinking_blocks: int
) -> None:
    sent_by_inference: Final = DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[dict(message) for message in messages],
        anthropic_messages_optional_request_params={**options, "max_tokens": 4096},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    _, route = await _count(
        httpx.Response(200, json={"input_tokens": 354}), count_options=options, messages=messages, model_to_use=model
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["messages"] == sent_by_inference["messages"]
    assert [block["type"] for block in sent["messages"][1]["content"]].count("thinking") == thinking_blocks


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (404, 405))
async def test_a_missing_count_route_leaves_the_count_to_the_estimate(status_code: int) -> None:
    result, route = await _count(httpx.Response(status_code, text="no such route"))

    assert route.called
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("host_key", ("api_base", "base_url"))
async def test_a_deployment_on_another_host_sends_its_key_to_no_deepseek_count_whichever_key_names_it(
    host_key: str,
) -> None:
    result, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}),
        litellm_params={"api_key": "sk-other-host", host_key: "https://gateway.example/deepseek"},
    )

    assert not route.called
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", ("https://inference.baseten.co/v1", "https://gateway.example/deepseek"))
async def test_a_deepseek_model_on_another_host_is_left_to_the_estimate_without_a_count_call(api_base: str) -> None:
    messages_url: Final = DeepSeekAnthropicMessagesConfig().get_complete_url(
        api_base=api_base, api_key=None, model="deepseek-v4-pro", optional_params={}, litellm_params={}
    )

    result, route = await _count(
        httpx.Response(401, json={"error": "Authentication required."}),
        count_route=f"{messages_url}/count_tokens",
        litellm_params={"api_key": "sk-other-host", "api_base": api_base},
    )

    assert not route.called
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    (
        httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Invalid schema for function 'get_weather': at '': null is not of types "
                    '"boolean", "object"',
                },
            },
        ),
        httpx.Response(408, text="timed out"),
        httpx.Response(422, json={"error": {"message": "Failed to deserialize the JSON body"}}),
        httpx.Response(429, json={"error": {"message": "Rate limit reached"}}),
        httpx.Response(500, text="internal error"),
        httpx.Response(503, text="overloaded"),
        httpx.ConnectError("connection refused"),
    ),
)
async def test_a_count_route_that_cannot_count_leaves_the_count_to_the_estimate(
    reply: httpx.Response | Exception,
) -> None:
    result, route = await _count(reply)

    assert route.called
    assert result is None


@pytest.mark.asyncio
async def test_a_rejected_count_answers_with_deepseeks_status() -> None:
    result, _ = await _count(httpx.Response(401, json={"error": {"message": "Authentication Fails"}}))

    assert result is not None
    assert (result.error, result.status_code, result.total_tokens) == (True, 401, 0)
    assert "Authentication Fails" in (result.error_message or "")


@pytest.mark.asyncio
async def test_count_without_messages_leaves_the_count_to_the_estimate() -> None:
    result, route = await _count(httpx.Response(200, json={"input_tokens": 91}), messages=[])

    assert (result, route.called) == (None, False)


@pytest.mark.asyncio
async def test_messages_count_rejects_an_effort_messages_inference_rejects_without_calling_deepseek() -> None:
    options: Final[dict[str, JsonValue]] = {"output_config": {"effort": "unlisted"}}
    with pytest.raises(AnthropicError) as rejected:
        DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
            model="deepseek-v4-pro",
            messages=[dict(message) for message in _WEATHER_IN_SF],
            anthropic_messages_optional_request_params={**options, "max_tokens": 4096},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    result, route = await _count(httpx.Response(200, json={"input_tokens": 91}), count_options=options)

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert (rejected.value.status_code, str(rejected.value.message)) == (400, result.error_message)


@pytest.mark.asyncio
async def test_chat_count_rejects_a_tool_call_chat_inference_rejects_without_calling_deepseek() -> None:
    messages: Final[list[dict[str, JsonValue]]] = [
        *_WEATHER_IN_SF,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "sunny?"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    result, route = await _count(
        httpx.Response(200, json={"input_tokens": 91}), messages_format="openai", messages=messages
    )

    assert route.called is False
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
