import json
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.anthropic_google_cloud.chat.transformation import AnthropicGoogleCloudConfig
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.vertex_ai import VertexPartnerProvider
from tests.unit.llms.anthropic_google_cloud.gateway import (
    MESSAGES_URL,
    PROJECT,
    WORKSPACE,
    Gateway,
    GoogleTokens,
    message,
)

MODEL: Final = "anthropic_google_cloud/claude-opus-5-5"
HELLO: Final = [{"role": "user", "content": "hi"}]
GOOGLE_TOKEN: Final = "ya29.explicit"
WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.fixture(autouse=True)
def first_party_key_in_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-never-be-sent")
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)


async def _complete(gateway: Gateway, run_async: bool, stream: bool) -> str:
    deployment: Final = {
        "model": MODEL,
        "messages": HELLO,
        "stream": stream,
        "api_key": GOOGLE_TOKEN,
        "vertex_project": PROJECT,
        "workspace_id": WORKSPACE,
    }
    if run_async:
        response = await litellm.acompletion(**deployment, client=gateway.async_client())
        if stream:
            return "".join([chunk.choices[0].delta.content or "" async for chunk in response])
        return response.choices[0].message.content
    sync_response = litellm.completion(**deployment, client=gateway.sync_client())
    if stream:
        return "".join(chunk.choices[0].delta.content or "" for chunk in sync_response)
    return sync_response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("run_async", [False, True], ids=["completion", "acompletion"])
async def test_a_completion_goes_to_the_workspace_with_the_google_token_only(run_async: bool, stream: bool) -> None:
    gateway: Final = Gateway()

    text: Final = await _complete(gateway, run_async, stream)

    (sent,) = gateway.sent
    assert text == "ok"
    assert sent.url == MESSAGES_URL
    assert sent.headers["authorization"] == f"Bearer {GOOGLE_TOKEN}"
    assert "x-api-key" not in sent.headers
    assert "anthropic-workspace-id" not in sent.headers
    assert "workspace_id" not in sent.body
    assert sent.body["model"] == "claude-opus-5-5"


@pytest.mark.asyncio
async def test_a_tool_call_round_trips_through_the_route() -> None:
    gateway: Final = Gateway(
        reply=message(
            {"input_tokens": 40, "output_tokens": 9},
            ({"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}},),
        )
    )

    response: Final = await litellm.acompletion(
        model=MODEL,
        messages=HELLO,
        tools=[WEATHER_TOOL],
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        client=gateway.async_client(),
    )

    (sent,) = gateway.sent
    (tool_call,) = response.choices[0].message.tool_calls
    assert [tool["name"] for tool in sent.body["tools"]] == ["get_weather"]
    assert tool_call.function.name == "get_weather"
    assert json.loads(tool_call.function.arguments) == {"city": "Paris"}


def test_api_base_replaces_the_invoke_base_and_needs_no_workspace() -> None:
    gateway: Final = Gateway()

    litellm.completion(
        model=MODEL,
        messages=HELLO,
        api_key=GOOGLE_TOKEN,
        api_base="https://claude-proxy.internal.example/invoke",
        client=gateway.sync_client(),
    )

    (sent,) = gateway.sent
    assert sent.url == "https://claude-proxy.internal.example/invoke/v1/messages"


def test_a_missing_workspace_names_both_ways_to_set_it() -> None:
    gateway: Final = Gateway()

    with pytest.raises(litellm.AuthenticationError) as raised:
        litellm.completion(
            model=MODEL, messages=HELLO, api_key=GOOGLE_TOKEN, vertex_project=PROJECT, client=gateway.sync_client()
        )

    assert "workspace_id" in str(raised.value)
    assert "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID" in str(raised.value)
    assert gateway.sent == []


def test_without_an_api_key_the_minted_google_token_replaces_every_anthropic_credential() -> None:
    config: Final = AnthropicGoogleCloudConfig(token_source=GoogleTokens(token="ya29.minted"))

    headers: Final = config.validate_environment(
        headers={"x-api-key": "sk-ant-from-the-client", "Authorization": "Bearer sk-ant-oat01-client"},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"workspace_id": WORKSPACE},
        litellm_params={},
        api_key=None,
    )

    assert {name.lower(): value for name, value in headers.items() if name.lower() in ("authorization", "x-api-key")} == {
        "authorization": "Bearer ya29.minted"
    }


@pytest.mark.parametrize("inference_geo", [None, "us"], ids=["global", "us-only"])
def test_a_completion_costs_what_the_first_party_api_charges(
    local_model_cost_map: None, inference_geo: str | None
) -> None:
    usage: Final = {
        "input_tokens": 1000,
        "output_tokens": 500,
        **({"inference_geo": inference_geo} if inference_geo else {}),
    }
    reply: Final = message(usage, ({"type": "text", "text": "ok"},))

    google_cloud: Final = litellm.completion(
        model=MODEL,
        messages=HELLO,
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        client=Gateway(reply=reply).sync_client(),
    )
    first_party: Final = litellm.completion(
        model="anthropic/claude-opus-5-5",
        messages=HELLO,
        api_key="sk-ant-first-party",
        client=Gateway(reply=reply).sync_client(),
    )

    assert google_cloud._hidden_params["response_cost"] == pytest.approx(first_party._hidden_params["response_cost"])


def test_us_only_inference_costs_a_tenth_more(local_model_cost_map: None) -> None:
    def cost(usage: dict[str, object]) -> float:
        response: Final = litellm.completion(
            model=MODEL,
            messages=HELLO,
            api_key=GOOGLE_TOKEN,
            vertex_project=PROJECT,
            workspace_id=WORKSPACE,
            client=Gateway(reply=message(usage, ({"type": "text", "text": "ok"},))).sync_client(),
        )
        return response._hidden_params["response_cost"]

    global_cost: Final = cost({"input_tokens": 1000, "output_tokens": 500})
    us_cost: Final = cost({"input_tokens": 1000, "output_tokens": 500, "inference_geo": "us"})

    assert global_cost > 0
    assert us_cost == pytest.approx(global_cost * 1.1)


def test_vertex_ai_claude_keeps_its_aiplatform_route() -> None:
    model, provider, _, _ = litellm.get_llm_provider("vertex_ai/claude-opus-5-5")

    url: Final = VertexBase.create_vertex_url(
        vertex_location="us-east5",
        vertex_project=PROJECT,
        partner=VertexPartnerProvider.claude,
        stream=False,
        model=model,
    )

    assert provider == "vertex_ai"
    assert httpx.URL(url).host == "us-east5-aiplatform.googleapis.com"
