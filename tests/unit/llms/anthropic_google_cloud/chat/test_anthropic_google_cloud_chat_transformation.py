import json
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.anthropic_google_cloud.chat.transformation import AnthropicGoogleCloudConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX
from litellm.types.llms.vertex_ai import VertexPartnerProvider
from litellm.types.utils import ChatCompletionDeltaToolCall
from tests.unit.llms.anthropic_google_cloud.gateway import (
    GOOGLE_TOKEN,
    MESSAGES_URL,
    MINTED_TOKEN,
    PROJECT,
    TEXT_STREAM,
    WORKSPACE,
    Gateway,
    GoogleTokens,
    message,
)

MODEL: Final = "anthropic_google_cloud/claude-opus-5-5"
HELLO: Final = [{"role": "user", "content": "hi"}]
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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ANTHROPIC_API_KEY>")
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", raising=False)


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


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_beta_headers_config")
async def test_a_hosted_mcp_tool_keeps_the_legacy_mcp_request_when_the_caller_names_a_newer_mcp_beta() -> None:
    gateway: Final = Gateway(reply=message({"input_tokens": 40, "output_tokens": 9}, ({"type": "text", "text": "ok"},)))

    await litellm.acompletion(
        model=MODEL,
        messages=HELLO,
        tools=[
            {
                "type": "mcp",
                "server_label": "deepwiki",
                "server_url": "https://mcp.deepwiki.com/mcp",
                "allowed_tools": ["read_wiki_structure"],
            }
        ],
        headers={"anthropic-beta": "mcp-client-2026-11-21"},
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        client=gateway.async_client(),
    )

    (sent,) = gateway.sent
    assert sorted(sent.headers["anthropic-beta"].split(",")) == ["mcp-client-2025-04-04", "mcp-client-2026-11-21"]
    assert sent.body["mcp_servers"] == [
        {
            "type": "url",
            "url": "https://mcp.deepwiki.com/mcp",
            "name": "deepwiki",
            "tool_configuration": {"allowed_tools": ["read_wiki_structure"]},
        }
    ]
    assert sent.body.get("tools") == []


def _tool_call_deltas(chunks: Iterable[litellm.ModelResponseStream]) -> Iterator[ChatCompletionDeltaToolCall]:
    for chunk in chunks:
        yield from chunk.choices[0].delta.tool_calls or ()


async def _streamed_tool_names(gateway: Gateway, run_async: bool, request: Mapping[str, object]) -> list[str]:
    chunks: Final = (
        [chunk async for chunk in await litellm.acompletion(**request, client=gateway.async_client())]
        if run_async
        else list(litellm.completion(**request, client=gateway.sync_client()))
    )
    return [call.function.name for call in _tool_call_deltas(chunks) if call.function.name]


@pytest.mark.asyncio
@pytest.mark.parametrize("run_async", [False, True], ids=["completion", "acompletion"])
async def test_a_streamed_tool_call_names_the_tool_the_caller_sent(run_async: bool) -> None:
    gateway: Final = Gateway(stream_calls_the_first_tool=True)
    tool_name: Final = "weather.get/current"

    names: Final = await _streamed_tool_names(
        gateway,
        run_async,
        {
            "model": MODEL,
            "messages": HELLO,
            "tools": [{**WEATHER_TOOL, "function": {**WEATHER_TOOL["function"], "name": tool_name}}],
            "stream": True,
            "api_key": GOOGLE_TOKEN,
            "vertex_project": PROJECT,
            "workspace_id": WORKSPACE,
        },
    )

    (sent,) = gateway.sent
    assert sent.body["tools"][0]["name"] != tool_name
    assert names == [tool_name]


@pytest.mark.parametrize("suffix", ["", "/v1/", "/v1/messages"], ids=["invoke", "versioned", "full-route"])
def test_api_base_replaces_the_invoke_base_and_needs_no_workspace(suffix: str) -> None:
    gateway: Final = Gateway()

    litellm.completion(
        model=MODEL,
        messages=HELLO,
        api_key=GOOGLE_TOKEN,
        api_base=f"https://claude-proxy.internal.example/invoke{suffix}",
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
    config: Final = AnthropicGoogleCloudConfig(token_source=GoogleTokens(token=MINTED_TOKEN))

    headers: Final = config.validate_environment(
        headers={
            "x-api-key": "<CLIENT_ANTHROPIC_API_KEY>",
            "Authorization": f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}01-client",
        },
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"workspace_id": WORKSPACE},
        litellm_params={},
        api_key=None,
    )

    assert {
        name.lower(): value for name, value in headers.items() if name.lower() in ("authorization", "x-api-key")
    } == {"authorization": f"Bearer {MINTED_TOKEN}"}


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
        api_key="<ANTHROPIC_API_KEY>",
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


def _speed_reaches_google(model: str) -> bool:
    gateway: Final = Gateway()
    litellm.completion(
        model=f"anthropic_google_cloud/{model}",
        messages=HELLO,
        speed="fast",
        drop_params=True,
        api_key=GOOGLE_TOKEN,
        vertex_project=PROJECT,
        workspace_id=WORKSPACE,
        client=gateway.sync_client(),
    )
    (sent,) = gateway.sent
    return "speed" in sent.body


def test_speed_reaches_google_only_where_the_route_row_offers_fast_mode(local_model_cost_map: None) -> None:
    route_rows: Final = {
        name.removeprefix("anthropic_google_cloud/"): row
        for name, row in litellm.model_cost.items()
        if name.startswith("anthropic_google_cloud/")
    }
    first_party_fast: Final = tuple(
        model for model in route_rows if litellm.model_cost.get(model, {}).get("supports_speed") is True
    )

    assert {model: _speed_reaches_google(model) for model in first_party_fast} == {
        model: route_rows[model].get("supports_speed") is True for model in first_party_fast
    }


def test_a_retiring_route_row_names_a_successor_on_this_route(local_model_cost_map: None) -> None:
    successors: Final = {
        name: row["successor_model"]
        for name, row in litellm.model_cost.items()
        if name.startswith("anthropic_google_cloud/") and "successor_model" in row
    }

    assert {name: litellm.model_cost[successor]["litellm_provider"] for name, successor in successors.items()} == (
        dict.fromkeys(successors, "anthropic_google_cloud")
    )


class _UpstreamEventStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield from (event + b"\n\n" for event in TEXT_STREAM.split(b"\n\n") if event)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self:
            yield event

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("run_async", [False, True], ids=["completion", "acompletion"])
async def test_closing_a_stream_early_closes_the_upstream_response(run_async: bool) -> None:
    upstream: Final = _UpstreamEventStream()
    transport: Final = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=upstream, headers={"content-type": "text/event-stream"})
    )
    deployment: Final = {
        "model": MODEL,
        "messages": HELLO,
        "stream": True,
        "api_key": GOOGLE_TOKEN,
        "vertex_project": PROJECT,
        "workspace_id": WORKSPACE,
    }

    if run_async:
        async_client: Final = AsyncHTTPHandler()
        async_client.client = httpx.AsyncClient(transport=transport)
        async_stream: Final = await litellm.acompletion(**deployment, client=async_client)
        await async_stream.__anext__()
        await async_stream.aclose()
    else:
        sync_stream: Final = litellm.completion(
            **deployment, client=HTTPHandler(client=httpx.Client(transport=transport))
        )
        next(sync_stream)
        sync_stream.close()

    assert upstream.closed
