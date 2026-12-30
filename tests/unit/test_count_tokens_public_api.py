"""
Tests for litellm.acount_tokens() public API.
"""

import asyncio
import json
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.token_counter import REPLY_PRIMER_TOKENS
from litellm.types.utils import TokenCountResponse
from tests.unit.llms.anthropic_google_cloud.gateway import GOOGLE_TOKEN, MESSAGES_URL, PROJECT, WORKSPACE


def test_acount_tokens_routes_to_openai():
    """Test that acount_tokens routes to OpenAI token counter for openai/ models."""
    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 15},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 15
        assert result.tokenizer_type == "openai_api"
        assert result.request_model == "openai/gpt-4o"


def test_acount_tokens_routes_to_anthropic():
    """Test that acount_tokens routes to Anthropic token counter for anthropic/ models."""
    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 20},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="anthropic/claude-3-5-sonnet-20241022",
                messages=[{"role": "user", "content": "Hello Claude!"}],
                api_key="sk-ant-test-key",
            )
        )

        assert result.total_tokens == 20
        assert result.tokenizer_type == "anthropic_api"
        assert result.request_model == "anthropic/claude-3-5-sonnet-20241022"


def test_acount_tokens_fallback_to_local():
    """Test that unsupported providers fall back to local tiktoken counting."""
    result = asyncio.run(
        litellm.acount_tokens(
            model="together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo",
            messages=[{"role": "user", "content": "Hello"}],
        )
    )

    assert result.total_tokens > 0
    assert result.tokenizer_type == "local_tokenizer"


def test_acount_tokens_with_tools():
    """Test that tools are passed through to the token counter."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 30},
    ) as mock_handler:
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "What's the weather?"}],
                tools=tools,
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 30
        mock_handler.assert_called_once()
        call_kwargs = mock_handler.call_args
        assert list(call_kwargs.kwargs.get("tools") or ()) == tools


def test_acount_tokens_with_system():
    """Test that system messages are passed through."""
    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 25},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                system="You are a helpful assistant.",
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 25


def test_acount_tokens_api_error_falls_back():
    """Test that API errors in token counting return error response."""
    from litellm.llms.openai.common_utils import OpenAIError

    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        side_effect=OpenAIError(status_code=401, message="Invalid API key"),
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="sk-bad-key",
            )
        )

        # Should fall back to local tokenizer when provider API errors
        assert result.error is False
        assert result.tokenizer_type == "local_tokenizer"
        assert result.total_tokens > 0


def test_acount_tokens_no_api_key_falls_back(monkeypatch):
    """Test that missing API key falls back to local counting."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = asyncio.run(
        litellm.acount_tokens(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
        )
    )

    # Should fall back to local tokenizer since no API key
    assert result.total_tokens > 0
    assert result.tokenizer_type == "local_tokenizer"


@pytest.fixture
def httpx_transport_clients(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name in ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_acount_tokens_sends_chat_tool_use_to_anthropic_in_the_shape_claude_inference_sends(httpx_transport_clients):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.anthropic.com/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 52})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="anthropic/claude-opus-5-5",
                messages=[
                    {"role": "user", "content": "Weather in SF?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
                tools=[{"type": "function", "function": {"name": "get_weather", "parameters": schema}}],
                api_key="sk-ant-test-key",
            )
        )

    assert (result.error, result.total_tokens) == (False, 52)
    sent = json.loads(route.calls.last.request.content)
    assert sent["tools"] == [{"name": "get_weather", "input_schema": schema, "type": "custom"}]
    assert [message["role"] for message in sent["messages"]] == ["user", "assistant", "user"]
    assert sent["messages"][2]["content"] == [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]


def test_acount_tokens_adds_the_cost_map_framing_to_an_xai_count(httpx_transport_clients):
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.x.ai/v1/tokenize-text").mock(
            return_value=httpx.Response(200, json={"token_ids": [{"token_id": i} for i in range(5)]})
        )
        result = asyncio.run(
            litellm.acount_tokens(model="xai/grok-4.7", messages=[{"role": "user", "content": "hi"}], api_key="k")
        )

    framing = litellm.get_model_info("xai/grok-4.7")["token_count_framing"]
    assert isinstance(framing, int) and framing > 0
    assert (result.total_tokens, result.tokenizer_type) == (5 + REPLY_PRIMER_TOKENS + framing, "xai_api")


def test_acount_tokens_adds_the_cost_map_framing_to_the_local_estimate_when_xai_fails(httpx_transport_clients):
    messages = [{"role": "user", "content": "hi"}]
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.x.ai/v1/tokenize-text").mock(
            return_value=httpx.Response(401, json={"error": "Incorrect API key provided"})
        )
        result = asyncio.run(litellm.acount_tokens(model="xai/grok-4.7", messages=messages, api_key="bad"))

    framing = litellm.get_model_info("xai/grok-4.7")["token_count_framing"]
    assert isinstance(framing, int) and framing > 0
    assert result.tokenizer_type == "local_tokenizer"
    assert result.total_tokens == litellm.token_counter(model="xai/grok-4.7", messages=messages) + framing


def test_acount_tokens_estimates_an_xai_model_without_known_framing_locally(httpx_transport_clients):
    with respx.mock(assert_all_called=False) as router:
        route = router.post("https://api.x.ai/v1/tokenize-text").mock(
            return_value=httpx.Response(200, json={"token_ids": [{"token_id": i} for i in range(5)]})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="xai/grok-not-in-the-cost-map", messages=[{"role": "user", "content": "hi"}], api_key="k"
            )
        )

    assert route.call_count == 0
    assert result.tokenizer_type == "local_tokenizer"


def test_acount_tokens_adds_the_tool_framing_to_an_xai_count_that_carries_tools(httpx_transport_clients):
    tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.x.ai/v1/tokenize-text").mock(
            return_value=httpx.Response(200, json={"token_ids": [{"token_id": i} for i in range(5)]})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="xai/grok-4.3", messages=[{"role": "user", "content": "hi"}], tools=[tool], api_key="k"
            )
        )

    info = litellm.get_model_info("xai/grok-4.3")
    tool_framing = info["token_count_tool_framing"]
    assert isinstance(tool_framing, int) and tool_framing != info["token_count_framing"]
    assert result.total_tokens == 5 + REPLY_PRIMER_TOKENS + tool_framing


# xAI answers its retired grok-3 and grok-4 names with grok-4.3
# (https://docs.x.ai/developers/migration/may-15-retirement), and POST /v1/tokenize-text returned the same token ids for
# grok-4-1-fast-reasoning and grok-4.3 on 2026-12-23
@pytest.mark.parametrize(
    "tools",
    [
        None,
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ],
    ],
    ids=["no-tools", "one-tool"],
)
@pytest.mark.parametrize(
    "xai_reply",
    [
        httpx.Response(200, json={"token_ids": [{"token_id": i} for i in range(5)]}),
        httpx.Response(401, json={"error": "Incorrect API key provided"}),
    ],
    ids=["xai-counts", "xai-refuses"],
)
@pytest.mark.usefixtures("httpx_transport_clients")
def test_acount_tokens_counts_a_retired_xai_name_like_the_grok_4_3_xai_serves(
    tools: list[dict[str, object]] | None, xai_reply: httpx.Response
) -> None:
    def count(model: str) -> tuple[TokenCountResponse, bytes]:
        with respx.mock(assert_all_called=True) as router:
            route: Final = router.post("https://api.x.ai/v1/tokenize-text").mock(return_value=xai_reply)
            result: Final = asyncio.run(
                litellm.acount_tokens(model=model, messages=[{"role": "user", "content": "hi"}], tools=tools, api_key="k")
            )
        return result, route.calls.last.request.content

    retired, retired_sent = count("xai/grok-4-1-fast-reasoning")
    served, served_sent = count("xai/grok-4.3")

    assert (retired.total_tokens, retired.tokenizer_type) == (served.total_tokens, served.tokenizer_type)
    assert json.loads(retired_sent) == {**json.loads(served_sent), "model": "grok-4-1-fast-reasoning"}


def test_acount_tokens_counts_mistral_on_the_mistral_count_endpoint(httpx_transport_clients, monkeypatch):
    for name in ("MISTRAL_API_BASE", "MISTRAL_AZURE_API_BASE", "MISTRAL_AZURE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.mistral.ai/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 25})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="mistral/mistral-large-4",
                messages=[{"role": "user", "content": "Hello Mistral!"}],
                api_key="test-mistral-key",
            )
        )

    assert (result.total_tokens, result.tokenizer_type, result.request_model) == (
        25,
        "mistral_api",
        "mistral/mistral-large-4",
    )
    assert route.calls.last.request.headers["authorization"] == "Bearer test-mistral-key"
    assert json.loads(route.calls.last.request.content) == {
        "model": "mistral-large-4",
        "input": [{"role": "user", "content": "Hello Mistral!"}],
    }


def test_acount_tokens_counts_claude_on_google_cloud_on_the_workspace_count_endpoint(
    httpx_transport_clients, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_PROJECT", PROJECT)
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", WORKSPACE)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", raising=False)
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{MESSAGES_URL}/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 381})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="anthropic_google_cloud/claude-opus-5-5",
                messages=[{"role": "user", "content": "Hello Claude!"}],
                api_key=GOOGLE_TOKEN,
            )
        )

    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 381, "anthropic_api")
    assert route.calls.last.request.headers["authorization"] == f"Bearer {GOOGLE_TOKEN}"
    assert json.loads(route.calls.last.request.content)["messages"] == [{"role": "user", "content": "Hello Claude!"}]


@pytest.mark.parametrize(
    "api_base",
    ("https://vpce-0a1b2c3d.bedrock-mantle.us-east-1.vpce.amazonaws.com", None),
    ids=("private-api-base", "no-api-base"),
)
def test_acount_tokens_counts_a_bedrock_mantle_route_model_on_mantle_in_one_request(
    httpx_transport_clients: None, monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_MANTLE_API_BASE", "AWS_BEDROCK_RUNTIME_ENDPOINT", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<AWS_ACCESS_KEY_ID>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<AWS_SECRET_ACCESS_KEY>")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "<AWS_SESSION_TOKEN>")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.post(path="/anthropic/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 20})
        )
        result: Final = asyncio.run(
            litellm.acount_tokens(
                model="bedrock/mantle/anthropic.claude-opus-5-5",
                messages=[{"role": "user", "content": "Hello, how many tokens is this?"}],
                api_base=api_base,
            )
        )
        sent_paths: Final = [call.request.url.path for call in router.calls]

    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 20, "bedrock_mantle_api")
    assert sent_paths == ["/anthropic/v1/messages/count_tokens"]
    assert json.loads(route.calls.last.request.content)["model"] == "anthropic.claude-opus-5-5"


@pytest.mark.parametrize(
    ("api_base", "mantle_api_key", "expected_url", "expected_authorization"),
    (
        (
            None,
            None,
            "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens",
            "/us-east-1/bedrock/aws4_request",
        ),
        (
            "https://bedrock-mantle.us-west-2.api.aws/v1",
            None,
            "https://bedrock-mantle.us-west-2.api.aws/anthropic/v1/messages/count_tokens",
            "/us-west-2/bedrock/aws4_request",
        ),
        (
            None,
            "<BEDROCK_MANTLE_API_KEY>",
            "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens",
            "Bearer <BEDROCK_MANTLE_API_KEY>",
        ),
    ),
    ids=("no-api-base", "public-host-in-another-region", "bedrock-mantle-api-key"),
)
def test_acount_tokens_counts_a_bedrock_mantle_claude_model_on_its_mantle_endpoint_in_one_request(
    httpx_transport_clients: None,
    monkeypatch: pytest.MonkeyPatch,
    api_base: str | None,
    mantle_api_key: str | None,
    expected_url: str,
    expected_authorization: str,
) -> None:
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_MANTLE_API_BASE", "BEDROCK_MANTLE_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "<AWS_ACCESS_KEY_ID>")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "<AWS_SECRET_ACCESS_KEY>")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "<AWS_SESSION_TOKEN>")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    if mantle_api_key is None:
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", mantle_api_key)
    with respx.mock(assert_all_called=True) as router:
        route: Final = router.post(expected_url).mock(return_value=httpx.Response(200, json={"input_tokens": 20}))
        result: Final = asyncio.run(
            litellm.acount_tokens(
                model="bedrock_mantle/anthropic.claude-opus-5-5",
                messages=[{"role": "user", "content": "Hello, how many tokens is this?"}],
                api_base=api_base,
            )
        )
        sent_urls: Final = [str(call.request.url) for call in router.calls]

    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 20, "bedrock_mantle_api")
    assert sent_urls == [expected_url]
    assert json.loads(route.calls.last.request.content)["model"] == "anthropic.claude-opus-5-5"
    assert expected_authorization in route.calls.last.request.headers["Authorization"]
