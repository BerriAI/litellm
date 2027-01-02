"""Tests for MiniMax native /v1/responses support."""

import json
from collections.abc import Iterator
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.utils import ProviderConfigManager

MODEL: Final = "minimax/MiniMax-M3.1-Flash"
API_BASE: Final = "https://api.minimax.cn/v1"

UNION_SCHEMA: Final[dict[str, object]] = {
    "type": "object",
    "properties": {"user_authorization": {"type": ["string", "null"]}},
    "required": ["user_authorization"],
}


def responses_body() -> dict[str, object]:
    return {
        "id": "resp_minimax",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "MiniMax-M3.1-Flash",
        "output": [
            {
                "type": "message",
                "id": "msg_minimax",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }


def chat_completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl-minimax",
        "object": "chat.completion",
        "created": 0,
        "model": "MiniMax-M3.1-Flash",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


@pytest.fixture
def minimax_env(local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MINIMAX_API_KEY", "minimax-test-key")
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
async def test_minimax_responses_reach_the_responses_endpoint(minimax_env: None, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{API_BASE}/responses").mock(return_value=httpx.Response(200, json=responses_body()))
    chat_route = respx_mock.post(f"{API_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_completion_body())
    )

    await litellm.aresponses(
        model=MODEL,
        input="hi",
        api_base=API_BASE,
        api_key="minimax-test-key",
    )

    assert chat_route.called is False
    assert route.called is True
    body = json.loads(route.calls.last.request.content)
    assert body["input"] == "hi"
    assert "messages" not in body


@pytest.mark.asyncio
async def test_minimax_responses_forward_tools_and_text_format_unchanged(
    minimax_env: None, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{API_BASE}/responses").mock(return_value=httpx.Response(200, json=responses_body()))

    await litellm.aresponses(
        model=MODEL,
        input="hi",
        api_base=API_BASE,
        api_key="minimax-test-key",
        tools=[{"type": "web_search"}],
        text={"format": {"type": "json_schema", "name": "Assessment", "schema": UNION_SCHEMA}},
        reasoning={"effort": "high"},
    )

    body = json.loads(route.calls.last.request.content)
    assert body["tools"] == [{"type": "web_search"}]
    assert body["text"]["format"]["schema"]["properties"]["user_authorization"]["type"] == ["string", "null"]
    assert body["reasoning"] == {"effort": "high"}


@pytest.mark.asyncio
async def test_minimax_responses_can_still_use_the_chat_bridge(minimax_env: None, respx_mock: respx.MockRouter) -> None:
    chat_route = respx_mock.post(f"{API_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_completion_body())
    )

    await litellm.aresponses(
        model=MODEL,
        input="hi",
        api_base=API_BASE,
        api_key="minimax-test-key",
        use_chat_completions_api=True,
    )

    assert chat_route.called is True


@pytest.mark.asyncio
async def test_minimax_responses_refuse_to_cancel(minimax_env: None, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{API_BASE}/responses/resp_minimax/cancel").mock(
        return_value=httpx.Response(200, json=responses_body())
    )

    with pytest.raises(UnsupportedParamsError):
        await litellm.acancel_responses(
            response_id="resp_minimax",
            custom_llm_provider="minimax",
            api_base=API_BASE,
            api_key="minimax-test-key",
        )

    assert route.called is False


def test_minimax_responses_do_not_open_a_native_websocket(minimax_env: None) -> None:
    config = ProviderConfigManager.get_provider_responses_api_config("minimax", MODEL, API_BASE)

    assert config is not None
    assert config.supports_native_websocket() is False
