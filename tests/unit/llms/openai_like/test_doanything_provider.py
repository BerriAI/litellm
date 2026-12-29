import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

BASE: Final = "https://api.doanything.dev/v1"
MODEL: Final = "glm-5.4-abliterated"


def test_doanything_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOANYTHING_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=f"doanything/{MODEL}") == (MODEL, "doanything", "fake-environment-key", BASE)
    assert get_llm_provider(
        model=f"doanything/{MODEL}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (MODEL, "doanything", "fake-explicit-key", "https://gateway.example/v1")


def test_missing_doanything_key_never_sends_openai_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOANYTHING_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(f"{BASE}/chat/completions").respond(401)
        with pytest.raises(litellm.AuthenticationError, match="DOANYTHING_API_KEY"):
            litellm.completion(
                model=f"doanything/{MODEL}", messages=[{"role": "user", "content": "Hello"}], num_retries=0
            )
        assert len(upstream.calls) == 0


def test_doanything_chat_forwards_reasoning_and_tools_and_accounts_for_cache(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("DOANYTHING_API_KEY", "fake-environment-key")
    tool: Final = {
        "type": "function",
        "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": MODEL,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": 80},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"doanything/{MODEL}",
            messages=[{"role": "user", "content": "Get a number"}],
            reasoning_effort="low",
            tools=[tool],
            tool_choice="auto",
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Get a number"}],
        "reasoning_effort": "low",
        "tools": [tool],
        "tool_choice": "auto",
    }
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        20 * 1.2e-06 + 80 * 2.25e-07 + 5 * 2.4e-06
    )


def test_doanything_uses_its_native_responses_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOANYTHING_API_KEY", "fake-environment-key")
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/responses").respond(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": MODEL,
                "status": "completed",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.responses(model=f"doanything/{MODEL}", input="Say hello", store=False)
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(route.calls.last.request.content)["model"] == MODEL
    assert response.output[0].content[0].text == "hello"


@pytest.mark.asyncio
async def test_doanything_uses_its_native_messages_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOANYTHING_API_KEY", "fake-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE}/messages").respond(
            200,
            json={
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"doanything/{MODEL}", messages=[{"role": "user", "content": "Say hello"}], max_tokens=64
        )
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(route.calls.last.request.content)["model"] == MODEL
    assert response["content"][0]["text"] == "hello"
