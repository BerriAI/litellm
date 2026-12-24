import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_API_BASE: Final = "https://api.derouter.app/v1"
_MODEL: Final = "coder3101/gemma-4-31B-it-heretic-TEE"
_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}


def _chat_completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-derouter",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
    }


def test_derouter_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEROUTER_API_KEY", "fake-environment-key")
    monkeypatch.delenv("DEROUTER_API_BASE", raising=False)
    assert get_llm_provider(model=f"derouter/{_MODEL}") == (_MODEL, "derouter", "fake-environment-key", _API_BASE)
    assert get_llm_provider(
        model=f"derouter/{_MODEL}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (_MODEL, "derouter", "fake-explicit-key", "https://gateway.example/v1")


def test_derouter_api_base_env_overrides_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEROUTER_API_KEY", "fake-environment-key")
    monkeypatch.setenv("DEROUTER_API_BASE", "https://derouter.env.example/v1")
    _, provider, _, api_base = get_llm_provider(model=f"derouter/{_MODEL}")
    assert provider == "derouter"
    assert api_base == "https://derouter.env.example/v1"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_derouter_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    monkeypatch.delenv("DEROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(f"{_API_BASE}/chat/completions").respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="DEROUTER_API_KEY"):
                await litellm.acompletion(
                    model=f"derouter/{_MODEL}", messages=[{"role": "user", "content": "Hello"}], num_retries=0
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="DEROUTER_API_KEY"):
                litellm.completion(
                    model=f"derouter/{_MODEL}", messages=[{"role": "user", "content": "Hello"}], num_retries=0
                )
        assert len(upstream.calls) == 0


def test_a_chat_request_keeps_the_full_model_id_and_its_tools(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("DEROUTER_API_KEY", "fake-environment-key")
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_chat_completion(_MODEL))
        response: Final = litellm.completion(
            model=f"derouter/{_MODEL}",
            messages=[{"role": "user", "content": "Get a number"}],
            max_completion_tokens=64,
            tools=[_TOOL],
            tool_choice="auto",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert body["model"] == _MODEL
    assert body["max_completion_tokens"] == 64
    assert body["tools"] == [_TOOL]
    assert body["tool_choice"] == "auto"
    assert response.choices[0].message.content == "pong"


def test_a_responses_request_goes_to_derouter_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEROUTER_API_KEY", "fake-environment-key")
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_chat_completion(_MODEL))
        route: Final = upstream.post(f"{_API_BASE}/responses").respond(
            200,
            json={
                "id": "resp-derouter",
                "object": "response",
                "created_at": 1,
                "model": _MODEL,
                "status": "completed",
                "output": [
                    {
                        "id": "msg-derouter",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
            },
        )
        response: Final = litellm.responses(model=f"derouter/{_MODEL}", input="ping", store=False)
    assert chat.call_count == 0
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(route.calls.last.request.content)["model"] == _MODEL
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_an_anthropic_messages_request_goes_to_derouter_messages(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("DEROUTER_API_KEY", "fake-environment-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_chat_completion(_MODEL))
        route: Final = upstream.post(f"{_API_BASE}/messages").respond(
            200,
            json={
                "id": "msg_derouter",
                "type": "message",
                "role": "assistant",
                "model": _MODEL,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"derouter/{_MODEL}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=64,
        )
    assert chat.call_count == 0
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(route.calls.last.request.content)["model"] == _MODEL
    assert response["content"][0]["text"] == "pong"
