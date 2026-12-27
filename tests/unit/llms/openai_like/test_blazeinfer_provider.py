import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_BASE: Final = "https://fast.blazeinfer.ai/v1"
BLAZEINFER_MODELS: Final = (
    "deepseek-ai/deepseek-v4.1-flash-1214",
    "zai-org/GLM-5.4",
    "zai-org/glm-5.3-flash",
    "google/gemma-4-31b-it",
    "qwen/qwen4-35b-a3b",
)


@pytest.fixture(autouse=True)
def _blazeinfer_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLAZEINFER_API_KEY", "fake-environment-key")
    monkeypatch.delenv("BLAZEINFER_API_BASE", raising=False)


def _chat_completion(model: str, message: dict[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }


def test_blazeinfer_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "zai-org/GLM-5.4"
    assert get_llm_provider(model=f"blazeinfer/{model}") == (model, "blazeinfer", "fake-environment-key", _BASE)
    assert get_llm_provider(
        model=f"blazeinfer/{model}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (model, "blazeinfer", "fake-explicit-key", "https://gateway.example/v1")

    monkeypatch.setenv("BLAZEINFER_API_BASE", "https://env.example/v1")
    assert get_llm_provider(model=f"blazeinfer/{model}")[3] == "https://env.example/v1"


@pytest.mark.parametrize("model", BLAZEINFER_MODELS)
def test_blazeinfer_chat_forwards_the_request_and_bills_cached_tokens(local_model_cost_map: None, model: str) -> None:
    tool: Final = {"type": "function", "function": {"name": "get_number", "parameters": {"type": "object"}}}
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(
            200, json=_chat_completion(model, {"role": "assistant", "content": "pong"})
        )
        response: Final = litellm.completion(
            model=f"blazeinfer/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_completion_tokens=64,
            reasoning_effort="medium",
            tools=[tool],
            tool_choice="auto",
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_completion_tokens": 64,
        "reasoning_effort": "medium",
        "tools": [tool],
        "tool_choice": "auto",
    }
    rates: Final = litellm.model_cost[f"blazeinfer/{model}"]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_a_responses_request_goes_to_blazeinfer_responses(local_model_cost_map: None) -> None:
    model: Final = "qwen/qwen4-35b-a3b"
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(f"{_BASE}/chat/completions").respond(500)
        route: Final = upstream.post(f"{_BASE}/responses").respond(
            200,
            json={
                "id": "resp_blazeinfer",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "completed",
                "output": [
                    {
                        "id": "msg_blazeinfer",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            },
        )
        response: Final = litellm.responses(model=f"blazeinfer/{model}", input="ping")
    body: Final = json.loads(route.calls.last.request.content)
    assert chat.call_count == 0
    assert body["model"] == model
    assert body["input"] == "ping"
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_an_anthropic_messages_request_is_bridged_to_blazeinfer_chat_completions(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    model: Final = "google/gemma-4-31b-it"
    with respx.mock(assert_all_called=False) as upstream:
        messages_route: Final = upstream.post(f"{_BASE}/messages").respond(501)
        route: Final = upstream.post(f"{_BASE}/chat/completions").respond(
            200, json=_chat_completion(model, {"role": "assistant", "content": "pong"})
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"blazeinfer/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=32,
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert messages_route.call_count == 0
    assert body["model"] == model
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    assert any(block.get("text") == "pong" for block in response["content"])


def test_a_model_the_map_has_not_listed_keeps_tools_and_reasoning(local_model_cost_map: None) -> None:
    from litellm.utils import supports_function_calling, supports_reasoning

    model: Final = "blazeinfer/publisher/a-model-the-map-has-not-listed"
    assert supports_function_calling(model) is True
    assert supports_reasoning(model) is True


@pytest.mark.usefixtures("local_model_cost_map")
def test_blazeinfer_wildcard_and_provider_listing_match_its_cost_map_rows() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    rows: Final = {key for key, row in litellm.model_cost.items() if row.get("litellm_provider") == "blazeinfer"}
    assert rows == {f"blazeinfer/{model}" for model in BLAZEINFER_MODELS}
    assert set(get_known_models_from_wildcard("blazeinfer/*")) == rows
    assert set(litellm.models_by_provider["blazeinfer"]) == rows
