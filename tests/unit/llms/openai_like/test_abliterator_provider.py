import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.utils import trim_messages

ABLITERATOR_API_BASE: Final = "https://abliterator.ai/v1"
ABLITERATOR_MODEL_ID: Final = "deepseek-v4.1-flash-abliterated"
ABLITERATOR_MODEL: Final = f"abliterator/{ABLITERATOR_MODEL_ID}"


def test_abliterator_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ABLITERATOR_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=ABLITERATOR_MODEL) == (
        ABLITERATOR_MODEL_ID,
        "abliterator",
        "fake-environment-key",
        ABLITERATOR_API_BASE,
    )
    assert get_llm_provider(
        model=ABLITERATOR_MODEL, api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (ABLITERATOR_MODEL_ID, "abliterator", "fake-explicit-key", "https://gateway.example/v1")


def test_abliterator_chat_forwards_reasoning_and_accounts_for_cache(local_model_cost_map: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{ABLITERATOR_API_BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": ABLITERATOR_MODEL_ID,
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
            model=ABLITERATOR_MODEL,
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort="low",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == ABLITERATOR_MODEL_ID
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message.content == "hello"
    rates: Final = litellm.model_cost[ABLITERATOR_MODEL]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.asyncio
async def test_abliterator_anthropic_messages_request_is_sent_natively() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{ABLITERATOR_API_BASE}/messages").respond(
            200,
            json={
                "id": "msg_abliterator",
                "type": "message",
                "role": "assistant",
                "model": ABLITERATOR_MODEL_ID,
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=ABLITERATOR_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="fake-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == ABLITERATOR_MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert response["content"][0]["text"] == "hello"


def test_abliterator_models_trim_to_their_input_budget(local_model_cost_map: None) -> None:
    model_names: Final = tuple(model for model in litellm.model_cost if model.startswith("abliterator/"))
    assert model_names
    messages: Final = [{"role": "user", "content": "hello " * 500}]
    budget: Final = 100
    for model in model_names:
        trimmed: Final = trim_messages(
            messages,
            model=model,
            trim_ratio=budget / litellm.model_cost[model]["max_input_tokens"],
        )
        assert litellm.token_counter(model=model, messages=messages) > budget
        assert litellm.token_counter(model=model, messages=trimmed) <= budget
