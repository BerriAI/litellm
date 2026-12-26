import json
from typing import Final
from uuid import uuid4

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, install_model_cost_map

MODELS: Final = ("deepseek-v4.1-flash-uncensored", "deepseek-v4.1-flash-1214")
BASE: Final = "https://api.antirefusal.com/v1"


@pytest.mark.parametrize("model", MODELS)
def test_antirefusal_chat_prices_cached_input_once(
    model: str, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    install_model_cost_map(GetModelCostMap.read_local_model_cost_map_bytes())
    token: Final = uuid4().hex
    monkeypatch.setenv("ANTI_REFUSAL_API_KEY", token)
    qualified: Final = f"antirefusal/{model}"
    assert get_llm_provider(model=qualified) == (model, "antirefusal", token, BASE)
    with respx.mock() as api:
        chat: Final = api.post(f"{BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-example",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1000,
                    "prompt_tokens_details": {"cached_tokens": 800},
                    "completion_tokens": 100,
                    "completion_tokens_details": {"reasoning_tokens": 90},
                    "total_tokens": 1100,
                },
            },
        )
        response: Final = litellm.completion(
            model=qualified,
            messages=[{"role": "user", "content": "Reply OK"}],
            reasoning_effort="low",
            max_tokens=128,
        )
    request: Final = chat.calls.last.request
    body: Final = json.loads(request.content)
    assert len(chat.calls) == 1
    assert request.headers["authorization"] == f"Bearer {token}"
    assert body["model"] == model
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message.content == "OK"
    rates: Final = litellm.model_cost[qualified]
    # Both input categories share a rate: https://antirefusal.com/models.json (2026-12-24).
    assert rates["cache_read_input_token_cost"] == rates["input_cost_per_token"] > 0
    expected: Final = 1000 * rates["input_cost_per_token"] + 100 * rates["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_antirefusal_override_keeps_the_undated_alias() -> None:
    assert get_llm_provider(
        model="antirefusal/deepseek-v4.1-flash-uncensored",
        api_key="override",
        api_base="https://proxy.example/v1",
    ) == ("deepseek-v4.1-flash-uncensored", "antirefusal", "override", "https://proxy.example/v1")


def test_antirefusal_responses_does_not_forward_web_search(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    install_model_cost_map(GetModelCostMap.read_local_model_cost_map_bytes())
    monkeypatch.setenv("ANTI_REFUSAL_API_KEY", uuid4().hex)
    function: Final = {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
    with respx.mock() as api:
        chat: Final = api.post(f"{BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-example",
                "object": "chat.completion",
                "created": 0,
                "model": MODELS[0],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            },
        )
        litellm.responses(model=f"antirefusal/{MODELS[0]}", input="Reply OK.", tools=[{"type": "web_search"}, function])
    body: Final = json.loads(chat.calls.last.request.content)
    assert "web_search_options" not in body
    assert [tool["function"]["name"] for tool in body["tools"]] == ["lookup"]
