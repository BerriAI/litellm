import json
from typing import Final

import pytest
import respx

import litellm


@pytest.mark.parametrize("cached", [0, 80])
@pytest.mark.parametrize(
    "model",
    [
        "deepseek/deepseek-v4-flash-0731",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash-1214",
        "moonshotai/kimi-k3.1-pro",
        "qwen/qwen4-35b-a3b",
        "z-ai/glm-5.3",
        "z-ai/glm-5.3-flash",
        "z-ai/glm-5.4",
    ],
)
def test_tensorx_chat_preserves_org_and_bills_cached_input(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str, cached: int
) -> None:
    monkeypatch.setenv("TENSORX_API_KEY", "fake-tensorx-key")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.tensorx.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": cached},
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"tensorx/{model}", messages=[{"role": "user", "content": "ping"}], num_retries=0
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-tensorx-key"
    assert json.loads(request.content)["model"] == model
    rates: Final = litellm.model_cost[f"tensorx/{model}"]
    expected: Final = (
        (100 - cached) * rates["input_cost_per_token"]
        + cached * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert expected > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_tensorx_catalog_lists_full_ids_for_wildcard_routes() -> None:
    listed: Final = litellm.get_valid_models(custom_llm_provider="tensorx", check_provider_endpoint=False)
    assert "tensorx/z-ai/glm-5.3-flash" in listed
    assert "tensorx/deepseek/deepseek-v4.1-flash-1214" in listed
