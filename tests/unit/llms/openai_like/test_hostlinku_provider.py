import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

PRIORITY_MODELS: Final = (
    "deepseek-v4-1-flash",
    "deepseek-v4-1-flash-fast",
    "deepseek-v4-1-flash-hyper",
    "glm-5-3",
    "glm-5-3-flash",
    "glm-5-3-flash-hyper",
    "glm-5-3-hyper",
    "kimi-k3-1-pro-hyper",
    "kimi-k3-fast",
    "muse-spark-open-hyper",
)


@pytest.mark.parametrize("model", PRIORITY_MODELS)
def test_priority_model_uses_hostlinku_credentials(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str
) -> None:
    monkeypatch.setenv("HOSTLINKU_API_KEY", "hostlinku-test-key")
    name: Final = f"hostlinku/{model}"
    assert get_llm_provider(model=name) == (model, "hostlinku", "hostlinku-test-key", "https://api.hostlinku.com/v1")
    assert litellm.model_cost[name]["litellm_provider"] == "hostlinku"
    assert get_llm_provider(model=name, api_key="explicit-key", api_base="https://gateway.example/v1") == (
        model,
        "hostlinku",
        "explicit-key",
        "https://gateway.example/v1",
    )


def test_missing_hostlinku_key_does_not_send_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOSTLINKU_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-test-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://api.hostlinku.com/v1/chat/completions").respond(401)
        with pytest.raises(litellm.AuthenticationError, match="HOSTLINKU_API_KEY"):
            litellm.completion(
                model="hostlinku/glm-5-3-flash", messages=[{"role": "user", "content": "Hi"}], num_retries=0
            )
        assert not upstream.calls


@pytest.mark.parametrize("cached", [0, 80])
def test_priority_chat_bills_cached_input_once(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, cached: int
) -> None:
    monkeypatch.setenv("HOSTLINKU_API_KEY", "hostlinku-test-key")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.hostlinku.com/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "glm-5-3-flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            },
        )
        response: Final = litellm.completion(
            model="hostlinku/glm-5-3-flash", messages=[{"role": "user", "content": "Hi"}]
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer hostlinku-test-key"
    assert json.loads(request.content)["model"] == "glm-5-3-flash"
    expected: Final = ((100 - cached) * 0.17 + cached * 0.035 + 5 * 0.58) / 1_000_000
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)
