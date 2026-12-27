import json
from typing import Final

import pytest
import respx

import litellm
from litellm.types.utils import LlmProviders

_BASE: Final = "https://gateway.api429.com/v1"
_ROUTE: Final = "api429/claude-sonnet-5-6"


def test_api429_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API429_API_KEY", "test-api429-key")
    monkeypatch.delenv("API429_API_BASE", raising=False)

    model, custom_llm_provider, dynamic_api_key, api_base = litellm.get_llm_provider(model=_ROUTE)

    assert model == "claude-sonnet-5-6"
    assert custom_llm_provider == LlmProviders.API429.value
    assert dynamic_api_key == "test-api429-key"
    assert api_base == _BASE


def test_api429_completion_uses_gateway_base_url(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("API429_API_KEY", "test-api429-key")
    monkeypatch.delenv("API429_API_BASE", raising=False)

    route: Final = respx_mock.post(f"{_BASE}/chat/completions").respond(
        json={
            "id": "chatcmpl-api429",
            "object": "chat.completion",
            "created": 1,
            "model": "claude-sonnet-5-6",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
    )

    response = litellm.completion(
        model=_ROUTE,
        messages=[{"role": "user", "content": "ping"}],
    )

    assert response.choices[0].message.content == "ok"
    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer test-api429-key"
    assert json.loads(route.calls.last.request.content)["model"] == "claude-sonnet-5-6"


@pytest.mark.usefixtures("local_model_cost_map")
def test_api429_models_registered_in_cost_map() -> None:
    assert _ROUTE in litellm.api429_models
    info = litellm.get_model_info(_ROUTE)
    assert info["litellm_provider"] == "api429"
    assert info["input_cost_per_token"] == pytest.approx(6e-07)
    assert info["output_cost_per_token"] == pytest.approx(3e-06)
