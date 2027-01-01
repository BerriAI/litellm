import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

AINESTRA_MODELS: Final = (
    "claude-fable-5",
    "claude-opus-4-8",
    "deepseek-v4-pro",
    "glm-5.2",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "kimi-k3",
)


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_ainestra_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("AINESTRA_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://api.ainestracloud.com/v1/chat/completions").respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="AINESTRA_API_KEY"):
                await litellm.acompletion(
                    model="ainestra/gpt-5.6-sol",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="AINESTRA_API_KEY"):
                litellm.completion(
                    model="ainestra/gpt-5.6-sol",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        assert len(upstream.calls) == 0


@pytest.mark.parametrize("model", AINESTRA_MODELS)
def test_ainestra_resolves_environment_and_explicit_credentials(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("AINESTRA_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=f"ainestra/{model}") == (
        model,
        "ainestra",
        "fake-environment-key",
        "https://api.ainestracloud.com/v1",
    )
    assert get_llm_provider(
        model=f"ainestra/{model}",
        api_key="fake-explicit-key",
        api_base="https://gateway.example/v1",
    ) == (model, "ainestra", "fake-explicit-key", "https://gateway.example/v1")


@pytest.mark.parametrize("model", AINESTRA_MODELS)
def test_ainestra_chat_completion_routes_and_tracks_cost(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str
) -> None:
    monkeypatch.setenv("AINESTRA_API_KEY", "fake-environment-key")
    with respx.mock(assert_all_called=True) as upstream:
        route = upstream.post("https://api.ainestracloud.com/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-ainestra-test",
                "object": "chat.completion",
                "created": 1798090000,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            },
        )
        resp = litellm.completion(
            model=f"ainestra/{model}",
            messages=[{"role": "user", "content": "ping"}],
            num_retries=0,
        )
        assert route.called
        assert route.calls.last.request.headers["authorization"] == "Bearer fake-environment-key"
        sent = json.loads(route.calls.last.request.content)
        assert sent["model"] == model
        assert resp.choices[0].message.content == "ok"
        assert litellm.completion_cost(completion_response=resp, model=f"ainestra/{model}") > 0
