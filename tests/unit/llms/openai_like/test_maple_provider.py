import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

_DEFAULT_API_BASE: Final = "http://127.0.0.1:8080/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_CHAT_MODEL: Final = "maple/gpt-oss-120b"
_EMBEDDING_MODEL: Final = "maple/qwen-embed-text"

_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_maple",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "gpt-oss-120b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "MAPLE_OK"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}

_EMBEDDING: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "qwen-embed-text",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}


def test_maple_model_uses_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAPLE_API_KEY", "maple-test-key")
    monkeypatch.delenv("MAPLE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == (
        "gpt-oss-120b",
        "maple",
        "maple-test-key",
        _DEFAULT_API_BASE,
    )


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "http://127.0.0.1:9090/v1", "maple-env-key"),
        (
            "http://maple.internal:8080/v1",
            "maple-explicit-key",
            "http://maple.internal:8080/v1",
            "maple-explicit-key",
        ),
    ),
)
def test_maple_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("MAPLE_API_KEY", "maple-env-key")
    monkeypatch.setenv("MAPLE_API_BASE", "http://127.0.0.1:9090/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("maple", expected_api_key, expected_api_base)


def test_maple_loopback_base_url_does_not_autodetect_unprefixed_calls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAPLE_API_KEY", "maple-env-key")

    assert JSONProviderRegistry.get_by_base_url(_DEFAULT_API_BASE) is None
    assert JSONProviderRegistry.get_by_base_url("http://localhost:8080/v1") is None

    _, provider, _, _ = get_llm_provider(model="gpt-4o", api_base=_DEFAULT_API_BASE)
    assert provider != "maple"


def test_maple_missing_key_rejects_before_openai_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MAPLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        with pytest.raises(litellm.AuthenticationError, match="MAPLE_API_KEY"):
            litellm.completion(
                model=_CHAT_MODEL,
                messages=[{"role": "user", "content": "Reply exactly MAPLE_OK"}],
            )

    assert route.call_count == 0


def test_maple_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Reply exactly MAPLE_OK"}],
            max_tokens=256,
            api_key="maple-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer maple-test-key"
    assert body["model"] == "gpt-oss-120b"
    assert body["max_tokens"] == 256
    assert response.choices[0].message.content == "MAPLE_OK"


def test_maple_chat_completion_respects_api_base_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAPLE_API_KEY", "maple-env-key")
    monkeypatch.setenv("MAPLE_API_BASE", "http://127.0.0.1:9090/v1")

    with respx.mock() as upstream:
        route: Final = upstream.post("http://127.0.0.1:9090/v1/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Reply exactly MAPLE_OK"}],
        )

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer maple-env-key"
    assert response.choices[0].message.content == "MAPLE_OK"


def test_maple_embedding_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING)
        response: Final = litellm.embedding(
            model=_EMBEDDING_MODEL,
            input=["hello maple"],
            api_key="maple-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer maple-test-key"
    assert body["model"] == "qwen-embed-text"
    assert body["input"] == ["hello maple"]
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]

def test_maple_rounds_reasoning_effort_to_declared_levels(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    local_map = GetModelCostMap.load_local_model_cost_map()
    assert "maple/gpt-oss-120b" in local_map
    monkeypatch.setitem(litellm.model_cost, "maple/gpt-oss-120b", local_map["maple/gpt-oss-120b"])
    monkeypatch.setattr(GetModelCostMap, "loaded_model_cost_map", classmethod(lambda cls: local_map))

    config = ProviderConfigManager.get_provider_chat_config(
        model="gpt-oss-120b",
        provider=LlmProviders.MAPLE,
    )
    assert config is not None
    # maple/gpt-oss-120b declares ["low", "medium", "high"], so "xhigh" should round to "high"
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-oss-120b",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "high"