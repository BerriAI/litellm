import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://gateway.voight.xyz/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "voight/z-ai/glm-5.4"
_FREE_MODEL: Final = "voight/qwen/qwen3.8-27b"
_CHAT_COMPLETION: Final = {
    "id": "gen-voight",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "z-ai/glm-5.4",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Voight", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_VOIGHT_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("voight/"))


def test_voight_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOIGHT_API_KEY", "voight-test-key")
    monkeypatch.delenv("VOIGHT_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("z-ai/glm-5.4", "voight", "voight-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://voight.env.example/v1", "voight-env-key"),
        (
            "https://voight.internal.example/v1",
            "voight-explicit-key",
            "https://voight.internal.example/v1",
            "voight-explicit-key",
        ),
    ),
)
def test_voight_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("VOIGHT_API_KEY", "voight-env-key")
    monkeypatch.setenv("VOIGHT_API_BASE", "https://voight.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("voight", expected_api_key, expected_api_base)


def test_voight_api_base_routes_an_unprefixed_model_to_voight(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOIGHT_API_KEY", "voight-env-key")

    model, provider, api_key, _ = get_llm_provider(model="z-ai/glm-5.4", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("z-ai/glm-5.4", "voight", "voight-env-key")


def test_voight_chat_completion_request_sends_max_tokens():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="voight-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer voight-test-key"
    assert body["model"] == "z-ai/glm-5.4"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Voight"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_voight_chat_cost_uses_the_cost_map_row():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="voight-test-key"
        )

    expected: Final = 10 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert expected > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_voight_free_model_costs_nothing():
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json={**_CHAT_COMPLETION, "model": "qwen/qwen3.8-27b"})
        response: Final = litellm.completion(
            model=_FREE_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="voight-test-key"
        )

    assert litellm.completion_cost(completion_response=response) == 0


def test_voight_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="voight-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "z-ai/glm-5.4"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Voight"


@pytest.mark.asyncio
async def test_voight_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="voight-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "z-ai/glm-5.4"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Voight" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_voight_wildcard_lists_every_voight_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert len(_VOIGHT_ROWS) == 20
    assert set(get_known_models_from_wildcard("voight/*")) == _VOIGHT_ROWS
