import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.utils import ProviderConfigManager

_DEFAULT_API_BASE: Final = "https://attested.lebrel.ai/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_IMAGE_GENERATIONS_URL: Final = f"{_DEFAULT_API_BASE}/images/generations"
_CHAT_MODEL: Final = "lebrel/lebrel/deepseek-v4.1-flash-uncensored"
_IMAGE_MODEL: Final = "lebrel/lebrel/chroma1-hd"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_lebrel",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "lebrel/deepseek-v4.1-flash-uncensored",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Lebrel", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_IMAGE: Final = {"created": 1_790_000_000, "data": [{"b64_json": "UklGRg=="}]}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_LEBREL_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("lebrel/"))


def test_lebrel_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LEBREL_API_KEY", "lebrel-test-key")
    monkeypatch.delenv("LEBREL_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("lebrel/deepseek-v4.1-flash-uncensored", "lebrel", "lebrel-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://lebrel.env.example/v1", "lebrel-env-key"),
        (
            "https://lebrel.internal.example/v1",
            "lebrel-explicit-key",
            "https://lebrel.internal.example/v1",
            "lebrel-explicit-key",
        ),
    ),
)
def test_lebrel_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("LEBREL_API_KEY", "lebrel-env-key")
    monkeypatch.setenv("LEBREL_API_BASE", "https://lebrel.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("lebrel", expected_api_key, expected_api_base)


def test_lebrel_api_base_routes_an_unprefixed_model_to_lebrel(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LEBREL_API_KEY", "lebrel-env-key")

    model, provider, api_key, _ = get_llm_provider(model="z-ai/glm-5.3-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("z-ai/glm-5.3-flash", "lebrel", "lebrel-env-key")


def test_lebrel_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="lebrel-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer lebrel-test-key"
    assert body["model"] == "lebrel/deepseek-v4.1-flash-uncensored"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "Hello from Lebrel"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_lebrel_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="lebrel-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_lebrel_image_generation_request_and_cost():
    with respx.mock() as upstream:
        route: Final = upstream.post(_IMAGE_GENERATIONS_URL).respond(200, json=_IMAGE)
        response: Final = litellm.image_generation(
            model=_IMAGE_MODEL, prompt="A lighthouse at dawn", size="1024x1024", api_key="lebrel-test-key"
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer lebrel-test-key"
    assert body["model"] == "lebrel/chroma1-hd"
    assert body["prompt"] == "A lighthouse at dawn"
    assert response.data[0].b64_json == "UklGRg=="
    assert litellm.completion_cost(
        completion_response=response, model=_IMAGE_MODEL, call_type="image_generation"
    ) == pytest.approx(_COST_MAP_ROWS[_IMAGE_MODEL]["output_cost_per_image"])


def test_lebrel_responses_requests_go_to_the_native_responses_endpoint():
    config: Final = ProviderConfigManager.get_provider_responses_api_config(provider="lebrel", model=_CHAT_MODEL)

    assert config is not None
    assert config.custom_llm_provider == "lebrel"
    assert config.get_complete_url(api_base=None, litellm_params={}) == f"{_DEFAULT_API_BASE}/responses"


@pytest.mark.asyncio
async def test_lebrel_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="lebrel-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "lebrel/deepseek-v4.1-flash-uncensored"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Lebrel" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_lebrel_wildcard_lists_every_lebrel_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _LEBREL_ROWS
    assert set(get_known_models_from_wildcard("lebrel/*")) == _LEBREL_ROWS
