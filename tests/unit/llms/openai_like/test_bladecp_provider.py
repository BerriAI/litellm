import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.bladecp.com/api/v1/inference/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "bladecp/deepseek-ai/DeepSeek-V4-Flash"
_UPSTREAM_MODEL: Final = "deepseek-ai/DeepSeek-V4-Flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_bladecp",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _UPSTREAM_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from BladeCP", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}
_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text()
)
_BLADECP_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("bladecp/"))


def test_bladecp_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BLADECP_AI_KEY", "bladecp-test-key")
    monkeypatch.delenv("BLADECP_AI_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "bladecp", "bladecp-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://bladecp.env.example/v1", "bladecp-env-key"),
        (
            "https://bladecp.internal.example/v1",
            "bladecp-explicit-key",
            "https://bladecp.internal.example/v1",
            "bladecp-explicit-key",
        ),
    ),
)
def test_bladecp_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("BLADECP_AI_KEY", "bladecp-env-key")
    monkeypatch.setenv("BLADECP_AI_BASE", "https://bladecp.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("bladecp", expected_api_key, expected_api_base)


def test_bladecp_api_base_routes_an_unprefixed_model_to_bladecp(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BLADECP_AI_KEY", "bladecp-env-key")

    model, provider, api_key, _ = get_llm_provider(model=_UPSTREAM_MODEL, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (_UPSTREAM_MODEL, "bladecp", "bladecp-env-key")


def test_bladecp_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="bladecp-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer bladecp-test-key"
    assert body == {
        "model": _UPSTREAM_MODEL,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_completion_tokens": 64,
    }
    assert response.choices[0].message.content == "Hello from BladeCP"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_bladecp_reasoning_effort_reaches_a_model_that_declares_levels():
    model: Final = next(name for name in sorted(_BLADECP_ROWS) if _COST_MAP_ROWS[name].get("reasoning_effort_levels"))
    level: Final = _COST_MAP_ROWS[model]["reasoning_effort_levels"][0]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort=level,
            api_key="bladecp-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body == {
        "model": model.removeprefix("bladecp/"),
        "messages": [{"role": "user", "content": "Say hello"}],
        "reasoning_effort": level,
    }


@pytest.mark.asyncio
async def test_bladecp_thinking_is_dropped_for_a_model_that_takes_no_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
):
    model: Final = next(name for name in sorted(_BLADECP_ROWS) if not _COST_MAP_ROWS[name]["supports_reasoning"])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        await litellm.anthropic.messages.acreate(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            drop_params=True,
            api_key="bladecp-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {
        "model": model.removeprefix("bladecp/"),
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 2048,
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_bladecp_chat_cost_uses_the_cost_map_row():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="bladecp-test-key"
        )

    expected: Final = 10 * row["input_cost_per_token"] + 3 * row["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_bladecp_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="bladecp-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {"model": _UPSTREAM_MODEL, "messages": [{"role": "user", "content": "Say hello"}]}
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from BladeCP"


@pytest.mark.asyncio
async def test_bladecp_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="bladecp-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body == {
        "model": _UPSTREAM_MODEL,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
    }
    assert any(block.get("text") == "Hello from BladeCP" for block in response["content"])


@pytest.mark.usefixtures("local_model_cost_map")
def test_bladecp_wildcard_lists_every_bladecp_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _BLADECP_ROWS
    assert set(get_known_models_from_wildcard("bladecp/*")) == _BLADECP_ROWS
