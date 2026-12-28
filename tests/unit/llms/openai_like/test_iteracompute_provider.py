import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

_DEFAULT_API_BASE: Final = "https://api.iteracompute.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"

_CHAT_MODEL: Final = "iteracompute/deepseek/deepseek-v4.1-flash"
_CLAUDE_MODEL: Final = "iteracompute/anthropic/claude-sonnet-5-6"
_OPENAI_MODEL: Final = "iteracompute/openai/gpt-6.3-astra"
_AUTO_MODEL: Final = "iteracompute/Auto"

_REPO_ROOT: Final = Path(litellm.__file__).parent.parent
_COST_MAP_ROWS: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_BACKUP_COST_MAP_ROWS: Final = json.loads(
    (_REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json").read_text()
)
_ITERACOMPUTE_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("iteracompute/"))

_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_iteracompute",
    "object": "chat.completion",
    "created": 1_798_000_000,
    "model": "deepseek/deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from IteraCompute", "reasoning_content": "Greet user"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {"cached_tokens": 60},
    },
}


def test_iteracompute_json_config_and_endpoints() -> None:
    provider: Final = JSONProviderRegistry.get("iteracompute")
    assert provider is not None
    assert provider.base_url == _DEFAULT_API_BASE
    assert provider.api_key_env == "ITERACOMPUTE_API_KEY"
    assert provider.api_base_env == "ITERACOMPUTE_API_BASE"
    assert provider.constraints.get("cache_control_ttl") is True
    assert list(provider.supported_endpoints) == ["/v1/chat/completions", "/v1/responses", "/v1/messages"]


@pytest.mark.parametrize(
    ("model", "expected_upstream"),
    (
        (_CHAT_MODEL, "deepseek/deepseek-v4.1-flash"),
        (_CLAUDE_MODEL, "anthropic/claude-sonnet-5-6"),
        (_OPENAI_MODEL, "openai/gpt-6.3-astra"),
        (_AUTO_MODEL, "Auto"),
    ),
)
def test_iteracompute_resolves_default_api_base_and_env_key(
    monkeypatch: pytest.MonkeyPatch, model: str, expected_upstream: str
) -> None:
    monkeypatch.setenv("ITERACOMPUTE_API_KEY", "ic-env-key")
    monkeypatch.delenv("ITERACOMPUTE_API_BASE", raising=False)

    resolved_model, provider, api_key, api_base = get_llm_provider(model=model)

    assert (resolved_model, provider, api_key, api_base) == (
        expected_upstream,
        "iteracompute",
        "ic-env-key",
        _DEFAULT_API_BASE,
    )


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://iteracompute.env.example/v1", "ic-env-key"),
        (
            "https://iteracompute.explicit.example/v1",
            "ic-explicit-key",
            "https://iteracompute.explicit.example/v1",
            "ic-explicit-key",
        ),
    ),
)
def test_iteracompute_credentials_prefer_explicit_values_over_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("ITERACOMPUTE_API_KEY", "ic-env-key")
    monkeypatch.setenv("ITERACOMPUTE_API_BASE", "https://iteracompute.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("iteracompute", expected_api_key, expected_api_base)


@pytest.mark.parametrize("unprefixed_model", ("Auto", "z-ai/glm-5.3-flash"))
def test_iteracompute_api_base_routes_unprefixed_model(monkeypatch: pytest.MonkeyPatch, unprefixed_model: str) -> None:
    monkeypatch.setenv("ITERACOMPUTE_API_KEY", "ic-env-key")

    model, provider, api_key, _ = get_llm_provider(model=unprefixed_model, api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == (unprefixed_model, "iteracompute", "ic-env-key")


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_iteracompute_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("ITERACOMPUTE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-env-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="ITERACOMPUTE_API_KEY"):
                await litellm.acompletion(
                    model=_CHAT_MODEL,
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="ITERACOMPUTE_API_KEY"):
                litellm.completion(
                    model=_CHAT_MODEL,
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        assert len(upstream.calls) == 0


def test_iteracompute_chat_completion_forwards_model_and_tools() -> None:
    tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=128,
            tools=[tool],
            tool_choice="auto",
            api_key="ic-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ic-test-key"
    assert body["model"] == "deepseek/deepseek-v4.1-flash"
    assert body["max_tokens"] == 128
    assert body["tools"] == [tool]
    assert body["tool_choice"] == "auto"
    assert response.choices[0].message.content == "Hello from IteraCompute"
    assert response.choices[0].message.reasoning_content == "Greet user"


def test_iteracompute_responses_routes_natively_without_chat_bridge(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("ITERACOMPUTE_API_KEY", "ic-test-key")
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(_RESPONSES_URL).respond(
            200,
            json={
                "id": "resp_iteracompute",
                "object": "response",
                "created_at": 1_798_000_000,
                "model": "openai/gpt-6.3-astra",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_iteracompute",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 2, "total_tokens": 14},
            },
        )
        response: Final = litellm.responses(model=_OPENAI_MODEL, input="ping", reasoning={"effort": "medium"})

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ic-test-key"
    assert body["model"] == "openai/gpt-6.3-astra"
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_iteracompute_anthropic_messages_routes_natively_and_preserves_cache_ttl(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("ITERACOMPUTE_API_KEY", "ic-test-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200,
            json={
                "id": "msg_iteracompute",
                "type": "message",
                "role": "assistant",
                "model": "anthropic/claude-sonnet-5-6",
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CLAUDE_MODEL,
            system=[{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=256,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer ic-test-key"
    assert body["model"] == "anthropic/claude-sonnet-5-6"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert response["content"][0]["text"] == "pong"


def test_iteracompute_cost_map_rows_are_valid_and_synced_with_backup() -> None:
    assert len(_ITERACOMPUTE_ROWS) == 31
    assert _AUTO_MODEL in _ITERACOMPUTE_ROWS
    assert _CHAT_MODEL in _ITERACOMPUTE_ROWS
    assert _CLAUDE_MODEL in _ITERACOMPUTE_ROWS
    assert _OPENAI_MODEL in _ITERACOMPUTE_ROWS

    for model_name in _ITERACOMPUTE_ROWS:
        row: Final = _COST_MAP_ROWS[model_name]
        assert _BACKUP_COST_MAP_ROWS[model_name] == row
        assert row["litellm_provider"] == "iteracompute"
        assert row["mode"] == "chat"
        assert row["max_input_tokens"] > 0
        assert row["max_output_tokens"] > 0
        assert row["input_cost_per_token"] > 0
        assert row["output_cost_per_token"] > 0
        if "cache_read_input_token_cost" in row:
            assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
            assert row["supports_prompt_caching"] is True


def test_iteracompute_public_provider_fields_metadata() -> None:
    fields_path: Final = _REPO_ROOT / "litellm" / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    entry: Final = next((p for p in providers if p["litellm_provider"] == "iteracompute"), None)
    assert entry is not None
    assert entry["provider"] == "ITERACOMPUTE"
    assert entry["provider_display_name"] == "IteraCompute"
    assert entry["default_model_placeholder"] == _CHAT_MODEL
    fields: Final = {f["key"]: f for f in entry["credential_fields"]}
    assert fields["api_base"]["placeholder"] == _DEFAULT_API_BASE
    assert fields["api_base"]["required"] is False
    assert fields["api_key"]["required"] is True
    assert fields["api_key"]["field_type"] == "password"


@pytest.mark.usefixtures("local_model_cost_map")
def test_iteracompute_chat_cost_bills_cached_prompt_tokens() -> None:
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="ic-test-key",
        )

    expected: Final = (
        40 * row["input_cost_per_token"] + 60 * row["cache_read_input_token_cost"] + 20 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_iteracompute_wildcard_lists_every_iteracompute_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _ITERACOMPUTE_ROWS
    assert set(get_known_models_from_wildcard("iteracompute/*")) == _ITERACOMPUTE_ROWS


@pytest.mark.usefixtures("local_model_cost_map")
def test_iteracompute_tiered_pricing_switches_above_context_threshold() -> None:
    model: Final = "iteracompute/anthropic/claude-haiku-5-5"
    low_prompt, low_completion = litellm.cost_per_token(model=model, prompt_tokens=10_000, completion_tokens=1_000)
    high_prompt, high_completion = litellm.cost_per_token(model=model, prompt_tokens=150_000, completion_tokens=1_000)

    assert (low_prompt, low_completion) == pytest.approx((10_000 * 1e-7, 1_000 * 5e-7))
    assert (high_prompt, high_completion) == pytest.approx((150_000 * 5e-7, 1_000 * 2.5e-6))
