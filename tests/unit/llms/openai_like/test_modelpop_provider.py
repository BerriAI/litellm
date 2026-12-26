import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import _endpoint_matches_api_base, get_llm_provider
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_PRIMARY_PRICES: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_BACKUP_PRICES: Final = json.loads((_REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json").read_text())
_MODELPOP_ROWS: Final = tuple(
    key for key, row in _PRIMARY_PRICES.items() if isinstance(row, dict) and row.get("litellm_provider") == "modelpop"
)
_DEFAULT_API_BASE: Final = "https://modelpop.dev/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_RESPONSES_URL: Final = f"{_DEFAULT_API_BASE}/responses"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_MODEL: Final = "modelpop/claude-sonnet-5"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_modelpop",
    "object": "chat.completion",
    "created": 1_796_000_000,
    "model": "claude-sonnet-5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from ModelPop", "reasoning_content": "Say hi"},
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


def test_modelpop_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-test-key")
    monkeypatch.delenv("MODELPOP_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("claude-sonnet-5", "modelpop", "modelpop-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://modelpop.env.example/v1", "modelpop-env-key"),
        (
            "https://modelpop.internal.example/v1",
            "modelpop-explicit-key",
            "https://modelpop.internal.example/v1",
            "modelpop-explicit-key",
        ),
    ),
)
def test_modelpop_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-env-key")
    monkeypatch.setenv("MODELPOP_API_BASE", "https://modelpop.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("modelpop", expected_api_key, expected_api_base)


def test_modelpop_api_base_routes_an_unprefixed_model_to_modelpop(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-env-key")

    model, provider, api_key, _ = get_llm_provider(model="claude-sonnet-5", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("claude-sonnet-5", "modelpop", "modelpop-env-key")


def test_modelpop_untrusted_api_base_does_not_receive_env_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-env-key")
    monkeypatch.delenv("MODELPOP_API_BASE", raising=False)

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base="https://untrusted.example/v1", api_key=None
    )

    assert (provider, api_key, api_base) == ("modelpop", None, "https://untrusted.example/v1")


def test_modelpop_http_api_base_does_not_match_https_endpoint_or_receive_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-env-key")
    monkeypatch.delenv("MODELPOP_API_BASE", raising=False)

    assert _endpoint_matches_api_base(_DEFAULT_API_BASE, "http://modelpop.dev/v1") is False

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base="http://modelpop.dev/v1", api_key=None
    )

    assert (provider, api_key, api_base) == ("modelpop", None, "http://modelpop.dev/v1")


def test_modelpop_configured_api_base_env_still_receives_env_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MODELPOP_API_KEY", "modelpop-env-key")
    monkeypatch.setenv("MODELPOP_API_BASE", "https://modelpop.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base="https://modelpop.env.example/v1", api_key=None
    )

    assert (provider, api_key, api_base) == ("modelpop", "modelpop-env-key", "https://modelpop.env.example/v1")


def test_modelpop_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="modelpop-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer modelpop-test-key"
    assert body["model"] == "claude-sonnet-5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from ModelPop"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_modelpop_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _PRIMARY_PRICES[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="modelpop-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_modelpop_responses_request_goes_to_modelpop_natively():
    with respx.mock() as upstream:
        route: Final = upstream.post(_RESPONSES_URL).respond(
            200,
            json={
                "id": "resp_modelpop",
                "object": "response",
                "created_at": 1_796_000_000,
                "model": "claude-sonnet-5",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_modelpop",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello from ModelPop", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="modelpop-test-key")

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer modelpop-test-key"
    assert body["model"] == "claude-sonnet-5"
    assert body["input"] == "Say hello"
    assert response.output[0].content[0].text == "Hello from ModelPop"


@pytest.mark.asyncio
async def test_modelpop_anthropic_messages_request_goes_to_modelpop_natively(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200,
            json={
                "id": "msg_modelpop",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [{"type": "text", "text": "Hello from ModelPop"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="modelpop-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer modelpop-test-key"
    assert body["model"] == "claude-sonnet-5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response["content"][0]["text"] == "Hello from ModelPop"


@pytest.mark.usefixtures("local_model_cost_map")
def test_modelpop_wildcard_lists_every_modelpop_row():
    assert _MODELPOP_ROWS
    assert set(get_known_models_from_wildcard("modelpop/*")) == set(_MODELPOP_ROWS)


@pytest.mark.parametrize("model", _MODELPOP_ROWS)
def test_modelpop_catalog_row_matches_its_backup_and_fits_its_context(model: str):
    row: Final = _PRIMARY_PRICES[model]

    assert row == _BACKUP_PRICES[model]
    assert row["mode"] == "chat"
    assert 0 < row["max_output_tokens"] <= row["max_input_tokens"]
    assert row["input_cost_per_token"] > 0
    assert row["output_cost_per_token"] > 0
