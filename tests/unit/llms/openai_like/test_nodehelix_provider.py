import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://nodehelix.io/api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MESSAGES_URL: Final = f"{_DEFAULT_API_BASE}/messages"
_CHAT_MODEL: Final = "nodehelix/deepseek-v4.1-flash"
_REASONING_MODEL: Final = "nodehelix/deepseek-v4-pro"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_nodehelix",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-v4-pro",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from NodeHelix", "reasoning_content": "Say hi"},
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
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
_REPO_ROOT: Final = Path(litellm.__file__).parent.parent
_COST_MAP_ROWS: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_BACKUP_COST_MAP_ROWS: Final = json.loads(
    (Path(litellm.__file__).parent / "model_prices_and_context_window_backup.json").read_text()
)
_NODEHELIX_ROWS: Final = frozenset(name for name in _COST_MAP_ROWS if name.startswith("nodehelix/"))
_NODEHELIX_OFF_PEAK_ROWS: Final = tuple(
    sorted(name for name in _NODEHELIX_ROWS if "off_peak_pricing" in _COST_MAP_ROWS[name])
)
# NodeHelix peak windows are Monday-Friday 01:00-04:00 and 06:00-10:00 UTC; all other hours and weekends are off-peak.
# Read on 2026-12-18 from https://nodehelix.io/pricing.
_WEEKDAY_PEAK_START: Final = datetime(2026, 12, 18, 1, 0, tzinfo=timezone.utc)
_WEEKDAY_PEAK_SECOND_WINDOW: Final = datetime(2026, 12, 18, 6, 30, tzinfo=timezone.utc)
_WEEKDAY_OFF_PEAK_BEFORE_PEAK: Final = datetime(2026, 12, 18, 0, 59, tzinfo=timezone.utc)
_WEEKDAY_OFF_PEAK_MIDDAY_GAP: Final = datetime(2026, 12, 18, 4, 0, tzinfo=timezone.utc)
_WEEKDAY_OFF_PEAK_AFTER_PEAK: Final = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
_WEEKEND_OFF_PEAK: Final = datetime(2026, 12, 19, 2, 0, tzinfo=timezone.utc)


def test_nodehelix_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NODEHELIX_API_KEY", "nodehelix-test-key")
    monkeypatch.delenv("NODEHELIX_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key) == ("deepseek-v4.1-flash", "nodehelix", "nodehelix-test-key")
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://nodehelix.env.example/api/v1", "nodehelix-env-key"),
        (
            "https://nodehelix.internal.example/api/v1",
            "nodehelix-explicit-key",
            "https://nodehelix.internal.example/api/v1",
            "nodehelix-explicit-key",
        ),
    ),
)
def test_nodehelix_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
) -> None:
    monkeypatch.setenv("NODEHELIX_API_KEY", "nodehelix-env-key")
    monkeypatch.setenv("NODEHELIX_API_BASE", "https://nodehelix.env.example/api/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("nodehelix", expected_api_key, expected_api_base)


def test_nodehelix_api_base_routes_an_unprefixed_model_to_nodehelix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NODEHELIX_API_KEY", "nodehelix-env-key")

    model, provider, api_key, _ = get_llm_provider(model="deepseek-v4.1-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("deepseek-v4.1-flash", "nodehelix", "nodehelix-env-key")


def test_nodehelix_chat_completion_request() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_REASONING_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=64,
            max_completion_tokens=128,
            reasoning_effort="high",
            tools=[_WEATHER_TOOL],
            api_key="nodehelix-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer nodehelix-test-key"
    assert body["model"] == "deepseek-v4-pro"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 64
    assert body["max_completion_tokens"] == 128
    assert body["reasoning_effort"] == "high"
    assert body["tools"] == [_WEATHER_TOOL]
    assert response.choices[0].message.content == "Hello from NodeHelix"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_nodehelix_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate() -> None:
    row: Final = _COST_MAP_ROWS[_REASONING_MODEL]
    with respx.mock() as upstream:
        upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_REASONING_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="nodehelix-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", _NODEHELIX_OFF_PEAK_ROWS)
@pytest.mark.parametrize(
    ("timestamp", "is_off_peak"),
    (
        (_WEEKDAY_PEAK_START, False),
        (_WEEKDAY_PEAK_SECOND_WINDOW, False),
        (_WEEKDAY_OFF_PEAK_BEFORE_PEAK, True),
        (_WEEKDAY_OFF_PEAK_MIDDAY_GAP, True),
        (_WEEKDAY_OFF_PEAK_AFTER_PEAK, True),
        (_WEEKEND_OFF_PEAK, True),
    ),
)
def test_nodehelix_time_of_day_pricing_switches_between_peak_and_off_peak(
    model: str, timestamp: datetime, is_off_peak: bool
) -> None:
    row: Final = _COST_MAP_ROWS[model]
    rates: Final = row["off_peak_pricing"] if is_off_peak else row
    response: Final = ModelResponse(
        model=model.removeprefix("nodehelix/"),
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=3,
            total_tokens=13,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=4),
        ),
    )
    expected: Final = (
        6 * rates["input_cost_per_token"]
        + 4 * rates["cache_read_input_token_cost"]
        + 3 * rates["output_cost_per_token"]
    )

    with pinned_billing_time(timestamp):
        actual: Final = litellm.completion_cost(completion_response=response, model=model)

    assert actual == pytest.approx(expected)


@pytest.mark.asyncio
async def test_nodehelix_anthropic_messages_request_goes_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200,
            json={
                "id": "msg_nodehelix",
                "type": "message",
                "role": "assistant",
                "model": "deepseek-v4.1-flash",
                "content": [{"type": "text", "text": "Hello from NodeHelix Messages"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="nodehelix-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _MESSAGES_URL
    assert request.headers["authorization"] == "Bearer nodehelix-test-key"
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert response["content"][0]["text"] == "Hello from NodeHelix Messages"


def test_nodehelix_responses_request_is_bridged_to_chat_completions() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(model=_CHAT_MODEL, input="Say hello", api_key="nodehelix-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from NodeHelix"


@pytest.mark.usefixtures("local_model_cost_map")
def test_nodehelix_provider_defaults_and_row_capability_overrides() -> None:
    assert litellm.supports_function_calling("uncatalogued-model", custom_llm_provider="nodehelix") is True
    assert litellm.supports_function_calling("nodehelix/seed-2.0-mini") is False
    assert litellm.supports_function_calling("nodehelix/deepseek-v4.1-flash") is True
    assert litellm.supports_reasoning("nodehelix/deepseek-v4-pro") is True
    assert litellm.supports_reasoning("nodehelix/seed-2.0-mini") is False


@pytest.mark.usefixtures("local_model_cost_map")
def test_nodehelix_wildcard_lists_every_nodehelix_row() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert _NODEHELIX_ROWS
    assert set(get_known_models_from_wildcard("nodehelix/*")) == _NODEHELIX_ROWS


def test_nodehelix_catalog_includes_rows_and_off_peak_rows() -> None:
    assert _NODEHELIX_ROWS
    assert _NODEHELIX_OFF_PEAK_ROWS


@pytest.mark.parametrize("model", sorted(_NODEHELIX_ROWS))
def test_nodehelix_catalog_row_matches_backup_and_has_valid_limits(model: str) -> None:
    row: Final = _COST_MAP_ROWS[model]
    assert row == _BACKUP_COST_MAP_ROWS[model]
    assert row["litellm_provider"] == "nodehelix"
    assert row["mode"] == "chat"
    assert 0 < row["max_output_tokens"] <= row["max_input_tokens"]
    assert 0 < row["cache_read_input_token_cost"] < row["input_cost_per_token"]
    assert row["output_cost_per_token"] > 0


def test_nodehelix_is_available_in_add_model_form() -> None:
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    nodehelix: Final = next(provider for provider in providers if provider["litellm_provider"] == "nodehelix")

    assert nodehelix["provider"] == "NODEHELIX"
    assert nodehelix["default_model_placeholder"] in _NODEHELIX_ROWS
    assert {field["key"]: field["required"] for field in nodehelix["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_nodehelix_supported_endpoints() -> None:
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = _REPO_ROOT / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["nodehelix"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["nodehelix"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS
