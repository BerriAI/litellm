import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final

import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm._internal_context import call_started_at, pinned_billing_time
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.proxy.public_endpoints import router as public_router
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://api.nodecode.ai/v1"
_MODEL: Final = "nodecode/nodecode-cyber-v1"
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
NODECODE_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("nodecode/")))
# Nodecode bills every token 50% less from Friday 00:00 to Monday 00:00 Amsterdam time. Read on 2026-12-02 from
# https://nodecode.ai/docs/pricing
_WEEKDAY_MOMENTS: Final = {
    "thu 23:59 cet": datetime(2026, 12, 3, 22, 59, tzinfo=timezone.utc),
    "mon 00:00 cet": datetime(2026, 12, 6, 23, 0, tzinfo=timezone.utc),
    "thu 23:59 cest": datetime(2026, 7, 2, 21, 59, tzinfo=timezone.utc),
}
_WEEKEND_MOMENTS: Final = {
    "fri 00:00 cet": datetime(2026, 12, 3, 23, 0, tzinfo=timezone.utc),
    "sun 23:59 cet": datetime(2026, 12, 6, 22, 59, tzinfo=timezone.utc),
    "fri 00:00 cest": datetime(2026, 7, 2, 22, 0, tzinfo=timezone.utc),
}


# Nodecode bills cached input at four times the cached price on a request with more than 262,144 input tokens.
# Read on 2026-12-02 from https://nodecode.ai/docs/pricing
_LONG_PROMPT_FLOOR: Final = 262_144
_SHORT_PROMPT: Final = 200_000
_CACHED: Final = 80_000
_COMPLETION: Final = 100_000
_CYBER_WEEKDAY_SHORT_CACHED: Final = 9e-09
_CYBER_WEEKDAY_LONG_CACHED: Final = 3.6e-08
_CYBER_WEEKEND_SHORT_CACHED: Final = 4.5e-09
_CYBER_WEEKEND_LONG_CACHED: Final = 1.8e-08


def _cost(model: str, started: datetime, prompt_tokens: int, completed: datetime | None = None) -> float:
    with call_started_at(started), pinned_billing_time(started if completed is None else completed):
        return litellm.completion_cost(
            completion_response=ModelResponse(
                model=model,
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=_COMPLETION,
                    total_tokens=prompt_tokens + _COMPLETION,
                    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=_CACHED),
                ),
            ),
            model=model,
            custom_llm_provider="nodecode",
        )


def _expected_cost(
    rates: dict[str, float], prompt_tokens: int, cache_read_key: str = "cache_read_input_token_cost"
) -> float:
    return (
        (prompt_tokens - _CACHED) * rates["input_cost_per_token"]
        + _CACHED * rates[cache_read_key]
        + _COMPLETION * rates["output_cost_per_token"]
    )


def _public_client() -> TestClient:
    app: Final = FastAPI()
    app.include_router(public_router)
    return TestClient(app)


def test_nodecode_is_listed_as_a_supported_provider():
    response: Final = _public_client().get("/public/providers")

    assert response.status_code == 200
    assert "nodecode" in response.json()


def test_nodecode_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test-key")
    monkeypatch.delenv("NODECODE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "nodecode-cyber-v1"
    assert provider == "nodecode"
    assert api_key == "sk-nc-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_nodecode_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env-key")
    monkeypatch.setenv("NODECODE_API_BASE", "https://nodecode.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base="https://nodecode.internal.example/v1",
        api_key="sk-nc-explicit-key",
    )

    assert provider == "nodecode"
    assert api_key == "sk-nc-explicit-key"
    assert api_base == "https://nodecode.internal.example/v1"


def test_nodecode_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env-key")
    monkeypatch.setenv("NODECODE_API_BASE", "https://nodecode.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=_MODEL,
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "nodecode"
    assert api_base == "https://nodecode.env.example/v1"


def test_nodecode_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="nodecode-cyber-v1",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "nodecode-cyber-v1"
    assert provider == "nodecode"
    assert api_key == "sk-nc-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", NODECODE_MODELS)
def test_nodecode_model_capabilities(model: str):
    from litellm.utils import (
        supports_function_calling,
        supports_prompt_caching,
        supports_reasoning,
        supports_response_schema,
        supports_tool_choice,
        supports_vision,
    )

    entry: Final = litellm.model_cost[model]
    model_info: Final = litellm.get_model_info(model)

    assert model_info["max_tokens"] == entry["max_output_tokens"]
    assert model_info["litellm_provider"] == "nodecode"
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_tool_choice(model) is entry["supports_tool_choice"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_prompt_caching(model) is entry["supports_prompt_caching"]
    assert supports_response_schema(model) is entry["supports_response_schema"]
    assert supports_vision(model) is ("image" in entry["supported_modalities"])


@pytest.mark.parametrize("model", NODECODE_MODELS)
def test_nodecode_model_info_keeps_cost_map_flags_when_provider_is_passed_separately(model: str):
    entry: Final = litellm.model_cost[model]
    model_info: Final = litellm.get_model_info(model=model.removeprefix("nodecode/"), custom_llm_provider="nodecode")

    assert model_info["supports_function_calling"] is entry["supports_function_calling"]
    assert model_info["supports_reasoning"] is entry["supports_reasoning"]


@pytest.mark.parametrize("model", NODECODE_MODELS)
@pytest.mark.parametrize("moment", _WEEKDAY_MOMENTS.values(), ids=_WEEKDAY_MOMENTS.keys())
def test_nodecode_bills_the_listed_rate_on_weekdays(model: str, moment: datetime):
    assert _cost(model, moment, _SHORT_PROMPT) == pytest.approx(
        _expected_cost(litellm.model_cost[model], _SHORT_PROMPT)
    )


@pytest.mark.parametrize("model", NODECODE_MODELS)
@pytest.mark.parametrize("moment", _WEEKEND_MOMENTS.values(), ids=_WEEKEND_MOMENTS.keys())
def test_nodecode_bills_the_off_peak_rate_on_amsterdam_weekends(model: str, moment: datetime):
    off_peak: Final = litellm.model_cost[model]["off_peak_pricing"]

    assert _expected_cost(off_peak, _SHORT_PROMPT) < _expected_cost(litellm.model_cost[model], _SHORT_PROMPT)
    assert _cost(model, moment, _SHORT_PROMPT) == pytest.approx(_expected_cost(off_peak, _SHORT_PROMPT))


@pytest.mark.parametrize("moment", _WEEKDAY_MOMENTS.values(), ids=_WEEKDAY_MOMENTS.keys())
@pytest.mark.parametrize(
    ("prompt_tokens", "cache_read_key"),
    (
        (_LONG_PROMPT_FLOOR, "cache_read_input_token_cost"),
        (_LONG_PROMPT_FLOOR + 1, f"cache_read_input_token_cost_above_{_LONG_PROMPT_FLOOR}_tokens"),
    ),
    ids=("at the floor", "over the floor"),
)
def test_nodecode_cyber_bills_cached_input_over_262144_prompt_tokens_at_the_long_prompt_rate(
    moment: datetime, prompt_tokens: int, cache_read_key: str
):
    row: Final = litellm.model_cost[_MODEL]

    assert row[f"cache_read_input_token_cost_above_{_LONG_PROMPT_FLOOR}_tokens"] > row["cache_read_input_token_cost"]
    assert _cost(_MODEL, moment, prompt_tokens) == pytest.approx(_expected_cost(row, prompt_tokens, cache_read_key))


@pytest.mark.parametrize(
    ("moment", "prompt_tokens", "off_peak", "cached_rate"),
    (
        (_WEEKDAY_MOMENTS["thu 23:59 cet"], _SHORT_PROMPT, False, _CYBER_WEEKDAY_SHORT_CACHED),
        (_WEEKDAY_MOMENTS["thu 23:59 cet"], _LONG_PROMPT_FLOOR + 1, False, _CYBER_WEEKDAY_LONG_CACHED),
        (_WEEKEND_MOMENTS["fri 00:00 cet"], _SHORT_PROMPT, True, _CYBER_WEEKEND_SHORT_CACHED),
        (_WEEKEND_MOMENTS["fri 00:00 cet"], _LONG_PROMPT_FLOOR + 1, True, _CYBER_WEEKEND_LONG_CACHED),
        (_WEEKEND_MOMENTS["sun 23:59 cet"], _LONG_PROMPT_FLOOR + 1, True, _CYBER_WEEKEND_LONG_CACHED),
    ),
    ids=("weekday short", "weekday long", "weekend short", "weekend long", "sunday long"),
)
def test_nodecode_cyber_bills_cached_input_at_the_listed_rate_for_its_day_and_prompt_size(
    moment: datetime, prompt_tokens: int, off_peak: bool, cached_rate: float
):
    row: Final = litellm.model_cost[_MODEL]
    rates: Final = row["off_peak_pricing"] if off_peak else row

    assert _cost(_MODEL, moment, prompt_tokens) == pytest.approx(
        (prompt_tokens - _CACHED) * rates["input_cost_per_token"]
        + _CACHED * cached_rate
        + _COMPLETION * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("model", NODECODE_MODELS)
@pytest.mark.parametrize(
    ("started", "completed", "off_peak"),
    (
        (_WEEKEND_MOMENTS["sun 23:59 cet"], _WEEKDAY_MOMENTS["mon 00:00 cet"] + timedelta(minutes=5), True),
        (_WEEKDAY_MOMENTS["thu 23:59 cet"], _WEEKEND_MOMENTS["fri 00:00 cet"] + timedelta(minutes=5), False),
    ),
    ids=("starts on the weekend, completes on monday", "starts on thursday, completes on the weekend"),
)
def test_nodecode_bills_a_call_at_the_rate_in_force_when_it_started(
    model: str, started: datetime, completed: datetime, off_peak: bool
):
    row: Final = litellm.model_cost[model]

    assert _cost(model, started, _SHORT_PROMPT, completed) == pytest.approx(
        _expected_cost(row["off_peak_pricing"] if off_peak else row, _SHORT_PROMPT)
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_nodecode_wildcard_expands_to_every_nodecode_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("nodecode/*")) == set(NODECODE_MODELS)


def test_nodecode_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("nodecode/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("nodecode/a-model-not-in-the-cost-map") is True


def test_nodecode_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    nodecode_entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("nodecode/")}

    assert nodecode_entries
    assert tuple(sorted(nodecode_entries)) == NODECODE_MODELS
    assert nodecode_entries == {name: backup[name] for name in nodecode_entries}


def test_nodecode_is_available_in_add_model_form():
    response: Final = _public_client().get("/public/providers/fields")
    nodecode: Final = next(provider for provider in response.json() if provider["litellm_provider"] == "nodecode")

    assert nodecode["provider"] == "NODECODE"
    assert nodecode["provider_display_name"] == "Nodecode"
    assert nodecode["default_model_placeholder"] in NODECODE_MODELS
    assert {field["key"]: field["required"] for field in nodecode["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_nodecode_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"
    backup: Final = json.loads(backup_path.read_text())["providers"]["nodecode"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["nodecode"]["endpoints"]

    response: Final = _public_client().get("/public/endpoints")
    served: Final = {
        endpoint["key"]: any(provider["slug"] == "nodecode" for provider in endpoint["providers"])
        for endpoint in response.json()["endpoints"]
    }

    assert backup == root
    assert {endpoint: served.get(endpoint, False) for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


@pytest.mark.parametrize("reasoning_effort", ["none", "max"])
def test_nodecode_chat_completion_request(reasoning_effort: str):
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl_nodecode",
                "object": "chat.completion",
                "created": 1_789_550_000,
                "model": "nodecode-cyber-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from Nodecode",
                            "reasoning_content": "Say hi",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
            api_key="sk-nc-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == f"{_DEFAULT_API_BASE}/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-nc-test-key"
    assert body["model"] == "nodecode-cyber-v1"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == reasoning_effort
    assert response.choices[0].message.content == "Hello from Nodecode"
    assert response.choices[0].message.reasoning_content == "Say hi"


def test_nodecode_responses_request_goes_to_native_responses_without_storing():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/responses").respond(
            200,
            json={
                "id": "resp_nodecode",
                "object": "response",
                "created_at": 1_789_550_000,
                "model": "nodecode-cyber-v1",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_nodecode",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello from Nodecode", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.responses(
            model=_MODEL,
            input="Say hello",
            store=True,
            api_key="sk-nc-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == f"{_DEFAULT_API_BASE}/responses"
    assert request.headers["authorization"] == "Bearer sk-nc-test-key"
    assert body["model"] == "nodecode-cyber-v1"
    assert body["input"] == "Say hello"
    assert body["store"] is False
    assert response.output[0].content[0].text == "Hello from Nodecode"


_MESSAGES_REPLY: Final = {
    "id": "msg_nodecode",
    "type": "message",
    "role": "assistant",
    "model": "nodecode-cyber-v1",
    "content": [{"type": "text", "text": "Hello from Nodecode"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 4, "output_tokens": 3},
}


@pytest.mark.asyncio
async def test_nodecode_anthropic_messages_request_goes_to_native_messages(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/messages").respond(200, json=_MESSAGES_REPLY)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="sk-nc-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == f"{_DEFAULT_API_BASE}/messages"
    assert request.headers["authorization"] == "Bearer sk-nc-test-key"
    assert body["model"] == "nodecode-cyber-v1"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert response["content"][0]["text"] == "Hello from Nodecode"


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ("low", "xhigh", "max"))
async def test_nodecode_cyber_messages_keep_adaptive_thinking_and_effort(monkeypatch: pytest.MonkeyPatch, effort: str):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/messages").respond(200, json=_MESSAGES_REPLY)
        await litellm.anthropic.messages.acreate(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            api_key="sk-nc-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": effort}
