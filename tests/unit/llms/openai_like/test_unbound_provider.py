import json
import uuid
from pathlib import Path

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

MODEL = "deepseek-v4-1-flash-1214-uncensored"
BASE_URL = "https://api.useunbound.ai/v1"


def _unbound_entries() -> tuple[tuple[str, dict], ...]:
    path = Path(litellm.__file__).parent / "model_prices_and_context_window_backup.json"
    prices = json.loads(path.read_text(encoding="utf-8"))
    assert "unbound/" + MODEL in prices
    return tuple((name, row) for name, row in prices.items() if name.startswith("unbound/"))


@pytest.mark.parametrize(("name", "row"), _unbound_entries())
def test_unbound_resolution_and_prices(name: str, row: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    key = uuid.uuid4().hex
    monkeypatch.setenv("UNBOUND_API_KEY", key)
    model, provider, token, base = get_llm_provider(
        model=name, custom_llm_provider=None, api_base=None, api_key=None
    )
    assert (model, provider, token, base) == (name.removeprefix("unbound/"), "unbound", key, BASE_URL)
    assert row["litellm_provider"] == provider
    assert row["mode"] == "chat"
    assert 0 < row["max_output_tokens"] <= row["max_input_tokens"]
    info = litellm.get_model_info(name)
    assert info["input_cost_per_token"] == row["input_cost_per_token"]
    assert info["output_cost_per_token"] == row["output_cost_per_token"]
    assert info["supports_function_calling"] == row["supports_function_calling"]
    assert info["supports_vision"] == row["supports_vision"]


def test_unbound_chat_request(monkeypatch: pytest.MonkeyPatch) -> None:
    key = uuid.uuid4().hex
    monkeypatch.setenv("UNBOUND_API_KEY", key)
    with respx.mock() as http:
        route = http.post(BASE_URL + "/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-example",
                "object": "chat.completion",
                "created": 1797332400,
                "model": MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )
        result = litellm.completion(model="unbound/" + MODEL, messages=[{"role": "user", "content": "Hi"}])
    assert route.call_count == 1
    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer " + key
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hi"}],
    }
    assert result.choices[0].message.content == "OK"
