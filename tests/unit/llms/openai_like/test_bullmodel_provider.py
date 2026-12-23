import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_DEFAULT_API_BASE: Final = "https://api.bullmodel.com/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_MODEL: Final = "bullmodel/deepseek-v4.1-flash"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_bullmodel",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from BullModel"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
}


def test_bullmodel_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BULLMODEL_API_KEY", "sk-bullmodel-test")
    model, custom_llm_provider, dynamic_api_key, api_base = get_llm_provider(model=_CHAT_MODEL)
    assert model == "deepseek-v4.1-flash"
    assert custom_llm_provider == "bullmodel"
    assert dynamic_api_key == "sk-bullmodel-test"
    assert api_base == _DEFAULT_API_BASE


def test_bullmodel_chat_completion_routes_to_gateway() -> None:
    with respx.mock() as upstream:
        route = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="sk-bullmodel-test",
        )

    body = json.loads(route.calls.last.request.content)
    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-bullmodel-test"
    assert body["model"] == "deepseek-v4.1-flash"
    assert response.choices[0].message.content == "Hello from BullModel"


def test_bullmodel_metadata_files_stay_in_sync() -> None:
    fields_path = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers = json.loads(fields_path.read_text(encoding="utf-8"))
    entry = next(p for p in providers if p["litellm_provider"] == "bullmodel")
    assert entry["provider"] == "BULLMODEL"

    root_pes = json.loads((_REPO_ROOT / "provider_endpoints_support.json").read_text(encoding="utf-8"))
    bak_pes = json.loads((Path(litellm.__file__).parent / "provider_endpoints_support_backup.json").read_text(encoding="utf-8"))
    assert root_pes["providers"]["bullmodel"] == bak_pes["providers"]["bullmodel"]

    root_cost = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text(encoding="utf-8"))
    bak_cost = json.loads((Path(litellm.__file__).parent / "model_prices_and_context_window_backup.json").read_text(encoding="utf-8"))
    bull_rows = [k for k in root_cost if k.startswith("bullmodel/")]
    assert len(bull_rows) >= 10
    for k in bull_rows:
        assert root_cost[k] == bak_cost[k]
