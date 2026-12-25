import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm


def test_nexroute_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("NEXROUTE_API_KEY", "nexroute-test-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="nexroute/gpt-oss-120b",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "gpt-oss-120b"
    assert provider == "nexroute"
    assert api_key == "nexroute-test-key"
    assert api_base == "https://nexroute.run/v1"


def test_nexroute_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setenv("NEXROUTE_API_KEY", "nexroute-env-key")

    _, provider, api_key, api_base = get_llm_provider(
        model="nexroute/gpt-oss-120b",
        custom_llm_provider=None,
        api_base="https://nexroute.internal.example/v1",
        api_key="nexroute-explicit-key",
    )

    assert provider == "nexroute"
    assert api_key == "nexroute-explicit-key"
    assert api_base == "https://nexroute.internal.example/v1"


def test_nexroute_is_available_in_add_model_form():
    fields_path = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers = json.loads(fields_path.read_text())
    nexroute = next(provider for provider in providers if provider["litellm_provider"] == "nexroute")

    assert nexroute["provider"] == "NEXROUTE"
    assert nexroute["provider_display_name"] == "NexRoute"
    assert nexroute["default_model_placeholder"] == "nexroute/gpt-oss-120b"
    assert {field["key"]: field["required"] for field in nexroute["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def _chat_body(usage: dict[str, int]) -> dict[str, object]:
    return {
        "id": "chatcmpl_nexroute",
        "object": "chat.completion",
        "created": 1_789_550_000,
        "model": "gpt-oss-120b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from NexRoute"},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def test_nexroute_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post("https://nexroute.run/v1/chat/completions").respond(
            200,
            json=_chat_body({"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}),
        )
        response: Final = litellm.completion(
            model="nexroute/gpt-oss-120b",
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="nexroute-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == "https://nexroute.run/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer nexroute-test-key"
    assert body["model"] == "gpt-oss-120b"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response.choices[0].message.content == "Hello from NexRoute"


@pytest.mark.usefixtures("local_model_cost_map")
def test_nexroute_completion_is_priced_at_its_catalog_row():
    # A million tokens each way: the catalog row is per million.
    response: Final = litellm.ModelResponse(
        model="gpt-oss-120b",
        usage=litellm.Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000),
    )

    assert litellm.completion_cost(completion_response=response, model="nexroute/gpt-oss-120b") == pytest.approx(0.015 + 0.075)


def test_nexroute_rows_are_the_same_in_both_price_maps():
    repo_root: Final = Path(__file__).resolve().parents[4]
    primary: Final = json.loads((repo_root / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((repo_root / "litellm" / "model_prices_and_context_window_backup.json").read_text())
    rows: Final = {key: row for key, row in primary.items() if key.startswith("nexroute/")}

    assert rows
    assert all(row["litellm_provider"] == "nexroute" for row in rows.values())
    assert {key: backup[key] for key in rows} == rows


def test_nexroute_embedding_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("NEXROUTE_API_KEY", "nexroute-test-key")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://nexroute.run/v1/embeddings").respond(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
                "model": "bge-m3",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
        response: Final = litellm.embedding(model="nexroute/bge-m3", input=["Hello world"])

    request: Final = route.calls.last.request
    assert route.call_count == 1
    assert str(request.url) == "https://nexroute.run/v1/embeddings"
    assert request.headers["authorization"] == "Bearer nexroute-test-key"
    assert json.loads(request.content) == {"model": "bge-m3", "input": ["Hello world"]}
    assert response.data[0]["embedding"] == [0.5, 0.25]
