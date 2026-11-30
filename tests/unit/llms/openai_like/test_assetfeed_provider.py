import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://api.assetfeed.com/api/v1/models"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_EMBEDDINGS_URL: Final = f"{_DEFAULT_API_BASE}/embeddings"
_OCR_MODEL: Final = "assetfeed/assetfeed-ocr-v1"
_EMBED_MODEL: Final = "assetfeed/assetfeed-embed-v1"
_IMAGE_URL: Final = "https://example.com/chart.png"
_IMAGE_DATA_URL: Final = "data:image/png;base64,iVBORw0KGgo="
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_assetfeed",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _OCR_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "BTC 97,450 +2.1%"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
}
_EMBEDDING_RESPONSE: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": _EMBED_MODEL,
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}


def test_assetfeed_is_a_registered_provider():
    assert litellm.LlmProviders.ASSETFEED.value == "assetfeed"
    assert "assetfeed" in litellm.provider_list
    assert "assetfeed" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


@pytest.mark.parametrize("model", [_OCR_MODEL, _EMBED_MODEL])
def test_assetfeed_provider_prefix_keeps_the_slash_in_model_ids(monkeypatch: pytest.MonkeyPatch, model: str):
    monkeypatch.setenv("ASSETFEED_API_KEY", "assetfeed-test-key")
    monkeypatch.delenv("ASSETFEED_API_BASE", raising=False)

    resolved_model, provider, api_key, api_base = get_llm_provider(
        model=f"assetfeed/{model}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert resolved_model == model
    assert provider == "assetfeed"
    assert api_key == "assetfeed-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_assetfeed_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "assetfeed-env-key")
    monkeypatch.setenv("ASSETFEED_API_BASE", "https://assetfeed.env.example/api/v1/models")

    _, provider, _, api_base = get_llm_provider(
        model=f"assetfeed/{_EMBED_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "assetfeed"
    assert api_base == "https://assetfeed.env.example/api/v1/models"


def test_assetfeed_ocr_chat_completion_sends_images_unchanged():
    content: Final = [
        {"type": "text", "text": "Read the text"},
        {"type": "image_url", "image_url": {"url": _IMAGE_URL}},
        {"type": "image_url", "image_url": {"url": _IMAGE_DATA_URL}},
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"assetfeed/{_OCR_MODEL}",
            messages=[{"role": "user", "content": content}],
            api_key="assetfeed-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer assetfeed-test-key"
    assert body["model"] == _OCR_MODEL
    assert body["messages"] == [{"role": "user", "content": content}]
    assert response.choices[0].message.content == "BTC 97,450 +2.1%"


def test_assetfeed_embedding_request_forwards_dimensions_and_input_type():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING_RESPONSE)
        response: Final = litellm.embedding(
            model=f"assetfeed/{_EMBED_MODEL}",
            input=["bitcoin etf inflows"],
            dimensions=512,
            input_type="query",
            api_key="assetfeed-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _EMBEDDINGS_URL
    assert request.headers["authorization"] == "Bearer assetfeed-test-key"
    assert body == {
        "model": _EMBED_MODEL,
        "input": ["bitcoin etf inflows"],
        "dimensions": 512,
        "input_type": "query",
    }
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


def test_assetfeed_embedding_merges_explicit_extra_body_into_the_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING_RESPONSE)
        litellm.embedding(
            model=f"assetfeed/{_EMBED_MODEL}",
            input=["Spot bitcoin ETFs saw net inflows this week."],
            extra_body={"input_type": "document"},
            api_key="assetfeed-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert "extra_body" not in body
    assert body["input_type"] == "document"


def test_assetfeed_embedding_extra_body_cannot_replace_model_or_input():
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING_RESPONSE)
        litellm.embedding(
            model=f"assetfeed/{_EMBED_MODEL}",
            input=["checked text"],
            extra_body={"model": "other-model", "input": ["unchecked text"], "input_type": "query", "user": None},
            api_key="assetfeed-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == _EMBED_MODEL
    assert body["input"] == ["checked text"]
    assert body["input_type"] == "query"
    assert "user" not in body


def test_assetfeed_router_deployment_sends_the_full_model_id():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "assetfeed-embed",
                "litellm_params": {"model": f"assetfeed/{_EMBED_MODEL}", "api_key": "assetfeed-test-key"},
            }
        ]
    )
    with respx.mock() as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING_RESPONSE)
        router.embedding(model="assetfeed-embed", input=["bitcoin etf inflows"])

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == _EMBED_MODEL


def test_assetfeed_embeddings_never_borrow_another_providers_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_LIKE_API_KEY", "other-provider-key")
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-key")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_EMBEDDINGS_URL).respond(200, json=_EMBEDDING_RESPONSE)
        with pytest.raises(litellm.BadRequestError, match="Missing API Key"):
            litellm.embedding(model=f"assetfeed/{_EMBED_MODEL}", input=["bitcoin etf inflows"])

    assert route.call_count == 0


def test_assetfeed_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    assetfeed: Final = next(provider for provider in providers if provider["litellm_provider"] == "assetfeed")

    assert assetfeed["provider"] == "ASSETFEED"
    assert assetfeed["provider_display_name"] == "AssetFeed"
    assert get_llm_provider(model=assetfeed["default_model_placeholder"])[1] == "assetfeed"
    assert {field["key"]: field["required"] for field in assetfeed["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_assetfeed_supported_endpoints_match_providers_json():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"
    backup: Final = json.loads(backup_path.read_text())["providers"]["assetfeed"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["assetfeed"]["endpoints"]

    assert backup == root
    assert root["chat_completions"] is True
    assert root["embeddings"] is JSONProviderRegistry.supports_embeddings("assetfeed") is True
    assert root["rerank"] is False
