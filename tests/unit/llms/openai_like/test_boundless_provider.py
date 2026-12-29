import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_API_BASE: Final = "https://api.inference.boundless.network/v1"
_MODEL: Final = "boundless/deepseek/deepseek-v4.1-flash-1214"
_UPSTREAM_MODEL: Final = "deepseek/deepseek-v4.1-flash-1214"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_boundless",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _UPSTREAM_MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}


def _boundless_rows(path: Path) -> dict[str, object]:
    return {name: row for name, row in json.loads(path.read_text()).items() if name.startswith("boundless/")}


def test_boundless_is_a_registered_provider():
    assert litellm.LlmProviders.BOUNDLESS.value == "boundless"
    assert "boundless" in litellm.provider_list
    assert "boundless" in litellm.constants.openai_compatible_providers
    assert _API_BASE in litellm.constants.openai_compatible_endpoints
    assert _MODEL in litellm.models_by_provider["boundless"]


@pytest.mark.parametrize(
    ("model", "upstream_model"),
    [
        (_MODEL, _UPSTREAM_MODEL),
        ("boundless/boundless/ergo-cyber", "boundless/ergo-cyber"),
    ],
)
def test_boundless_provider_resolution(monkeypatch: pytest.MonkeyPatch, model: str, upstream_model: str):
    monkeypatch.setenv("BOUNDLESS_API_KEY", "boundless-test-key")
    monkeypatch.delenv("BOUNDLESS_API_BASE", raising=False)

    resolved_model, provider, api_key, api_base = get_llm_provider(model=model)

    assert (resolved_model, provider, api_key, api_base) == (
        upstream_model,
        "boundless",
        "boundless-test-key",
        _API_BASE,
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_boundless_cost_uses_the_cached_rate():
    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=_MODEL,
            usage=Usage(
                prompt_tokens=1_000_000,
                completion_tokens=1_000_000,
                total_tokens=2_000_000,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400_000),
            ),
        ),
        model=_MODEL,
        custom_llm_provider="boundless",
    )

    assert cost == pytest.approx(0.6 * 0.098 + 0.4 * 0.002 + 0.29)


def test_boundless_backup_files_mirror_the_root_files():
    package_root: Final = Path(litellm.__file__).parent
    repo_root: Final = package_root.parent
    rows: Final = _boundless_rows(repo_root / "model_prices_and_context_window.json")

    assert rows
    assert rows == _boundless_rows(package_root / "model_prices_and_context_window_backup.json")
    assert (
        json.loads((repo_root / "provider_endpoints_support.json").read_text())["providers"]["boundless"]
        == json.loads((package_root / "provider_endpoints_support_backup.json").read_text())["providers"]["boundless"]
    )


def test_boundless_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            api_key="boundless-test-key",
        )

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer boundless-test-key"
    assert json.loads(request.content)["model"] == _UPSTREAM_MODEL
    assert response.choices[0].message.content == "Hello"


def test_boundless_responses_request_uses_the_native_endpoint():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_API_BASE}/responses").respond(
            200,
            json={
                "id": "resp_boundless",
                "object": "response",
                "created_at": 1_790_000_000,
                "status": "completed",
                "model": _UPSTREAM_MODEL,
                "output": [],
            },
        )
        litellm.responses(model=_MODEL, input="Say hello", api_key="boundless-test-key")

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == _UPSTREAM_MODEL


@pytest.mark.asyncio
async def test_boundless_messages_request_uses_the_native_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_API_BASE}/messages").respond(
            200,
            json={
                "id": "msg_boundless",
                "type": "message",
                "role": "assistant",
                "model": _UPSTREAM_MODEL,
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )
        await litellm.anthropic.messages.acreate(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="boundless-test-key",
        )

    assert route.call_count == 1
    assert json.loads(route.calls.last.request.content)["model"] == _UPSTREAM_MODEL
