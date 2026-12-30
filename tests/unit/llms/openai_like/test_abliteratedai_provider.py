import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

MODELS: Final = {
    "deepseek-v4.1-flash-abliterated": (0.10, 0.60, 0.039),
    "glm-5.3-abliterated": (1.20, 2.63, 0.285),
    "glm-5.3-flash-abliterated": (0.15, 0.68, 0.09),
    "glm-5.4-abliterated": (0.50, 2.16, 0.2886),
    "kimi-k3.1-pro-abliterated": (2.10, 4.20, 0.21),
    "Qwen4-35b-abliterated": (0.075, 0.285, 0.015),
}
UPSTREAM_ALIASES: Final = {
    "deepseek-v4.1-flash-abliterated": ("deepseek-v4.1-flash-uncensored",),
    "glm-5.3-abliterated": ("glm-5.3-abliterated-vip",),
    "glm-5.3-flash-abliterated": ("glm-5.3-flash-abliterated-vip",),
    "glm-5.4-abliterated": ("glm-5.4-abliterated-value",),
    "kimi-k3.1-pro-abliterated": ("kimi-k3.1-pro-abliterated-vip",),
    "Qwen4-35b-abliterated": ("qwen4-35b-a3b-abliterated", "Qwen4-35b-abliterated-vip"),
}


@pytest.fixture
def abliteratedai_model_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    package_root: Final = Path(litellm.__file__).resolve().parent.parent
    prices: Final = json.loads((package_root / "model_prices_and_context_window.json").read_text())
    for model in MODELS:
        monkeypatch.setitem(litellm.model_cost, f"abliteratedai/{model}", prices[f"abliteratedai/{model}"])
    for aliases in UPSTREAM_ALIASES.values():
        for alias in aliases:
            monkeypatch.setitem(litellm.model_cost, f"abliteratedai/{alias}", prices[f"abliteratedai/{alias}"])
    litellm.get_model_info.cache_clear()


def test_abliteratedai_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ABLITERATEDAI_API_KEY", "fake-environment-key")
    assert get_llm_provider(model="abliteratedai/glm-5.3-abliterated") == (
        "glm-5.3-abliterated",
        "abliteratedai",
        "fake-environment-key",
        "https://api.abliteratedai.io/v1",
    )
    assert get_llm_provider(
        model="abliteratedai/glm-5.3-abliterated", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == ("glm-5.3-abliterated", "abliteratedai", "fake-explicit-key", "https://gateway.example/v1")


def test_abliteratedai_base_url_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ABLITERATEDAI_API_KEY", "fake-environment-key")
    monkeypatch.setenv("ABLITERATEDAI_API_BASE", "https://gateway.example/v1")
    assert get_llm_provider(model="abliteratedai/deepseek-v4.1-flash-abliterated") == (
        "deepseek-v4.1-flash-abliterated",
        "abliteratedai",
        "fake-environment-key",
        "https://gateway.example/v1",
    )


def test_abliteratedai_is_available_in_add_model_form() -> None:
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    provider: Final = next(item for item in providers if item["litellm_provider"] == "abliteratedai")
    assert provider["provider"] == "ABLITERATEDAI"
    assert provider["provider_display_name"] == "AbliteratedAI"
    assert provider["default_model_placeholder"] == "abliteratedai/deepseek-v4.1-flash-abliterated"
    assert {field["key"]: field["required"] for field in provider["credential_fields"]} == {
        "api_key": True,
        "api_base": False,
    }


def test_abliteratedai_catalog_prices_and_capabilities(abliteratedai_model_cost: None) -> None:
    for model, (input_rate, output_rate, cached_rate) in MODELS.items():
        row: Final = litellm.model_cost[f"abliteratedai/{model}"]
        assert row["input_cost_per_token"] == pytest.approx(input_rate / 1_000_000)
        assert row["output_cost_per_token"] == pytest.approx(output_rate / 1_000_000)
        assert row["cache_read_input_token_cost"] == pytest.approx(cached_rate / 1_000_000)
        assert row["max_input_tokens"] == 1_000_000
        assert "max_output_tokens" not in row
        assert row["supported_endpoints"] == ["/v1/chat/completions", "/v1/responses", "/v1/messages"]
        assert row["supports_function_calling"] is True
        assert row["supports_prompt_caching"] is True
        assert row["supports_vision"] is True
        for alias in UPSTREAM_ALIASES[model]:
            assert litellm.model_cost[f"abliteratedai/{alias}"] == row
            assert litellm.get_model_info(f"abliteratedai/{alias}")["litellm_provider"] == "abliteratedai"


@pytest.mark.parametrize(
    ("model", "alias"),
    [(model, alias) for model, aliases in UPSTREAM_ALIASES.items() for alias in aliases],
)
def test_abliteratedai_chat_prices_the_upstream_response_alias(
    abliteratedai_model_cost: None, model: str, alias: str
) -> None:
    with respx.mock() as upstream:
        upstream.post("https://api.abliteratedai.io/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": alias,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )
        response: Final = litellm.completion(
            model=f"abliteratedai/{model}",
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
        )
    assert response.model == f"abliteratedai/{alias}"
    rates: Final = litellm.model_cost[f"abliteratedai/{model}"]
    expected: Final = 20 * rates["input_cost_per_token"] + 5 * rates["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_abliteratedai_chat_completion_accounts_for_cached_tokens(abliteratedai_model_cost: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.abliteratedai.io/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-v4.1-flash-abliterated",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": 80},
                },
            },
        )
        response: Final = litellm.completion(
            model="abliteratedai/deepseek-v4.1-flash-abliterated",
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert str(request.url) == "https://api.abliteratedai.io/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == "deepseek-v4.1-flash-abliterated"
    assert response.choices[0].message.content == "hello"
    rates: Final = litellm.model_cost["abliteratedai/deepseek-v4.1-flash-abliterated"]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_abliteratedai_uses_native_responses_endpoint() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.abliteratedai.io/v1/responses").respond(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": "glm-5.4-abliterated",
                "status": "completed",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.responses(
            model="abliteratedai/glm-5.4-abliterated",
            api_key="fake-test-key",
            input="Say hello",
            store=False,
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert str(request.url) == "https://api.abliteratedai.io/v1/responses"
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == "glm-5.4-abliterated"
    assert body["input"] == "Say hello"
    assert response.output[0].content[0].text == "hello"


@pytest.mark.asyncio
async def test_abliteratedai_uses_native_messages_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.abliteratedai.io/v1/messages").respond(
            200,
            json={
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": "glm-5.3-flash-abliterated",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model="abliteratedai/glm-5.3-flash-abliterated",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="fake-test-key",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert str(request.url) == "https://api.abliteratedai.io/v1/messages"
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "glm-5.3-flash-abliterated"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response["content"][0]["text"] == "hello"
