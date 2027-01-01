import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx
from openai import OpenAI

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.proxy.auth.model_checks import get_provider_models

CLOD_API_BASE: Final = "https://api.clod.io/v1"

CLOD_MODELS: Final = (
    "gemma-4-31b-it",
    "nemotron-3p5-super-vl",
    "qwen3p5-9b",
    "trinity-mini",
)


class _RecordingCLoD:
    def __init__(self, usage: Mapping[str, object]) -> None:
        self.usage: Final = usage
        self.requests: tuple[httpx.Request, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-clod",
                "object": "chat.completion",
                "created": 1234567890,
                "model": json.loads(request.content)["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": dict(self.usage),
            },
        )

    def client(self) -> OpenAI:
        return OpenAI(
            api_key="clod-test-key",
            base_url=CLOD_API_BASE,
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        )


def test_prefixed_model_reaches_clod_chat_completions_without_the_prefix():
    clod: Final = _RecordingCLoD({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})

    with clod.client() as client:
        litellm.completion(
            model="clod/gemma-4-31b-it",
            messages=[{"role": "user", "content": "hello"}],
            client=client,
        )

    assert len(clod.requests) == 1
    assert str(clod.requests[0].url) == f"{CLOD_API_BASE}/chat/completions"
    assert json.loads(clod.requests[0].content) == {
        "model": "gemma-4-31b-it",
        "messages": [{"role": "user", "content": "hello"}],
    }


def test_responses_request_reaches_clod_responses_natively():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{CLOD_API_BASE}/responses").respond(
            200,
            json={
                "id": "resp_clod",
                "object": "response",
                "created_at": 1_792_000_000,
                "model": "gemma-4-31b-it",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_clod",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hi", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
            },
        )
        response: Final = litellm.responses(model="clod/gemma-4-31b-it", input="hello", api_key="clod-test-key")

    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == "gemma-4-31b-it"
    assert body["input"] == "hello"
    assert response.output[0].content[0].text == "hi"


@pytest.mark.parametrize("model", CLOD_MODELS)
def test_clod_completion_is_charged_at_the_cost_map_rates(model: str):
    usage: Final = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "total_tokens": 1200,
        "prompt_tokens_details": {"cached_tokens": 400},
    }
    clod: Final = _RecordingCLoD(usage)

    with clod.client() as client:
        response: Final = litellm.completion(
            model=f"clod/{model}",
            messages=[{"role": "user", "content": "hello"}],
            client=client,
        )

    rates: Final = litellm.model_cost[f"clod/{model}"]
    cached_rate: Final = rates.get("cache_read_input_token_cost", rates["input_cost_per_token"])
    expected_cost: Final = (
        600 * rates["input_cost_per_token"] + 400 * cached_rate + 200 * rates["output_cost_per_token"]
    )
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)
    assert expected_cost > 0


@pytest.mark.parametrize("model", CLOD_MODELS)
def test_model_info_reports_the_reasoning_support_litellm_routes_with(model: str):
    model_info: Final = litellm.get_model_info(f"clod/{model}")

    assert bool(model_info.get("supports_reasoning")) == litellm.utils.supports_reasoning(f"clod/{model}")


def test_clod_key_and_base_come_from_clod_env_vars(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CLOD_API_KEY", "clod-env-key")
    monkeypatch.delenv("CLOD_API_BASE", raising=False)

    assert get_llm_provider(model="clod/gemma-4-31b-it") == (
        "gemma-4-31b-it",
        "clod",
        "clod-env-key",
        CLOD_API_BASE,
    )

    monkeypatch.setenv("CLOD_API_BASE", "https://clod.internal.example/v1")

    assert get_llm_provider(model="clod/gemma-4-31b-it")[3] == "https://clod.internal.example/v1"


def test_clod_wildcard_lists_every_clod_catalog_model():
    catalog_models: Final = sorted(
        key for key, row in litellm.model_cost.items() if row.get("litellm_provider") == "clod"
    )

    assert catalog_models
    assert sorted(get_provider_models("clod") or []) == catalog_models
