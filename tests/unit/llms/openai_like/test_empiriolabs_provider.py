"""
Unit tests for the EmpirioLabs OpenAI-like provider.
"""

import asyncio
import json
import os
import sys
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import pytest
import respx

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
)

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

EMPIRIOLABS_BASE_URL = "https://api.empiriolabs.ai/v1"


def _get_config():
    provider = JSONProviderRegistry.get("empiriolabs")
    assert provider is not None
    config_class = create_config_class(provider)
    return config_class()


def test_empiriolabs_provider_registered():
    provider = JSONProviderRegistry.get("empiriolabs")
    assert provider is not None
    assert provider.base_url == EMPIRIOLABS_BASE_URL
    assert provider.api_key_env == "EMPIRIOLABS_API_KEY"
    assert provider.api_base_env == "EMPIRIOLABS_API_BASE"


def test_empiriolabs_resolves_env_api_key(monkeypatch):
    config = _get_config()
    monkeypatch.setenv("EMPIRIOLABS_API_KEY", "test-key")
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == EMPIRIOLABS_BASE_URL
    assert api_key == "test-key"


def test_empiriolabs_maps_max_completion_tokens():
    config = _get_config()
    params = config.map_openai_params(
        non_default_params={"max_completion_tokens": 256},
        optional_params={},
        model="empiriolabs/qwen3-7-plus",
        drop_params=False,
    )
    assert params.get("max_tokens") == 256
    assert "max_completion_tokens" not in params


def test_empiriolabs_complete_url_appends_endpoint():
    config = _get_config()
    url = config.get_complete_url(
        api_base=EMPIRIOLABS_BASE_URL,
        api_key="test-key",
        model="empiriolabs/qwen3-7-plus",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{EMPIRIOLABS_BASE_URL}/chat/completions"


def test_empiriolabs_chat_models_still_route_through_the_json_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMPIRIOLABS_API_KEY", "environment-key")
    monkeypatch.delenv("EMPIRIOLABS_API_BASE", raising=False)

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{EMPIRIOLABS_BASE_URL}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl_empiriolabs",
                "object": "chat.completion",
                "created": 1_789_550_000,
                "model": "qwen3-7-plus",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from EmpirioLabs AI"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
            },
        )
        response: Final = litellm.completion(
            model="empiriolabs/qwen3-7-plus",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=16,
        )

    request: Final = route.calls.last.request
    assert litellm.get_llm_provider("empiriolabs/qwen3-7-plus") == (
        "qwen3-7-plus",
        "empiriolabs",
        "environment-key",
        EMPIRIOLABS_BASE_URL,
    )
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer environment-key"
    assert json.loads(request.content) == {
        "model": "qwen3-7-plus",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 16,
    }
    assert response.choices[0].message.content == "Hello from EmpirioLabs AI"


EMBEDDING_RESPONSE: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "text-embedding-v4",
    "usage": {"prompt_tokens": 2, "total_tokens": 2},
}


def test_empiriolabs_embeddings_post_to_v1_embeddings_with_the_bearer_key():
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{EMPIRIOLABS_BASE_URL}/embeddings").respond(200, json=EMBEDDING_RESPONSE)
        response: Final = litellm.embedding(
            model="empiriolabs/text-embedding-v4",
            input=["Say hello"],
            api_key="empiriolabs-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer empiriolabs-test-key"
    assert body["model"] == "text-embedding-v4"
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]


SEARCHED_CHAT_RESPONSE: Final = {
    "id": "chatcmpl_empiriolabs_search",
    "object": "chat.completion",
    "created": 1_789_550_000,
    "model": "qwen3-7-plus",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Two searched answers"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 4,
        "completion_tokens": 5,
        "total_tokens": 9,
        "tool_usage": {"web_search": 2, "code_interpreter": 1},
    },
}


@pytest.mark.parametrize("base_llm_http_handler", [True, False])
def test_empiriolabs_web_search_calls_in_tool_usage_are_billed_per_call(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, base_llm_http_handler: bool
) -> None:
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(base_llm_http_handler).lower())
    with respx.mock() as upstream:
        upstream.post(f"{EMPIRIOLABS_BASE_URL}/chat/completions").respond(200, json=SEARCHED_CHAT_RESPONSE)
        response: Final = litellm.completion(
            model="empiriolabs/qwen3-7-plus",
            messages=[{"role": "user", "content": "Search twice"}],
            api_key="empiriolabs-test-key",
        )

    row: Final = litellm.model_cost["empiriolabs/qwen3-7-plus"]
    token_cost: Final = 4 * row["input_cost_per_token"] + 5 * row["output_cost_per_token"]
    per_search: Final = row["search_context_cost_per_query"]["search_context_size_medium"]
    assert response.usage.server_tool_use.web_search_requests == 2
    assert litellm.completion_cost(
        completion_response=response, model="empiriolabs/qwen3-7-plus", custom_llm_provider="empiriolabs"
    ) == pytest.approx(token_cost + 2 * per_search)


BILLED_MODEL: Final = "deepseek-v4-pro"
TOKEN_USAGE: Final = {"prompt_tokens": 895, "completion_tokens": 137, "total_tokens": 1032}
RESPONSES_TOKEN_USAGE: Final = {"input_tokens": 895, "output_tokens": 137, "total_tokens": 1032}


class _CostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: list[float | None] = []  # mutable-ok: test probe accumulates logged costs

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:  # noqa: ANN001  # mirrors the untyped CustomLogger hook signature
        self.costs.append(kwargs.get("response_cost"))


async def _logged_cost(recorder: _CostRecorder, calls: int) -> float | None:
    for _ in range(50):
        if len(recorder.costs) >= calls:
            return recorder.costs[-1]
        await asyncio.sleep(0.05)
    raise AssertionError("success callback never ran")


def _sse(*events: Mapping[str, object]) -> httpx.Response:
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def _chat_reply(usage: Mapping[str, object], stream: bool) -> httpx.Response:
    base: Final = {"id": "chatcmpl-test", "created": 1700000000, "model": BILLED_MODEL}
    if not stream:
        message: Final = {"role": "assistant", "content": "hello"}
        choices: Final = [{"index": 0, "finish_reason": "stop", "message": message}]
        return httpx.Response(200, json={**base, "object": "chat.completion", "choices": choices, "usage": usage})
    chunk: Final = {**base, "object": "chat.completion.chunk"}
    return _sse(
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}}], "usage": None},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None},
        {**chunk, "choices": [], "usage": usage},
    )


def _responses_reply(usage: Mapping[str, object], stream: bool) -> httpx.Response:
    content: Final = [{"type": "output_text", "text": "hello", "annotations": []}]
    response: Final = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1700000000,
        "model": BILLED_MODEL,
        "status": "completed",
        "output": [{"type": "message", "id": "msg_test", "status": "completed", "role": "assistant", "content": content}],
        "usage": usage,
    }
    if not stream:
        return httpx.Response(200, json=response)
    return _sse({"type": "response.completed", "response": response, "sequence_number": 1})


async def _billed_cost(
    recorder: _CostRecorder, endpoint: str, stream: bool, usage_extra: Mapping[str, object]
) -> float | None:
    calls: Final = len(recorder.costs) + 1
    model: Final = f"empiriolabs/{BILLED_MODEL}"
    with respx.mock(using="httpx") as upstream:
        if endpoint == "chat":
            upstream.post(f"{EMPIRIOLABS_BASE_URL}/chat/completions").mock(
                return_value=_chat_reply({**TOKEN_USAGE, **usage_extra}, stream)
            )
            chat: Final = await litellm.acompletion(
                model=model,
                api_key="test-key",
                messages=[{"role": "user", "content": "hello"}],
                stream=stream,
                stream_options={"include_usage": True} if stream else None,
                web_search_linkup=True,
            )
            if stream:
                _ = [chunk async for chunk in chat]
        else:
            upstream.post(f"{EMPIRIOLABS_BASE_URL}/responses").mock(
                return_value=_responses_reply({**RESPONSES_TOKEN_USAGE, **usage_extra}, stream)
            )
            reply: Final = await litellm.aresponses(
                model=model, api_key="test-key", input="hello", stream=stream, extra_body={"web_search_linkup": True}
            )
            if stream:
                _ = [event async for event in reply]
    return await _logged_cost(recorder, calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("sync", "stream"))
@pytest.mark.parametrize("endpoint", ("chat", "responses"))
async def test_empiriolabs_spend_is_the_cost_usd_the_provider_reports(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, stream: bool
) -> None:
    """
    A Linkup web search is charged in usage.cost_usd with no usage.tool_usage count, so the reported charge is the
    only place the search fee shows up.
    """
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    token_priced: Final = await _billed_cost(recorder, endpoint, stream, {})
    assert token_priced is not None and token_priced > 0
    charge_with_search_fee: Final = token_priced + 0.5

    assert await _billed_cost(recorder, endpoint, stream, {"cost_usd": charge_with_search_fee}) == pytest.approx(
        charge_with_search_fee
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cost_usd", ("invalid", -1, None, True))
async def test_empiriolabs_unusable_cost_usd_falls_back_to_the_cost_map(
    monkeypatch: pytest.MonkeyPatch, cost_usd: object
) -> None:
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    token_priced: Final = await _billed_cost(recorder, "chat", False, {})

    assert await _billed_cost(recorder, "chat", False, {"cost_usd": cost_usd}) == pytest.approx(token_priced)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("sync", "stream"))
@pytest.mark.parametrize("endpoint", ("chat", "responses"))
async def test_empiriolabs_discount_applies_to_the_reported_cost_usd(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, stream: bool
) -> None:
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    undiscounted: Final = await _billed_cost(recorder, endpoint, stream, {"cost_usd": 0.5})
    monkeypatch.setattr(litellm, "cost_discount_config", {"empiriolabs": 0.25})

    assert await _billed_cost(recorder, endpoint, stream, {"cost_usd": 0.5}) == pytest.approx(undiscounted * 0.75)


@pytest.mark.asyncio
async def test_empiriolabs_responses_body_reprices_to_the_reported_cost_usd(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder: Final = _CostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    model: Final = f"empiriolabs/{BILLED_MODEL}"
    with respx.mock(using="httpx") as upstream:
        upstream.post(f"{EMPIRIOLABS_BASE_URL}/responses").mock(
            return_value=_responses_reply({**RESPONSES_TOKEN_USAGE, "cost_usd": 0.5}, stream=False)
        )
        reply: Final = await litellm.aresponses(model=model, api_key="test-key", input="hello")
    billed: Final = await _logged_cost(recorder, 1)

    repriced: Final = litellm.completion_cost(
        completion_response=reply, model=model, custom_llm_provider="empiriolabs", call_type="aresponses"
    )

    assert repriced == pytest.approx(billed) == pytest.approx(0.5)
