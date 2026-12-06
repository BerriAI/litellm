import json
from datetime import datetime
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
from litellm.types.utils import Delta, ModelResponse, ModelResponseStream, StreamingChoices, Usage

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
_PRIMARY_PRICES: Final = json.loads((_REPO_ROOT / "model_prices_and_context_window.json").read_text())
_BACKUP_PRICES: Final = json.loads((_REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json").read_text())
_PROVIDERS_JSON: Final = json.loads(
    (Path(litellm.__file__).parent / "llms" / "openai_like" / "providers.json").read_text()
)
_CATALOG_MODELS: Final = tuple(
    key for key, row in _PRIMARY_PRICES.items() if isinstance(row, dict) and row.get("litellm_provider") == "thegrid"
)
_MODEL: Final = "thegrid/code-standard"
_MODEL_ID: Final = "code-standard"
_CHAT_URL: Final = "https://api.thegrid.ai/v1/chat/completions"
_RESPONSES_URL: Final = "https://api.thegrid.ai/v1/responses"
_MESSAGES_URL: Final = "https://messages-beta.api.thegrid.ai/v1/messages"
# The Grid AI's usage.cost is several times what it charges, so it must never be the bill.
_REPORTED_COST: Final = 3.8e-06


def _chat_body(usage: dict[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl_thegrid",
        "object": "chat.completion",
        "created": 1_792_000_000,
        "model": _MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": usage,
    }


def _catalog_price(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    row: Final = litellm.model_cost[model]
    return prompt_tokens * row["input_cost_per_token"] + completion_tokens * row["output_cost_per_token"]


def test_thegrid_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, json=_chat_body({"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        )
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_completion_tokens=256,
            api_key="grid-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer grid-test-key"
    assert body["model"] == _MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    assert body["max_completion_tokens"] == 256
    assert response.choices[0].message.content == "pong"


def test_thegrid_reads_its_key_and_base_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("THEGRID_API_KEY", "grid-env-key")
    monkeypatch.setenv("THEGRID_API_BASE", "https://grid.internal.example/v1")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://grid.internal.example/v1/chat/completions").respond(
            200, json=_chat_body({"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        )
        litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "ping"}])

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer grid-env-key"


def test_thegrid_without_its_own_key_fails_before_sending_the_openai_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("THEGRID_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setattr(litellm, "openai_key", "openai-secret")
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, json=_chat_body({"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        )
        with pytest.raises(litellm.AuthenticationError, match="THEGRID_API_KEY"):
            litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "ping"}])

    assert route.call_count == 0


def test_thegrid_does_not_forward_the_openai_organization(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_ORGANIZATION", "org-openai-secret")
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, json=_chat_body({"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        )
        litellm.completion(model=_MODEL, messages=[{"role": "user", "content": "ping"}], api_key="grid-test-key")

    assert "openai-organization" not in route.calls.last.request.headers


def test_thegrid_responses_are_bridged_through_chat_completions():
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, json=_chat_body({"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        )
        native: Final = upstream.post(_RESPONSES_URL)
        response: Final = litellm.responses(model=_MODEL, input="ping", api_key="grid-test-key")

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert native.call_count == 0
    assert request.headers["authorization"] == "Bearer grid-test-key"
    assert body["model"] == _MODEL_ID
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_thegrid_anthropic_messages_are_sent_natively_with_anthropic_fields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_MESSAGES_URL).respond(
            200,
            json={
                "id": "msg_thegrid",
                "type": "message",
                "role": "assistant",
                "model": _MODEL_ID,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        )
        bridged: Final = upstream.post(_CHAT_URL)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=2048,
            top_k=5,
            thinking={"type": "enabled", "budget_tokens": 1024},
            api_key="grid-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert bridged.call_count == 0
    assert request.headers["authorization"] == "Bearer grid-test-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == _MODEL_ID
    assert body["top_k"] == 5
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert response["content"][0]["text"] == "pong"


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_chat_is_billed_at_its_catalog_row_not_its_reported_usage_cost():
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(
            200,
            json=_chat_body({"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18, "cost": _REPORTED_COST}),
        )
        response: Final = litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "ping"}], api_key="grid-test-key"
        )

    expected: Final = _catalog_price(_MODEL, 13, 5)
    assert response._hidden_params["response_cost"] == pytest.approx(expected)
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)
    assert "cost" not in response.usage.model_dump()


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_responses_are_billed_at_their_catalog_row_not_their_reported_usage_cost():
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(
            200,
            json=_chat_body({"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18, "cost": _REPORTED_COST}),
        )
        response: Final = litellm.responses(model=_MODEL, input="ping", api_key="grid-test-key")

    assert response._hidden_params["response_cost"] == pytest.approx(_catalog_price(_MODEL, 13, 5))
    assert response.usage.cost is None


def _stream_chunk(model_id: str, content: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl_thegrid",
        created=1_792_000_000,
        model=model_id,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content, role="assistant"))
        ],
    )


def _built_stream(model_id: str) -> tuple[LiteLLMLogging, ModelResponse]:
    usage_chunk: Final = _stream_chunk(model_id, "")
    usage_chunk.usage = Usage(prompt_tokens=13, completion_tokens=5, total_tokens=18, cost=_REPORTED_COST)
    logging_obj: Final = LiteLLMLogging(
        model=model_id,
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
        call_type="completion",
        start_time=datetime(2026, 11, 9, 12, 0, 0),
        litellm_call_id="thegrid-call",
        function_id="thegrid-function",
    )
    logging_obj.update_environment_variables(
        model=model_id,
        user=None,
        optional_params={},
        litellm_params={"custom_llm_provider": "thegrid"},
        custom_llm_provider="thegrid",
    )
    response: Final = litellm.stream_chunk_builder(
        chunks=[_stream_chunk(model_id, "pong", finish_reason="stop"), usage_chunk],
        messages=[{"role": "user", "content": "ping"}],
        logging_obj=logging_obj,
    )
    assert isinstance(response, ModelResponse)
    return logging_obj, response


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_stream_is_billed_and_reported_at_its_catalog_row_not_its_reported_usage_cost():
    logging_obj, response = _built_stream(_MODEL_ID)

    expected: Final = _catalog_price(_MODEL, 13, 5)
    assert logging_obj.response_cost_calculator(result=response) == pytest.approx(expected)
    assert litellm.completion_cost(completion_response=response, custom_llm_provider="thegrid") == pytest.approx(
        expected
    )
    assert response.usage.cost == pytest.approx(expected)


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_stream_for_a_model_litellm_cannot_price_does_not_report_the_grid_usage_cost():
    logging_obj, response = _built_stream("model-missing-from-the-cost-map")

    assert logging_obj.response_cost_calculator(result=response) is None
    assert "cost" not in response.usage.model_dump()


_UNPRICED_MODEL_ID: Final = "model-missing-from-the-cost-map"


def _grid_stream_body(model_id: str) -> str:
    events: Final = (
        {
            "id": "chatcmpl_thegrid",
            "object": "chat.completion.chunk",
            "created": 1_792_000_000,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl_thegrid",
            "object": "chat.completion.chunk",
            "created": 1_792_000_000,
            "model": model_id,
            "choices": [],
            "usage": {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18, "cost": _REPORTED_COST},
        },
    )
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def _unpriced_deployment_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "grid",
                "litellm_params": {"model": f"thegrid/{_UNPRICED_MODEL_ID}", "api_key": "grid-test-key"},
            }
        ]
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_chat_stream_on_an_unpriced_deployment_does_not_report_a_zero_cost():
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(
            200, text=_grid_stream_body(_UNPRICED_MODEL_ID), headers={"content-type": "text/event-stream"}
        )
        chunks: Final = tuple(
            _unpriced_deployment_router().completion(
                model="grid",
                messages=[{"role": "user", "content": "ping"}],
                stream=True,
                stream_options={"include_usage": True},
            )
        )

    usage: Final = next(chunk.usage for chunk in reversed(chunks) if getattr(chunk, "usage", None))
    assert usage.prompt_tokens == 13
    assert "cost" not in usage.model_dump()


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_responses_stream_on_an_unpriced_deployment_does_not_report_a_zero_cost():
    with respx.mock() as upstream:
        upstream.post(_CHAT_URL).respond(
            200, text=_grid_stream_body(_UNPRICED_MODEL_ID), headers={"content-type": "text/event-stream"}
        )
        events: Final = tuple(_unpriced_deployment_router().responses(model="grid", input="ping", stream=True))

    completed: Final = next(event for event in reversed(events) if event.type == "response.completed")
    assert completed.response.usage.input_tokens == 13
    assert completed.response.usage.cost is None


@pytest.mark.usefixtures("local_model_cost_map")
def test_thegrid_model_missing_from_the_cost_map_still_sends_tools_and_reasoning_effort():
    tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200, json=_chat_body({"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18})
        )
        litellm.completion(
            model=f"thegrid/{_UNPRICED_MODEL_ID}",
            messages=[{"role": "user", "content": "ping"}],
            tools=[tool],
            tool_choice="auto",
            reasoning_effort="low",
            api_key="grid-test-key",
        )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == [tool]
    assert body["tool_choice"] == "auto"
    assert body["reasoning_effort"] == "low"


def test_thegrid_wildcard_lists_every_catalog_model():
    assert _CATALOG_MODELS
    assert sorted(get_known_models_from_wildcard("thegrid/*")) == sorted(_CATALOG_MODELS)
    assert set(litellm.get_valid_models(custom_llm_provider="thegrid")) == set(_CATALOG_MODELS)


@pytest.mark.parametrize("model", _CATALOG_MODELS)
def test_thegrid_catalog_row_matches_its_backup_and_declares_the_provider_endpoints(model: str):
    row: Final = _PRIMARY_PRICES[model]
    assert _BACKUP_PRICES[model] == row
    assert row["supported_endpoints"] == _PROVIDERS_JSON["thegrid"]["supported_endpoints"]
    assert row["input_cost_per_token"] > 0
    assert row["output_cost_per_token"] > 0


def test_thegrid_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    thegrid: Final = next(provider for provider in providers if provider["litellm_provider"] == "thegrid")

    assert thegrid["default_model_placeholder"] in _CATALOG_MODELS
    assert {field["key"]: field["required"] for field in thegrid["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }
