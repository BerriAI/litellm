from __future__ import annotations

import base64
import json

import httpx
import pytest
import respx
from pydantic import BaseModel

import litellm
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_responses_api_response


def _decode_litellm_response_id(encoded_id: str) -> str:
    if not encoded_id.startswith("resp_"):
        return encoded_id
    decoded = base64.b64decode(encoded_id.removeprefix("resp_")).decode("utf-8")
    return decoded


def _responses_sse_bytes(
    *,
    deltas: tuple[str, ...] = ("hello", " responses"),
    model: str = "gpt-4o-mini",
    response_id: str = "resp_stream_1",
) -> bytes:
    created_payload = {
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": 1700000000,
            "status": "in_progress",
            "model": model,
            "output": [],
        },
    }
    delta_events = tuple(
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_stream_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            },
        )
        for text in deltas
    )
    completed_payload = {
        "type": "response.completed",
        "response": openai_responses_api_response(
            text="".join(deltas),
            model=model,
            response_id=response_id,
            input_tokens=9,
            output_tokens=5,
        ),
    }
    events = (
        ("response.created", created_payload),
        *delta_events,
        ("response.completed", completed_payload),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


class _StructuredAnswer(BaseModel):
    answer: str
    score: int


def test_responses_sync_forwards_all_params_and_parses_response() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update({k.lower(): v for k, v in request.headers.items()})
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=openai_responses_api_response(
                text="sync responses output",
                model="gpt-4o-mini",
                response_id="resp_sync_1",
                input_tokens=11,
                output_tokens=6,
            ),
        )

    tools = [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a key",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
        }
    ]

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(side_effect=handler)

        result = litellm.responses(
            model="openai/gpt-4o-mini",
            input="Hello world",
            instructions="Be concise.",
            tools=tools,
            tool_choice="auto",
            previous_response_id="resp_prev_0",
            max_output_tokens=120,
            temperature=0.3,
            top_p=0.95,
            parallel_tool_calls=True,
            metadata={"trace": "t-1"},
            store=False,
            truncation="auto",
            user="resp-user",
            extra_headers={"X-Custom-Header": "hdr-val"},
            extra_body={"custom_flag": True},
            api_key="test-api-key",
        )

    assert captured_headers["authorization"] == " ".join(("Bearer", "test-api-key"))
    assert captured_headers["x-custom-header"] == "hdr-val"
    assert captured_body["model"] == "gpt-4o-mini"
    assert captured_body["input"] == "Hello world"
    assert captured_body["instructions"] == "Be concise."
    assert captured_body["tools"] == tools
    assert captured_body["tool_choice"] == "auto"
    assert captured_body["previous_response_id"] == "resp_prev_0"
    assert captured_body["max_output_tokens"] == 120
    assert captured_body["temperature"] == 0.3
    assert captured_body["top_p"] == 0.95
    assert captured_body["parallel_tool_calls"] is True
    assert captured_body["metadata"] == {"trace": "t-1"}
    assert captured_body["store"] is False
    assert captured_body["truncation"] == "auto"
    assert captured_body["user"] == "resp-user"
    assert captured_body["custom_flag"] is True

    assert "response_id:resp_sync_1" in _decode_litellm_response_id(result.id)
    assert result.status == "completed"
    assert result.output[0].content[0].text == "sync responses output"
    assert result.usage.input_tokens == 11
    assert result.usage.output_tokens == 6


def test_responses_reasoning_param_forwarded_for_reasoning_model_and_rejected_for_non_reasoning() -> None:
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=openai_responses_api_response(text="reasoned", model="o3-mini", response_id="resp_o3_1"),
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(side_effect=handler)

        result = litellm.responses(
            model="openai/o3-mini",
            input="Solve 2+2",
            reasoning={"effort": "low"},
            api_key="test-api-key",
        )

    assert captured_body["reasoning"] == {"effort": "low"}
    assert result.output[0].content[0].text == "reasoned"

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.responses(
            model="openai/gpt-4o-mini",
            input="Solve 2+2",
            reasoning={"effort": "low"},
            api_key="test-api-key",
        )


@pytest.mark.asyncio
async def test_aresponses_item_list_input_and_text_format(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=openai_responses_api_response(
                text='{"answer": "ok", "score": 5}',
                model="gpt-4o-mini",
                response_id="resp_async_1",
            ),
        )

    items = [{"role": "user", "content": [{"type": "input_text", "text": "Rate this"}]}]

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(side_effect=handler)

        result = await litellm.aresponses(
            model="openai/gpt-4o-mini",
            input=items,
            text_format=_StructuredAnswer,
            api_key="test-api-key",
        )

    assert captured_body["input"] == items
    assert captured_body["text"]["format"]["type"] == "json_schema"
    assert captured_body["text"]["format"]["name"] == "_StructuredAnswer"
    assert "response_id:resp_async_1" in _decode_litellm_response_id(result.id)
    assert result.output[0].content[0].text == '{"answer": "ok", "score": 5}'


def test_responses_sync_streaming_yields_events() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_responses_sse_bytes(deltas=("sync", " stream"), response_id="resp_stream_sync"),
            )
        )

        stream = litellm.responses(
            model="openai/gpt-4o-mini",
            input="Stream sync",
            stream=True,
            api_key="test-api-key",
        )
        events = list(stream)

    event_types = [getattr(event, "type", None) for event in events]
    assert "response.created" in event_types
    assert "response.output_text.delta" in event_types
    assert "response.completed" in event_types
    deltas = [event.delta for event in events if getattr(event, "type", None) == "response.output_text.delta"]
    assert "".join(deltas) == "sync stream"


@pytest.mark.asyncio
async def test_aresponses_async_streaming_yields_events(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_responses_sse_bytes(deltas=("async", " stream"), response_id="resp_stream_async"),
            )
        )

        stream = await litellm.aresponses(
            model="openai/gpt-4o-mini",
            input="Stream async",
            stream=True,
            api_key="test-api-key",
        )
        events = [event async for event in stream]

    deltas = [event.delta for event in events if getattr(event, "type", None) == "response.output_text.delta"]
    assert "".join(deltas) == "async stream"


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ],
)
def test_responses_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"upstream {status_code}", "type": "api_error"}},
            )
        )

        with pytest.raises(expected_exc):
            litellm.responses(
                model="openai/gpt-4o-mini",
                input="trigger error",
                api_key="test-api-key",
            )


def test_responses_mock_response_short_circuits_without_http() -> None:
    result = litellm.responses(
        model="openai/gpt-4o-mini",
        input="mocked",
        mock_response="mocked responses text",
    )
    assert result.status == "completed"
    assert result.output[0].content[0].text == "mocked responses text"


def test_get_delete_cancel_list_input_items_sync() -> None:
    captured_list_query: dict[str, str] = {}

    def list_handler(request: httpx.Request) -> httpx.Response:
        captured_list_query.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "item_1", "type": "message", "role": "user", "content": []}],
                "first_id": "item_1",
                "last_id": "item_1",
                "has_more": False,
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.openai.com/v1/responses/resp_123").mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text="fetched", response_id="resp_123"),
            )
        )
        mock_router.delete("https://api.openai.com/v1/responses/resp_123").mock(
            return_value=httpx.Response(
                200,
                json={"id": "resp_123", "object": "response.deleted", "deleted": True},
            )
        )
        mock_router.post("https://api.openai.com/v1/responses/resp_123/cancel").mock(
            return_value=httpx.Response(
                200,
                json={
                    **openai_responses_api_response(text="", response_id="resp_123"),
                    "status": "cancelled",
                },
            )
        )
        mock_router.get("https://api.openai.com/v1/responses/resp_123/input_items").mock(side_effect=list_handler)

        fetched = litellm.get_responses(
            response_id="resp_123",
            custom_llm_provider="openai",
            api_key="test-api-key",
        )
        deleted = litellm.delete_responses(
            response_id=fetched.id,
            api_key="test-api-key",
        )
        cancelled = litellm.cancel_responses(
            response_id=fetched.id,
            api_key="test-api-key",
        )
        items = litellm.list_input_items(
            response_id=fetched.id,
            limit=5,
            order="asc",
            after="item_0",
            api_key="test-api-key",
        )

    assert "response_id:resp_123" in _decode_litellm_response_id(fetched.id)
    assert fetched.output[0].content[0].text == "fetched"
    assert deleted.id == "resp_123"
    assert deleted.deleted is True
    assert "response_id:resp_123" in _decode_litellm_response_id(cancelled.id)
    assert cancelled.status == "cancelled"
    assert items["data"][0]["id"] == "item_1"
    assert captured_list_query["limit"] == "5"
    assert captured_list_query["order"] == "asc"
    assert captured_list_query["after"] == "item_0"


@pytest.mark.asyncio
async def test_aget_adelete_acancel_alist_input_items_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.openai.com/v1/responses/resp_456").mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text="async fetched", response_id="resp_456"),
            )
        )
        mock_router.delete("https://api.openai.com/v1/responses/resp_456").mock(
            return_value=httpx.Response(
                200,
                json={"id": "resp_456", "object": "response.deleted", "deleted": True},
            )
        )
        mock_router.post("https://api.openai.com/v1/responses/resp_456/cancel").mock(
            return_value=httpx.Response(
                200,
                json={
                    **openai_responses_api_response(text="", response_id="resp_456"),
                    "status": "cancelled",
                },
            )
        )
        mock_router.get("https://api.openai.com/v1/responses/resp_456/input_items").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"id": "item_async_1", "type": "message", "role": "user", "content": []}],
                    "has_more": False,
                },
            )
        )

        fetched = await litellm.aget_responses(
            response_id="resp_456",
            custom_llm_provider="openai",
            api_key="test-api-key",
        )
        deleted = await litellm.adelete_responses(
            response_id=fetched.id,
            api_key="test-api-key",
        )
        cancelled = await litellm.acancel_responses(
            response_id=fetched.id,
            api_key="test-api-key",
        )
        items = await litellm.alist_input_items(
            response_id=fetched.id,
            limit=10,
            order="desc",
            api_key="test-api-key",
        )

    assert "response_id:resp_456" in _decode_litellm_response_id(fetched.id)
    assert fetched.output[0].content[0].text == "async fetched"
    assert deleted.id == "resp_456"
    assert deleted.deleted is True
    assert "response_id:resp_456" in _decode_litellm_response_id(cancelled.id)
    assert cancelled.status == "cancelled"
    assert items["data"][0]["id"] == "item_async_1"


def test_list_input_items_without_provider_raises() -> None:
    with pytest.raises(Exception, match="custom_llm_provider"):
        litellm.list_input_items(response_id="resp_no_provider")
