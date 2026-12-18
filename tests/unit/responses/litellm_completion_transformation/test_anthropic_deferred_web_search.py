import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Final
from unittest.mock import MagicMock

import httpx
import litellm
import pytest
import respx
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.llms.anthropic.chat.handler import ModelResponseIterator
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.responses.litellm_completion_transformation.streaming_iterator import (
    LiteLLMCompletionStreamingIterator,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Function,
    Message,
    ModelResponse,
)

_MODEL: Final = "anthropic/claude-sonnet-4-5"
_ANTHROPIC_MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"
_SEARCH_ID: Final = "srvtoolu_01Deferred"
_FETCH_ID: Final = "srvtoolu_02DeferredFetch"
_CLIENT_CALL_ID: Final = "toolu_01Client"

_SEARCH_RESULT_BLOCK: Final[dict[str, object]] = {
    "type": "web_search_tool_result",
    "tool_use_id": _SEARCH_ID,
    "content": [
        {
            "type": "web_search_result",
            "url": "https://docs.python.org/3.14/",
            "title": "Python 3.14",
            "encrypted_content": "enc_123",
        }
    ],
}

_SEARCH_ERROR_BLOCK: Final[dict[str, object]] = {
    "type": "web_search_tool_result",
    "tool_use_id": _SEARCH_ID,
    "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
}

_FETCH_RESULT_BLOCK: Final[dict[str, object]] = {
    "type": "web_fetch_tool_result",
    "tool_use_id": _FETCH_ID,
    "content": {
        "type": "web_fetch_result",
        "url": "https://example.com/spec",
        "retrieved_at": "2026-01-01T00:00:00Z",
        "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "spec"}},
    },
}


class _FakeStreamWrapper:
    def __init__(self, chunks: Sequence[object]) -> None:
        self._iter = iter(chunks)
        self.completion_stream: object = None
        self.logging_obj = MagicMock()

    def __iter__(self) -> Iterator[object]:
        return self

    def __next__(self) -> object:
        return next(self._iter)

    def __aiter__(self) -> AsyncIterator[object]:
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _anthropic_response_body(content: list[dict[str, object]], stop_reason: str = "end_turn") -> dict[str, object]:
    return {
        "id": "msg_deferred_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 35},
    }


def _pending_search_item(call_id: str = f"ws_{_SEARCH_ID}", query: str = "python 3.14") -> dict[str, object]:
    return {
        "id": call_id,
        "type": "web_search_call",
        "status": "in_progress",
        "action": {"type": "search", "query": query, "queries": [query], "sources": []},
    }


def _pending_fetch_item(call_id: str = f"ws_{_FETCH_ID}", url: str = "https://example.com/spec") -> dict[str, object]:
    return {
        "id": call_id,
        "type": "web_search_call",
        "status": "in_progress",
        "action": {"type": "open_page", "url": url},
    }


@pytest.mark.parametrize(
    ("result_block", "prior_item", "expected_status", "expected_url"),
    [
        (_SEARCH_RESULT_BLOCK, _pending_search_item(), "completed", "https://docs.python.org/3.14/"),
        (_SEARCH_ERROR_BLOCK, _pending_search_item(), "failed", None),
        (_FETCH_RESULT_BLOCK, _pending_fetch_item(), "completed", None),
    ],
    ids=["search_completed", "search_failed", "fetch_completed"],
)
def test_non_streaming_deferred_web_result_emits_web_search_call(
    result_block: dict[str, object],
    prior_item: dict[str, object],
    expected_status: str,
    expected_url: str | None,
) -> None:
    model_response: Final = AnthropicConfig().transform_parsed_response(
        completion_response=_anthropic_response_body([result_block, {"type": "text", "text": "Here is the answer."}]),
        raw_response=httpx.Response(status_code=200, headers={}),
        model_response=ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )

    provider_calls: Final = model_response.choices[0].message.provider_specific_fields.get("web_search_calls")
    assert provider_calls is not None and len(provider_calls) == 1
    assert provider_calls[0].id == prior_item["id"]
    assert provider_calls[0].status == expected_status

    responses_output: Final = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input=[
                {"role": "user", "content": "Check docs"},
                prior_item,
                {"type": "function_call", "call_id": _CLIENT_CALL_ID, "name": "get_env", "arguments": "{}"},
                {"type": "function_call_output", "call_id": _CLIENT_CALL_ID, "output": "ok"},
            ],
            responses_api_request={"tools": [{"type": "web_search"}]},
            chat_completion_response=model_response,
        )
    )
    web_calls: Final = [item for item in responses_output.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in web_calls] == [(prior_item["id"], expected_status)]
    if expected_url is not None:
        assert web_calls[0].action.query == "python 3.14"
        assert [s.url for s in web_calls[0].action.sources] == [expected_url]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streaming_deferred_web_search_result_emits_web_search_call(sync_mode: bool) -> None:
    sse_events: Final[tuple[dict[str, object], ...]] = (
        {
            "type": "message_start",
            "message": _anthropic_response_body([], stop_reason="end_turn"),
        },
        {"type": "content_block_start", "index": 0, "content_block": _SEARCH_RESULT_BLOCK},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Done."}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    )
    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    chunks: Final = [parser.chunk_parser(event) for event in sse_events]
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(chunks),
        request_input=[
            {"role": "user", "content": "Check docs"},
            _pending_search_item(),
            {"type": "function_call", "call_id": _CLIENT_CALL_ID, "name": "get_env", "arguments": "{}"},
            {"type": "function_call_output", "call_id": _CLIENT_CALL_ID, "output": "ok"},
        ],
        responses_api_request={"tools": [{"type": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    events: Final = [event for event in iterator] if sync_mode else [event async for event in iterator]
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    web_calls: Final = [item for item in completed.response.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in web_calls] == [(f"ws_{_SEARCH_ID}", "completed")]
    assert web_calls[0].action.query == "python 3.14"
    assert [s.url for s in web_calls[0].action.sources] == ["https://docs.python.org/3.14/"]


def _sent_server_tool_pairs(messages: Sequence[Mapping[str, object]]) -> tuple[set[str], set[str]]:
    use_ids: Final[set[str]] = set()
    result_ids: Final[set[str]] = set()
    for message in messages:
        content: object = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "server_tool_use" and isinstance(block.get("id"), str):
                use_ids.add(block["id"])
            elif (
                isinstance(block.get("type"), str)
                and block["type"].endswith("_tool_result")
                and isinstance(block.get("tool_use_id"), str)
            ):
                result_ids.add(block["tool_use_id"])
    return use_ids, result_ids


def test_three_turn_deferred_web_search_mixed_with_client_tool_succeeds(respx_mock: respx.MockRouter) -> None:
    tools: Final = [
        {"type": "web_search"},
        {"type": "function", "name": "get_env", "parameters": {"type": "object", "properties": {}}},
    ]
    turn1_body: Final = _anthropic_response_body(
        [
            {"type": "server_tool_use", "id": _SEARCH_ID, "name": "web_search", "input": {"query": "python 3.14"}},
            {"type": "tool_use", "id": _CLIENT_CALL_ID, "name": "get_env", "input": {}},
        ],
        stop_reason="tool_use",
    )
    turn2_body: Final = _anthropic_response_body([_SEARCH_RESULT_BLOCK, {"type": "text", "text": "Python 3.14 ready."}])
    turn3_body: Final = _anthropic_response_body([{"type": "text", "text": "Follow-up answered."}])

    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(200, json=turn1_body),
            httpx.Response(200, json=turn2_body),
            httpx.Response(200, json=turn3_body),
        ]
    )

    user1: Final[dict[str, object]] = {"role": "user", "content": "Search python 3.14 and check env."}
    resp1: Final = litellm.responses(model=_MODEL, input=[user1], tools=tools, api_key="mock_api_key")
    assert [(item.type, getattr(item, "status", None)) for item in resp1.output] == [
        ("web_search_call", "in_progress"),
        ("function_call", "completed"),
    ]

    history2: Final = [
        user1,
        *(item.model_dump(exclude_none=True) for item in resp1.output),
        {"type": "function_call_output", "call_id": _CLIENT_CALL_ID, "output": "linux"},
    ]
    resp2: Final = litellm.responses(model=_MODEL, input=history2, tools=tools, api_key="mock_api_key")
    web_calls2: Final = [item for item in resp2.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in web_calls2] == [(f"ws_{_SEARCH_ID}", "completed")]
    assert web_calls2[0].action.query == "python 3.14"
    assert [s.url for s in web_calls2[0].action.sources] == ["https://docs.python.org/3.14/"]

    history3: Final = [
        *history2,
        *(item.model_dump(exclude_none=True) for item in resp2.output),
        {"role": "user", "content": "Summarize in one line."},
    ]
    resp3: Final = litellm.responses(model=_MODEL, input=history3, tools=tools, api_key="mock_api_key")
    assert resp3.output[-1].content[0].text == "Follow-up answered."

    sent3: Final = json.loads(route.calls[2].request.read())["messages"]
    use_ids, result_ids = _sent_server_tool_pairs(sent3)
    assert use_ids <= result_ids


def _anthropic_sse(*events: Mapping[str, object]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def test_three_turn_streaming_deferred_web_search_mixed_with_client_tool_succeeds(
    respx_mock: respx.MockRouter,
) -> None:
    tools: Final = [
        {"type": "web_search"},
        {"type": "function", "name": "get_env", "parameters": {"type": "object", "properties": {}}},
    ]
    sse1: Final = _anthropic_sse(
        {"type": "message_start", "message": _anthropic_response_body([], stop_reason="tool_use")},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": _SEARCH_ID, "name": "web_search", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "python 3.14"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": _CLIENT_CALL_ID, "name": "get_env", "input": {}},
        },
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    )
    sse2: Final = _anthropic_sse(
        {"type": "message_start", "message": _anthropic_response_body([], stop_reason="end_turn")},
        {"type": "content_block_start", "index": 0, "content_block": _SEARCH_RESULT_BLOCK},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Python 3.14 ready."}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    )
    sse3: Final = _anthropic_sse(
        {"type": "message_start", "message": _anthropic_response_body([], stop_reason="end_turn")},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Follow-up ok."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    )

    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse1),
            httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse2),
            httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse3),
        ]
    )

    user1: Final[dict[str, object]] = {"role": "user", "content": "Search python 3.14 and check env."}
    events1: Final = list(
        litellm.responses(model=_MODEL, input=[user1], tools=tools, stream=True, api_key="mock_api_key")
    )
    resp1: Final = events1[-1].response

    history2: Final = [
        user1,
        *(item.model_dump(exclude_none=True) for item in resp1.output),
        {"type": "function_call_output", "call_id": _CLIENT_CALL_ID, "output": "linux"},
    ]
    events2: Final = list(
        litellm.responses(model=_MODEL, input=history2, tools=tools, stream=True, api_key="mock_api_key")
    )
    resp2: Final = events2[-1].response
    web_calls2: Final = [item for item in resp2.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in web_calls2] == [(f"ws_{_SEARCH_ID}", "completed")]
    assert web_calls2[0].action.query == "python 3.14"
    assert [s.url for s in web_calls2[0].action.sources] == ["https://docs.python.org/3.14/"]

    history3: Final = [
        *history2,
        *(item.model_dump(exclude_none=True) for item in resp2.output),
        {"role": "user", "content": "Summarize in one line."},
    ]
    events3: Final = list(
        litellm.responses(model=_MODEL, input=history3, tools=tools, stream=True, api_key="mock_api_key")
    )
    assert events3[-1].response.output[-1].content[0].text == "Follow-up ok."

    sent3: Final = json.loads(route.calls[2].request.read())["messages"]
    use_ids, result_ids = _sent_server_tool_pairs(sent3)
    assert use_ids <= result_ids


def test_anthropic_messages_pt_replays_deferred_web_search_result_on_subsequent_turn() -> None:
    turn1_assistant: Final = Message(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageToolCall(
                id=_CLIENT_CALL_ID,
                type="function",
                function=Function(name="get_env", arguments="{}"),
            )
        ],
        provider_specific_fields={
            "server_tool_calls": [
                {
                    "id": _SEARCH_ID,
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "python 3.14"}'},
                }
            ]
        },
    )
    turn2_assistant: Final = Message(
        role="assistant",
        content="Python 3.14 ready.",
        provider_specific_fields={"web_search_results": [_SEARCH_RESULT_BLOCK]},
    )

    anthropic_messages: Final = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "Search and check env."},
            turn1_assistant.model_dump(),
            {"role": "tool", "tool_call_id": _CLIENT_CALL_ID, "content": "linux"},
            turn2_assistant.model_dump(),
            {"role": "user", "content": "Follow-up."},
        ],
        model="claude-sonnet-4-5",
        llm_provider="anthropic",
    )

    use_ids, result_ids = _sent_server_tool_pairs(anthropic_messages)
    assert use_ids == {_SEARCH_ID}
    assert result_ids == {_SEARCH_ID}
