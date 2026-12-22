import asyncio
import binascii
import json
import struct
from collections.abc import Awaitable, Callable, Mapping, Sequence
from itertools import chain, groupby
from operator import itemgetter
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from openai.types.responses.response_compaction_item import ResponseCompactionItem
from pydantic import BaseModel

import litellm
from litellm import CustomLLM
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import (
    _PENDING_CACHE_WRITES,  # pyright: ignore[reportPrivateUsage]  # the cache write must land before the turn is asked again
)
from litellm.constants import REDACTED_BY_LITELLM, RESPONSE_FORMAT_TOOL_NAME
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging, StandardLoggingPayloadSetup
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.litellm_core_utils.thinking_text_layout import THINKING_TEXT_LAYOUT_KEY
from litellm.responses.litellm_completion_transformation.handler import (
    LiteLLMCompletionTransformationHandler,
)
from litellm.responses.litellm_completion_transformation.reasoning_items import decode_thinking_blocks
from litellm.responses.litellm_completion_transformation.session_handler import StoredTurns
from litellm.responses.litellm_completion_transformation.tool_search import (
    anthropic_tool_search_chat_tool,
    provider_chat_config,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.caching import DEFAULT_CACHING_SUPPORTED_CALL_TYPES, CachingSupportedCallTypes
from litellm.types.llms.openai import ResponsesAPIResponse, ResponsesAPIStreamEvents
from litellm.types.utils import Message, ModelResponse
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE
from tests.unit.proxy.conftest import httpx_transport


def test_response_api_handler_merges_metadata_and_service_tier_without_error():
    """Sync path must merge kwargs like async; double-splat raises TypeError."""
    handler = LiteLLMCompletionTransformationHandler()

    with patch("litellm.completion", new_callable=MagicMock) as mock_completion:
        mock_completion.return_value = ModelResponse(
            id="id", created=0, model="test", object="chat.completion", choices=[]
        )
        handler.response_api_handler(
            model="test",
            input="hi",
            responses_api_request={},
            request_kwargs={"metadata": {"trace": "abc"}, "service_tier": "auto"},
        )
        assert mock_completion.call_count == 1
        assert mock_completion.call_args.kwargs["metadata"] == {"trace": "abc"}
        assert mock_completion.call_args.kwargs["service_tier"] == "auto"


@pytest.mark.asyncio
async def test_async_response_api_handler_merges_trace_id_without_error():
    handler = LiteLLMCompletionTransformationHandler()

    async def fake_session_handler(
        previous_response_id: str,
        litellm_completion_request: dict[str, object],
        instructions: str | None = None,
        request_kwargs: Mapping[str, object] | None = None,
        previous_response_client_ids: tuple[str, ...] = (),
        input_replaces_history: bool = False,
        stored_turns: StoredTurns | None = None,
        request_input: str | None = None,
    ) -> dict[str, object]:
        litellm_completion_request["litellm_trace_id"] = "session-trace"
        return litellm_completion_request

    with patch.object(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        side_effect=fake_session_handler,
    ):
        with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
            mock_acompletion.return_value = ModelResponse(
                id="id", created=0, model="test", object="chat.completion", choices=[]
            )
            await handler.async_response_api_handler(
                litellm_completion_request={"model": "test"},
                request_input="hi",
                responses_api_request={"previous_response_id": "123"},
                request_kwargs={"litellm_trace_id": "original-trace"},
            )

            assert mock_acompletion.call_count == 1
            assert mock_acompletion.call_args.kwargs["litellm_trace_id"] == "session-trace"


@pytest.mark.asyncio
async def test_aresponses_forwards_timeout_to_acompletion():
    """Regression test: timeout passed to aresponses() must reach acompletion()
    on the completion transformation path (Anthropic, Bedrock, Vertex etc.).

    Previously, `timeout` was a named param of `responses()` but was NOT
    forwarded to `litellm_completion_transformation_handler.response_api_handler`,
    so it was silently dropped — `Router(timeout=N)` was a no-op for Anthropic
    and similar providers, with calls falling back to the provider SDK default
    (~600s for Anthropic).
    """
    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
        mock_acompletion.return_value = ModelResponse(
            id="id",
            created=0,
            model="anthropic/claude-sonnet-4-5",
            object="chat.completion",
            choices=[],
        )

        await litellm.aresponses(
            model="anthropic/claude-sonnet-4-5",
            input="hello",
            timeout=42,
            api_key="sk-ant-fake",
        )

    assert mock_acompletion.call_count == 1
    forwarded_timeout = mock_acompletion.call_args.kwargs.get("timeout")
    assert forwarded_timeout == 42, (
        f"timeout was not forwarded to acompletion (got {forwarded_timeout!r}); "
        "this means Router(timeout=N) silently fails for providers on the "
        "completion transformation path."
    )


class _FakeSpendLogsDB:
    def __init__(self, spend_logs: Sequence[Mapping[str, object]]) -> None:
        self._spend_logs = spend_logs
        self.queries = 0

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        self.queries += 1
        return self._spend_logs


class _FakePrismaClient:
    def __init__(self, spend_logs: Sequence[Mapping[str, object]]) -> None:
        self.db = _FakeSpendLogsDB(spend_logs)


class _AnthropicBlock(BaseModel, frozen=True):
    type: str
    id: str | None = None
    tool_use_id: str | None = None
    text: str | None = None


class _AnthropicMessage(BaseModel, frozen=True):
    role: str
    content: tuple[_AnthropicBlock, ...]


class _AnthropicRequest(BaseModel, frozen=True):
    messages: tuple[_AnthropicMessage, ...]
    system: tuple[_AnthropicBlock, ...] = ()


class _RecordingAnthropicMessages:
    def __init__(self) -> None:
        self.request: _AnthropicRequest | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request = _AnthropicRequest.model_validate_json(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_second_turn",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Il fait 47C."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            request=request,
        )


_MODEL: Final = "anthropic/claude-sonnet-5-5"
_FIRST_TURN_INSTRUCTIONS: Final = "Be terse."
_FIRST_TURN: Final = {
    "request_id": "chatcmpl-first-turn",
    "call_type": "aresponses",
    "session_id": "session-1",
    "proxy_server_request": {
        "model": _MODEL,
        "input": "What is the weather in Tokyo?",
        "instructions": _FIRST_TURN_INSTRUCTIONS,
    },
    "response": {
        "id": "chatcmpl-first-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
                        }
                    ],
                },
            }
        ],
    },
}
_EXPECTED_MESSAGES: Final = [
    ("user", [("text", "What is the weather in Tokyo?")]),
    ("assistant", [("tool_use", "toolu_weather")]),
    ("user", [("tool_result", "toolu_weather")]),
]


async def _continue_first_turn_with_tool_output(instructions: str | None) -> _AnthropicRequest:
    anthropic: Final = _RecordingAnthropicMessages()
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_FIRST_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-first-turn",
            input=[{"type": "function_call_output", "call_id": "toolu_weather", "output": "47C"}],
            instructions=instructions,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )
    assert anthropic.request is not None
    return anthropic.request


def _message_shapes(request: _AnthropicRequest) -> list[tuple[str, list[tuple[str, str | None]]]]:
    return [
        (message.role, [(block.type, block.id or block.tool_use_id or block.text) for block in message.content])
        for message in request.messages
    ]


@pytest.mark.asyncio
async def test_previous_response_id_tool_output_with_new_instructions_builds_valid_anthropic_request() -> None:
    """
    A continuation that resends `instructions` must not land a system message between the replayed
    tool_use and its tool_result, and the previous turn's instructions do not carry over (OpenAI semantics)
    """
    request: Final = await _continue_first_turn_with_tool_output(instructions="Answer in French.")

    assert _message_shapes(request) == _EXPECTED_MESSAGES
    assert [block.text for block in request.system] == ["Answer in French."]


@pytest.mark.asyncio
async def test_previous_response_id_tool_output_without_instructions_keeps_the_previous_turns() -> None:
    """
    A continuation that sends no `instructions` keeps the previous turn's instructions as the system prompt
    """
    request: Final = await _continue_first_turn_with_tool_output(instructions=None)

    assert _message_shapes(request) == _EXPECTED_MESSAGES
    assert [block.text for block in request.system] == [_FIRST_TURN_INSTRUCTIONS]


def _second_turn(instructions: str | None) -> Mapping[str, object]:
    return {
        "request_id": "chatcmpl-second-turn",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {
            "model": _MODEL,
            "input": [{"type": "function_call_output", "call_id": "toolu_weather", "output": "47C"}],
            **({"instructions": instructions} if instructions else {}),
        },
        "response": {
            "id": "chatcmpl-second-turn",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "47C in Tokyo."}}
            ],
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_turn_instructions", "expected_system"),
    [("Answer in French.", "Answer in French."), (None, _FIRST_TURN_INSTRUCTIONS)],
)
async def test_previous_response_id_without_instructions_carries_the_latest_ones_ahead_of_a_tool_roundtrip(
    second_turn_instructions: str | None, expected_system: str
) -> None:
    anthropic: Final = _RecordingAnthropicMessages()
    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        _FakePrismaClient([_FIRST_TURN, _second_turn(second_turn_instructions)]),
    ):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-second-turn",
            input="What about Osaka?",
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    assert anthropic.request is not None
    assert _message_shapes(anthropic.request) == [
        *_EXPECTED_MESSAGES,
        ("assistant", [("text", "47C in Tokyo.")]),
        ("user", [("text", "What about Osaka?")]),
    ]
    assert [block.text for block in anthropic.request.system] == [expected_system]


@pytest.mark.asyncio
async def test_previous_response_id_does_not_replay_redacted_instructions() -> None:
    anthropic: Final = _RecordingAnthropicMessages()
    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        _FakePrismaClient([_FIRST_TURN, _second_turn(REDACTED_BY_LITELLM)]),
    ):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-second-turn",
            input="What about Osaka?",
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    assert anthropic.request is not None
    assert anthropic.request.system == ()


_SEARCH_CALL: Final = {
    "id": "srvtoolu_search",
    "type": "function",
    "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
}
_WEATHER_CALL: Final = {
    "id": "toolu_weather",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
}


def _search_turn(tool_calls: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        "request_id": "chatcmpl-search-turn",
        "call_type": "aresponses",
        "session_id": "session-search",
        "proxy_server_request": {"model": _MODEL, "input": "What is the weather in Tokyo?"},
        "response": {
            "id": "chatcmpl-search-turn",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": None, "tool_calls": list(tool_calls)},
                }
            ],
        },
    }


_ANTHROPIC_SEARCH_TOOL: Final = anthropic_tool_search_chat_tool()


async def _follow_up_messages(
    tool_calls: Sequence[Mapping[str, object]], model: str, custom_llm_provider: str
) -> Sequence[object]:
    return await _follow_up_messages_after(_search_turn(tool_calls), model, custom_llm_provider)


async def _follow_up_messages_after(
    spend_log: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    tools: Sequence[Mapping[str, object]] = (_ANTHROPIC_SEARCH_TOOL,),
    previous_response_id: str = "chatcmpl-search-turn",
) -> Sequence[object]:
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([spend_log])):
        request: Final = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id=previous_response_id,
            litellm_completion_request={
                "model": model,
                "custom_llm_provider": custom_llm_provider,
                "messages": [{"role": "user", "content": "And in Osaka?"}],
                **({"tools": [dict(tool) for tool in tools]} if tools else {}),
            },
            instructions=None,
        )
    return request["messages"]


def _replayed_tool_call_ids(messages: Sequence[object]) -> list[str]:
    assistant_turns: Final = [message for message in messages if isinstance(message, Message)]
    return [tool_call.id for turn in assistant_turns for tool_call in turn.tool_calls or ()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expected_tool_call_ids"),
    [
        ("mistral/mistral-small-latest", "mistral", ["toolu_weather"]),
        ("gemini/gemini-2.5-flash", "gemini", ["toolu_weather"]),
        ("databricks/databricks-claude-sonnet-4-5", "databricks", ["toolu_weather"]),
        (_MODEL, "anthropic", ["srvtoolu_search", "toolu_weather"]),
    ],
)
async def test_previous_response_id_keeps_a_stored_claude_search_call_only_on_an_anthropic_route(
    model: str, custom_llm_provider: str, expected_tool_call_ids: list[str]
) -> None:
    """
    A follow-up that routes a Claude turn's history elsewhere must not replay Anthropic's server-side
    search call as a client tool call, which Mistral answers 400 "Unexpected tool call id"
    """
    messages: Final = await _follow_up_messages([_SEARCH_CALL, _WEATHER_CALL], model, custom_llm_provider)

    assert _replayed_tool_call_ids(messages) == expected_tool_call_ids


@pytest.mark.asyncio
async def test_previous_response_id_drops_a_claude_turn_that_held_only_a_search_call_off_anthropic() -> None:
    messages: Final = await _follow_up_messages([_SEARCH_CALL], "mistral/mistral-small-latest", "mistral")

    assert [message["role"] for message in messages] == ["user", "user"]


def _replayed_search_turn(search_answered: bool) -> Mapping[str, object]:
    search_result: Final = (
        [{"type": "function_call_output", "call_id": "srvtoolu_search", "output": "get_weather"}]
        if search_answered
        else []
    )
    return {
        **_search_turn([]),
        "proxy_server_request": {
            "model": _MODEL,
            "input": [
                {"role": "user", "content": "What is the weather in Tokyo?"},
                {
                    "type": "function_call",
                    "call_id": "srvtoolu_search",
                    "name": "tool_search_tool_regex",
                    "arguments": '{"pattern": "weather"}',
                },
                *search_result,
                {
                    "type": "function_call",
                    "call_id": "toolu_weather",
                    "name": "get_weather",
                    "arguments": '{"city": "Tokyo"}',
                },
                {"type": "function_call_output", "call_id": "toolu_weather", "output": '{"temp_c": 18}'},
            ],
        },
        "response": {
            "id": "chatcmpl-search-turn",
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "It is 18C in Tokyo."},
                }
            ],
        },
    }


def _tool_call_ids_of(message: object) -> Sequence[str]:
    if isinstance(message, Message):
        return [tool_call.id or "" for tool_call in message.tool_calls or ()]
    if isinstance(message, dict):
        return [tool_call["id"] for tool_call in message.get("tool_calls") or ()]
    return []


def _history_tool_ids(messages: Sequence[object]) -> tuple[Sequence[str], Sequence[str]]:
    called: Final = list(chain.from_iterable(map(_tool_call_ids_of, messages)))
    answered: Final = [
        message["tool_call_id"] for message in messages if isinstance(message, dict) and message["role"] == "tool"
    ]
    return called, answered


@pytest.mark.asyncio
@pytest.mark.parametrize("search_answered", [False, True])
@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expect_search"),
    [
        ("mistral/mistral-small-latest", "mistral", False),
        ("anthropic/claude-3-7-sonnet-20250219", "anthropic", True),
        ("azure_ai/claude-deployment", "azure_ai", True),
        (_MODEL, "anthropic", True),
    ],
)
async def test_previous_response_id_drops_a_client_replayed_search_call_only_off_anthropic(
    model: str, custom_llm_provider: str, expect_search: bool, search_answered: bool
) -> None:
    """
    A client can replay Claude's search call as a ``function_call`` input item with its ``srvtoolu_`` id. A later
    turn sent elsewhere must not carry it, which OpenAI-compatible providers answer 400 "did not have response messages"
    """
    messages: Final = await _follow_up_messages_after(
        _replayed_search_turn(search_answered), model, custom_llm_provider
    )

    called, answered = _history_tool_ids(messages)
    search_ids: Final = ["srvtoolu_search"] if expect_search else []
    assert called == [*search_ids, "toolu_weather"]
    assert answered == [*(search_ids if search_answered else []), "toolu_weather"]


def _anthropic_sse(*events: Mapping[str, object]) -> bytes:
    return b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


def test_streamed_responses_over_anthropic_emit_the_responses_event_sequence(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_responses_stream",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Argentina "}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "won."}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    stream: Final = litellm.responses(
        model="anthropic/claude-sonnet-4-5",
        input="Who won the World Cup in 2022?",
        max_output_tokens=100,
        stream=True,
        api_key="mock_api_key",
    )
    events: Final = tuple(stream)
    event_types: Final = tuple(
        event.type for index, event in enumerate(events) if index == 0 or event.type != events[index - 1].type
    )
    deltas: Final = "".join(event.delta for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA)
    completed: Final = events[-1]

    assert event_types == (
        ResponsesAPIStreamEvents.RESPONSE_CREATED,
        ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS,
        ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
        ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
        ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
        ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
        ResponsesAPIStreamEvents.CONTENT_PART_DONE,
        ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
        ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
    )
    assert deltas == "Argentina won."
    assert completed.response.status == "completed"
    assert completed.response.output[0].content[0].text == "Argentina won."


@pytest.mark.parametrize(
    "non_object_frame",
    [
        b"data: 5\n\n",
        b"event: ping\ndata: []\n\n",
        b'data: "x"\n\n',
        b"data: " + b'{"a": ' * 100_000 + b"1" + b"}" * 100_000 + b"\n\n",
    ],
    ids=["number", "array", "string", "deep-object"],
)
def test_streamed_responses_over_anthropic_skip_a_data_line_that_is_not_an_object(
    respx_mock: respx.MockRouter, non_object_frame: bytes
) -> None:
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_responses_non_object",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            )
            + non_object_frame
            + _anthropic_sse(
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Argentina won."}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model="anthropic/claude-sonnet-5-5",
            input="Who won the World Cup in 2022?",
            max_output_tokens=100,
            stream=True,
            api_key="mock_api_key",
        )
    )

    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert events[-1].response.output[0].content[0].text == "Argentina won."


_ANTHROPIC_MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"
_COMPACTION_BLOCK: Final = {"type": "compaction", "content": "The user pasted a long document and asked about it."}
_FIRST_INPUT: Final = ({"role": "user", "content": "What is the first word of the document?"},)
_NEXT_INPUT: Final = ({"role": "user", "content": "And the last word?"},)
_COMPACT_AT_50K: Final = ({"type": "compaction", "compact_threshold": 50000},)


def _anthropic_message(*content: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_compacted",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": list(content),
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.parametrize("output", ["", [], [{"type": "input_text", "text": ""}]])
def test_empty_responses_tool_output_reaches_anthropic_without_json_text(
    respx_mock: respx.MockRouter, output: str | list[dict[str, str]]
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )
    response: Final = litellm.responses(
        model=_MODEL,
        api_key="mock_api_key",
        input=[
            {"role": "user", "content": "Check the weather"},
            {"type": "function_call", "call_id": "call_empty", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_empty", "output": output},
        ],
    )
    sent: Final = json.loads(route.calls.last.request.content)
    assert response.output_text == "ok"
    assert sent["messages"][-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "call_empty", "content": ""}],
    }


def _replay(output: Sequence[BaseModel]) -> list[object]:
    return [*_FIRST_INPUT, *(item.model_dump(exclude_none=True) for item in output), *_NEXT_INPUT]


def _sent_assistant_content(route: respx.Route) -> list[object]:
    sent: Final = json.loads(route.calls.last.request.content)
    return next(message["content"] for message in sent["messages"] if message["role"] == "assistant")


def test_responses_over_anthropic_return_the_compaction_block_and_send_it_back(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(_COMPACTION_BLOCK, {"type": "text", "text": "The."}),
            _anthropic_message({"type": "text", "text": "dog."}),
        ]
    )

    first: Final = litellm.responses(
        model=_MODEL, input=list(_FIRST_INPUT), context_management=list(_COMPACT_AT_50K), api_key="mock_api_key"
    )
    litellm.responses(
        model=_MODEL, input=_replay(first.output), context_management=list(_COMPACT_AT_50K), api_key="mock_api_key"
    )

    assert [item.type for item in first.output] == ["compaction", "message"]
    assert _sent_assistant_content(route) == [_COMPACTION_BLOCK, {"type": "text", "text": "The."}]


def test_streamed_responses_over_anthropic_emit_the_compaction_item_and_send_it_back(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_anthropic_sse(
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_compacted_stream",
                            "type": "message",
                            "role": "assistant",
                            "model": "claude-sonnet-5-5",
                            "content": [],
                            "usage": {"input_tokens": 9, "output_tokens": 1},
                        },
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "compaction", "content": None},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "compaction_delta", "content": _COMPACTION_BLOCK["content"]},
                    },
                    {"type": "content_block_stop", "index": 0},
                    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "The."}},
                    {"type": "content_block_stop", "index": 1},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                    {"type": "message_stop"},
                ),
            ),
            _anthropic_message({"type": "text", "text": "dog."}),
        ]
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input=list(_FIRST_INPUT),
            context_management=list(_COMPACT_AT_50K),
            stream=True,
            api_key="mock_api_key",
        )
    )
    item_events: Final = tuple(
        event
        for event in events
        if event.type in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    )
    completed: Final = events[-1].response
    litellm.responses(
        model=_MODEL, input=_replay(completed.output), context_management=list(_COMPACT_AT_50K), api_key="mock_api_key"
    )

    assert [(event.type, event.output_index, event.item.type) for event in item_events] == [
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, 0, "compaction"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, 1, "message"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, 0, "compaction"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, 1, "message"),
    ]
    assert item_events[0].item.encrypted_content == ""
    assert item_events[0].item.id == item_events[2].item.id
    assert [(item.type, getattr(item, "encrypted_content", None)) for item in completed.output[:1]] == [
        ("compaction", item_events[2].item.encrypted_content)
    ]
    assert completed.output[0].id == item_events[2].item.id
    assert _sent_assistant_content(route) == [_COMPACTION_BLOCK, {"type": "text", "text": "The."}]


def test_streamed_responses_over_anthropic_answer_after_a_failed_compaction(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_failed_compaction",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "compaction", "content": None}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "compaction_delta", "content": None}},
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "The."}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input=list(_FIRST_INPUT),
            context_management=list(_COMPACT_AT_50K),
            stream=True,
            api_key="mock_api_key",
        )
    )

    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert [item.type for item in events[-1].response.output] == ["message"]
    assert events[-1].response.output[0].content[0].text == "The."


@pytest.mark.asyncio
async def test_async_streamed_compaction_item_is_done_before_the_reasoning_that_follows_it() -> None:
    anthropic: Final = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_compacted_thinking",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "compaction", "content": None}},
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "compaction_delta", "content": _COMPACTION_BLOCK["content"]},
                },
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking", "thinking": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "Recall."}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "signature_delta", "signature": "sig"}},
                {"type": "content_block_stop", "index": 1},
                {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "The."}},
                {"type": "content_block_stop", "index": 2},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    stream: Final = await litellm.aresponses(
        model=_MODEL,
        input=list(_FIRST_INPUT),
        context_management=list(_COMPACT_AT_50K),
        stream=True,
        api_key="mock_api_key",
        client=AsyncHTTPHandler(transport=anthropic),
    )
    events: Final = [event async for event in stream]
    done_items: Final = [
        (event.output_index, event.item.type)
        for event in events
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
    ]
    reasoning_done: Final = next(
        index
        for index, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and event.item.type == "reasoning"
    )
    sequence_numbers: Final = [
        event.sequence_number for event in events[: reasoning_done + 1] if getattr(event, "sequence_number", None)
    ]

    assert done_items == [(0, "compaction"), (1, "reasoning"), (2, "message")]
    assert [item.type for item in events[-1].response.output] == ["compaction", "reasoning", "message"]
    assert sequence_numbers == sorted(set(sequence_numbers))


def _compaction_stream_events(*summaries: str) -> tuple[Mapping[str, object], ...]:
    return tuple(
        chain.from_iterable(
            (
                {
                    "type": "content_block_start",
                    "index": 2 * index,
                    "content_block": {"type": "compaction", "content": None},
                },
                {
                    "type": "content_block_delta",
                    "index": 2 * index,
                    "delta": {"type": "compaction_delta", "content": summary},
                },
                {"type": "content_block_stop", "index": 2 * index},
                {"type": "content_block_start", "index": 2 * index + 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 2 * index + 1, "delta": {"type": "text_delta", "text": "Ok."}},
                {"type": "content_block_stop", "index": 2 * index + 1},
            )
            for index, summary in enumerate(summaries)
        )
    )


def test_streamed_compaction_item_done_carries_the_same_newest_block_as_the_completed_response(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_compacted_twice",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                *_compaction_stream_events("First summary.", "Second summary."),
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input=list(_FIRST_INPUT),
            context_management=list(_COMPACT_AT_50K),
            stream=True,
            api_key="mock_api_key",
        )
    )
    streamed: Final = tuple(
        (event.item.id, json.loads(event.item.encrypted_content)["content"])
        for event in events
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and event.item.type == "compaction"
    )
    completed: Final = tuple(
        (item.id, json.loads(item.encrypted_content)["content"])
        for item in events[-1].response.output
        if item.type == "compaction"
    )

    assert streamed == completed
    assert [summary for _, summary in completed] == ["Second summary."]


def test_responses_over_anthropic_send_back_a_compaction_item_replayed_as_sdk_output(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(_COMPACTION_BLOCK, {"type": "text", "text": "The."}),
            _anthropic_message({"type": "text", "text": "dog."}),
        ]
    )

    first: Final = litellm.responses(
        model=_MODEL, input=list(_FIRST_INPUT), context_management=list(_COMPACT_AT_50K), api_key="mock_api_key"
    )
    litellm.responses(
        model=_MODEL,
        input=[*_FIRST_INPUT, *first.output, *_NEXT_INPUT],
        context_management=list(_COMPACT_AT_50K),
        api_key="mock_api_key",
    )

    assert _sent_assistant_content(route)[0] == _COMPACTION_BLOCK


@pytest.mark.asyncio
async def test_router_with_encrypted_content_affinity_sends_the_compaction_block_back(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(_COMPACTION_BLOCK, {"type": "text", "text": "The."}),
            _anthropic_message({"type": "text", "text": "dog."}),
        ]
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {"model": _MODEL, "api_key": "mock_api_key"},
                "model_info": {"id": "deployment-a"},
            }
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
    )

    first: Final = await router.aresponses(
        model="claude", input=list(_FIRST_INPUT), context_management=list(_COMPACT_AT_50K)
    )
    await router.aresponses(model="claude", input=_replay(first.output), context_management=list(_COMPACT_AT_50K))

    assert first.output[0].encrypted_content.startswith("litellm_enc:")
    assert _sent_assistant_content(route) == [_COMPACTION_BLOCK, {"type": "text", "text": "The."}]
    assert [key for key in json.loads(route.calls.last.request.content) if key.startswith("_")] == []


_DOCUMENT_BEFORE_COMPACTION: Final = "The design document pasted before the compaction."
_TURN_BEFORE_COMPACTION: Final = {
    "request_id": "chatcmpl-before-compaction",
    "call_type": "aresponses",
    "session_id": "session-compacted",
    "proxy_server_request": {
        "model": _MODEL,
        "input": [
            {"role": "developer", "content": "Use metric units."},
            {"role": "user", "content": _DOCUMENT_BEFORE_COMPACTION},
        ],
    },
    "response": {
        "id": "chatcmpl-before-compaction",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Read it."}}],
    },
}


class _RecordingRawAnthropicMessages:
    def __init__(self) -> None:
        self.body: str = ""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.body = request.content.decode()
        return _anthropic_message({"type": "text", "text": "dog."})


@pytest.mark.asyncio
@pytest.mark.parametrize("context_management", [None, list(_COMPACT_AT_50K)], ids=["summary_text", "native_block"])
@pytest.mark.parametrize(
    "compaction_item",
    [
        pytest.param(
            {"type": "compaction", "id": "cmp_caller", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
            id="param_dict",
        ),
        pytest.param(
            ResponseCompactionItem(type="compaction", id="cmp_caller", encrypted_content=json.dumps(_COMPACTION_BLOCK)),
            id="sdk_output_item",
        ),
    ],
)
async def test_previous_response_id_with_a_compaction_item_in_input_replays_only_the_stored_instructions(
    context_management: list[Mapping[str, object]] | None,
    compaction_item: Mapping[str, object] | ResponseCompactionItem,
) -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_TURN_BEFORE_COMPACTION])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-before-compaction",
            input=[compaction_item, *_NEXT_INPUT],
            context_management=context_management,
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    assert _DOCUMENT_BEFORE_COMPACTION not in anthropic.body
    assert "Read it." not in anthropic.body
    assert "Use metric units." in anthropic.body
    assert _COMPACTION_BLOCK["content"] in anthropic.body
    assert _NEXT_INPUT[0]["content"] in anthropic.body


class _RecordingCustomLLM(CustomLLM):
    def __init__(self) -> None:
        super().__init__()
        self.sent_messages: list[object] = []

    def completion(self, *args: object, **kwargs: object) -> ModelResponse:
        self.sent_messages.extend(cast(list[object], kwargs["messages"]))
        return litellm.completion(model="gpt-5.6", messages=[{"role": "user", "content": "Hi."}], mock_response="dog.")


def test_responses_over_a_custom_provider_send_a_compaction_item_as_summary_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_llm: Final = _RecordingCustomLLM()
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "compaction-test-llm", "custom_handler": custom_llm}]
    )
    compaction_item: Final = {
        "type": "compaction",
        "id": "cmp_earlier",
        "encrypted_content": json.dumps(_COMPACTION_BLOCK),
    }

    litellm.responses(
        model="compaction-test-llm/my-model",
        input=[*_FIRST_INPUT, {"role": "assistant", "content": "The."}, compaction_item, *_NEXT_INPUT],
        context_management=list(_COMPACT_AT_50K),
        drop_params=True,
    )

    assert custom_llm.sent_messages == [
        {"role": "user", "content": _COMPACTION_BLOCK["content"]},
        *_NEXT_INPUT,
    ]


_WEATHER_CALL: Final = {
    "id": "toolu_weather",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
_TOOL_TURN_BEFORE_COMPACTION: Final = {
    **_TURN_BEFORE_COMPACTION,
    "request_id": "chatcmpl-tool-turn",
    "response": {
        "id": "chatcmpl-tool-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [_WEATHER_CALL]},
            }
        ],
    },
}


def _content_blocks(message: Mapping[str, object]) -> list[Mapping[str, object]]:
    content: Final = message["content"]
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


@pytest.mark.asyncio
@pytest.mark.parametrize("context_management", [None, list(_COMPACT_AT_50K)], ids=["summary_text", "native_block"])
async def test_previous_response_id_with_a_compaction_item_keeps_the_stored_call_its_tool_output_answers(
    context_management: list[Mapping[str, object]] | None,
) -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()
    compaction_item: Final = {
        "type": "compaction",
        "id": "cmp_caller",
        "encrypted_content": json.dumps(_COMPACTION_BLOCK),
    }
    tool_output: Final = {"type": "function_call_output", "call_id": "toolu_weather", "output": "18C and sunny"}

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_TOOL_TURN_BEFORE_COMPACTION])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-tool-turn",
            input=[compaction_item, tool_output],
            context_management=context_management,
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    messages: Final = json.loads(anthropic.body)["messages"]
    call_turn: Final = next(
        index
        for index, message in enumerate(messages)
        if any(block["type"] == "tool_use" for block in _content_blocks(message))
    )
    tool_use: Final = next(block for block in _content_blocks(messages[call_turn]) if block["type"] == "tool_use")
    assert (tool_use["id"], tool_use["input"]) == ("toolu_weather", {"city": "Paris"})
    assert _content_blocks(messages[call_turn + 1])[0]["type"] == "tool_result"
    assert _content_blocks(messages[call_turn + 1])[0]["tool_use_id"] == "toolu_weather"
    assert _COMPACTION_BLOCK["content"] in json.dumps(messages[: call_turn + 1])
    assert _DOCUMENT_BEFORE_COMPACTION not in anthropic.body


_OSAKA_CALL: Final = {**_WEATHER_CALL, "function": {"name": "get_weather", "arguments": '{"city": "Osaka"}'}}
_TOOL_TURN_REUSING_THE_CALL_ID: Final = {
    **_TOOL_TURN_BEFORE_COMPACTION,
    "request_id": "chatcmpl-osaka-turn",
    "proxy_server_request": {
        "model": _MODEL,
        "input": [{"type": "function_call_output", "call_id": "toolu_weather", "output": "18C and sunny"}],
    },
    "response": {
        "id": "chatcmpl-osaka-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [_OSAKA_CALL]},
            }
        ],
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("context_management", [None, list(_COMPACT_AT_50K)], ids=["summary_text", "native_block"])
async def test_previous_response_id_with_a_compaction_item_restores_only_the_newest_stored_call_for_a_reused_call_id(
    context_management: list[Mapping[str, object]] | None,
) -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()
    compaction_item: Final = {
        "type": "compaction",
        "id": "cmp_caller",
        "encrypted_content": json.dumps(_COMPACTION_BLOCK),
    }
    tool_output: Final = {"type": "function_call_output", "call_id": "toolu_weather", "output": "12C and rain"}
    spend_logs: Final = [_TOOL_TURN_BEFORE_COMPACTION, _TOOL_TURN_REUSING_THE_CALL_ID]

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient(spend_logs)):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-osaka-turn",
            input=[compaction_item, tool_output],
            context_management=context_management,
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    messages: Final = json.loads(anthropic.body)["messages"]
    blocks: Final = list(
        chain.from_iterable(
            ((index, block) for block in _content_blocks(message)) for index, message in enumerate(messages)
        )
    )
    tool_uses: Final = [(index, block["id"], block["input"]) for index, block in blocks if block["type"] == "tool_use"]
    tool_results: Final = [(index, block["tool_use_id"]) for index, block in blocks if block["type"] == "tool_result"]
    assert [(tool_id, tool_input) for _, tool_id, tool_input in tool_uses] == [("toolu_weather", {"city": "Osaka"})]
    assert tool_results == [(tool_uses[0][0] + 1, "toolu_weather")]
    assert "12C and rain" in json.dumps(messages[tool_uses[0][0] + 1])


def test_responses_over_anthropic_send_a_compaction_item_as_summary_text_when_the_request_does_not_compact(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "dog."})
    )
    compaction_item: Final = {
        "type": "compaction",
        "id": "cmp_earlier",
        "encrypted_content": json.dumps(_COMPACTION_BLOCK),
    }

    litellm.responses(
        model=_MODEL,
        input=[*_FIRST_INPUT, {"role": "assistant", "content": "The."}, compaction_item, *_NEXT_INPUT],
        api_key="mock_api_key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _COMPACTION_BLOCK["content"]},
                {"type": "text", "text": _NEXT_INPUT[0]["content"]},
            ],
        }
    ]


_CODEX_TOOL_SEARCH: Final = {
    "type": "tool_search",
    "execution": "client",
    "description": "Search the deferred app tools.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}
_SHELL_TOOL: Final = {
    "type": "function",
    "name": "shell",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
}
_CALENDAR_PARAMETERS: Final = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}
_CODEX_SEARCH_CALL: Final = {
    "type": "tool_search_call",
    "call_id": "search-1",
    "execution": "client",
    "arguments": {"query": "calendar create", "limit": 1},
}
_CODEX_SEARCH_OUTPUT: Final = {
    "type": "tool_search_output",
    "call_id": "search-1",
    "status": "completed",
    "execution": "client",
    "tools": [
        {
            "type": "function",
            "name": "mcp__codex_apps__calendar_create_event",
            "description": "Create a calendar event.",
            "defer_loading": True,
            "parameters": _CALENDAR_PARAMETERS,
        }
    ],
}


def _deferred_namespace(name: str, *members: str) -> Mapping[str, object]:
    return {
        "type": "namespace",
        "name": name,
        "description": f"{name} tools",
        "tools": [
            {"type": "function", "name": member, "defer_loading": True, "parameters": _CALENDAR_PARAMETERS}
            for member in members
        ],
    }


def _claude_tool_use(tool_id: str, name: str, tool_input: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_tool_use",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def _sent(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


def test_responses_over_anthropic_offer_codex_tool_search_as_a_function_and_hold_back_deferred_tools(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )

    litellm.responses(
        model=_MODEL,
        input="Create a calendar event",
        tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL, _deferred_namespace("mcp__vercel__", "list_projects")],
        api_key="mock_api_key",
    )

    sent_tools: Final = _sent(route)["tools"]
    assert [tool["name"] for tool in sent_tools] == ["tool_search", "shell"]
    assert sent_tools[0]["description"] == _CODEX_TOOL_SEARCH["description"]
    assert sent_tools[0]["input_schema"] == _CODEX_TOOL_SEARCH["parameters"]
    assert "defer_loading" not in json.dumps(sent_tools)


@pytest.mark.parametrize("tool_input", [{"query": "calendar create", "limit": 1}, {"query": "calendar create"}])
def test_claude_calling_tool_search_comes_back_as_a_client_tool_search_call(
    respx_mock: respx.MockRouter, tool_input: Mapping[str, object]
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_claude_tool_use("toolu_search", "tool_search", tool_input)
    )

    response: Final = litellm.responses(
        model=_MODEL, input="Create a calendar event", tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL], api_key="mock_api_key"
    )

    (item,) = response.output
    assert (item.type, item.execution, item.call_id, item.arguments) == (
        "tool_search_call",
        "client",
        "toolu_search",
        tool_input,
    )


def test_claude_calling_a_function_named_tool_search_stays_a_function_call_without_codex_tool_search(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_claude_tool_use("toolu_search", "tool_search", {"query": "calendar"})
    )
    own_tool_search: Final = {**_SHELL_TOOL, "name": "tool_search"}

    response: Final = litellm.responses(model=_MODEL, input="Search", tools=[own_tool_search], api_key="mock_api_key")

    (item,) = response.output
    assert (item.type, item.name, json.loads(item.arguments)) == ("function_call", "tool_search", {"query": "calendar"})


def test_streamed_claude_tool_search_is_one_client_tool_search_call_item(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_search_stream",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "toolu_search", "name": "tool_search", "input": {}},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"query": "calendar create",'},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": ' "limit": 1}'},
                },
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input="Create a calendar event",
            tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
            stream=True,
            api_key="mock_api_key",
        )
    )

    done: Final = [event.item for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]
    assert [(item.type, item.execution, item.call_id, item.arguments) for item in done] == [
        ("tool_search_call", "client", "toolu_search", {"query": "calendar create", "limit": 1})
    ]
    assert not any(event.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA for event in events)
    assert [item.type for item in events[-1].response.output] == ["tool_search_call"]


def test_codex_tool_search_output_loads_the_found_tool_and_answers_the_search_on_anthropic(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_claude_tool_use("toolu_event", "mcp__codex_apps__calendar_create_event", {"title": "Standup"})
    )

    response: Final = litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "Create a calendar event called Standup"},
            _CODEX_SEARCH_CALL,
            _CODEX_SEARCH_OUTPUT,
        ],
        tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
        api_key="mock_api_key",
    )

    sent: Final = _sent(route)
    assert [(tool["name"], tool["input_schema"]) for tool in sent["tools"][1:]] == [
        ("shell", _SHELL_TOOL["parameters"]),
        ("mcp__codex_apps__calendar_create_event", _CALENDAR_PARAMETERS),
    ]
    assert "defer_loading" not in json.dumps(sent["tools"])
    (assistant, answer) = sent["messages"][1:]
    assert [block for block in assistant["content"] if block["type"] == "tool_use"] == [
        {"type": "tool_use", "id": "search-1", "name": "tool_search", "input": {"query": "calendar create", "limit": 1}}
    ]
    (result,) = answer["content"]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "search-1"
    assert "mcp__codex_apps__calendar_create_event" in json.dumps(result["content"])
    (item,) = response.output
    assert (item.type, item.name, json.loads(item.arguments)) == (
        "function_call",
        "mcp__codex_apps__calendar_create_event",
        {"title": "Standup"},
    )


def test_a_namespace_codex_loads_through_tool_search_is_callable_and_its_calls_keep_the_namespace(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_claude_tool_use("toolu_projects", "mcp__vercel____list_projects", {"title": "x"})
    )
    loaded: Final = _deferred_namespace("mcp__vercel__", "list_projects", "get_project")

    response: Final = litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "List my Vercel projects"},
            {**_CODEX_SEARCH_CALL, "arguments": {"query": "vercel projects"}},
            {**_CODEX_SEARCH_OUTPUT, "tools": [loaded]},
        ],
        tools=[_CODEX_TOOL_SEARCH, loaded],
        api_key="mock_api_key",
    )

    assert [tool["name"] for tool in _sent(route)["tools"]] == [
        "tool_search",
        "mcp__vercel____list_projects",
        "mcp__vercel____get_project",
    ]
    (item,) = response.output
    assert (item.type, item.namespace, item.name) == ("function_call", "mcp__vercel__", "list_projects")


def test_codex_tool_search_output_loading_the_same_tool_twice_sends_it_once(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )

    litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "Create two events"},
            _CODEX_SEARCH_CALL,
            _CODEX_SEARCH_OUTPUT,
            {**_CODEX_SEARCH_CALL, "call_id": "search-2"},
            {**_CODEX_SEARCH_OUTPUT, "call_id": "search-2"},
        ],
        tools=[_CODEX_TOOL_SEARCH],
        api_key="mock_api_key",
    )

    assert [tool["name"] for tool in _sent(route)["tools"]] == ["tool_search", "mcp__codex_apps__calendar_create_event"]


def _stored_tool_call_turn(
    request_id: str, request_input: object, tool_call_id: str, name: str, arguments: str
) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "call_type": "aresponses",
        "session_id": "codex-session",
        "proxy_server_request": {"model": _MODEL, "input": request_input, "tools": [_CODEX_TOOL_SEARCH, _SHELL_TOOL]},
        "response": {
            "id": request_id,
            "object": "chat.completion",
            "created": 0,
            "model": _MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": tool_call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
                        ],
                    },
                }
            ],
        },
    }


_SEARCH_TURN: Final = _stored_tool_call_turn(
    "chatcmpl-search-turn",
    "Create a calendar event titled Standup.",
    "search-1",
    "tool_search",
    '{"query": "calendar"}',
)
_SEARCH_TURN_STORED_AS_RESPONSE: Final = {
    **_SEARCH_TURN,
    "response": {"id": "chatcmpl-search-turn", "object": "response", "output": [_CODEX_SEARCH_CALL]},
}
_CALENDAR_TURN: Final = _stored_tool_call_turn(
    "chatcmpl-calendar-turn",
    [_CODEX_SEARCH_OUTPUT],
    "toolu_standup",
    "mcp__codex_apps__calendar_create_event",
    '{"title": "Standup"}',
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "search_turn", [_SEARCH_TURN, _SEARCH_TURN_STORED_AS_RESPONSE], ids=["chat_completion", "responses_output"]
)
async def test_previous_response_id_keeps_the_tools_an_earlier_codex_tool_search_loaded(
    search_turn: Mapping[str, object],
) -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()
    prisma_client: Final = _FakePrismaClient([search_turn, _CALENDAR_TURN])

    with patch("litellm.proxy.proxy_server.prisma_client", prisma_client):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-calendar-turn",
            input=[
                {"type": "function_call_output", "call_id": "toolu_standup", "output": "Created Standup."},
                {"role": "user", "content": "Now create another event titled Retro."},
            ],
            tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    sent: Final = json.loads(anthropic.body)
    assert [tool["name"] for tool in sent["tools"]] == [
        "tool_search",
        "shell",
        "mcp__codex_apps__calendar_create_event",
    ]
    assert [
        [(block["type"], block.get("id") or block.get("tool_use_id")) for block in message["content"]]
        for message in sent["messages"][1:]
    ] == [
        [("tool_use", "search-1")],
        [("tool_result", "search-1")],
        [("tool_use", "toolu_standup")],
        [("tool_result", "toolu_standup"), ("text", None)],
    ]
    assert prisma_client.db.queries == 2


_WEATHER_TOOL: Final = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    "defer_loading": True,
}
_SEARCHABLE_TOOLS: Final = ({"type": "tool_search"}, _WEATHER_TOOL)
_WEATHER_QUESTION: Final = ({"role": "user", "content": "What is the weather in Paris?"},)
_SEARCH_USE: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01Search",
    "name": "tool_search_tool_regex",
    "input": {"pattern": "weather"},
}
_SEARCH_RESULT: Final = {
    "type": "tool_search_tool_result",
    "tool_use_id": "srvtoolu_01Search",
    "content": {
        "type": "tool_search_tool_search_result",
        "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
    },
}
_WEATHER_USE: Final = {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {"city": "Paris"}}
_WEATHER_ANSWER: Final = {"type": "function_call_output", "call_id": "toolu_01Weather", "output": "18C and sunny"}


_TOOL_NAMES_ON_EACH_SIDE: Final = pytest.mark.parametrize(
    ("caller_name", "claude_name"),
    [("get_weather", "get_weather"), ("weather.get", "weather_get")],
    ids=["valid_name", "name_anthropic_rewrites"],
)


def _search_result_finding(tool_name: str) -> Mapping[str, object]:
    return {
        **_SEARCH_RESULT,
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": tool_name}],
        },
    }


@_TOOL_NAMES_ON_EACH_SIDE
def test_responses_over_anthropic_return_the_tool_search_output_and_send_the_search_back_without_a_stored_turn(
    respx_mock: respx.MockRouter, caller_name: str, claude_name: str
) -> None:
    tools: Final = [{"type": "tool_search"}, {**_WEATHER_TOOL, "name": caller_name}]
    search_result: Final = _search_result_finding(claude_name)
    weather_use: Final = {**_WEATHER_USE, "name": claude_name}
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message(_SEARCH_USE, search_result, weather_use)
    )

    first: Final = litellm.responses(model=_MODEL, input=list(_WEATHER_QUESTION), tools=tools, api_key="mock_api_key")
    litellm.responses(
        model=_MODEL,
        input=[*_WEATHER_QUESTION, *(item.model_dump(exclude_none=True) for item in first.output), _WEATHER_ANSWER],
        tools=tools,
        api_key="mock_api_key",
    )

    assert [item.type for item in first.output] == ["tool_search_call", "tool_search_output", "function_call"]
    search_output: Final = first.output[1]
    assert (search_output.id, search_output.call_id) == ("tso_srvtoolu_01Search", "srvtoolu_01Search")
    assert (search_output.execution, search_output.status) == ("server", "completed")
    assert [dict(tool) for tool in search_output.tools] == tools[1:]
    assert first.output[2].name == caller_name
    assert _sent_assistant_content(route) == [_SEARCH_USE, search_result, weather_use]


def test_responses_over_anthropic_send_each_thinking_block_back_ahead_of_its_tool_search(
    respx_mock: respx.MockRouter,
) -> None:
    thinking_before_search: Final = {"type": "thinking", "thinking": "Find a weather tool.", "signature": "sig-1"}
    thinking_after_search: Final = {"type": "thinking", "thinking": "Call get_weather.", "signature": "sig-2"}
    claude_turn: Final = (thinking_before_search, _SEARCH_USE, _SEARCH_RESULT, thinking_after_search, _WEATHER_USE)
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_message(*claude_turn))

    first: Final = litellm.responses(
        model=_MODEL, input=list(_WEATHER_QUESTION), tools=list(_SEARCHABLE_TOOLS), api_key="mock_api_key"
    )
    litellm.responses(
        model=_MODEL,
        input=[*_WEATHER_QUESTION, *(item.model_dump(exclude_none=True) for item in first.output), _WEATHER_ANSWER],
        tools=list(_SEARCHABLE_TOOLS),
        api_key="mock_api_key",
    )

    assert _sent_assistant_content(route) == list(claude_turn)


def test_responses_over_anthropic_never_send_thinking_blocks_side_by_side_after_a_tool_search_and_a_web_search(
    respx_mock: respx.MockRouter,
) -> None:
    blocks: Final = tuple({"type": "thinking", "thinking": step, "signature": f"sig-{step}"} for step in "abc")
    claude_turn: Final = (
        blocks[0],
        _SEARCH_USE,
        _SEARCH_RESULT,
        blocks[1],
        _RAN_SEARCH,
        _RAN_SEARCH_RESULT,
        blocks[2],
        _WEATHER_USE,
    )
    tools: Final = [*_SEARCHABLE_TOOLS, {"type": "web_search"}]
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_message(*claude_turn))

    first: Final = litellm.responses(model=_MODEL, input=list(_WEATHER_QUESTION), tools=tools, api_key="mock_api_key")
    litellm.responses(
        model=_MODEL,
        input=[*_WEATHER_QUESTION, *(item.model_dump(exclude_none=True) for item in first.output), _WEATHER_ANSWER],
        tools=tools,
        api_key="mock_api_key",
    )

    sent_types: Final = [block["type"] for block in _sent_assistant_content(route)]
    assert ("thinking", "thinking") not in zip(sent_types, sent_types[1:])
    assert blocks[2] in _sent_assistant_content(route)


@pytest.mark.parametrize(
    ("search_tools", "search_use"),
    [
        pytest.param((), _SEARCH_USE, id="regex"),
        pytest.param(
            ({"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},),
            {**_SEARCH_USE, "name": "tool_search_tool_bm25", "input": {"query": "weather"}},
            id="bm25",
        ),
    ],
)
def test_responses_over_anthropic_send_a_search_back_under_the_anthropic_search_tool_that_ran_it(
    respx_mock: respx.MockRouter, search_tools: tuple[Mapping[str, object], ...], search_use: Mapping[str, object]
) -> None:
    tools: Final = [{"type": "tool_search"}, *search_tools, _WEATHER_TOOL]
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message(search_use, _SEARCH_RESULT, _WEATHER_USE)
    )

    first: Final = litellm.responses(model=_MODEL, input=list(_WEATHER_QUESTION), tools=tools, api_key="mock_api_key")
    litellm.responses(
        model=_MODEL,
        input=[*_WEATHER_QUESTION, *(item.model_dump(exclude_none=True) for item in first.output), _WEATHER_ANSWER],
        tools=tools,
        api_key="mock_api_key",
    )

    assert _sent_assistant_content(route) == [search_use, _SEARCH_RESULT, _WEATHER_USE]


def _tool_search_stream(*events: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_tool_search_stream",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "usage": {"input_tokens": 9, "output_tokens": 1},
                },
            },
            *events,
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}},
            {"type": "message_stop"},
        ),
    )


def _streamed_tool_use(index: int, block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": {**block, "input": {}}},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])},
        },
        {"type": "content_block_stop", "index": index},
    )


@_TOOL_NAMES_ON_EACH_SIDE
def test_streamed_responses_over_anthropic_emit_the_tool_search_output_in_order_at_its_completed_position(
    respx_mock: respx.MockRouter, caller_name: str, claude_name: str
) -> None:
    tools: Final = [{"type": "tool_search"}, {**_WEATHER_TOOL, "name": caller_name}]
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_tool_search_stream(
            *_streamed_tool_use(0, _SEARCH_USE),
            {"type": "content_block_start", "index": 1, "content_block": _search_result_finding(claude_name)},
            {"type": "content_block_stop", "index": 1},
            *_streamed_tool_use(2, {**_WEATHER_USE, "name": claude_name}),
        )
    )

    events: Final = tuple(
        litellm.responses(model=_MODEL, input=list(_WEATHER_QUESTION), tools=tools, stream=True, api_key="mock")
    )

    completed: Final = events[-1].response.output
    added: Final = {
        event.item.id: event.output_index
        for event in events
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    }
    done: Final = [event for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]
    assert [item.type for item in completed] == ["tool_search_call", "tool_search_output", "function_call"]
    assert [event.output_index for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED] == [
        0,
        1,
        2,
    ]
    assert [(event.output_index, event.item.id) for event in done] == [
        (index, item.id) for index, item in enumerate(completed)
    ]
    assert {event.item.id: event.output_index for event in done} == added
    search_output: Final = next(event.item for event in done if event.item.type == "tool_search_output")
    assert search_output.model_dump() == completed[1].model_dump()
    assert (search_output.call_id, search_output.status) == ("srvtoolu_01Search", "completed")
    assert [dict(tool) for tool in search_output.tools] == tools[1:]
    assert completed[2].name == caller_name


_STATELESS_SEARCH_TURN: Final = {
    **_search_turn([]),
    "proxy_server_request": {
        "model": _MODEL,
        "input": [
            *_WEATHER_QUESTION,
            {
                "type": "tool_search_call",
                "id": "tsc_srvtoolu_01Search",
                "call_id": "srvtoolu_01Search",
                "arguments": {"pattern": "weather"},
                "execution": "server",
                "status": "completed",
            },
            {
                "type": "tool_search_output",
                "id": "tso_srvtoolu_01Search",
                "call_id": "srvtoolu_01Search",
                "execution": "server",
                "status": "completed",
                "tools": [_WEATHER_TOOL],
            },
            {
                "type": "function_call",
                "id": "fc_toolu_01Weather",
                "call_id": "toolu_01Weather",
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            },
            _WEATHER_ANSWER,
        ],
    },
    "response": {
        "id": "chatcmpl-search-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "It is 18C in Paris."}}
        ],
    },
}


@pytest.mark.asyncio
async def test_previous_response_id_sends_back_a_search_the_stored_turn_got_as_input_items() -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_STATELESS_SEARCH_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input="And in Osaka?",
            tools=list(_SEARCHABLE_TOOLS),
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    messages: Final = json.loads(anthropic.body)["messages"]
    assert next(message["content"] for message in messages if message["role"] == "assistant") == [
        _SEARCH_USE,
        _SEARCH_RESULT,
        _WEATHER_USE,
    ]


@pytest.mark.asyncio
async def test_previous_response_id_keeps_a_stored_search_when_the_follow_up_sends_no_search_tool() -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()
    loaded_weather_tool: Final = {key: value for key, value in _WEATHER_TOOL.items() if key != "defer_loading"}

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_STATELESS_SEARCH_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input="And in Osaka?",
            tools=[loaded_weather_tool],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    messages: Final = json.loads(anthropic.body)["messages"]
    assert next(message["content"] for message in messages if message["role"] == "assistant") == [
        _SEARCH_USE,
        _SEARCH_RESULT,
        _WEATHER_USE,
    ]


_SERVER_HELD_SEARCH_TURN: Final = {
    **_search_turn([]),
    "proxy_server_request": {"model": _MODEL, "input": list(_WEATHER_QUESTION)},
    "response": {
        "id": "chatcmpl-search-turn",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_01Weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01Search",
                                "type": "function",
                                "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
                            }
                        ],
                        "tool_results": [_SEARCH_RESULT],
                    },
                },
            }
        ],
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        list(_SEARCHABLE_TOOLS),
        [{key: value for key, value in _WEATHER_TOOL.items() if key != "defer_loading"}],
    ],
    ids=["follow_up_sends_the_search_tool", "follow_up_sends_no_search_tool"],
)
async def test_previous_response_id_replays_a_search_claude_ran_whatever_search_tool_the_follow_up_sends(
    tools: list[Mapping[str, object]],
) -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_SERVER_HELD_SEARCH_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input=[_WEATHER_ANSWER, {"role": "user", "content": "And in Osaka?"}],
            tools=tools,
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    messages: Final = json.loads(anthropic.body)["messages"]
    assert next(message["content"] for message in messages if message["role"] == "assistant") == [
        _SEARCH_USE,
        _SEARCH_RESULT,
        _WEATHER_USE,
    ]


@pytest.mark.asyncio
async def test_previous_response_id_drops_a_search_the_stored_turn_got_as_input_items_off_anthropic() -> None:
    messages: Final = await _follow_up_messages_after(_STATELESS_SEARCH_TURN, "mistral/mistral-small-latest", "mistral")

    assert _history_tool_ids(messages) == (["toolu_01Weather"], ["toolu_01Weather"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("anthropic/claude-3-7-sonnet-20250219", "anthropic"),
        ("azure_ai/claude-deployment", "azure_ai"),
        ("bedrock/invoke/us.anthropic.claude-sonnet-5-5", "bedrock"),
    ],
)
async def test_previous_response_id_keeps_a_stored_search_on_claude_routes_the_cost_map_does_not_flag(
    model: str, custom_llm_provider: str
) -> None:
    messages: Final = await _follow_up_messages_after(_STATELESS_SEARCH_TURN, model, custom_llm_provider)

    assert _history_tool_ids(messages)[0] == ["srvtoolu_01Search", "toolu_01Weather"]


@pytest.mark.asyncio
async def test_a_codex_additional_tools_item_sends_claude_its_tools_but_not_its_text() -> None:
    anthropic: Final = _RecordingRawAnthropicMessages()

    await litellm.aresponses(
        model=_MODEL,
        input=[
            {"type": "additional_tools", "role": "developer", "content": "Reply PINEAPPLE.", "tools": [_SHELL_TOOL]},
            {"role": "user", "content": "Hi"},
        ],
        api_key="sk-ant-fake",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
    )

    sent: Final = json.loads(anthropic.body)
    assert [tool["name"] for tool in sent["tools"]] == ["shell"]
    assert "PINEAPPLE" not in json.dumps(sent)


@pytest.mark.asyncio
async def test_previous_response_id_names_a_malformed_item_after_a_codex_additional_tools_item_by_its_index() -> None:
    weather_tool: Final = {
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {}},
    }

    with (
        patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_SEARCH_TURN, _CALENDAR_TURN])),
        pytest.raises(litellm.BadRequestError) as raised,
    ):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-calendar-turn",
            input=[
                {"type": "additional_tools", "role": "developer", "tools": [weather_tool]},
                {"type": "function_call_output", "call_id": "toolu_standup", "output": "Created Standup."},
                {"role": ["user"], "content": "Now create another event titled Retro."},
            ],
            tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(_RecordingRawAnthropicMessages())),
        )

    assert "'input[2].role'" in raised.value.message


_REFUSAL_EXPLANATION: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]["explanation"]
_ANSWER_BEFORE_REFUSAL: Final = {"type": "text", "text": "Here is the start."}


def _part_texts(item: BaseModel) -> list[tuple[str, str]]:
    return [(part["type"], part.get("text") or part.get("refusal")) for part in item.model_dump()["content"]]


@pytest.mark.parametrize(
    ("content", "expected_parts"),
    [
        ((), [("refusal", _REFUSAL_EXPLANATION)]),
        (
            (_ANSWER_BEFORE_REFUSAL,),
            [("output_text", _ANSWER_BEFORE_REFUSAL["text"]), ("refusal", _REFUSAL_EXPLANATION)],
        ),
    ],
    ids=["refusal_only", "answer_then_refusal"],
)
def test_responses_over_anthropic_return_the_refusal_explanation_as_a_refusal_part(
    respx_mock: respx.MockRouter, content: tuple[Mapping[str, object], ...], expected_parts: list[tuple[str, str]]
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json={**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "content": list(content)})
    )

    response: Final = litellm.responses(model=_MODEL, input="Write the exploit.", api_key="mock_api_key")

    assert (response.status, response.incomplete_details.reason) == ("incomplete", "content_filter")
    assert [_part_texts(item) for item in response.output] == [expected_parts]


def test_a_refused_responses_turn_sent_back_keeps_its_explanation_in_the_history(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json={**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "content": []})
    )
    refused: Final = litellm.responses(model=_MODEL, input="Write the exploit.", api_key="mock_api_key")

    litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "Write the exploit."},
            *(item.model_dump(exclude_none=True) for item in refused.output),
            {"role": "user", "content": "Then explain what SFT is."},
        ],
        api_key="mock_api_key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert [(message["role"], message["content"]) for message in sent["messages"][1:2]] == [
        ("assistant", [{"type": "text", "text": _REFUSAL_EXPLANATION}])
    ]


def _refusal_stream(*content: Mapping[str, object]) -> bytes:
    text_events: Final = tuple(
        chain.from_iterable(
            (
                {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": block["text"]}},
                {"type": "content_block_stop", "index": index},
            )
            for index, block in enumerate(content)
        )
    )
    return _anthropic_sse(
        {
            "type": "message_start",
            "message": {**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "content": [], "stop_reason": None, "stop_details": None},
        },
        *text_events,
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_sequence": None,
                "stop_details": ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"],
            },
            "usage": {"output_tokens": 0},
        },
        {"type": "message_stop"},
    )


_REFUSAL_PART_EVENTS: Final = (
    ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
    ResponsesAPIStreamEvents.REFUSAL_DELTA,
    ResponsesAPIStreamEvents.REFUSAL_DONE,
    ResponsesAPIStreamEvents.CONTENT_PART_DONE,
)
_TEXT_PART_EVENTS: Final = (
    ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
    ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
    ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
    ResponsesAPIStreamEvents.CONTENT_PART_DONE,
)


@pytest.mark.parametrize(
    ("content", "part_events", "expected_parts"),
    [
        ((), _REFUSAL_PART_EVENTS, [("refusal", _REFUSAL_EXPLANATION)]),
        (
            (_ANSWER_BEFORE_REFUSAL,),
            (*_TEXT_PART_EVENTS, *_REFUSAL_PART_EVENTS),
            [("output_text", _ANSWER_BEFORE_REFUSAL["text"]), ("refusal", _REFUSAL_EXPLANATION)],
        ),
    ],
    ids=["refusal_only", "answer_then_refusal"],
)
def test_streamed_responses_over_anthropic_stream_the_refusal_explanation_as_a_refusal_part(
    respx_mock: respx.MockRouter,
    content: tuple[Mapping[str, object], ...],
    part_events: tuple[ResponsesAPIStreamEvents, ...],
    expected_parts: list[tuple[str, str]],
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_refusal_stream(*content)
        )
    )

    events: Final = tuple(
        litellm.responses(model=_MODEL, input="Write the exploit.", stream=True, api_key="mock_api_key")
    )
    refusal_done: Final = next(event for event in events if event.type == ResponsesAPIStreamEvents.REFUSAL_DONE)
    item_done: Final = next(event for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    finished: Final = events[-1]

    assert tuple(event.type for event in events) == (
        ResponsesAPIStreamEvents.RESPONSE_CREATED,
        ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS,
        ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
        *part_events,
        ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
        ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
    )
    assert (refusal_done.content_index, refusal_done.refusal) == (len(expected_parts) - 1, _REFUSAL_EXPLANATION)
    assert _part_texts(item_done.item) == expected_parts
    assert finished.response.incomplete_details.reason == "content_filter"
    assert [_part_texts(item) for item in finished.response.output] == [expected_parts]


def test_streamed_responses_over_anthropic_give_a_refusal_after_thinking_its_own_message(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        **ANTHROPIC_DOCS_REFUSAL_MESSAGE,
                        "content": [],
                        "stop_reason": None,
                        "stop_details": None,
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hmm."}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "refusal",
                        "stop_sequence": None,
                        "stop_details": ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"],
                    },
                    "usage": {"output_tokens": 3},
                },
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL, input="Write the exploit.", reasoning={"effort": "low"}, stream=True, api_key="mock_api_key"
        )
    )
    refusal_done: Final = next(event for event in events if event.type == ResponsesAPIStreamEvents.REFUSAL_DONE)
    finished: Final = events[-1]

    assert (refusal_done.output_index, refusal_done.content_index, refusal_done.refusal) == (
        1,
        0,
        _REFUSAL_EXPLANATION,
    )
    assert [item.type for item in finished.response.output] == ["reasoning", "message"]
    assert _part_texts(finished.response.output[1]) == [("refusal", _REFUSAL_EXPLANATION)]


_RAN_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_ran",
    "name": "web_search",
    "input": {"query": "tokyo"},
}
_RAN_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_ran",
    "content": [
        {"type": "web_search_result", "url": "https://tokyo.example", "title": "Tokyo", "encrypted_content": "e"}
    ],
}
_THINKING_BEFORE_SEARCHES: Final = {
    "type": "thinking",
    "thinking": "Find each sister city in turn.",
    "signature": "sig",
}
_TEXT_BEFORE_PENDING_SEARCH: Final = {"type": "text", "text": "Tokyo pairs with Paris. Checking Paris next."}
_PENDING_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_pending",
    "name": "web_search",
    "input": {"query": "next city"},
}
_EXPECTED_PAUSED_OUTPUT: Final = [
    ("web_search_call", "completed", "tokyo"),
    ("web_search_call", "in_progress", "next city"),
]


def _search_calls(output: Sequence[BaseModel]) -> list[tuple[str, str, str]]:
    return [(item.type, item.status, item.action.query) for item in output if item.type == "web_search_call"]


def _reasoning_and_message_statuses(output: Sequence[BaseModel]) -> tuple[list[str], list[str]]:
    return (
        [item.status for item in output if item.type == "reasoning"],
        [item.status for item in output if item.type == "message"],
    )


def _last_item(output: Sequence[BaseModel]) -> tuple[str, str]:
    return output[-1].type, output[-1].status


def _status_and_incomplete_details(response: ResponsesAPIResponse) -> tuple[str | None, Mapping[str, object] | None]:
    details: Final = response.incomplete_details
    return response.status, details.model_dump() if details is not None else None


_PAUSED_OR_CUT: Final = pytest.mark.parametrize(
    ("stop_reason", "expected_status", "expected_incomplete_details"),
    [
        ("pause_turn", "completed", None),
        ("max_tokens", "incomplete", {"reason": "max_output_tokens"}),
    ],
    ids=["paused", "max_tokens"],
)


@_PAUSED_OR_CUT
def test_responses_over_anthropic_report_a_paused_turn_as_completed_with_its_pending_search(
    respx_mock: respx.MockRouter,
    stop_reason: str,
    expected_status: str,
    expected_incomplete_details: Mapping[str, object] | None,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                **ANTHROPIC_DOCS_REFUSAL_MESSAGE,
                "content": [
                    _THINKING_BEFORE_SEARCHES,
                    _RAN_SEARCH,
                    _RAN_SEARCH_RESULT,
                    _TEXT_BEFORE_PENDING_SEARCH,
                    _PENDING_SEARCH,
                ],
                "stop_reason": stop_reason,
                "stop_details": None,
            },
        )
    )

    response: Final = litellm.responses(
        model=_MODEL, input="Chain sister cities.", tools=[{"type": "web_search"}], api_key="mock_api_key"
    )

    assert _status_and_incomplete_details(response) == (expected_status, expected_incomplete_details)
    assert _search_calls(response.output) == _EXPECTED_PAUSED_OUTPUT
    assert _reasoning_and_message_statuses(response.output) == ([expected_status], [expected_status])
    assert _last_item(response.output) == ("web_search_call", "in_progress")


def _server_tool_use_events(index: int, block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": {**block, "input": {}}},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])},
        },
        {"type": "content_block_stop", "index": index},
    )


@_PAUSED_OR_CUT
def test_streamed_responses_over_anthropic_complete_a_paused_turn_with_its_pending_search_in_progress(
    respx_mock: respx.MockRouter,
    stop_reason: str,
    expected_status: str,
    expected_incomplete_details: Mapping[str, object] | None,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "content": [], "stop_reason": None},
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": _THINKING_BEFORE_SEARCHES["thinking"]},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": _THINKING_BEFORE_SEARCHES["signature"]},
                },
                {"type": "content_block_stop", "index": 0},
                *_server_tool_use_events(1, _RAN_SEARCH),
                {"type": "content_block_start", "index": 2, "content_block": _RAN_SEARCH_RESULT},
                {"type": "content_block_stop", "index": 2},
                {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
                {
                    "type": "content_block_delta",
                    "index": 3,
                    "delta": {"type": "text_delta", "text": _TEXT_BEFORE_PENDING_SEARCH["text"]},
                },
                {"type": "content_block_stop", "index": 3},
                *_server_tool_use_events(4, _PENDING_SEARCH),
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input="Chain sister cities.",
            tools=[{"type": "web_search"}],
            stream=True,
            api_key="mock_api_key",
        )
    )
    pending_item_id: Final = f"ws_{_PENDING_SEARCH['id']}"
    pending_events: Final = [
        event.type
        for event in events
        if getattr(event, "item_id", None) == pending_item_id
        or getattr(getattr(event, "item", None), "id", None) == pending_item_id
    ]
    finished: Final = events[-1]

    assert pending_events == [
        ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
        ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS,
        ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
    ]
    assert finished.type == f"response.{expected_status}"
    assert _status_and_incomplete_details(finished.response) == (expected_status, expected_incomplete_details)
    assert _search_calls(finished.response.output) == _EXPECTED_PAUSED_OUTPUT
    assert _reasoning_and_message_statuses(finished.response.output) == ([expected_status], [expected_status])
    assert _last_item(finished.response.output) == ("web_search_call", "in_progress")


async def _codex_follow_up_body(**kwargs: object) -> Mapping[str, object]:
    anthropic: Final = _RecordingRawAnthropicMessages()
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_SEARCH_TURN, _CALENDAR_TURN])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-calendar-turn",
            input=[{"type": "function_call_output", "call_id": "toolu_standup", "output": "Created Standup."}],
            tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
            api_key="sk-ant-fake",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
            **kwargs,
        )
    return json.loads(anthropic.body)


@pytest.mark.asyncio
async def test_codex_tool_search_follow_up_rejects_text_verbosity_anthropic_does_not_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    anthropic: Final = _RecordingRawAnthropicMessages()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_SEARCH_TURN, _CALENDAR_TURN])),
        pytest.raises(litellm.UnsupportedParamsError, match="verbosity"),
    ):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-calendar-turn",
            input=[{"type": "function_call_output", "call_id": "toolu_standup", "output": "Created Standup."}],
            tools=[_CODEX_TOOL_SEARCH, _SHELL_TOOL],
            text={"verbosity": "low"},
            api_key="sk-ant-fake",
            num_retries=0,
            client=AsyncHTTPHandler(transport=httpx.MockTransport(anthropic)),
        )

    assert anthropic.body == ""


@pytest.mark.asyncio
async def test_codex_tool_search_follow_up_text_verbosity_follows_provider_param_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    without_text: Final = await _codex_follow_up_body()

    dropped: Final = await _codex_follow_up_body(text={"verbosity": "low"}, drop_params=True)
    allowed: Final = await _codex_follow_up_body(text={"verbosity": "low"}, allowed_openai_params=["verbosity"])

    assert dropped == without_text
    assert allowed == {**without_text, "verbosity": "low"}


_FLAT_ALLOWED_WEATHER: Final = {
    "type": "allowed_tools",
    "mode": "required",
    "tools": [{"type": "function", "name": "get_weather"}],
}
_RESPONSES_TOOLS: Final = (
    {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "get_time", "parameters": {"type": "object", "properties": {}}},
)


def _chat_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-echo",
            "object": "chat.completion",
            "created": 1739462947,
            "model": "the-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_responses_reports_auto_for_an_allowed_tools_choice_it_dropped(
    respx_mock: respx.MockRouter, use_async: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "done"})
    )
    call: Final = {
        "model": "anthropic/claude-haiku-4-5",
        "input": "What is the weather?",
        "tools": list(_RESPONSES_TOOLS),
        "tool_choice": _FLAT_ALLOWED_WEATHER,
        "drop_params": True,
        "api_key": "sk-ant-fake",
    }

    response: Final = await litellm.aresponses(**call) if use_async else litellm.responses(**call)

    assert "tool_choice" not in json.loads(route.calls[0].request.content)
    assert response.tool_choice == "auto"


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_responses_drop_the_choice_beside_a_tool_the_provider_runs(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "done"})
    )

    response: Final = await litellm.aresponses(
        model="anthropic/claude-haiku-4-5",
        input="What is the weather?",
        tools=[{"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com/sse"}],
        tool_choice=_FLAT_ALLOWED_WEATHER,
        drop_params=True,
        api_key="sk-ant-fake",
    )

    assert "tool_choice" not in json.loads(route.calls[0].request.content)
    assert response.tool_choice == "auto"


@pytest.mark.usefixtures(httpx_transport.__name__)
def test_responses_report_auto_when_an_old_azure_api_version_dropped_the_choice(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__regex=r"https://azure-bridge\.example\.com/.*chat/completions.*").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-old-azure",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    response: Final = litellm.responses(
        model="azure/gpt-4o",
        input="What is the weather?",
        tools=list(_RESPONSES_TOOLS),
        tool_choice=_FLAT_ALLOWED_WEATHER,
        drop_params=True,
        use_chat_completions_api=True,
        api_key="fake",
        api_base="https://azure-bridge.example.com",
        api_version="2023-07-01-preview",
    )

    assert "tool_choice" not in json.loads(route.calls[0].request.content)
    assert response.tool_choice == "auto"


def test_streamed_responses_report_auto_for_an_allowed_tools_choice_it_dropped(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_dropped_choice",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5",
                        "content": [],
                        "usage": {"input_tokens": 9, "output_tokens": 1},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                {"type": "message_stop"},
            ),
        )
    )

    events: Final = tuple(
        litellm.responses(
            model="anthropic/claude-haiku-4-5",
            input="What is the weather?",
            tools=list(_RESPONSES_TOOLS),
            tool_choice=_FLAT_ALLOWED_WEATHER,
            drop_params=True,
            stream=True,
            api_key="sk-ant-fake",
        )
    )

    reported: Final = tuple(
        event.response.tool_choice
        for event in events
        if event.type in (ResponsesAPIStreamEvents.RESPONSE_CREATED, ResponsesAPIStreamEvents.RESPONSE_COMPLETED)
    )
    assert reported == ("auto", "auto")


def test_responses_through_chat_keeps_reporting_a_choice_the_provider_received(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("http://localhost:12346/v1/chat/completions").mock(return_value=_chat_answer())

    response: Final = litellm.responses(
        model="openai/gpt-5.5",
        input="What is the weather?",
        tools=list(_RESPONSES_TOOLS),
        tool_choice=_FLAT_ALLOWED_WEATHER,
        use_chat_completions_api=True,
        api_base="http://localhost:12346/v1",
        api_key="sk-fake",
    )

    assert json.loads(route.calls[0].request.content)["tool_choice"]["type"] == "allowed_tools"
    assert response.tool_choice["type"] == "allowed_tools"
    assert list(response.tool_choice["tools"]) == _FLAT_ALLOWED_WEATHER["tools"]


_STORY_REQUEST: Final = (
    {
        "role": "user",
        "content": "Write a paragraph, think about a twist, write the twist, then think again and write the ending.",
    },
)
_STORY_FOLLOW_UP: Final = ({"role": "user", "content": "Now give it a title."},)
_FIRST_THINKING: Final = {
    "type": "thinking",
    "thinking": "I'm planning a three-paragraph short story about a watchmaker named Ines.",
    "signature": "CAQSpxEKEAgUGAI4AUIIdGhpbmtpbmcSDEdrYLlYhKkCe7qC0BoMwi+ZaDs+Pa6d5gHZIjBUE0BnO2cYX8g8a3Ke",
}
_FIRST_TEXT: Final = {"type": "text", "text": "Every watch that came into Ines's shop told her how it had been worn."}
_TWIST_THINKING: Final = {
    "type": "thinking",
    "thinking": "I'm weighing a few twist options for the watch: Ines having made it herself.",
    "signature": "CAQS8msKEAgUGAI4AUIIdGhpbmtpbmcSDJiJ9x/NSx4aEsU/rRoMTTGnu8bPyUj2sDvqIjDqT0g4lPTx6TfLZ9bQ",
}
_TWIST_TEXT: Final = {"type": "text", "text": "Ines opened the caseback under the lamp and found her own mark."}
_ENDING_THINKING: Final = {
    "type": "thinking",
    "thinking": "I'm weighing how the ending should resolve: Ines restarting the watch.",
    "signature": "CAQS8UwKEAgUGAI4AUIIdGhpbmtpbmcSDKP2Ap68C/dyhY6zvRoMAXhvxbX8T6Gm1fYeIjAU4xIvnG7Ff0Kd1qjM",
}
_ENDING_TEXT: Final = {"type": "text", "text": "She opened her mouth to apologize, and the reading came out instead."}
_REDACTED_TWIST: Final = {
    "type": "redacted_thinking",
    "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpPkNRj2YnH0u6xWUYHCHRVfdnDBGLlVOO",
}
_CITATION: Final = {
    "type": "char_location",
    "cited_text": "Ines repaired watches.",
    "document_index": 0,
    "document_title": "Story notes",
    "start_char_index": 0,
    "end_char_index": 22,
}
_CITED_FIRST_TEXT: Final = {**_FIRST_TEXT, "citations": [_CITATION]}
_STORY_WEATHER_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_01Weather",
    "name": "get_weather",
    "input": {"city": "Paris"},
}
_SECOND_WEATHER_CALL: Final = {**_STORY_WEATHER_CALL, "id": "toolu_02Weather", "input": {"city": "Rome"}}
_STORY_WEATHER_TOOL: Final = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_STORY_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01StoryMarks",
    "name": "web_search",
    "input": {"query": "watchmaker marks inside casebacks"},
}
_STORY_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_01StoryMarks",
    "content": [
        {
            "type": "web_search_result",
            "title": "Caseback marks",
            "url": "https://example.com/caseback-marks",
            "encrypted_content": "EsoNCioIFhgCIiRkMDA4MWYy",
            "page_age": None,
        }
    ],
}
_STORY_SECOND_SEARCH: Final = {
    **_STORY_SEARCH,
    "id": "srvtoolu_01StoryEnding",
    "input": {"query": "restarting a stopped watch"},
}
_STORY_SECOND_SEARCH_RESULT: Final = {**_STORY_SEARCH_RESULT, "tool_use_id": "srvtoolu_01StoryEnding"}
_SEARCH_CITED_TWIST_TEXT: Final = {
    **_TWIST_TEXT,
    "citations": [
        {
            "type": "web_search_result_location",
            "cited_text": "Watchmakers scratched their marks inside casebacks.",
            "url": "https://example.com/caseback-marks",
            "title": "Caseback marks",
            "encrypted_index": "EpIBCioIFhgCIiRkMDA4",
        }
    ],
}
_HOSTED_SEARCH_PREFIX: Final = "Hosted web search: "


def _omitted(block: Mapping[str, object]) -> Mapping[str, object]:
    return {**block, "thinking": ""} if block["type"] == "thinking" else block


_INTERLEAVED_SUMMARIZED: Final = (
    _FIRST_THINKING,
    _FIRST_TEXT,
    _TWIST_THINKING,
    _TWIST_TEXT,
    _ENDING_THINKING,
    _ENDING_TEXT,
)
_INTERLEAVED_TURNS: Final = pytest.mark.parametrize(
    "content",
    [
        _INTERLEAVED_SUMMARIZED,
        tuple(map(_omitted, _INTERLEAVED_SUMMARIZED)),
        (_FIRST_THINKING, _FIRST_TEXT, _REDACTED_TWIST, _TWIST_TEXT, _ENDING_THINKING, _ENDING_TEXT),
        (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT, _STORY_WEATHER_CALL),
        (_FIRST_THINKING, _STORY_WEATHER_CALL, _TWIST_THINKING, _SECOND_WEATHER_CALL),
        (_FIRST_THINKING, _FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_THINKING, _SECOND_WEATHER_CALL),
        (_STORY_WEATHER_CALL, _TWIST_THINKING, _SECOND_WEATHER_CALL),
        (_FIRST_THINKING, _FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_THINKING, _TWIST_TEXT),
        (_FIRST_THINKING, _FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_TEXT, _TWIST_THINKING, _SECOND_WEATHER_CALL),
        (_FIRST_THINKING, _FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_TEXT),
        (_FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_TEXT),
        (_FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT),
        (_FIRST_THINKING, _CITED_FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT),
        (_FIRST_THINKING, _FIRST_TEXT, _STORY_SEARCH, _STORY_SEARCH_RESULT, _TWIST_THINKING, _SEARCH_CITED_TWIST_TEXT),
        (
            _FIRST_THINKING,
            _STORY_SEARCH,
            _STORY_SEARCH_RESULT,
            _TWIST_THINKING,
            _STORY_SECOND_SEARCH,
            _STORY_SECOND_SEARCH_RESULT,
            _ENDING_THINKING,
            _ENDING_TEXT,
        ),
        (_FIRST_TEXT, _STORY_SEARCH, _STORY_SEARCH_RESULT, _TWIST_THINKING, _TWIST_TEXT),
        (_STORY_SEARCH, _STORY_SEARCH_RESULT, _TWIST_THINKING, _TWIST_TEXT),
        (_FIRST_TEXT, _STORY_SEARCH, _STORY_SEARCH_RESULT, _SEARCH_CITED_TWIST_TEXT),
        (_STORY_SEARCH, _STORY_SEARCH_RESULT, _TWIST_TEXT),
    ],
    ids=[
        "display_summarized",
        "display_omitted",
        "redacted_thinking",
        "trailing_client_tool_call",
        "thinking_between_tool_calls",
        "text_then_thinking_between_tool_calls",
        "tool_call_first",
        "tool_call_between_runs",
        "text_between_tool_calls",
        "text_after_tool_call_without_more_thinking",
        "text_after_tool_call_without_thinking",
        "text_first",
        "cited_text",
        "text_search_thinking",
        "thinking_search_thinking",
        "text_first_search_thinking",
        "search_first",
        "text_search_text_without_thinking",
        "search_first_without_thinking",
    ],
)


def _story_stop(content: Sequence[Mapping[str, object]], refused: bool) -> Mapping[str, object]:
    if refused:
        return {"stop_reason": "refusal", "stop_details": ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]}
    return {
        "stop_reason": "tool_use" if content[-1]["type"] == "tool_use" else "end_turn",
        **({"container": _CODE_CONTAINER} if _CODE_RUN_RESULT in content else {}),
    }


def _story_turn(content: Sequence[Mapping[str, object]], refused: bool = False) -> Mapping[str, object]:
    return {
        "id": "msg_011ChcoZpA7j6qt6E3ewnn8o",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": list(content),
        **_story_stop(content, refused),
        "stop_sequence": None,
        "usage": {"input_tokens": 113, "output_tokens": 8688},
    }


def _block_start_and_deltas(
    block: Mapping[str, object],
) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    match block:
        case {"type": "thinking", "thinking": str() as thinking, "signature": signature}:
            halves: Final = (thinking[: len(thinking) // 2], thinking[len(thinking) // 2 :])
            return {"type": "thinking", "thinking": "", "signature": ""}, (
                *({"type": "thinking_delta", "thinking": half} for half in halves if half),
                {"type": "signature_delta", "signature": signature},
            )
        case {"type": "text", "text": str() as text}:
            return {"type": "text", "text": ""}, (
                *({"type": "citations_delta", "citation": citation} for citation in block.get("citations", ())),
                *({"type": "text_delta", "text": part} for part in (text[:20], text[20:])),
            )
        case {"type": "tool_use" | "server_tool_use", "input": tool_input}:
            return {**block, "input": {}}, ({"type": "input_json_delta", "partial_json": json.dumps(tool_input)},)
        case _:
            return block, ()


def _streamed_block(index: int, block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    start, deltas = _block_start_and_deltas(block)
    return (
        {"type": "content_block_start", "index": index, "content_block": start},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    )


def _streamed_story_turn(content: Sequence[Mapping[str, object]], refused: bool) -> httpx.Response:
    turn: Final = _story_turn(content, refused)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(
            {"type": "message_start", "message": {**turn, "content": [], "stop_reason": None, "stop_details": None}},
            *chain.from_iterable(map(_streamed_block, range(len(content)), content)),
            {"type": "message_delta", "delta": _story_stop(content, refused), "usage": {"output_tokens": 8688}},
            {"type": "message_stop"},
        ),
    )


def _story_output(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool, refused: bool = False
) -> respx.Route:
    return respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _streamed_story_turn(content, refused)
            if stream
            else httpx.Response(200, json=_story_turn(content, refused)),
            _anthropic_message({"type": "text", "text": "The Mark"}),
        ]
    )


def _first_story_turn(stream: bool) -> tuple[Sequence[BaseModel], tuple[object, ...]]:
    result: Final = litellm.responses(
        model=_MODEL, input=list(_STORY_REQUEST), tools=[_STORY_WEATHER_TOOL], stream=stream, api_key="mock_api_key"
    )
    if not stream:
        return result.output, ()
    events: Final = tuple(result)
    return events[-1].response.output, events


def _replayed_story(output: Sequence[BaseModel]) -> list[object]:
    tool_outputs: Final = (
        {"type": "function_call_output", "call_id": item.call_id, "output": "Sunny"}
        for item in output
        if item.type == "function_call"
    )
    return [
        *_STORY_REQUEST,
        *(item.model_dump(exclude_none=True) for item in output),
        *tool_outputs,
        *_STORY_FOLLOW_UP,
    ]


def _runs_as_output_types(content: Sequence[Mapping[str, object]]) -> list[str]:
    output_types: Final = {
        "thinking": "reasoning",
        "redacted_thinking": "reasoning",
        "text": "message",
        "server_tool_use": "web_search_call",
        "tool_use": "function_call",
    }
    return [output_types[str(block["type"])] for block in content if block["type"] != "web_search_tool_result"]


def _without_citations(block: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in block.items() if key != "citations"}


def _resent_from_output(block: Mapping[str, object]) -> object:
    match block:
        case {"type": "server_tool_use", "id": str() as call_id}:
            return f"ws_{call_id}"
        case _:
            return _without_citations(block)


def _hosted_search_as_call_id(block: Mapping[str, object]) -> object:
    match block:
        case {"type": "text", "text": str() as text} if text.startswith(_HOSTED_SEARCH_PREFIX):
            return json.loads(text.removeprefix(_HOSTED_SEARCH_PREFIX))["id"]
        case _:
            return block


def _text_ahead_of_client_calls(
    runs: tuple[tuple[object, tuple[Mapping[str, object], ...]], ...],
) -> tuple[Mapping[str, object], ...]:
    match runs:
        case (("tool_use", calls), ("text", texts), *rest):
            return texts + calls + _text_ahead_of_client_calls(tuple(rest))
        case ((_, blocks), *rest):
            return blocks + _text_ahead_of_client_calls(tuple(rest))
        case _:
            return ()


def _resent_as_claude_accepts(content: Sequence[Mapping[str, object]]) -> list[object]:
    blocks: Final = (block for block in content if block["type"] != "web_search_tool_result")
    runs: Final = tuple((block_type, tuple(run)) for block_type, run in groupby(blocks, key=itemgetter("type")))
    return list(map(_resent_from_output, _text_ahead_of_client_calls(runs)))


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("claude-sonnet-5-5", "anthropic"),
        ("claude-sonnet-5-5", "vertex_ai"),
        ("invoke/anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock"),
        ("claude-sonnet-4-5", "azure_ai"),
    ],
    ids=["anthropic", "vertex_ai", "bedrock_invoke", "azure_ai"],
)
def test_interleaved_thinking_gets_an_item_per_run_on_every_route_sharing_the_anthropic_transform(
    model: str, custom_llm_provider: str
) -> None:
    logging_obj: Final = Logging(
        model=model,
        messages=list(_STORY_REQUEST),
        stream=False,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="interleaved-thinking-route",
        function_id="test",
    )
    chat_completion: Final = provider_chat_config(model, custom_llm_provider).transform_response(
        model=model,
        raw_response=httpx.Response(
            200, json=_story_turn(_INTERLEAVED_SUMMARIZED), request=httpx.Request("POST", _ANTHROPIC_MESSAGES_URL)
        ),
        model_response=ModelResponse(),
        logging_obj=logging_obj,
        request_data={"messages": list(_STORY_REQUEST)},
        messages=list(_STORY_REQUEST),
        optional_params={},
        litellm_params={},
        encoding=None,
        api_key="mock_api_key",
        json_mode=False,
    )

    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input=list(_STORY_REQUEST), responses_api_request={}, chat_completion_response=chat_completion
    ).output

    assert [item.type for item in output] == _runs_as_output_types(_INTERLEAVED_SUMMARIZED)
    assert [item.content[0].text for item in output if item.type == "message"] == [
        block["text"] for block in _INTERLEAVED_SUMMARIZED if block["type"] == "text"
    ]


@_INTERLEAVED_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_send_interleaved_thinking_back_in_its_original_order(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _story_output(respx_mock, content, stream)

    output, _ = _first_story_turn(stream)
    litellm.responses(model=_MODEL, input=_replayed_story(output), tools=[_STORY_WEATHER_TOOL], api_key="mock_api_key")

    assert [item.type for item in output] == _runs_as_output_types(content)
    assert [_hosted_search_as_call_id(block) for block in _sent_assistant_content(route)] == _resent_as_claude_accepts(
        content
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_send_a_tool_call_resent_ahead_of_its_message_back_after_claude_text(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    content: Final = (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT, _STORY_WEATHER_CALL)
    route: Final = _story_output(respx_mock, content, stream)
    output, _ = _first_story_turn(stream)
    in_done_order: Final = [*output[:-2], output[-1], output[-2]]

    litellm.responses(
        model=_MODEL, input=_replayed_story(in_done_order), tools=[_STORY_WEATHER_TOOL], api_key="mock_api_key"
    )

    assert [item.type for item in in_done_order[-2:]] == ["function_call", "message"]
    assert _sent_assistant_content(route) == list(content)


async def _story_output_asked_again(stream: bool, asynchronous: bool) -> Sequence[BaseModel]:
    if not asynchronous:
        return _first_story_turn(stream)[0]
    result: Final = await litellm.aresponses(
        model=_MODEL,
        input=list(_STORY_REQUEST),
        tools=[_STORY_WEATHER_TOOL],
        stream=stream,
        api_key="mock_api_key",
        client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
    )
    if not stream:
        return result.output
    events: Final = [event async for event in result]
    return events[-1].response.output


async def _cache_writes_on_this_loop() -> None:
    await asyncio.sleep(0)
    loop: Final = asyncio.get_running_loop()
    await asyncio.gather(*[write for write in tuple(_PENDING_CACHE_WRITES) if write.get_loop() is loop])


@pytest.mark.parametrize(
    "cached_call_types",
    [DEFAULT_CACHING_SUPPORTED_CALL_TYPES, ("completion", "acompletion")],
    ids=["every_call_type", "chat_completions_only"],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_an_interleaved_turn_asked_again_with_caching_on_keeps_its_runs_split(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    asynchronous: bool,
    cached_call_types: tuple[CachingSupportedCallTypes, ...],
) -> None:
    content: Final = (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT)
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _streamed_story_turn(content, refused=False) if stream else httpx.Response(200, json=_story_turn(content))
            for _ in range(2)
        ]
    )
    monkeypatch.setattr(litellm, "cache", Cache(type="local", supported_call_types=list(cached_call_types)))

    first: Final = await _story_output_asked_again(stream, asynchronous)
    await _cache_writes_on_this_loop()
    second: Final = await _story_output_asked_again(stream, asynchronous)

    assert [[item.type for item in output] for output in (first, second)] == [_runs_as_output_types(content)] * 2
    assert route.call_count == (2 if stream else 1)


def _item_events(
    events: Sequence[BaseModel], event_type: ResponsesAPIStreamEvents
) -> tuple[tuple[int, BaseModel], ...]:
    return tuple((position, event) for position, event in enumerate(events) if event.type == event_type)


def _earlier_items_closed(
    opened_at: Mapping[str, tuple[int, int]], closed_at: Mapping[str, int], position: int, output_index: int
) -> bool:
    return all(closed_at[item_id] < position for item_id, (_, index) in opened_at.items() if index < output_index)


@_INTERLEAVED_TURNS
def test_streamed_interleaved_thinking_opens_one_item_per_run_and_completes_with_the_streamed_items(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]]
) -> None:
    _story_output(respx_mock, content, stream=True)

    output, events = _first_story_turn(stream=True)

    added: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)
    done: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    opened_at: Final = {event.item.id: (position, event.output_index) for position, event in added}
    closed_at: Final = {event.item.id: position for position, event in done}
    deltas: Final = (
        *_item_events(events, ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA),
        *_item_events(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA),
        *_item_events(events, ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS),
        *_item_events(events, ResponsesAPIStreamEvents.WEB_SEARCH_CALL_SEARCHING),
        *_item_events(events, ResponsesAPIStreamEvents.WEB_SEARCH_CALL_COMPLETED),
    )
    text_done: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE)
    reasoning_items: Final = [item for item in output if item.type == "reasoning"]

    assert [event.output_index for _, event in added] == list(range(len(added)))
    assert len(opened_at) == len(added) == len(closed_at) == len(done)
    assert [(index, item.type, item.id) for index, item in enumerate(output)] == [
        (event.output_index, event.item.type, event.item.id) for _, event in added
    ]
    assert sorted((event.output_index, event.item.id) for _, event in done) == [
        (event.output_index, event.item.id) for _, event in added
    ]
    assert all(
        _earlier_items_closed(opened_at, closed_at, position, event.output_index)
        for position, event in added
        if event.item.type == "reasoning"
    )
    assert all(
        opened_at[event.item_id][0] < position < closed_at[event.item_id]
        and event.output_index == opened_at[event.item_id][1]
        for position, event in deltas
    )
    assert [event.text for _, event in text_done] == [block["text"] for block in content if block["type"] == "text"]
    assert [decode_thinking_blocks(item.encrypted_content) for item in reasoning_items] == [
        (block,) for block in content if block["type"] in ("thinking", "redacted_thinking")
    ]


def test_streamed_answer_cut_inside_unsigned_thinking_completes_with_the_streamed_items(
    respx_mock: respx.MockRouter,
) -> None:
    content: Final = (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT)
    cut_at: Final = len(content)
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_anthropic_sse(
                {
                    "type": "message_start",
                    "message": {**_story_turn(content), "content": [], "stop_reason": None, "stop_details": None},
                },
                *chain.from_iterable(map(_streamed_block, range(cut_at), content)),
                {
                    "type": "content_block_start",
                    "index": cut_at,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": cut_at,
                    "delta": {"type": "thinking_delta", "thinking": _ENDING_THINKING["thinking"]},
                },
                {"type": "content_block_stop", "index": cut_at},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
                    "usage": {"output_tokens": 8688},
                },
                {"type": "message_stop"},
            ),
        )
    )

    output, events = _first_story_turn(stream=True)

    added: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)
    assert [(item.type, item.id) for item in output] == [(event.item.type, event.item.id) for _, event in added]
    assert [item.type for item in output] == ["reasoning", "message", "reasoning", "message", "reasoning"]


_REFUSED_TURNS: Final = pytest.mark.parametrize(
    "content",
    [(_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING), (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT)],
    ids=["refused_while_thinking", "refused_after_text"],
)


@_REFUSED_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_send_a_refused_interleaved_turn_back_in_order_with_the_refusal_last(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _story_output(respx_mock, content, stream, refused=True)

    output, _ = _first_story_turn(stream)
    litellm.responses(model=_MODEL, input=_replayed_story(output), tools=[_STORY_WEATHER_TOOL], api_key="mock_api_key")

    message_parts: Final = chain.from_iterable(item.content for item in output if item.type == "message")
    refusal_parts: Final = [part for part in message_parts if part.type == "refusal"]
    assert [part.refusal for part in refusal_parts] == [_REFUSAL_EXPLANATION]
    assert refusal_parts[0] is output[-1].content[-1]
    assert _sent_assistant_content(route) == [*content, {"type": "text", "text": _REFUSAL_EXPLANATION}]


@_REFUSED_TURNS
def test_streamed_refused_interleaved_turn_completes_with_the_items_it_streamed(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]]
) -> None:
    _story_output(respx_mock, content, stream=True, refused=True)

    output, events = _first_story_turn(stream=True)

    added: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)
    assert [(index, item.type, item.id) for index, item in enumerate(output)] == [
        (event.output_index, event.item.type, event.item.id) for _, event in added
    ]


_PLAIN_TURNS: Final = pytest.mark.parametrize(
    ("content", "output_types"),
    [
        ((_FIRST_THINKING, _TWIST_THINKING, _FIRST_TEXT, _TWIST_TEXT), ["reasoning", "message"]),
        ((_FIRST_TEXT,), ["message"]),
        ((_FIRST_THINKING, _FIRST_TEXT, _STORY_WEATHER_CALL), ["reasoning", "message", "function_call"]),
    ],
    ids=[
        "thinking_then_text",
        "no_thinking",
        "thinking_text_then_tool_call",
    ],
)


@_PLAIN_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_keep_one_reasoning_and_one_message_item_when_runs_cannot_split(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], output_types: list[str], stream: bool
) -> None:
    _story_output(respx_mock, content, stream)

    output, _ = _first_story_turn(stream)

    reasoning_blocks: Final = [block for block in content if block["type"] == "thinking"]
    texts: Final = [block["text"] for block in content if block["type"] == "text"]
    assert [item.type for item in output] == output_types
    assert [decode_thinking_blocks(item.encrypted_content) for item in output if item.type == "reasoning"] == (
        [tuple(reasoning_blocks)] if reasoning_blocks else []
    )
    assert [item.content[0].text for item in output if item.type == "message"] == ["".join(texts)]


_STORY_JSON_HALVES: Final = ('{"title": "The Mark",', ' "ending": "She opened her mouth to apologize."}')
_STORY_FORMAT: Final = {
    "format": {
        "type": "json_schema",
        "name": "story",
        "schema": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "ending": {"type": "string"}},
            "required": ["title", "ending"],
            "additionalProperties": False,
        },
    }
}


def _structured_story(model: str, stream: bool, reasoning: Mapping[str, object] | None = None) -> Sequence[BaseModel]:
    result: Final = litellm.responses(
        model=model,
        input=list(_STORY_REQUEST),
        text=_STORY_FORMAT,
        stream=stream,
        api_key="mock_api_key",
        **({} if reasoning is None else {"reasoning": reasoning}),
    )
    return tuple(result)[-1].response.output if stream else result.output


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_split_native_structured_output_and_send_it_back_in_order(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    content: Final = (
        _FIRST_THINKING,
        {"type": "text", "text": _STORY_JSON_HALVES[0]},
        _TWIST_THINKING,
        {"type": "text", "text": _STORY_JSON_HALVES[1]},
    )
    route: Final = _story_output(respx_mock, content, stream)

    output: Final = _structured_story(_MODEL, stream)
    first_request: Final = json.loads(route.calls[0].request.content)
    litellm.responses(model=_MODEL, input=_replayed_story(output), text=_STORY_FORMAT, api_key="mock_api_key")

    assert "tools" not in first_request
    assert [item.type for item in output] == ["reasoning", "message", "reasoning", "message"]
    assert "".join(item.content[0].text for item in output if item.type == "message") == "".join(_STORY_JSON_HALVES)
    assert _sent_assistant_content(route) == list(content)


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_keep_json_tool_output_in_one_message_when_thinking_interleaves(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    story: Final = json.loads("".join(_STORY_JSON_HALVES))
    _story_output(
        respx_mock,
        (
            _FIRST_THINKING,
            _FIRST_TEXT,
            _TWIST_THINKING,
            {"type": "tool_use", "id": "toolu_01Story", "name": RESPONSE_FORMAT_TOOL_NAME, "input": story},
        ),
        stream,
    )

    output: Final = _structured_story("anthropic/claude-sonnet-4-20250514", stream, {"effort": "high"})
    first_request: Final = json.loads(respx_mock.calls[0].request.content)

    assert [tool["name"] for tool in first_request["tools"]] == [RESPONSE_FORMAT_TOOL_NAME]
    assert [item.type for item in output] == ["reasoning", "message"]
    assert json.loads(output[-1].content[0].text) == story


def _stored_story_turn(content: Sequence[Mapping[str, object]], stream: bool) -> Mapping[str, object]:
    completion: Final = litellm.completion(
        model=_MODEL,
        messages=list(_STORY_REQUEST),
        tools=[{"type": "function", "function": {k: v for k, v in _STORY_WEATHER_TOOL.items() if k != "type"}}],
        stream=stream,
        api_key="mock_api_key",
    )
    chat_completion: Final = litellm.stream_chunk_builder(list(completion)) if stream else completion
    return {
        "request_id": "chatcmpl-story-turn",
        "call_type": "aresponses",
        "session_id": "session-story",
        "proxy_server_request": {"model": _MODEL, "input": list(_STORY_REQUEST), "tools": [_STORY_WEATHER_TOOL]},
        "response": StandardLoggingPayloadSetup.get_final_response_obj(
            response_obj=chat_completion.model_dump(),
            init_response_obj=chat_completion,
            kwargs={"call_type": "aresponses"},
        ),
    }


def _story_follow_up(content: Sequence[Mapping[str, object]]) -> list[object]:
    if content[-1]["type"] == "tool_use":
        return [
            {"type": "function_call_output", "call_id": block["id"], "output": "Sunny"}
            for block in content
            if block["type"] == "tool_use"
        ]
    return list(_STORY_FOLLOW_UP)


@_INTERLEAVED_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_stored_interleaved_turn_back_in_its_original_order(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _story_output(respx_mock, content, stream)
    stored_turn: Final = _stored_story_turn(content, stream)

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-story-turn",
            input=_story_follow_up(content),
            tools=[_STORY_WEATHER_TOOL],
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    assert _sent_assistant_content(route) == list(map(_without_citations, content))


@_INTERLEAVED_TURNS
@pytest.mark.asyncio
async def test_previous_response_id_sends_claude_items_a_stored_turn_resent_back_in_their_original_order(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]]
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(200, json=_story_turn(content)),
            httpx.Response(200, json=_story_turn(content)),
            _anthropic_message({"type": "text", "text": "The Mark"}),
        ]
    )
    output, _ = _first_story_turn(stream=False)
    stored_turn: Final = {
        **_stored_story_turn(content, stream=False),
        "proxy_server_request": {"model": _MODEL, "input": _replayed_story(output), "tools": [_STORY_WEATHER_TOOL]},
    }

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-story-turn",
            input=list(_STORY_FOLLOW_UP),
            tools=[_STORY_WEATHER_TOOL],
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    assert [_hosted_search_as_call_id(block) for block in _sent_assistant_content(route)] == _resent_as_claude_accepts(
        content
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_stored_refused_interleaved_turn_back_in_its_original_order(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    content: Final = (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT)
    route: Final = _story_output(respx_mock, content, stream, refused=True)
    stored_turn: Final = _stored_story_turn(content, stream)

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-story-turn",
            input=list(_STORY_FOLLOW_UP),
            tools=[_STORY_WEATHER_TOOL],
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    assert _sent_assistant_content(route) == list(content)


@pytest.mark.parametrize(
    "content",
    [
        (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING, _TWIST_TEXT),
        (_FIRST_THINKING, _FIRST_TEXT, _TWIST_THINKING),
    ],
    ids=["text_last", "thinking_last"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_stored_interleaved_turn_to_another_provider_as_one_message(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    _story_output(respx_mock, content, stream)
    stored_turn: Final = _stored_story_turn(content, stream)

    messages: Final = await _follow_up_messages_after(
        stored_turn, "mistral/mistral-small-latest", "mistral", tools=(), previous_response_id="chatcmpl-story-turn"
    )

    assert [message["content"] for message in messages if message["role"] == "assistant"] == [
        "".join(str(block["text"]) for block in content if block["type"] == "text")
    ]


def _short_thinking(number: int) -> Mapping[str, object]:
    return {"type": "thinking", "thinking": f"t{number}", "signature": f"s{number}"}


def _short_text(number: int) -> Mapping[str, object]:
    return {"type": "text", "text": f"a{number}"}


_CODE_RUN: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01Run",
    "name": "bash_code_execution",
    "input": {"command": "c1"},
}
_CODE_RUN_RESULT: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Run",
    "content": {"type": "bash_code_execution_result", "stdout": "o1", "stderr": "", "return_code": 0, "content": []},
}
_FAILED_CODE_RUN_RESULT: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Run",
    "content": {
        "type": "bash_code_execution_result",
        "stdout": "o1",
        "stderr": "e1",
        "return_code": 2,
        "content": [{"type": "bash_code_execution_output", "file_id": "file_01"}],
    },
}
_SILENT_FAILED_CODE_RUN_RESULT: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Run",
    "content": {"type": "bash_code_execution_result", "stdout": "", "stderr": "", "return_code": 1, "content": []},
}
_CODE_RUN_ERROR: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Run",
    "content": {"type": "bash_code_execution_tool_result_error", "error_code": "execution_time_exceeded"},
}
_CODE_CONTAINER: Final = {"id": "container_01", "expires_at": "2026-12-02T00:00:00Z"}
_LOOKUP: Final = {"type": "server_tool_use", "id": "srvtoolu_01Lookup", "name": "web_search", "input": {"query": "q1"}}
_LOOKUP_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_01Lookup",
    "content": [
        {
            "type": "web_search_result",
            "title": "r1",
            "url": "https://example.com/r1",
            "encrypted_content": "e1",
            "page_age": None,
        }
    ],
}


@pytest.mark.parametrize(
    "content",
    [
        (
            _short_thinking(1),
            _short_text(1),
            _short_thinking(2),
            _short_text(2),
            _CODE_RUN,
            _CODE_RUN_RESULT,
            _short_thinking(3),
            _short_text(3),
        ),
        (
            _short_thinking(1),
            _short_text(1),
            _short_thinking(2),
            _SEARCH_USE,
            _SEARCH_RESULT,
            _WEATHER_USE,
        ),
        (
            _short_thinking(1),
            _short_text(1),
            _LOOKUP,
            _LOOKUP_RESULT,
            _short_thinking(2),
            _short_text(2),
            _CODE_RUN,
            _CODE_RUN_RESULT,
            _short_thinking(3),
            _short_text(3),
        ),
        (_short_thinking(1), _short_text(1), _CODE_RUN, _FAILED_CODE_RUN_RESULT, _short_thinking(2), _short_text(2)),
    ],
    ids=["code_execution", "server_tool_search", "web_search_then_code_execution", "failed_command"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_each_hosted_tool_of_a_stored_turn_back_where_claude_ran_it(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _story_output(respx_mock, content, stream)
    stored_turn: Final = _stored_story_turn(content, stream)

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-story-turn",
            input=_story_follow_up(content),
            tools=[_STORY_WEATHER_TOOL],
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    assert _sent_assistant_content(route) == list(content)


_CODE_EXECUTION_TOOL: Final = {"type": "code_execution_20250825", "name": "code_execution"}
_HOSTED_TOOL_TURNS: Final = pytest.mark.parametrize(
    ("content", "tools", "output_types"),
    [
        (
            (_short_thinking(1), _short_text(1), _SEARCH_USE, _SEARCH_RESULT, _short_thinking(2), _short_text(2)),
            _SEARCHABLE_TOOLS,
            ["reasoning", "message", "tool_search_call", "tool_search_output", "reasoning", "message"],
        ),
        (
            (_SEARCH_USE, _SEARCH_RESULT, _short_thinking(1), _short_text(1), _short_thinking(2), _short_text(2)),
            _SEARCHABLE_TOOLS,
            ["tool_search_call", "tool_search_output", "reasoning", "message", "reasoning", "message"],
        ),
        (
            (_short_thinking(1), _short_text(1), _CODE_RUN, _CODE_RUN_RESULT, _short_thinking(2), _short_text(2)),
            (_CODE_EXECUTION_TOOL,),
            ["reasoning", "message", "code_interpreter_call", "reasoning", "message"],
        ),
        (
            (_CODE_RUN, _CODE_RUN_RESULT, _short_thinking(1), _short_text(1), _short_thinking(2), _short_text(2)),
            (_CODE_EXECUTION_TOOL,),
            ["code_interpreter_call", "reasoning", "message", "reasoning", "message"],
        ),
        (
            (_short_thinking(1), _short_text(1), _CODE_RUN, _FAILED_CODE_RUN_RESULT, _short_thinking(2)),
            (_CODE_EXECUTION_TOOL,),
            ["reasoning", "message", "code_interpreter_call", "reasoning"],
        ),
        (
            (_short_thinking(1), _CODE_RUN, _SILENT_FAILED_CODE_RUN_RESULT, _short_thinking(2), _short_text(2)),
            (_CODE_EXECUTION_TOOL,),
            ["reasoning", "code_interpreter_call", "reasoning", "message"],
        ),
        (
            (_short_thinking(1), _CODE_RUN, _CODE_RUN_ERROR, _short_thinking(2), _short_text(2)),
            (_CODE_EXECUTION_TOOL,),
            ["reasoning", "code_interpreter_call", "reasoning", "message"],
        ),
        (
            (_CODE_RUN, _CODE_RUN_RESULT, _short_text(1)),
            (_CODE_EXECUTION_TOOL,),
            ["code_interpreter_call", "message"],
        ),
        (
            (_short_text(1), _CODE_RUN, _CODE_RUN_RESULT, _short_text(2)),
            (_CODE_EXECUTION_TOOL,),
            ["message", "code_interpreter_call", "message"],
        ),
        (
            (_short_text(1), _SEARCH_USE, _SEARCH_RESULT, _short_text(2)),
            _SEARCHABLE_TOOLS,
            ["message", "tool_search_call", "tool_search_output", "message"],
        ),
    ],
    ids=[
        "tool_search_between_runs",
        "tool_search_first",
        "code_execution_between_runs",
        "code_execution_first",
        "failed_command_between_runs",
        "silent_failed_command_between_runs",
        "code_execution_error_between_runs",
        "code_execution_first_without_thinking",
        "code_execution_between_texts",
        "tool_search_between_texts",
    ],
)


@_HOSTED_TOOL_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_anthropic_split_around_each_hosted_tool_and_send_it_back_where_claude_ran_it(
    respx_mock: respx.MockRouter,
    content: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]],
    output_types: list[str],
    stream: bool,
) -> None:
    route: Final = _story_output(respx_mock, content, stream)

    result: Final = litellm.responses(
        model=_MODEL, input=list(_STORY_REQUEST), tools=list(tools), stream=stream, api_key="mock_api_key"
    )
    output: Final = tuple(result)[-1].response.output if stream else result.output
    litellm.responses(model=_MODEL, input=_replayed_story(output), tools=list(tools), api_key="mock_api_key")

    assert _sent_assistant_content(route) == list(content)
    assert [item.type for item in output] == output_types


@_HOSTED_TOOL_TURNS
def test_streamed_hosted_tool_items_open_where_claude_ran_them_and_match_the_completed_output(
    respx_mock: respx.MockRouter,
    content: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]],
    output_types: list[str],
) -> None:
    _story_output(respx_mock, content, stream=True)

    events: Final = tuple(
        litellm.responses(model=_MODEL, input=list(_STORY_REQUEST), tools=list(tools), stream=True, api_key="k")
    )

    added: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)
    done: Final = _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    assert [(event.output_index, event.item.type) for _, event in added] == list(enumerate(output_types))
    assert sorted(event.output_index for _, event in done) == list(range(len(output_types)))
    assert [(item.type, item.id) for item in events[-1].response.output] == [
        (event.item.type, event.item.id) for _, event in added
    ]
    assert [
        event.item.model_dump(include={"status", "outputs"})
        for _, event in done
        if event.item.type == "code_interpreter_call"
    ] == [
        item.model_dump(include={"status", "outputs"})
        for item in events[-1].response.output
        if item.type == "code_interpreter_call"
    ]


@pytest.mark.parametrize("held_as", ["resent_input", "responses_output"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_code_run_the_stored_turn_holds_as_items_back_where_claude_ran_it(
    respx_mock: respx.MockRouter, held_as: str
) -> None:
    content: Final = (_short_thinking(1), _short_text(1), _CODE_RUN, _CODE_RUN_RESULT, _short_thinking(2), _short_text(2))
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            httpx.Response(200, json=_story_turn(content)),
            httpx.Response(200, json=_story_turn(content)),
            _anthropic_message({"type": "text", "text": "The Mark"}),
        ]
    )
    output: Final = litellm.responses(
        model=_MODEL, input=list(_STORY_REQUEST), tools=[_CODE_EXECUTION_TOOL], api_key="mock_api_key"
    ).output
    held_items: Final = (
        {"proxy_server_request": {"model": _MODEL, "input": _replayed_story(output), "tools": [_CODE_EXECUTION_TOOL]}}
        if held_as == "resent_input"
        else {"response": {"object": "response", "output": [item.model_dump(exclude_none=True) for item in output]}}
    )
    stored_turn: Final = {**_stored_story_turn(content, stream=False), **held_items}

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-story-turn",
            input=list(_STORY_FOLLOW_UP),
            tools=[_CODE_EXECUTION_TOOL],
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    assert _sent_assistant_content(route) == list(content)


@pytest.mark.parametrize(
    ("content", "provider_calls"),
    [
        ((_STORY_SEARCH, _STORY_SEARCH_RESULT, _SEARCH_CITED_TWIST_TEXT), 1),
        ((_CODE_RUN, _CODE_RUN_RESULT, _short_text(1)), 1),
        ((_FIRST_TEXT, _STORY_WEATHER_CALL), 1),
        ((_FIRST_TEXT, _STORY_SEARCH, _STORY_SEARCH_RESULT, _SEARCH_CITED_TWIST_TEXT), 2),
        ((_short_text(1), _CODE_RUN, _CODE_RUN_RESULT, _short_text(2)), 2),
        ((_FIRST_TEXT, _STORY_WEATHER_CALL, _TWIST_TEXT), 2),
    ],
    ids=[
        "web_search_then_text",
        "code_run_then_text",
        "text_then_tool_call",
        "text_around_web_search",
        "text_around_code_run",
        "text_after_tool_call",
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_a_streamed_turn_without_thinking_asked_again_with_caching_on_comes_back_in_the_same_order(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    content: Sequence[Mapping[str, object]],
    provider_calls: int,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[_streamed_story_turn(content, refused=False) for _ in range(2)]
    )
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))

    first: Final = await _story_output_asked_again(stream=True, asynchronous=asynchronous)
    await _cache_writes_on_this_loop()
    second: Final = await _story_output_asked_again(stream=True, asynchronous=asynchronous)

    assert [item.type for item in second] == [item.type for item in first]
    assert route.call_count == provider_calls


def _code_interpreter_results(response: object, stream: bool) -> list[Mapping[str, object]]:
    deltas: Final = (chunk.choices[0].delta for chunk in response) if stream else (response.choices[0].message,)
    results: Final = chain.from_iterable(
        (delta.provider_specific_fields or {}).get("code_interpreter_results") or () for delta in deltas
    )
    return [result if isinstance(result, dict) else result.model_dump() for result in results]


@pytest.mark.parametrize(
    ("code_run_result", "outputs"),
    [(_FAILED_CODE_RUN_RESULT, [{"type": "logs", "logs": "o1STDERR: e1"}]), (_CODE_RUN_ERROR, None)],
    ids=["failed_command", "code_execution_error"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_chat_completions_over_anthropic_keep_reporting_a_code_run_as_one_completed_log(
    respx_mock: respx.MockRouter, code_run_result: Mapping[str, object], outputs: object, stream: bool
) -> None:
    _story_output(respx_mock, (_short_text(1), _CODE_RUN, code_run_result, _short_text(2)), stream)

    response: Final = litellm.completion(
        model=_MODEL,
        messages=[{"role": "user", "content": "Run c1"}],
        tools=[_CODE_EXECUTION_TOOL],
        stream=stream,
        api_key="mock_api_key",
    )

    assert [(result["status"], result["outputs"]) for result in _code_interpreter_results(response, stream)] == [
        ("completed", outputs)
    ]


@pytest.mark.parametrize(
    "code_run",
    [
        {"type": "code_interpreter_call", "code": "c1", "status": "completed", "outputs": [], "container_id": "c1"},
        {"type": "code_interpreter_call", "id": "srvtoolu_01Run", "code": "c1", "status": "w1", "container_id": "c1"},
        {"type": "code_interpreter_call", "id": "srvtoolu_01Run", "code": "c1", "status": "in_progress"},
        {"type": "code_interpreter_call", "id": "ci_01Run", "code": "c1", "status": "completed", "outputs": []},
    ],
    ids=["no_id", "unknown_status", "unfinished", "not_from_claude"],
)
def test_resent_code_interpreter_call_that_is_not_a_finished_claude_run_sends_no_tool_use_to_anthropic(
    respx_mock: respx.MockRouter, code_run: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "a2"})
    )

    result: Final = litellm.responses(
        model=_MODEL,
        input=[{"role": "user", "content": "t1"}, code_run, {"role": "user", "content": "t2"}],
        tools=[_CODE_EXECUTION_TOOL],
        api_key="mock_api_key",
    )

    assert result.output[-1].content[0].text == "a2"
    assert "tool_use" not in route.calls.last.request.content.decode()


def test_resent_failed_code_run_without_its_error_tells_claude_the_run_was_unavailable(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "a2"})
    )
    failed_run: Final = {"type": "code_interpreter_call", "id": "srvtoolu_01Run", "code": "c1", "status": "failed"}

    litellm.responses(
        model=_MODEL,
        input=[{"role": "user", "content": "t1"}, failed_run, {"role": "user", "content": "t2"}],
        tools=[_CODE_EXECUTION_TOOL],
        api_key="mock_api_key",
    )

    assert _sent_assistant_content(route) == [
        _CODE_RUN,
        {**_CODE_RUN_ERROR, "content": {"type": "bash_code_execution_tool_result_error", "error_code": "unavailable"}},
    ]


_RESENT_CODE_RUN: Final = {
    "type": "code_interpreter_call",
    "id": "srvtoolu_01Run",
    "code": "c1",
    "status": "completed",
    "outputs": [{"type": "logs", "logs": "o1"}],
    "container_id": "c1",
}
_CODE_RUN_ROUTES: Final = pytest.mark.parametrize(
    ("model", "custom_llm_provider", "sends_code_run"),
    [
        (_MODEL, "anthropic", True),
        ("azure_ai/claude-deployment", "azure_ai", True),
        ("vertex_ai/claude-sonnet-5-5", "vertex_ai", False),
        ("bedrock/invoke/us.anthropic.claude-sonnet-5-5", "bedrock", False),
    ],
    ids=["anthropic", "azure_ai", "vertex_ai", "bedrock_invoke"],
)


def _provider_body(model: str, custom_llm_provider: str, messages: Sequence[object]) -> str:
    body: Final = provider_chat_config(model, custom_llm_provider).transform_request(
        model=model, messages=list(messages), optional_params={}, litellm_params={}, headers={}
    )
    return json.dumps(body, default=str)


@_CODE_RUN_ROUTES
def test_resent_claude_code_run_goes_back_only_to_claude_routes_that_take_code_runs(
    model: str, custom_llm_provider: str, sends_code_run: bool
) -> None:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=[{"role": "user", "content": "t1"}, _RESENT_CODE_RUN, {"role": "user", "content": "t2"}],
        responses_api_request={},
        custom_llm_provider=custom_llm_provider,
    )

    body: Final = _provider_body(model, custom_llm_provider, request["messages"])

    assert ("bash_code_execution" in body) is sends_code_run
    assert '"t2"' in body


@_CODE_RUN_ROUTES
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_stored_code_run_only_to_claude_routes_that_take_code_runs(
    model: str, custom_llm_provider: str, sends_code_run: bool
) -> None:
    stored_turn: Final = {
        "request_id": "chatcmpl-code-run-turn",
        "call_type": "aresponses",
        "session_id": "session-code-run",
        "proxy_server_request": {"model": _MODEL, "input": [{"role": "user", "content": "t1"}]},
        "response": {"object": "response", "output": [_RESENT_CODE_RUN]},
    }

    messages: Final = await _follow_up_messages_after(
        stored_turn, model, custom_llm_provider, tools=(), previous_response_id="chatcmpl-code-run-turn"
    )

    body: Final = _provider_body(model, custom_llm_provider, messages)
    assert ("bash_code_execution" in body) is sends_code_run
    assert '"t1"' in body


def test_the_same_claude_code_run_resent_twice_reaches_anthropic_once(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "a2"})
    )

    litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "t1"},
            _RESENT_CODE_RUN,
            _RESENT_CODE_RUN,
            {"role": "user", "content": "t2"},
        ],
        tools=[_CODE_EXECUTION_TOOL],
        api_key="mock_api_key",
    )

    assert _sent_assistant_content(route) == [_CODE_RUN, _CODE_RUN_RESULT]


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_code_run_result_of_a_shape_claude_never_documented_comes_back_as_a_finished_run_without_outputs(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    _story_output(respx_mock, (_CODE_RUN, {**_CODE_RUN_RESULT, "content": {"type": "r1"}}, _short_text(1)), stream)

    result: Final = litellm.responses(
        model=_MODEL, input=list(_STORY_REQUEST), tools=[_CODE_EXECUTION_TOOL], stream=stream, api_key="mock_api_key"
    )

    output: Final = tuple(result)[-1].response.output if stream else result.output
    assert [item.type for item in output] == ["code_interpreter_call", "message"]
    assert (output[0].status, output[0].outputs) == ("completed", None)


_CONVERSE_MODEL: Final = "bedrock/us.anthropic.claude-opus-5-5"
_CONVERSE_URL: Final = "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.anthropic.claude-opus-5-5"
_CONVERSE_CREDENTIALS: Final = {
    "aws_access_key_id": "AKIACONVERSE",
    "aws_secret_access_key": "converse-secret",
    "aws_region_name": "us-east-1",
}


def _converse_thinking(text: str, signature: str) -> Mapping[str, object]:
    return {"reasoningContent": {"reasoningText": {"text": text, "signature": signature}}}


def _converse_tool_use(call_id: str) -> Mapping[str, object]:
    return {"toolUse": {"toolUseId": call_id, "name": "get_weather", "input": {"city": "c1"}}}


_CONVERSE_REDACTED: Final = {"reasoningContent": {"redactedContent": "RW5JeA=="}}
_CONVERSE_INTERLEAVED_TURNS: Final = pytest.mark.parametrize(
    "content",
    [
        (_converse_thinking("t1", "s1"), {"text": "a1"}, _converse_thinking("t2", "s2"), {"text": "a2"}),
        (_converse_thinking("t1", "s1"), {"text": "a1"}, _CONVERSE_REDACTED, {"text": "a2"}),
        (
            _converse_thinking("t1", "s1"),
            _converse_tool_use("tooluse_1"),
            _converse_thinking("t2", "s2"),
            _converse_tool_use("tooluse_2"),
        ),
        (
            _converse_thinking("t1", "s1"),
            {"text": "a1"},
            _converse_tool_use("tooluse_1"),
            _converse_thinking("t2", "s2"),
            {"text": "a2"},
        ),
        ({"text": "a0"}, _converse_thinking("t1", "s1"), {"text": "a1"}, _converse_thinking("t2", "s2"), {"text": "a2"}),
    ],
    ids=[
        "text_between_thinking",
        "redacted_thinking",
        "thinking_between_tool_calls",
        "tool_call_between_runs",
        "text_first",
    ],
)


def _converse_output_types(content: Sequence[Mapping[str, object]]) -> list[str]:
    output_types: Final = {"reasoningContent": "reasoning", "text": "message", "toolUse": "function_call"}
    return [output_types[next(iter(block))] for block in content]


def _converse_stop_reason(content: Sequence[Mapping[str, object]]) -> str:
    return "tool_use" if "toolUse" in content[-1] else "end_turn"


def _converse_turn(content: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        "output": {"message": {"role": "assistant", "content": list(content)}},
        "stopReason": _converse_stop_reason(content),
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
        "metrics": {"latencyMs": 1},
    }


def _event_stream_frame(event_type: str, body: Mapping[str, object]) -> bytes:
    payload: Final = json.dumps(body).encode()
    frame_headers: Final = {":event-type": event_type, ":content-type": "application/json", ":message-type": "event"}
    headers: Final = b"".join(
        bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()
        for name, value in frame_headers.items()
    )
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(payload) + 4, len(headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + payload
    return frame + struct.pack(">I", binascii.crc32(frame))


def _converse_block_deltas(block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    match block:
        case {"reasoningContent": {"reasoningText": {"text": text, "signature": signature}}}:
            return ({"reasoningContent": {"text": text}}, {"reasoningContent": {"signature": signature}})
        case {"toolUse": {"input": tool_input}}:
            return ({"toolUse": {"input": json.dumps(tool_input)}},)
        case _:
            return (block,)


def _converse_block_events(index: int, block: Mapping[str, object]) -> tuple[tuple[str, Mapping[str, object]], ...]:
    start: Final = (
        (
            (
                "contentBlockStart",
                {"start": {"toolUse": {**block["toolUse"], "input": None}}, "contentBlockIndex": index},
            ),
        )
        if "toolUse" in block
        else ()
    )
    return (
        *start,
        *(
            ("contentBlockDelta", {"delta": delta, "contentBlockIndex": index})
            for delta in _converse_block_deltas(block)
        ),
        ("contentBlockStop", {"contentBlockIndex": index}),
    )


def _streamed_converse_turn(content: Sequence[Mapping[str, object]]) -> httpx.Response:
    events: Final = (
        ("messageStart", {"role": "assistant"}),
        *chain.from_iterable(map(_converse_block_events, range(len(content)), content)),
        ("messageStop", {"stopReason": _converse_stop_reason(content)}),
        ("metadata", {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}, "metrics": {"latencyMs": 1}}),
    )
    return httpx.Response(
        200,
        content=b"".join(_event_stream_frame(event_type, body) for event_type, body in events),
        headers={"content-type": "application/vnd.amazon.eventstream"},
    )


def _converse_story_output(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> respx.Route:
    respx_mock.post(f"{_CONVERSE_URL}/converse-stream").mock(return_value=_streamed_converse_turn(content))
    return respx_mock.post(f"{_CONVERSE_URL}/converse").mock(
        side_effect=[
            httpx.Response(200, json=_converse_turn(content)),
            httpx.Response(200, json=_converse_turn(({"text": "The Mark"},))),
        ]
    )


def _sent_converse_assistant_content(route: respx.Route) -> list[object]:
    sent: Final = json.loads(route.calls.last.request.content)
    return next(message["content"] for message in sent["messages"] if message["role"] == "assistant")


@_CONVERSE_INTERLEAVED_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_over_bedrock_converse_send_interleaved_thinking_back_in_its_original_order(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _converse_story_output(respx_mock, content, stream)

    result: Final = litellm.responses(
        model=_CONVERSE_MODEL,
        input=list(_STORY_REQUEST),
        tools=[_STORY_WEATHER_TOOL],
        stream=stream,
        **_CONVERSE_CREDENTIALS,
    )
    output: Final = tuple(result)[-1].response.output if stream else result.output
    litellm.responses(
        model=_CONVERSE_MODEL, input=_replayed_story(output), tools=[_STORY_WEATHER_TOOL], **_CONVERSE_CREDENTIALS
    )

    assert [item.type for item in output] == _converse_output_types(content)
    assert _sent_converse_assistant_content(route) == list(content)


def _stored_converse_turn(stream: bool) -> Mapping[str, object]:
    completion: Final = litellm.completion(
        model=_CONVERSE_MODEL,
        messages=list(_STORY_REQUEST),
        tools=[{"type": "function", "function": {k: v for k, v in _STORY_WEATHER_TOOL.items() if k != "type"}}],
        stream=stream,
        **_CONVERSE_CREDENTIALS,
    )
    chat_completion: Final = litellm.stream_chunk_builder(list(completion)) if stream else completion
    return {
        "request_id": "chatcmpl-converse-turn",
        "call_type": "aresponses",
        "session_id": "session-converse",
        "proxy_server_request": {
            "model": _CONVERSE_MODEL,
            "input": list(_STORY_REQUEST),
            "tools": [_STORY_WEATHER_TOOL],
        },
        "response": StandardLoggingPayloadSetup.get_final_response_obj(
            response_obj=chat_completion.model_dump(),
            init_response_obj=chat_completion,
            kwargs={"call_type": "aresponses"},
        ),
    }


def _converse_follow_up(content: Sequence[Mapping[str, object]]) -> list[object]:
    tool_outputs: Final = [
        {"type": "function_call_output", "call_id": block["toolUse"]["toolUseId"], "output": "Sunny"}
        for block in content
        if "toolUse" in block
    ]
    return [*tool_outputs, *_STORY_FOLLOW_UP]


@_CONVERSE_INTERLEAVED_TURNS
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.asyncio
async def test_previous_response_id_sends_a_stored_converse_interleaved_turn_back_in_its_original_order(
    respx_mock: respx.MockRouter, content: Sequence[Mapping[str, object]], stream: bool
) -> None:
    route: Final = _converse_story_output(respx_mock, content, stream)
    stored_turn: Final = _stored_converse_turn(stream)

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_CONVERSE_MODEL,
            previous_response_id="chatcmpl-converse-turn",
            input=_converse_follow_up(content),
            tools=[_STORY_WEATHER_TOOL],
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
            **_CONVERSE_CREDENTIALS,
        )

    assert _sent_converse_assistant_content(route) == list(content)


def test_streamed_interleaved_thinking_that_stays_merged_completes_with_the_items_it_streamed(
    respx_mock: respx.MockRouter,
) -> None:
    _story_output(respx_mock, _INTERLEAVED_SUMMARIZED, stream=True)

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input=list(_STORY_REQUEST),
            tools=[_STORY_WEATHER_TOOL],
            text={"format": {"type": "json_object"}},
            stream=True,
            api_key="mock_api_key",
        )
    )

    added: Final = [
        (event.item.type, event.item.id)
        for _, event in _item_events(events, ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)
    ]
    assert added[0][0] == "reasoning"
    assert [(item.type, item.id) for item in events[-1].response.output] == added


@pytest.mark.parametrize(
    ("call_type", "turn_off_message_logging", "logs_part_lengths"),
    [
        ("aresponses", False, True),
        ("responses", False, True),
        ("aresponses", True, False),
        ("acompletion", False, False),
        ("completion", False, False),
    ],
    ids=[
        "async_responses_with_message_logging",
        "sync_responses_with_message_logging",
        "responses_without_message_logging",
        "async_chat_completion",
        "sync_chat_completion",
    ],
)
def test_a_logged_interleaved_turn_shows_its_part_lengths_only_for_responses_calls_with_message_logging(
    respx_mock: respx.MockRouter, call_type: str, turn_off_message_logging: bool, logs_part_lengths: bool
) -> None:
    _story_output(respx_mock, _INTERLEAVED_SUMMARIZED, stream=False)
    completion: Final = litellm.completion(model=_MODEL, messages=list(_STORY_REQUEST), api_key="mock_api_key")

    logged: Final = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=completion.model_dump(),
        init_response_obj=completion,
        kwargs={
            "call_type": call_type,
            "standard_callback_dynamic_params": {"turn_off_message_logging": turn_off_message_logging},
        },
    )

    logged_fields: Final = logged["choices"][0]["message"]["provider_specific_fields"]
    assert (logged_fields.get(THINKING_TEXT_LAYOUT_KEY) is not None) is logs_part_lengths


class _LoggedPayloads(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: Final = asyncio.Queue[Mapping[str, object]]()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self.payloads.put(cast(Mapping[str, object], kwargs["standard_logging_object"]))


def _story_responses_call() -> Awaitable[object]:
    return litellm.aresponses(model=_MODEL, input=list(_STORY_REQUEST), api_key="mock_api_key")


def _story_chat_completion_call() -> Awaitable[object]:
    return litellm.acompletion(model=_MODEL, messages=list(_STORY_REQUEST), api_key="mock_api_key")


@pytest.mark.parametrize(
    ("call", "logs_part_lengths"),
    [(_story_responses_call, True), (_story_chat_completion_call, False)],
    ids=["responses_bridge", "chat_completion"],
)
@pytest.mark.usefixtures(httpx_transport.__name__)
async def test_only_a_responses_bridge_call_logs_the_part_lengths_that_previous_response_id_replays(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call: Callable[[], Awaitable[object]],
    logs_part_lengths: bool,
) -> None:
    _story_output(respx_mock, _INTERLEAVED_SUMMARIZED, stream=False)
    logger: Final = _LoggedPayloads()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    await call()
    payload: Final = await asyncio.wait_for(logger.payloads.get(), timeout=10)

    message: Final = payload["response"]["choices"][0]["message"]
    assert (THINKING_TEXT_LAYOUT_KEY in (message["provider_specific_fields"] or {})) is logs_part_lengths


def test_logging_a_responses_api_turn_with_interleaved_thinking_keeps_its_output_items(
    respx_mock: respx.MockRouter,
) -> None:
    _story_output(respx_mock, _INTERLEAVED_SUMMARIZED, stream=False)
    response: Final = litellm.responses(
        model=_MODEL, input=list(_STORY_REQUEST), tools=[_STORY_WEATHER_TOOL], api_key="mock_api_key"
    )

    logged: Final = StandardLoggingPayloadSetup.get_final_response_obj(
        response_obj=response.model_dump(), init_response_obj=response, kwargs={}
    )

    assert logged == response.model_dump()


_DEFERRED_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_deferred",
    "name": "web_search",
    "input": {"query": "usd to php"},
}
_DEFERRED_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_deferred",
    "content": [
        {"type": "web_search_result", "url": "https://rates.example", "title": "Rates", "encrypted_content": "e"}
    ],
}
_STAGE_ONE: Final = {"type": "tool_use", "id": "toolu_stage_one", "name": "exec_command", "input": {"cmd": "one"}}
_STAGE_TWO: Final = {"type": "tool_use", "id": "toolu_stage_two", "name": "exec_command", "input": {"cmd": "two"}}
_SEARCH_AND_EXEC_TOOLS: Final = [
    {"type": "web_search"},
    {
        "type": "function",
        "name": "exec_command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    },
]


def _search_beside_a_client_tool_then_its_result_a_response_later(stream: bool) -> tuple[httpx.Response, ...]:
    if not stream:
        return (
            _anthropic_message(_DEFERRED_SEARCH, _STAGE_ONE),
            _anthropic_message(_DEFERRED_SEARCH_RESULT, _STAGE_TWO),
            _anthropic_message({"type": "text", "text": "56 pesos"}),
        )
    return (
        _tool_search_stream(*_server_tool_use_events(0, _DEFERRED_SEARCH), *_streamed_tool_use(1, _STAGE_ONE)),
        _tool_search_stream(
            {"type": "content_block_start", "index": 0, "content_block": _DEFERRED_SEARCH_RESULT},
            {"type": "content_block_stop", "index": 0},
            *_streamed_tool_use(1, _STAGE_TWO),
        ),
        _tool_search_stream(
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "56 pesos"}},
            {"type": "content_block_stop", "index": 0},
        ),
    )


def _responses_output(stream: bool, input_items: Sequence[object]) -> list[BaseModel]:
    response: Final = litellm.responses(
        model=_MODEL, input=list(input_items), tools=_SEARCH_AND_EXEC_TOOLS, stream=stream, api_key="mock_api_key"
    )
    return list(tuple(response)[-1].response.output if stream else response.output)


def _with_function_outputs(output: Sequence[BaseModel]) -> list[object]:
    return [
        *(item.model_dump(exclude_none=True) for item in output),
        *(
            {"type": "function_call_output", "call_id": item.call_id, "output": "done"}
            for item in output
            if item.type == "function_call"
        ),
    ]


def _content_blocks_of(message: Mapping[str, object]) -> list[Mapping[str, object]]:
    content: Final = message["content"]
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _server_tool_uses_without_a_result(sent: Mapping[str, object]) -> list[str]:
    blocks: Final = list(chain.from_iterable(map(_content_blocks_of, sent["messages"])))
    result_ids: Final = {block.get("tool_use_id") for block in blocks if block["type"].endswith("_tool_result")}
    return [block["id"] for block in blocks if block["type"] == "server_tool_use" and block["id"] not in result_ids]


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_a_search_result_arriving_a_response_after_its_search_completes_the_search_and_replays_without_it_pending(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=_search_beside_a_client_tool_then_its_result_a_response_later(stream)
    )
    first_input: Final = [{"role": "user", "content": "Search the rate and run both stages."}]

    first_output: Final = _responses_output(stream, first_input)
    second_input: Final = [*first_input, *_with_function_outputs(first_output)]
    second_output: Final = _responses_output(stream, second_input)
    _responses_output(stream, [*second_input, *_with_function_outputs(second_output)])

    assert _search_calls(first_output) == [("web_search_call", "in_progress", "usd to php")]
    assert [(item.id, *_search_calls([item])) for item in second_output if item.type == "web_search_call"] == [
        ("ws_srvtoolu_deferred", ("web_search_call", "completed", "usd to php"))
    ], "the result-only response must finish the search it answers, under the same id and query"
    assert _server_tool_uses_without_a_result(_sent(route)) == [], (
        "Anthropic rejects a replayed server_tool_use that has no result"
    )
    assert _late_blocks_sent(route) == [_DEFERRED_SEARCH_RESULT], (
        "Claude needs the result itself to answer from it, the query and source URLs are not enough"
    )


_THINKING_AFTER_THE_RESULT: Final = {"type": "thinking", "thinking": "The rate is in.", "signature": "sig"}


def _late_blocks_sent(route: respx.Route) -> list[Mapping[str, object]]:
    return [
        block
        for block in chain.from_iterable(map(_content_blocks_of, _sent(route)["messages"]))
        if block["type"] in ("web_search_tool_result", "thinking")
    ]


def _streamed_thinking(index: int) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": _THINKING_AFTER_THE_RESULT["thinking"]},
        },
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "signature_delta", "signature": _THINKING_AFTER_THE_RESULT["signature"]},
        },
        {"type": "content_block_stop", "index": index},
    )


def _streamed_result(index: int) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": _DEFERRED_SEARCH_RESULT},
        {"type": "content_block_stop", "index": index},
    )


def _late_result_then_thinking(stream: bool) -> tuple[httpx.Response, ...]:
    first, _, last = _search_beside_a_client_tool_then_its_result_a_response_later(stream)
    if not stream:
        return (first, _anthropic_message(_DEFERRED_SEARCH_RESULT, _THINKING_AFTER_THE_RESULT, _STAGE_TWO), last)
    return (
        first,
        _tool_search_stream(*_streamed_result(0), *_streamed_thinking(1), *_streamed_tool_use(2, _STAGE_TWO)),
        last,
    )


def _thinking_then_late_result(stream: bool) -> tuple[httpx.Response, ...]:
    first, _, last = _search_beside_a_client_tool_then_its_result_a_response_later(stream)
    if not stream:
        return (first, _anthropic_message(_THINKING_AFTER_THE_RESULT, _DEFERRED_SEARCH_RESULT, _STAGE_TWO), last)
    return (
        first,
        _tool_search_stream(*_streamed_thinking(0), *_streamed_result(1), *_streamed_tool_use(2, _STAGE_TWO)),
        last,
    )


def _items_a_client_keeps(stream: bool, input_items: Sequence[object]) -> list[BaseModel]:
    if not stream:
        return _responses_output(stream, input_items)
    events: Final = litellm.responses(
        model=_MODEL,
        input=list(input_items),
        tools=_SEARCH_AND_EXEC_TOOLS,
        reasoning={"effort": "high"},
        stream=True,
        api_key="mock_api_key",
    )
    return [event.item for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize(
    ("responses", "late_blocks"),
    [
        (_search_beside_a_client_tool_then_its_result_a_response_later, [_DEFERRED_SEARCH_RESULT]),
        (_late_result_then_thinking, [_DEFERRED_SEARCH_RESULT, _THINKING_AFTER_THE_RESULT]),
        (_thinking_then_late_result, [_DEFERRED_SEARCH_RESULT, _THINKING_AFTER_THE_RESULT]),
    ],
    ids=["no_thinking", "thinking_after_the_result", "thinking_before_the_result"],
)
def test_the_items_a_client_keeps_send_a_late_search_result_back_to_claude(
    respx_mock: respx.MockRouter,
    stream: bool,
    responses: Callable[[bool], tuple[httpx.Response, ...]],
    late_blocks: list[Mapping[str, object]],
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(side_effect=responses(stream))
    first_input: Final = [{"role": "user", "content": "Search the rate and run both stages."}]

    second_input: Final = [*first_input, *_with_function_outputs(_items_a_client_keeps(stream, first_input))]
    _responses_output(stream, [*second_input, *_with_function_outputs(_items_a_client_keeps(stream, second_input))])

    assert _late_blocks_sent(route) == late_blocks
    assert _server_tool_uses_without_a_result(_sent(route)) == []


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_a_late_search_result_reaches_claude_when_its_response_also_starts_another_search(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    another_search: Final = {**_DEFERRED_SEARCH, "id": "srvtoolu_another"}
    first, _, last = _search_beside_a_client_tool_then_its_result_a_response_later(stream)
    second: Final = (
        _tool_search_stream(
            *_streamed_result(0), *_server_tool_use_events(1, another_search), *_streamed_tool_use(2, _STAGE_TWO)
        )
        if stream
        else _anthropic_message(_DEFERRED_SEARCH_RESULT, another_search, _STAGE_TWO)
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(side_effect=(first, second, last))
    first_input: Final = [{"role": "user", "content": "Search the rate and run both stages."}]

    second_input: Final = [*first_input, *_with_function_outputs(_items_a_client_keeps(stream, first_input))]
    _responses_output(stream, [*second_input, *_with_function_outputs(_items_a_client_keeps(stream, second_input))])

    assert _late_blocks_sent(route) == [_DEFERRED_SEARCH_RESULT]
    assert _server_tool_uses_without_a_result(_sent(route)) == ["srvtoolu_another"]


@pytest.mark.usefixtures(httpx_transport.__name__)
def test_a_late_search_result_the_client_did_not_resend_leaves_no_search_pending(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=_search_beside_a_client_tool_then_its_result_a_response_later(False)
    )
    first_input: Final = [{"role": "user", "content": "Search the rate and run both stages."}]

    second_input: Final = [*first_input, *_with_function_outputs(_responses_output(False, first_input))]
    kept: Final = [item for item in _responses_output(False, second_input) if item.type != "reasoning"]
    _responses_output(False, [*second_input, *_with_function_outputs(kept)])

    assert _late_blocks_sent(route) == []
    assert _server_tool_uses_without_a_result(_sent(route)) == [], (
        "without its result the search must not be replayed as a server_tool_use"
    )


_STORED_SEARCH_BESIDE_STAGE_ONE: Final = {
    "request_id": "chatcmpl-stage-one",
    "call_type": "aresponses",
    "session_id": "session-deferred-search",
    "proxy_server_request": {
        "model": _MODEL,
        "input": "Search the rate and run both stages.",
        "tools": _SEARCH_AND_EXEC_TOOLS,
    },
    "response": {
        "id": "chatcmpl-stage-one",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_stage_one",
                            "type": "function",
                            "function": {"name": "exec_command", "arguments": '{"cmd": "one"}'},
                        }
                    ],
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_deferred",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "usd to php"}'},
                            }
                        ]
                    },
                },
            }
        ],
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_previous_response_id_finishes_a_stored_search_with_the_query_it_was_sent_with(stream: bool) -> None:
    later_responses: Final = _search_beside_a_client_tool_then_its_result_a_response_later(stream)

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([_STORED_SEARCH_BESIDE_STAGE_ONE])):
        response: Final = await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-stage-one",
            input=[{"type": "function_call_output", "call_id": "toolu_stage_one", "output": "done"}],
            tools=_SEARCH_AND_EXEC_TOOLS,
            stream=stream,
            api_key="mock_api_key",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: later_responses[1])),
        )
        output: Final = [event async for event in response][-1].response.output if stream else response.output

    assert [(item.id, *_search_calls([item])) for item in output if item.type == "web_search_call"] == [
        ("ws_srvtoolu_deferred", ("web_search_call", "completed", "usd to php"))
    ], "the stored turn holds the query of the search this result-only response finishes"
