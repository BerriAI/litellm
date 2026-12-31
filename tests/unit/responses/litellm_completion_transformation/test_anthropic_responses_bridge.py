import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate, chain
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
import respx
from openai import omit
from openai.lib.streaming.responses import ResponseStreamState
from openai.types.responses import (
    ResponseCodeInterpreterToolCall,
    ResponseCompletedEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseStreamEvent,
)
from openai.types.responses.parsed_response import ParsedResponse
from openai.types.responses.response_compaction_item import ResponseCompactionItem
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm import CustomLLM
from litellm.constants import REDACTED_BY_LITELLM
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.responses.litellm_completion_transformation.claude_hosted_tools import (
    CLAUDE_CODE_EXECUTION_TOOL_TYPE,
    CLAUDE_COMPUTER_TOOLSET_TYPE,
    openai_computer_call,
)
from litellm.responses.litellm_completion_transformation.handler import (
    LiteLLMCompletionTransformationHandler,
)
from litellm.responses.litellm_completion_transformation.session_handler import StoredTurns
from litellm.responses.litellm_completion_transformation.tool_search import anthropic_tool_search_chat_tool
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import AllMessageValues, OutputItemDoneEvent, ResponsesAPIResponse, ResponsesAPIStreamEvents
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
        reuses_claude_container: bool = False,
        replays_claude_code_steps: bool = True,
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


async def _follow_up_request_after(
    spend_log: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    tools: Sequence[Mapping[str, object]] = (_ANTHROPIC_SEARCH_TOOL,),
    messages: Sequence[Mapping[str, object]] = ({"role": "user", "content": "And in Osaka?"},),
    reuses_claude_container: bool = False,
) -> Mapping[str, object]:
    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([spend_log])):
        return await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="chatcmpl-search-turn",
            litellm_completion_request={
                "model": model,
                "custom_llm_provider": custom_llm_provider,
                "messages": [dict(message) for message in messages],
                **({"tools": [dict(tool) for tool in tools]} if tools else {}),
            },
            instructions=None,
            reuses_claude_container=reuses_claude_container,
        )


async def _follow_up_messages_after(
    spend_log: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    tools: Sequence[Mapping[str, object]] = (_ANTHROPIC_SEARCH_TOOL,),
) -> Sequence[object]:
    request: Final = await _follow_up_request_after(spend_log, model, custom_llm_provider, tools)
    return cast(Sequence[object], request["messages"])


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


_COMPUTER_USE_PREVIEW: Final = {
    "type": "computer_use_preview",
    "display_width": 1024,
    "display_height": 768,
    "environment": "browser",
}
_WHITE_PIXEL_DATA_URL: Final = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)
_CTRL_CLICK_MEMBER_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_click",
    "name": "left_click",
    "toolset_name": "computer",
    "input": {"coordinate": [640, 400], "text": "ctrl"},
}
_CTRL_CLICK_ACTION: Final = {"type": "click", "button": "left", "x": 640, "y": 400, "keys": ["CTRL"]}


def _assert_sends_a_toolset_whose_members_all_map_to_computer_call_actions(route: respx.Route) -> None:
    sent_tool: Final = json.loads(route.calls[0].request.content)["tools"]
    assert [tool["type"] for tool in sent_tool] == [CLAUDE_COMPUTER_TOOLSET_TYPE]
    withheld: Final = sent_tool[0]["configs"]
    assert {config["enabled"] for config in withheld.values()} == {False}
    full_member_input: Final = json.dumps(
        {"coordinate": [1, 2], "start_coordinate": [0, 0], "text": "a", "scroll_direction": "up", "scroll_amount": 1}
    )
    assert [
        member for member in withheld if openai_computer_call("toolu_x", member, full_member_input, "completed")
    ] == []


def test_responses_computer_use_preview_loop_runs_over_anthropic(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[_anthropic_message(_CTRL_CLICK_MEMBER_CALL), _anthropic_message({"type": "text", "text": "Done."})]
    )
    user_turn: Final = {"role": "user", "content": "Click the search box while holding ctrl."}

    first: Final = litellm.responses(
        model=_MODEL, input=[user_turn], tools=[_COMPUTER_USE_PREVIEW], api_key="mock_api_key"
    )

    _assert_sends_a_toolset_whose_members_all_map_to_computer_call_actions(route)
    assert [(item.type, item.call_id, item.action.model_dump(exclude_none=True)) for item in first.output] == [
        ("computer_call", "toolu_click", _CTRL_CLICK_ACTION)
    ]

    litellm.responses(
        model=_MODEL,
        tools=[_COMPUTER_USE_PREVIEW],
        api_key="mock_api_key",
        input=[
            user_turn,
            *(item.model_dump(exclude_none=True) for item in first.output),
            {
                "type": "computer_call_output",
                "call_id": "toolu_click",
                "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
            },
        ],
    )

    replayed: Final = json.loads(route.calls[1].request.content)["messages"]
    assert replayed[1]["content"] == [{**_CTRL_CLICK_MEMBER_CALL, "id": "toolu_click"}]
    tool_result: Final = replayed[2]["content"][0]
    assert (tool_result["type"], tool_result["tool_use_id"], tool_result["toolset_name"]) == (
        "tool_result",
        "toolu_click",
        "computer",
    )
    assert [part["type"] for part in tool_result["content"]] == ["image"]


def _anthropic_tool_use_stream(tool_use: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_tool_use",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "usage": {"input_tokens": 9, "output_tokens": 1},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {**tool_use, "input": {}}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_use["input"])},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 30}},
            {"type": "message_stop"},
        ),
    )


def test_streamed_responses_computer_use_preview_emit_a_computer_call_item(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_tool_use_stream(_CTRL_CLICK_MEMBER_CALL)
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input="Click the search box while holding ctrl.",
            tools=[_COMPUTER_USE_PREVIEW],
            stream=True,
            api_key="mock_api_key",
        )
    )

    _assert_sends_a_toolset_whose_members_all_map_to_computer_call_actions(route)
    items: Final = [
        event.model_dump(exclude_none=True)["item"]
        for event in events
        if event.type in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    assert [(item["type"], item["status"], item["action"]) for item in items] == [
        ("computer_call", "in_progress", _CTRL_CLICK_ACTION),
        ("computer_call", "completed", _CTRL_CLICK_ACTION),
    ]
    assert ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA not in {event.type for event in events}
    completed: Final = events[-1]
    assert [(item.type, item.call_id) for item in completed.response.output] == [("computer_call", "toolu_click")]


_NATIVE_COMPUTER_MODEL: Final = "claude-sonnet-4-6"
_NATIVE_CTRL_CLICK_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_click",
    "name": "computer",
    "input": {"action": "left_click", "coordinate": [640, 400], "text": "ctrl"},
}


def _assert_sends_the_native_computer_tool_the_cost_map_names(route: respx.Route) -> None:
    tool_type: Final = AnthropicModelInfo.computer_use_tool_type(_NATIVE_COMPUTER_MODEL)
    assert tool_type is not None
    sent: Final = route.calls[0].request
    assert json.loads(sent.content)["tools"] == [
        {"type": tool_type, "name": "computer", "display_width_px": 1024, "display_height_px": 768}
    ]
    assert AnthropicModelInfo().get_computer_tool_beta_header(tool_type) in sent.headers["anthropic-beta"]


def test_responses_computer_use_preview_runs_the_native_computer_tool_on_a_claude_model_without_the_toolset(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[_anthropic_message(_NATIVE_CTRL_CLICK_CALL), _anthropic_message({"type": "text", "text": "Done."})]
    )
    user_turn: Final = {"role": "user", "content": "Click the search box while holding ctrl."}

    first: Final = litellm.responses(
        model=f"anthropic/{_NATIVE_COMPUTER_MODEL}",
        input=[user_turn],
        tools=[_COMPUTER_USE_PREVIEW],
        api_key="mock_api_key",
    )

    _assert_sends_the_native_computer_tool_the_cost_map_names(route)
    assert [(item.type, item.call_id, item.action.model_dump(exclude_none=True)) for item in first.output] == [
        ("computer_call", "toolu_click", _CTRL_CLICK_ACTION)
    ]

    litellm.responses(
        model=f"anthropic/{_NATIVE_COMPUTER_MODEL}",
        tools=[_COMPUTER_USE_PREVIEW],
        api_key="mock_api_key",
        input=[
            user_turn,
            *(item.model_dump(exclude_none=True) for item in first.output),
            {
                "type": "computer_call_output",
                "call_id": "toolu_click",
                "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
            },
        ],
    )

    replayed: Final = json.loads(route.calls[1].request.content)["messages"]
    assert replayed[1]["content"] == [_NATIVE_CTRL_CLICK_CALL]
    tool_result: Final = replayed[2]["content"][0]
    assert (tool_result["type"], tool_result["tool_use_id"], "toolset_name" in tool_result) == (
        "tool_result",
        "toolu_click",
        False,
    )


@pytest.mark.parametrize("base_model_from", ["model_info", "base_model"])
def test_responses_computer_use_preview_on_a_custom_named_deployment_follows_its_base_model(
    respx_mock: respx.MockRouter, base_model_from: str
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message(_NATIVE_CTRL_CLICK_CALL)
    )

    litellm.responses(
        model="anthropic/team-computer-agent",
        input="Click the search box while holding ctrl.",
        tools=[_COMPUTER_USE_PREVIEW],
        api_key="mock_api_key",
        **(
            {"model_info": {"base_model": _NATIVE_COMPUTER_MODEL}}
            if base_model_from == "model_info"
            else {"base_model": _NATIVE_COMPUTER_MODEL}
        ),
    )

    _assert_sends_the_native_computer_tool_the_cost_map_names(route)


def test_streamed_native_computer_tool_use_is_one_computer_call_item(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_tool_use_stream(_NATIVE_CTRL_CLICK_CALL)
    )

    events: Final = tuple(
        litellm.responses(
            model=f"anthropic/{_NATIVE_COMPUTER_MODEL}",
            input="Click the search box while holding ctrl.",
            tools=[_COMPUTER_USE_PREVIEW],
            stream=True,
            api_key="mock_api_key",
        )
    )

    _assert_sends_the_native_computer_tool_the_cost_map_names(route)
    items: Final = [
        event.model_dump(exclude_none=True)["item"]
        for event in events
        if event.type in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    assert [(item["type"], item["status"], item["action"]) for item in items] == [
        ("computer_call", "in_progress", _CTRL_CLICK_ACTION),
        ("computer_call", "completed", _CTRL_CLICK_ACTION),
    ]
    assert ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA not in {event.type for event in events}


_LOOKUP_TOOL: Final = {
    "type": "function",
    "name": "lookup",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
}


@pytest.mark.parametrize(
    "tool_use",
    [
        {**_CTRL_CLICK_MEMBER_CALL, "id": "toolu_hold", "input": {"text": "ctrl"}},
        {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {"query": "weather"}},
    ],
    ids=["member_call_without_an_openai_action", "declared_function"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_tool_call_with_no_computer_action_stays_a_function_call(
    respx_mock: respx.MockRouter, tool_use: Mapping[str, object], stream: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_tool_use_stream(tool_use) if stream else _anthropic_message(tool_use)
    )

    response: Final = litellm.responses(
        model=_MODEL,
        input="Look up the weather or click.",
        tools=[_COMPUTER_USE_PREVIEW, _LOOKUP_TOOL],
        stream=stream,
        api_key="mock_api_key",
    )

    sent_tools: Final = json.loads(route.calls.last.request.content)["tools"]
    assert [tool.get("name", tool["type"]) for tool in sent_tools] == [CLAUDE_COMPUTER_TOOLSET_TYPE, "lookup"]
    output: Final = tuple(response)[-1].response.output if stream else response.output
    assert [(item.type, item.name, item.call_id) for item in output] == [
        ("function_call", tool_use["name"], tool_use["id"])
    ]


@pytest.mark.parametrize(
    "container_field",
    [{"container": {"type": "auto", "file_ids": []}}, {}],
    ids=["auto_container", "no_container"],
)
def test_responses_code_interpreter_runs_on_claude_code_execution(
    respx_mock: respx.MockRouter, container_field: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "1267650600228229401496703205376"})
    )

    litellm.responses(
        model=_MODEL,
        input="Use code to compute 2**100.",
        tools=[{"type": "code_interpreter", **container_field}],
        api_key="mock_api_key",
    )

    assert json.loads(route.calls.last.request.content)["tools"] == [
        {"type": CLAUDE_CODE_EXECUTION_TOOL_TYPE, "name": "code_execution"}
    ]


@pytest.mark.parametrize(
    "container, named_setting",
    [
        ({"type": "auto", "file_ids": ["file_1"]}, "`container.file_ids`"),
        ({"type": "auto", "memory_limit": "4g"}, "`container.memory_limit`"),
    ],
    ids=["file_ids", "memory_limit"],
)
def test_responses_code_interpreter_setting_claude_lacks_answers_400_or_drops_only_that_setting(
    respx_mock: respx.MockRouter, container: object, named_setting: str
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )
    request: Final = {
        "model": _MODEL,
        "input": "Use code to compute 2**100.",
        "tools": [{"type": "code_interpreter", "container": container}],
        "api_key": "mock_api_key",
    }

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.responses(**request)

    assert rejected.value.status_code == 400
    assert named_setting in str(rejected.value)
    assert route.call_count == 0

    litellm.responses(**request, drop_params=True)

    assert [tool["type"] for tool in json.loads(route.calls.last.request.content)["tools"]] == [
        CLAUDE_CODE_EXECUTION_TOOL_TYPE
    ]


_CODE_INTERPRETER: Final = {"type": "code_interpreter", "container": {"type": "auto"}}


def test_responses_code_interpreter_with_a_container_id_runs_in_that_claude_container(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )

    litellm.responses(
        model=_MODEL,
        input="List the files in your container.",
        tools=[{"type": "code_interpreter", "container": "container_abc"}],
        api_key="mock_api_key",
    )

    assert json.loads(route.calls.last.request.content)["container"] == "container_abc"


@pytest.mark.parametrize(
    "openai_container_id",
    ["cntr_6b2725openai", ResponsesAPIRequestUtils.build_container_id("openai", None, "cntr_6b2725openai")],
    ids=["provider_id", "litellm_encoded_id"],
)
def test_responses_code_interpreter_naming_an_openai_container_answers_400_or_runs_in_a_new_claude_container(
    respx_mock: respx.MockRouter, openai_container_id: str
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )
    request: Final = {
        "model": _MODEL,
        "input": "List the files in your container.",
        "tools": [{"type": "code_interpreter", "container": openai_container_id}],
        "api_key": "mock_api_key",
    }

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.responses(**request)

    assert rejected.value.status_code == 400
    assert "OpenAI container" in str(rejected.value)
    assert route.call_count == 0

    litellm.responses(**request, drop_params=True)

    assert "container" not in json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(
    "replayed_container_id",
    ["container_abc", ResponsesAPIRequestUtils.build_container_id("anthropic", None, "container_abc")],
    ids=["provider_id", "litellm_encoded_id"],
)
@pytest.mark.parametrize(
    ("code_tool", "container"),
    [
        (_CODE_INTERPRETER, "container_abc"),
        ({"type": CLAUDE_CODE_EXECUTION_TOOL_TYPE, "name": "code_execution"}, None),
        ({"type": "code_execution_20250825", "name": "code_execution"}, None),
    ],
    ids=["code_interpreter", "claude_code_execution", "older_claude_code_execution"],
)
def test_replaying_a_claude_code_step_reuses_its_container_only_for_code_interpreter(
    respx_mock: respx.MockRouter, replayed_container_id: str, code_tool: Mapping[str, object], container: str | None
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "hello-42"})
    )

    litellm.responses(
        model=_MODEL,
        tools=[code_tool],
        api_key="mock_api_key",
        input=[
            {"role": "user", "content": "Write hello-42 to /tmp/state.txt."},
            {
                "type": "code_interpreter_call",
                "id": "srvtoolu_write",
                "code": "printf hello-42 > /tmp/state.txt",
                "container_id": replayed_container_id,
                "outputs": [],
                "status": "completed",
            },
            {"role": "user", "content": "Now print /tmp/state.txt."},
        ],
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent.get("container") == container
    assert "printf hello-42 > /tmp/state.txt" in json.dumps(sent["messages"])
    assert replayed_container_id not in json.dumps(sent["messages"])


def test_a_conversation_that_ran_code_on_openai_keeps_claude_in_its_own_container(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "hello-42"})
    )

    litellm.responses(
        model=_MODEL,
        tools=[_CODE_INTERPRETER],
        api_key="mock_api_key",
        input=[
            {"role": "user", "content": "Write hello-42 to /tmp/state.txt."},
            {
                "type": "code_interpreter_call",
                "id": "srvtoolu_write",
                "code": "printf hello-42 > /tmp/state.txt",
                "container_id": "container_abc",
                "outputs": [],
                "status": "completed",
            },
            {"role": "user", "content": "Add 1 and 2."},
            {
                "type": "code_interpreter_call",
                "id": "ci_openai_step",
                "code": "print(1 + 2)",
                "container_id": "cntr_openai",
                "outputs": [{"type": "logs", "logs": "3\n"}],
                "status": "completed",
            },
            {"role": "user", "content": "Now print /tmp/state.txt."},
        ],
    )

    assert json.loads(route.calls.last.request.content)["container"] == "container_abc"


_REPLAYED_HOSTED_TOOL_STEPS: Final = (
    {"role": "user", "content": "Click the search box, then count the files."},
    {
        "type": "computer_call",
        "call_id": "toolu_click",
        "action": {"type": "click", "button": "left", "x": 640, "y": 400},
        "pending_safety_checks": [],
        "status": "completed",
    },
    {
        "type": "computer_call_output",
        "call_id": "toolu_click",
        "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,c2NyZWVuc2hvdA=="},
    },
    {
        "type": "code_interpreter_call",
        "id": "srvtoolu_count",
        "code": "ls | wc -l",
        "container_id": "container_abc",
        "outputs": [],
        "status": "completed",
    },
)
_HOSTED_TOOL_ROUTES: Final = pytest.mark.parametrize(
    ("model", "custom_llm_provider", "computer_use", "code_interpreter", "replays_click", "replays_code"),
    [
        ("gemini-3.8-flash", "gemini", False, False, False, False),
        ("mistral/mistral-large-latest", "mistral", False, False, False, False),
        (_MODEL, "anthropic", False, False, False, False),
        (_MODEL, "anthropic", False, True, False, True),
        (_MODEL, "anthropic", True, False, True, False),
        (_MODEL, "anthropic", True, True, True, True),
    ],
    ids=[
        "gemini",
        "mistral",
        "claude_without_hosted_tools",
        "claude_with_code_interpreter",
        "claude_with_computer_use",
        "claude_with_both",
    ],
)


def _claude_hosted_tools(computer_use: bool, code_interpreter: bool) -> tuple[Mapping[str, object], ...]:
    return (
        *(({"type": CLAUDE_COMPUTER_TOOLSET_TYPE},) if computer_use else ()),
        *((_CLAUDE_CODE_EXECUTION_TOOL,) if code_interpreter else ()),
    )


def _openai_hosted_tools(computer_use: bool, code_interpreter: bool) -> list[Mapping[str, object]]:
    return [
        *([_COMPUTER_USE_PREVIEW] if computer_use else []),
        *([_CODE_INTERPRETER] if code_interpreter else []),
    ]


def _claude_answers_a_computer_call(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_message(_CTRL_CLICK_MEMBER_CALL))
    litellm.responses(
        model=_MODEL, input="Click the search box.", tools=[_COMPUTER_USE_PREVIEW], api_key="mock_api_key"
    )


def _assert_replays_hosted_tool_steps(messages: Sequence[object], replays_click: bool, replays_code: bool) -> None:
    called, _ = _history_tool_ids(messages)
    sent: Final = json.dumps(messages, default=str)
    assert called == (["toolu_click"] if replays_click else [])
    assert ("ls | wc -l" in sent) is replays_code
    assert "c2NyZWVuc2hvdA==" in sent
    assert "container_abc" not in sent


@_HOSTED_TOOL_ROUTES
def test_replayed_computer_and_code_interpreter_steps_reach_only_claude(
    respx_mock: respx.MockRouter,
    model: str,
    custom_llm_provider: str,
    computer_use: bool,
    code_interpreter: bool,
    replays_click: bool,
    replays_code: bool,
) -> None:
    _claude_answers_a_computer_call(respx_mock)
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=[*_REPLAYED_HOSTED_TOOL_STEPS, {"role": "user", "content": "What did you find?"}],
        responses_api_request={"tools": _openai_hosted_tools(computer_use, code_interpreter)},
        custom_llm_provider=custom_llm_provider,
    )

    _assert_replays_hosted_tool_steps(request["messages"], replays_click, replays_code)


@pytest.mark.asyncio
@_HOSTED_TOOL_ROUTES
async def test_previous_response_id_replays_computer_and_code_interpreter_steps_only_to_claude(
    respx_mock: respx.MockRouter,
    model: str,
    custom_llm_provider: str,
    computer_use: bool,
    code_interpreter: bool,
    replays_click: bool,
    replays_code: bool,
) -> None:
    _claude_answers_a_computer_call(respx_mock)
    hosted_tool_turn: Final = {
        **_search_turn([]),
        "proxy_server_request": {"model": _MODEL, "input": list(_REPLAYED_HOSTED_TOOL_STEPS)},
    }

    messages: Final = await _follow_up_messages_after(
        hosted_tool_turn, model, custom_llm_provider, tools=_claude_hosted_tools(computer_use, code_interpreter)
    )

    _assert_replays_hosted_tool_steps(messages, replays_click, replays_code)


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("hosted_tool", [_CODE_INTERPRETER, _COMPUTER_USE_PREVIEW], ids=lambda tool: tool["type"])
def test_responses_tool_choice_forcing_a_hosted_tool_answers_400_naming_it_even_under_drop_params(
    respx_mock: respx.MockRouter, hosted_tool: Mapping[str, object], drop_params: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "ok"})
    )

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.responses(
            model=_MODEL,
            input="Use the tool.",
            tools=[hosted_tool],
            tool_choice={"type": hosted_tool["type"]},
            drop_params=drop_params,
            api_key="mock_api_key",
        )

    assert rejected.value.status_code == 400
    assert f"tool_choice type '{hosted_tool['type']}'" in str(rejected.value)
    assert route.call_count == 0


_OPENAI_STREAM_EVENT: Final = TypeAdapter(ResponseStreamEvent)
_CODE_EXECUTION_USE: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_run",
    "name": "bash_code_execution",
    "input": {"command": "python3 -c 'print(2**100)'"},
}
_CODE_EXECUTION_RESULT: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_run",
    "content": {
        "type": "bash_code_execution_result",
        "stdout": "1267650600228229401496703205376\n",
        "stderr": "",
        "return_code": 0,
        "content": [],
    },
}
_CODE_EXECUTION_ANSWER: Final = {"type": "text", "text": "2**100 is 1267650600228229401496703205376."}
_CODE_EXECUTION_CONTAINER: Final = {"id": "cntr_run", "expires_at": "2026-10-29T18:00:00Z"}


def _content_block_events(index: int, block: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    match block:
        case {"input": block_input}:
            return (
                {"type": "content_block_start", "index": index, "content_block": {**block, "input": {}}},
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(block_input)},
                },
                {"type": "content_block_stop", "index": index},
            )
        case {"type": "text", "text": str() as text}:
            return (
                {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
                {"type": "content_block_stop", "index": index},
            )
        case {"type": "thinking", "thinking": str() as thinking, "signature": str() as signature}:
            return (
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
                {"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": thinking}},
                {"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": signature}},
                {"type": "content_block_stop", "index": index},
            )
        case _:
            return (
                {"type": "content_block_start", "index": index, "content_block": block},
                {"type": "content_block_stop", "index": index},
            )


def _stop_reason_after(last_block: Mapping[str, object]) -> str:
    match last_block["type"]:
        case "text":
            return "end_turn"
        case "tool_use":
            return "tool_use"
        case _:
            return "pause_turn"


def _anthropic_turn(stream: bool, *content: Mapping[str, object], stop_reason: str | None = None) -> httpx.Response:
    ended_by: Final = stop_reason or _stop_reason_after(content[-1])
    if not stream:
        return httpx.Response(
            200,
            json={
                "id": "msg_code_execution",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": list(content),
                "container": _CODE_EXECUTION_CONTAINER,
                "stop_reason": ended_by,
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 30},
            },
        )
    blocks: Final = chain.from_iterable(_content_block_events(index, block) for index, block in enumerate(content))
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_anthropic_sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_code_execution",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "usage": {"input_tokens": 9, "output_tokens": 1},
                },
            },
            *blocks,
            {
                "type": "message_delta",
                "delta": {"stop_reason": ended_by, "container": _CODE_EXECUTION_CONTAINER},
                "usage": {"output_tokens": 30},
            },
            {"type": "message_stop"},
        ),
    )


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_responses_code_interpreter_call_comes_before_the_answer_message(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(stream, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)
    )

    response: Final = litellm.responses(
        model=_MODEL,
        input="Use code to compute 2**100.",
        tools=[_CODE_INTERPRETER],
        stream=stream,
        api_key="mock_api_key",
    )

    output: Final = tuple(response)[-1].response.output if stream else response.output
    assert [item.type for item in output] == ["code_interpreter_call", "message"]


_EDITED_FILE: Final = "/workspace/fib.py"


@pytest.mark.parametrize(
    "editor_input, editor_result, code, logs",
    [
        (
            {"command": "view", "view_range": [2, -1]},
            {"type": "text_editor_code_execution_view_result", "file_type": "text", "content": "print(total)\n"},
            "sed -n '2,$p' /workspace/fib.py",
            "print(total)\n",
        ),
        (
            {"command": "create", "file_text": "print(56)\nEOF\n"},
            {"type": "text_editor_code_execution_create_result", "is_file_update": True},
            "cat > /workspace/fib.py <<'EOF_'\nprint(56)\nEOF\nEOF_",
            None,
        ),
        (
            {"command": "str_replace", "old_str": "55", "new_str": "56"},
            {"type": "text_editor_code_execution_str_replace_result", "lines": ["-total = 55", "+total = 56"]},
            "python3 - <<'EOF'\n"
            "from pathlib import Path\n"
            "path = Path('/workspace/fib.py')\n"
            "path.write_text(path.read_text().replace('55', '56', 1))\n"
            "EOF",
            "-total = 55\n+total = 56",
        ),
    ],
    ids=["view_range", "create", "str_replace"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_claude_file_editor_step_is_a_code_interpreter_call_whose_code_makes_the_same_edit(
    respx_mock: respx.MockRouter,
    stream: bool,
    editor_input: Mapping[str, object],
    editor_result: Mapping[str, object],
    code: str,
    logs: str | None,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(
            stream,
            {
                "type": "server_tool_use",
                "id": "srvtoolu_edit",
                "name": "text_editor_code_execution",
                "input": {**editor_input, "path": _EDITED_FILE},
            },
            {"type": "text_editor_code_execution_tool_result", "tool_use_id": "srvtoolu_edit", "content": editor_result},
            _CODE_EXECUTION_ANSWER,
        )
    )

    response: Final = litellm.responses(
        model=_MODEL, input="Edit the file.", tools=[_CODE_INTERPRETER], stream=stream, api_key="mock_api_key"
    )

    call: Final = (tuple(response)[-1].response.output if stream else response.output)[0]
    assert (call.type, call.id, call.code) == ("code_interpreter_call", "srvtoolu_edit", code)
    assert [output.logs for output in call.outputs or ()] == ([logs] if logs else [])


def test_streamed_responses_code_interpreter_emit_the_code_interpreter_call_the_response_completes_with(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(True, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input="Use code to compute 2**100.",
            tools=[_CODE_INTERPRETER],
            stream=True,
            api_key="mock_api_key",
        )
    )

    completed_call: Final = ResponseCodeInterpreterToolCall.model_validate_json(
        events[-1].response.output[0].model_dump_json()
    )
    call_events: Final = [
        json.loads(event.model_dump_json()) for event in events if getattr(event, "output_index", None) == 0
    ]
    assert [event["type"] for event in call_events] == [
        "response.output_item.added",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call_code.delta",
        "response.code_interpreter_call_code.done",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call.completed",
        "response.output_item.done",
    ]
    progress_events: Final = [_OPENAI_STREAM_EVENT.validate_python(event) for event in call_events[1:-1]]
    assert {event.item_id for event in progress_events} == {completed_call.id}
    assert ResponseCodeInterpreterToolCall.model_validate(call_events[0]["item"]).status == "in_progress"
    assert ResponseCodeInterpreterToolCall.model_validate(call_events[-1]["item"]) == completed_call
    assert completed_call.code == _CODE_EXECUTION_USE["input"]["command"]
    assert call_events[3]["code"] == completed_call.code
    assert "function_call" not in {getattr(getattr(event, "item", None), "type", None) for event in events}
    assert {
        ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
        ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
    }.isdisjoint(event.type for event in events)


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_code_execution_with_no_result_yet_is_an_incomplete_code_interpreter_call(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(stream, _CODE_EXECUTION_USE))

    response: Final = litellm.responses(
        model=_MODEL,
        input="Use code to compute 2**100.",
        tools=[_CODE_INTERPRETER],
        stream=stream,
        api_key="mock_api_key",
    )

    output: Final = tuple(response)[-1].response.output if stream else response.output
    assert [(item.type, item.status, item.code) for item in output] == [
        ("code_interpreter_call", "incomplete", _CODE_EXECUTION_USE["input"]["command"])
    ]


_CALLED_DIRECTLY: Final = {"caller": {"type": "direct"}}
_LOOKUP_USE: Final = {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {"query": "weather"}}
_CLAUDE_CODE_EXECUTION_TOOL: Final = {"type": CLAUDE_CODE_EXECUTION_TOOL_TYPE, "name": "code_execution"}
_ANSWERS_AFTER_CLAUDE_TURN: Final = (
    {"role": "tool", "tool_call_id": "toolu_lookup", "content": "sunny"},
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,c2hvdA=="}}]},
    {"role": "user", "content": "What did you find?"},
)


_CLAUDE_TURN_CONTENT: Final = (
    _CODE_EXECUTION_USE,
    _CODE_EXECUTION_RESULT,
    {**_CTRL_CLICK_MEMBER_CALL, **_CALLED_DIRECTLY},
    {**_LOOKUP_USE, **_CALLED_DIRECTLY},
)


def _stored_claude_turn(
    respx_mock: respx.MockRouter,
    tools: Sequence[Mapping[str, object]],
    content: Sequence[Mapping[str, object]] = _CLAUDE_TURN_CONTENT,
) -> Mapping[str, object]:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(False, *content))
    reply: Final = litellm.completion(
        model=_MODEL, messages=[{"role": "user", "content": "Click the search box."}], api_key="mock_api_key"
    )
    return {
        "request_id": "chatcmpl-search-turn",
        "call_type": "aresponses",
        "session_id": "session-search",
        "proxy_server_request": {"model": _MODEL, "input": "Click the search box.", "tools": list(tools)},
        "response": cast(ModelResponse, reply).model_dump(),
    }


def _as_sent(messages: object) -> str:
    return json.dumps(
        [message.model_dump() if isinstance(message, Message) else message for message in cast(list[object], messages)]
    )


@pytest.mark.asyncio
@_HOSTED_TOOL_ROUTES
async def test_previous_response_id_sends_claude_computer_calls_only_to_claude_with_its_computer_tool(
    respx_mock: respx.MockRouter,
    model: str,
    custom_llm_provider: str,
    computer_use: bool,
    code_interpreter: bool,
    replays_click: bool,
    replays_code: bool,
) -> None:
    claude_turn: Final = _stored_claude_turn(respx_mock, [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER, _LOOKUP_TOOL])

    request: Final = await _follow_up_request_after(
        claude_turn,
        model,
        custom_llm_provider,
        tools=_claude_hosted_tools(computer_use, code_interpreter),
        messages=_ANSWERS_AFTER_CLAUDE_TURN,
    )

    called, _ = _history_tool_ids(cast(Sequence[object], request["messages"]))
    assert called == (["toolu_click", "toolu_lookup"] if replays_click else ["toolu_lookup"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [("gemini-3.8-flash", "gemini"), ("mistral/mistral-large-latest", "mistral")],
)
async def test_previous_response_id_keeps_claude_only_caller_off_other_models(
    respx_mock: respx.MockRouter, model: str, custom_llm_provider: str
) -> None:
    claude_turn: Final = _stored_claude_turn(respx_mock, [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER, _LOOKUP_TOOL])

    request: Final = await _follow_up_request_after(
        claude_turn, model, custom_llm_provider, tools=(), messages=_ANSWERS_AFTER_CLAUDE_TURN
    )

    assert "toolu_lookup" in _as_sent(request["messages"])
    assert "caller" not in _as_sent(request["messages"])


@pytest.mark.asyncio
async def test_previous_response_id_keeps_a_call_to_a_client_function_named_computer_for_other_models(
    respx_mock: respx.MockRouter,
) -> None:
    computer_function: Final = {
        "type": "function",
        "name": "computer",
        "parameters": {"type": "object", "properties": {"action": {"type": "string"}}},
    }
    function_call: Final = {"type": "tool_use", "id": "toolu_fn", "name": "computer", "input": {"action": "screenshot"}}
    claude_turn: Final = _stored_claude_turn(respx_mock, [computer_function], [function_call])

    request: Final = await _follow_up_request_after(
        claude_turn,
        "mistral/mistral-large-latest",
        "mistral",
        tools=(),
        messages=({"role": "tool", "tool_call_id": "toolu_fn", "content": "done"},),
    )

    called, _ = _history_tool_ids(cast(Sequence[object], request["messages"]))
    assert called == ["toolu_fn"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "container"),
    [
        ((_CODE_INTERPRETER,), _CODE_EXECUTION_CONTAINER["id"]),
        ((_CLAUDE_CODE_EXECUTION_TOOL,), None),
        (({"type": "code_execution_20250825", "name": "code_execution"},), None),
        ((_LOOKUP_TOOL,), None),
    ],
    ids=["code_interpreter", "claude_code_execution", "older_claude_code_execution", "no_code_execution"],
)
async def test_previous_response_id_back_to_claude_runs_code_in_the_stored_container_only_for_code_interpreter(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    tools: Sequence[Mapping[str, object]],
    container: str | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    claude_turn: Final = _stored_claude_turn(
        respx_mock, [_CODE_INTERPRETER], (_CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(False, _CODE_EXECUTION_ANSWER)
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([claude_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input="Now print the file you wrote.",
            tools=[dict(tool) for tool in tools],
            api_key="mock_api_key",
        )

    assert json.loads(route.calls.last.request.content).get("container") == container


@pytest.mark.asyncio
async def test_previous_response_id_back_to_claude_keeps_a_reply_that_only_ran_code_and_a_computer_action(
    respx_mock: respx.MockRouter,
) -> None:
    claude_turn: Final = _stored_claude_turn(
        respx_mock,
        [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER],
        (_CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CTRL_CLICK_MEMBER_CALL),
    )
    request: Final = await _follow_up_request_after(
        claude_turn,
        _MODEL,
        "anthropic",
        tools=(_CLAUDE_CODE_EXECUTION_TOOL,),
        messages=_ANSWERS_AFTER_CLAUDE_TURN[1:],
        reuses_claude_container=True,
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(False, _LOOKUP_USE))

    litellm.completion(
        model=_MODEL,
        messages=cast(list[AllMessageValues], request["messages"]),
        tools=[_CLAUDE_CODE_EXECUTION_TOOL],
        container=request["container"],
        api_key="mock_api_key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["container"] == _CODE_EXECUTION_CONTAINER["id"]
    assert [block["type"] for block in sent["messages"][1]["content"]] == [
        "server_tool_use",
        "bash_code_execution_tool_result",
    ]


_SCREENSHOT_MEMBER_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_shot",
    "name": "screenshot",
    "toolset_name": "computer",
    "input": {},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools", [(_CODE_INTERPRETER,), (_CODE_INTERPRETER, _LOOKUP_TOOL)], ids=["code_interpreter", "with_a_function"]
)
async def test_previous_response_id_back_to_claude_without_computer_use_sends_the_screenshot_as_a_user_image(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tools: Sequence[Mapping[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    claude_turn: Final = _stored_claude_turn(
        respx_mock,
        [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER],
        (_CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _SCREENSHOT_MEMBER_CALL),
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(False, _CODE_EXECUTION_ANSWER)
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([claude_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input=[
                {
                    "type": "computer_call_output",
                    "call_id": "toolu_shot",
                    "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
                },
                {"role": "user", "content": "Now click the search bar."},
            ],
            tools=[dict(tool) for tool in tools],
            api_key="mock_api_key",
        )

    sent: Final = json.loads(route.calls.last.request.content)["messages"]
    assert "toolu_shot" not in json.dumps(sent)
    assert [block["type"] for block in sent[-1]["content"]] == ["image", "text"]


@pytest.mark.asyncio
async def test_previous_response_id_after_a_toolset_turn_sends_its_click_as_a_native_computer_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    toolset_turn: Final = _stored_claude_turn(respx_mock, [_COMPUTER_USE_PREVIEW], (_CTRL_CLICK_MEMBER_CALL,))
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "Done."})
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([toolset_turn])):
        await litellm.aresponses(
            model=f"anthropic/{_NATIVE_COMPUTER_MODEL}",
            previous_response_id="chatcmpl-search-turn",
            input=[
                {
                    "type": "computer_call_output",
                    "call_id": "toolu_click",
                    "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
                }
            ],
            tools=[_COMPUTER_USE_PREVIEW],
            api_key="mock_api_key",
        )

    sent: Final = json.loads(route.calls.last.request.content)["messages"]
    assert sent[1]["content"] == [_NATIVE_CTRL_CLICK_CALL]
    assert (sent[2]["content"][0]["tool_use_id"], "toolset_name" in sent[2]["content"][0]) == ("toolu_click", False)


@pytest.mark.asyncio
async def test_previous_response_id_after_a_native_computer_turn_sends_its_click_as_a_toolset_member_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    native_turn: Final = _stored_claude_turn(respx_mock, [_COMPUTER_USE_PREVIEW], (_NATIVE_CTRL_CLICK_CALL,))
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "Done."})
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([native_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input=[
                {
                    "type": "computer_call_output",
                    "call_id": "toolu_click",
                    "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
                }
            ],
            tools=[_COMPUTER_USE_PREVIEW],
            api_key="mock_api_key",
        )

    sent: Final = json.loads(route.calls.last.request.content)["messages"]
    assert sent[1]["content"] == [_CTRL_CLICK_MEMBER_CALL]
    assert (sent[2]["content"][0]["tool_use_id"], sent[2]["content"][0].get("toolset_name")) == (
        "toolu_click",
        "computer",
    )


@pytest.mark.asyncio
async def test_previous_response_id_after_a_reply_that_got_a_late_code_result_sends_that_result_back_to_claude(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tools: Final = [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER]
    waiting_turn: Final = _stored_claude_turn(respx_mock, tools, (_CODE_EXECUTION_USE, _SCREENSHOT_MEMBER_CALL))
    late_turn: Final = {
        **_stored_claude_turn(respx_mock, tools, (_CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)),
        "request_id": "chatcmpl-late-result-turn",
        "proxy_server_request": {
            "model": _MODEL,
            "input": [
                {
                    "type": "computer_call_output",
                    "call_id": "toolu_shot",
                    "output": {"type": "computer_screenshot", "image_url": _WHITE_PIXEL_DATA_URL},
                }
            ],
            "tools": tools,
        },
    }
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(False, _CODE_EXECUTION_ANSWER)
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([waiting_turn, late_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-late-result-turn",
            input=[{"role": "user", "content": "What did the Python step print?"}],
            tools=tools,
            api_key="mock_api_key",
        )

    sent: Final = json.loads(route.calls.last.request.content)["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert sorted(block["type"] for block in sent[1]["content"]) == ["server_tool_use", "tool_use"]
    assert [block["type"] for block in sent[3]["content"]] == ["bash_code_execution_tool_result", "text"]
    assert sent[3]["content"][0]["tool_use_id"] == _CODE_EXECUTION_USE["id"]


_OPENAI_SDK_BASE_URL: Final = "http://openai-sdk.test/v1"
_CODE_EXECUTION_PREAMBLE: Final = {"type": "text", "text": "I will compute it with Python. "}
_CLICK_NARRATION: Final = {"type": "text", "text": "Clicking the search box."}


def _code_interpreter_timeline_entry(event: BaseModel) -> str | None:
    match json.loads(event.model_dump_json()):
        case {"type": "response.output_text.delta", "delta": str() as delta}:
            return delta
        case {"type": "response.output_item.added" | "response.output_item.done" as kind, "item": {"type": item_type}}:
            return f"{kind} {item_type}"
        case {"type": str() as kind} if kind.startswith("response.code_interpreter_call"):
            return kind
        case _:
            return None


def test_streamed_code_interpreter_call_runs_between_the_messages_written_around_it(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(
            True, _CODE_EXECUTION_PREAMBLE, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER
        )
    )

    events: Final = tuple(
        litellm.responses(
            model=_MODEL,
            input="Use code to compute 2**100.",
            tools=[_CODE_INTERPRETER],
            stream=True,
            api_key="mock_api_key",
        )
    )

    assert [entry for entry in map(_code_interpreter_timeline_entry, events) if entry is not None] == [
        "response.output_item.added message",
        _CODE_EXECUTION_PREAMBLE["text"],
        "response.output_item.done message",
        "response.output_item.added code_interpreter_call",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call_code.delta",
        "response.code_interpreter_call_code.done",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call.completed",
        "response.output_item.added message",
        _CODE_EXECUTION_ANSWER["text"],
        "response.output_item.done code_interpreter_call",
        "response.output_item.done message",
    ]
    assert [item.type for item in events[-1].response.output] == ["message", "code_interpreter_call", "message"]


_EARLIER_STEP_LATE_RESULT: Final = {**_CODE_EXECUTION_RESULT, "tool_use_id": "srvtoolu_earlier"}


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_a_code_result_claude_returns_a_response_late_comes_back_as_a_completed_code_interpreter_call(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_turn(stream, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)
    )

    response: Final = litellm.responses(
        model=_MODEL, input="Go on.", tools=[_CODE_INTERPRETER], stream=stream, api_key="mock_api_key"
    )

    output: Final = tuple(response)[-1].response.output if stream else response.output
    late_calls: Final = [item for item in output if item.type == "code_interpreter_call"]
    assert [(call.id, call.status) for call in late_calls] == [(_CODE_EXECUTION_USE["id"], "completed")]
    assert _CODE_EXECUTION_RESULT["content"]["stdout"] in late_calls[0].outputs[0].logs


def _kinds_and_step_ids(output: Sequence[BaseModel]) -> list[tuple[str, str | None]]:
    return [(item.type, item.id if item.type == "code_interpreter_call" else None) for item in output]


def test_a_late_code_result_lands_at_the_same_output_position_streamed_or_not(respx_mock: respx.MockRouter) -> None:
    content: Final = (_EARLIER_STEP_LATE_RESULT, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER)
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[_anthropic_turn(False, *content), _anthropic_turn(True, *content)]
    )

    non_streamed: Final = litellm.responses(
        model=_MODEL, input="Go on.", tools=[_CODE_INTERPRETER], api_key="mock_api_key"
    )
    streamed: Final = tuple(
        litellm.responses(model=_MODEL, input="Go on.", tools=[_CODE_INTERPRETER], stream=True, api_key="mock_api_key")
    )[-1].response

    assert "srvtoolu_earlier" in {step_id for _, step_id in _kinds_and_step_ids(non_streamed.output)}
    assert _kinds_and_step_ids(streamed.output) == _kinds_and_step_ids(non_streamed.output)


def test_a_client_resending_every_output_item_sends_claude_its_own_code_step_blocks(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(_CODE_EXECUTION_USE, _SCREENSHOT_MEMBER_CALL),
            _anthropic_message(_CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
            _anthropic_message({"type": "text", "text": "It printed 2**100."}),
        ]
    )
    tools: Final = [_COMPUTER_USE_PREVIEW, _CODE_INTERPRETER]
    asked: Final = {"role": "user", "content": "Compute 2**100 and take a screenshot at the same time."}

    first: Final = litellm.responses(model=_MODEL, input=[asked], tools=tools, api_key="mock_api_key")
    screenshot_call_id: Final = next(item.call_id for item in first.output if item.type == "computer_call")
    turn_2_input: Final = [
        asked,
        *(item.model_dump(exclude_none=True) for item in first.output),
        {
            "type": "computer_call_output",
            "call_id": screenshot_call_id,
            "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,c2NyZWVuc2hvdA=="},
        },
    ]
    second: Final = litellm.responses(model=_MODEL, input=turn_2_input, tools=tools, api_key="mock_api_key")
    litellm.responses(
        model=_MODEL,
        input=[
            *turn_2_input,
            *(item.model_dump(exclude_none=True) for item in second.output),
            {"role": "user", "content": "What did the Python step print?"},
        ],
        tools=tools,
        api_key="mock_api_key",
    )

    turn_2_sent: Final = json.loads(route.calls[1].request.content)["messages"]
    turn_3_sent: Final = json.loads(route.calls[2].request.content)["messages"]
    assert turn_2_sent[1]["content"][0] == _CODE_EXECUTION_USE
    assert turn_3_sent[1] == turn_2_sent[1]
    assert turn_3_sent[3]["content"][0] == _CODE_EXECUTION_RESULT


def test_a_resent_claude_code_step_reaches_claude_with_its_stdout_and_stderr_apart(
    respx_mock: respx.MockRouter,
) -> None:
    failed_result: Final = {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": "srvtoolu_run",
        "content": {
            "type": "bash_code_execution_result",
            "stdout": "partial\n",
            "stderr": "ZeroDivisionError: division by zero\n",
            "return_code": 1,
            "content": [],
        },
    }
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(_CODE_EXECUTION_USE, failed_result, {"type": "text", "text": "It failed."}),
            _anthropic_message({"type": "text", "text": "It divided by zero."}),
        ]
    )
    asked: Final = {"role": "user", "content": "Run the script."}

    first: Final = litellm.responses(model=_MODEL, input=[asked], tools=[_CODE_INTERPRETER], api_key="mock_api_key")
    litellm.responses(
        model=_MODEL,
        input=[
            asked,
            *(item.model_dump(exclude_none=True) for item in first.output),
            {"role": "user", "content": "Why did it fail?"},
        ],
        tools=[_CODE_INTERPRETER],
        api_key="mock_api_key",
    )

    sent_messages: Final = json.loads(route.calls[1].request.content)["messages"]
    sent_blocks: Final = tuple(
        chain.from_iterable(message["content"] for message in sent_messages if isinstance(message["content"], list))
    )
    assert [
        (block["content"]["stdout"], block["content"]["stderr"])
        for block in sent_blocks
        if block["type"] == "bash_code_execution_tool_result"
    ] == [("partial\n", "ZeroDivisionError: division by zero\n")]


def test_a_code_interpreter_call_claude_never_ran_reaches_it_as_text(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "It printed 3."})
    )

    litellm.responses(
        model=_MODEL,
        tools=[_CODE_INTERPRETER],
        api_key="mock_api_key",
        input=[
            {"role": "user", "content": "Add 1 and 2."},
            {
                "type": "code_interpreter_call",
                "id": "ci_openai_step",
                "code": "print(1 + 2)",
                "container_id": "cntr_openai",
                "outputs": [{"type": "logs", "logs": "3\n"}],
                "status": "completed",
            },
            {"role": "user", "content": "What did it print?"},
        ],
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert "container" not in sent
    assert [block["type"] for block in sent["messages"][1]["content"]] == ["text"]
    assert "print(1 + 2)" in sent["messages"][1]["content"][0]["text"]


class _SnapshotKeepingResponseStreamState(ResponseStreamState[None]):
    snapshot: ParsedResponse[object] | None = None

    def accumulate_event(self, event: ResponseStreamEvent) -> ParsedResponse[object]:
        self.snapshot = super().accumulate_event(event)
        return self.snapshot


def _sse_body(events: Sequence[BaseModel]) -> bytes:
    return b"".join(f"data: {event.model_dump_json()}\n\n".encode() for event in events)


def _message_texts(items: Sequence[BaseModel]) -> list[list[str]]:
    return [[part.text for part in item.content] for item in items if isinstance(item, ResponseOutputMessage)]


@pytest.mark.parametrize(
    ("tools", "content"),
    [
        pytest.param(
            [_CODE_INTERPRETER],
            (_CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
            id="code_first",
        ),
        pytest.param(
            [_CODE_INTERPRETER],
            (_CODE_EXECUTION_PREAMBLE, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
            id="text_before_code",
        ),
        pytest.param([_CODE_INTERPRETER], (_CODE_EXECUTION_USE,), id="code_without_result"),
        pytest.param([_CODE_INTERPRETER], (_CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER), id="late_code_result"),
        pytest.param(
            [_CODE_INTERPRETER],
            (_EARLIER_STEP_LATE_RESULT, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
            id="late_code_result_then_code",
        ),
        pytest.param([_COMPUTER_USE_PREVIEW], (_CTRL_CLICK_MEMBER_CALL, _CLICK_NARRATION), id="computer_call_first"),
        pytest.param([_COMPUTER_USE_PREVIEW], (_CLICK_NARRATION, _CTRL_CLICK_MEMBER_CALL), id="text_first"),
    ],
)
def test_openai_sdk_accumulates_a_streamed_hosted_tool_turn_into_its_completed_response(
    respx_mock: respx.MockRouter, tools: list[Mapping[str, object]], content: tuple[Mapping[str, object], ...]
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(True, *content))
    bridged: Final = tuple(
        litellm.responses(model=_MODEL, input="Go.", tools=tools, stream=True, api_key="mock_api_key")
    )
    respx_mock.post(f"{_OPENAI_SDK_BASE_URL}/responses").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_body(bridged))
    )

    events: Final = tuple(
        openai.OpenAI(api_key="mock_api_key", base_url=_OPENAI_SDK_BASE_URL, max_retries=0).responses.create(
            model=_MODEL, input="Go.", stream=True
        )
    )
    state: Final = _SnapshotKeepingResponseStreamState(input_tools=omit, text_format=omit)
    sdk_events: Final = tuple(chain.from_iterable(state.handle_event(event) for event in events))

    completed: Final = events[-1]
    assert isinstance(completed, ResponseCompletedEvent) and state.snapshot is not None
    assert sdk_events[-1].type == completed.type
    added_indexes: Final = [event.output_index for event in events if isinstance(event, ResponseOutputItemAddedEvent)]
    assert added_indexes == list(range(len(completed.response.output)))
    items_added_so_far: Final = accumulate(isinstance(event, ResponseOutputItemAddedEvent) for event in events)
    assert all(getattr(event, "output_index", -1) < added for event, added in zip(events, items_added_so_far))
    done_items: Final = {
        event.output_index: event.item for event in events if isinstance(event, ResponseOutputItemDoneEvent)
    }
    accumulated: Final = [done_items.get(index, item) for index, item in enumerate(state.snapshot.output)]
    assert [item.to_dict(exclude_none=True) for item in accumulated] == [
        item.to_dict(exclude_none=True) for item in completed.response.output
    ]
    assert _message_texts(state.snapshot.output) == _message_texts(completed.response.output)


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
    assert [
        getattr(event.item, "status", None)
        for event in events
        if isinstance(event, OutputItemDoneEvent) and getattr(event.item, "type", None) == "message"
    ] == [expected_status]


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


_SECOND_CODE_EXECUTION_USE: Final = {**_CODE_EXECUTION_USE, "id": "srvtoolu_run_again"}
_SECOND_CODE_EXECUTION_RESULT: Final = {**_CODE_EXECUTION_RESULT, "tool_use_id": "srvtoolu_run_again"}


def _thinking(signature: str) -> dict[str, str]:
    return {"type": "thinking", "thinking": f"thought {signature}", "signature": signature}


@pytest.mark.parametrize(
    "written",
    [
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Let me run it."},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
        (_thinking("sig-1"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _thinking("sig-2"), _CODE_EXECUTION_ANSWER),
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Running it. "},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            {"type": "text", "text": "It ran."},
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
        (_thinking("sig-1"), _thinking("sig-2"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
        (
            _thinking("sig-1"),
            _thinking("sig-2"),
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _thinking("sig-3"),
            _CODE_EXECUTION_ANSWER,
        ),
        (_CODE_EXECUTION_PREAMBLE, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
        (_CODE_EXECUTION_PREAMBLE, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT),
    ],
    ids=[
        "text_before_the_step",
        "step_between_thinking",
        "text_on_both_sides_of_the_step",
        "two_blocks_before_the_step",
        "two_blocks_before_the_step_and_one_after",
        "no_thinking_text_on_both_sides_of_the_step",
        "no_thinking_text_before_the_step",
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_a_resent_reply_that_runs_code_reaches_claude_in_the_order_it_was_written(
    respx_mock: respx.MockRouter, written: tuple[Mapping[str, object], ...], stream: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[_anthropic_turn(stream, *written), _anthropic_message({"type": "text", "text": "Done."})]
    )
    asked: Final = {"role": "user", "content": "Compute 2**100 and check it."}
    request: Final = {
        "model": _MODEL,
        "tools": [_CODE_INTERPRETER],
        "reasoning": {"effort": "high"},
        "include": ["reasoning.encrypted_content"],
        "api_key": "mock_api_key",
    }

    first: Final = litellm.responses(input=[asked], stream=stream, **request)
    first_output: Final = list(first)[-1].response.output if stream else first.output
    litellm.responses(
        input=[
            asked,
            *(item.model_dump(exclude_none=True) for item in first_output),
            {"role": "user", "content": "Is that right?"},
        ],
        **request,
    )

    resent: Final = json.loads(route.calls[1].request.content)["messages"][1]["content"]
    assert [(block["type"], block.get("signature"), block.get("text")) for block in resent] == [
        (block["type"], block.get("signature"), block.get("text")) for block in written
    ]


@pytest.mark.parametrize(
    "written",
    [
        (_thinking("sig-1"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _thinking("sig-2"), _CODE_EXECUTION_ANSWER),
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Running it. "},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            {"type": "text", "text": "It ran."},
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Running it. "},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _CODE_EXECUTION_ANSWER,
        ),
        (_thinking("sig-1"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
        (
            _thinking("sig-1"),
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _SECOND_CODE_EXECUTION_USE,
            _SECOND_CODE_EXECUTION_RESULT,
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
        (
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _SECOND_CODE_EXECUTION_USE,
            _SECOND_CODE_EXECUTION_RESULT,
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
    ],
    ids=[
        "step_between_thinking",
        "text_on_both_sides_of_the_step",
        "no_thinking_after_the_step",
        "step_then_answer",
        "two_steps_in_a_row_between_thinking",
        "two_steps_in_a_row_then_thinking",
    ],
)
def test_a_streamed_claude_reply_that_thinks_and_runs_code_streams_the_items_it_completes_with(
    respx_mock: respx.MockRouter, written: tuple[Mapping[str, object], ...]
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(True, *written))

    events: Final = list(
        litellm.responses(
            model=_MODEL,
            input="Compute 2**100 and check it.",
            tools=[_CODE_INTERPRETER],
            reasoning={"effort": "high"},
            include=["reasoning.encrypted_content"],
            stream=True,
            api_key="mock_api_key",
        )
    )

    streamed: Final = sorted(
        (event for event in events if event.type == "response.output_item.done"), key=lambda event: event.output_index
    )
    assert [(event.item.type, event.item.id) for event in streamed] == [
        (item.type, item.id) for item in events[-1].response.output
    ], "a client that keeps the streamed items holds the same items as the completed response"


def test_a_claude_reply_cut_off_after_a_code_step_marks_only_its_last_message_incomplete(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_cut",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [
                    _thinking("sig-1"),
                    {"type": "text", "text": "Running it. "},
                    _CODE_EXECUTION_USE,
                    _CODE_EXECUTION_RESULT,
                    {"type": "text", "text": "It printed 2**100 and"},
                ],
                "container": _CODE_EXECUTION_CONTAINER,
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 30},
            },
        )
    )

    response: Final = litellm.responses(
        model=_MODEL,
        input="Compute 2**100 and check it.",
        tools=[_CODE_INTERPRETER],
        reasoning={"effort": "high"},
        api_key="mock_api_key",
    )

    assert [(item.type, getattr(item, "status", None)) for item in response.output if item.type != "reasoning"] == [
        ("message", "completed"),
        ("code_interpreter_call", "completed"),
        ("message", "incomplete"),
    ], "only the text the cut stopped is incomplete"


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
def test_a_resent_claude_reply_cut_off_while_thinking_after_a_code_step_keeps_every_thinking_block(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    written: Final = (
        _thinking("sig-1"),
        {"type": "text", "text": "Running it. "},
        _CODE_EXECUTION_USE,
        _CODE_EXECUTION_RESULT,
        _thinking("sig-2"),
        _thinking("sig-3"),
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_turn(stream, *written, stop_reason="max_tokens"),
            _anthropic_message({"type": "text", "text": "Done."}),
        ]
    )
    asked: Final = {"role": "user", "content": "Compute 2**100 and check it."}
    request: Final = {
        "model": _MODEL,
        "tools": [_CODE_INTERPRETER],
        "reasoning": {"effort": "high"},
        "include": ["reasoning.encrypted_content"],
        "api_key": "mock_api_key",
    }

    first: Final = litellm.responses(input=[asked], stream=stream, **request)
    first_output: Final = list(first)[-1].response.output if stream else first.output
    litellm.responses(
        input=[
            asked,
            *(item.model_dump(exclude_none=True) for item in first_output),
            {"role": "user", "content": "Go on."},
        ],
        **request,
    )

    resent: Final = json.loads(route.calls[1].request.content)["messages"][1]["content"]
    assert [(block["type"], block.get("signature")) for block in resent] == [
        (block["type"], block.get("signature")) for block in written
    ]


def _stored_streamed_claude_turn(
    respx_mock: respx.MockRouter, tools: Sequence[Mapping[str, object]], content: Sequence[Mapping[str, object]]
) -> Mapping[str, object]:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_turn(True, *content))
    chunks: Final = list(
        cast(
            "litellm.CustomStreamWrapper",
            litellm.completion(
                model=_MODEL,
                messages=[{"role": "user", "content": "Click the search box."}],
                stream=True,
                api_key="mock_api_key",
            ),
        )
    )
    return {
        "request_id": "chatcmpl-search-turn",
        "call_type": "aresponses",
        "session_id": "session-search",
        "proxy_server_request": {"model": _MODEL, "input": "Click the search box.", "tools": list(tools)},
        "response": cast(ModelResponse, litellm.stream_chunk_builder(chunks)).model_dump(),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("first_turn_streamed", [False, True], ids=["stored_reply", "stored_streamed_reply"])
@pytest.mark.parametrize(
    "written",
    [
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Let me run it."},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _thinking("sig-2"),
            _CODE_EXECUTION_ANSWER,
        ),
        (_thinking("sig-1"), _thinking("sig-2"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
        (_CODE_EXECUTION_PREAMBLE, _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
        (_CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
    ],
    ids=[
        "thinking_around_the_step",
        "two_blocks_before_the_step",
        "no_thinking_text_on_both_sides_of_the_step",
        "no_thinking_step_first",
    ],
)
async def test_a_previous_response_id_turn_after_a_reply_that_runs_code_reaches_claude_in_written_order(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    first_turn_streamed: bool,
    written: tuple[Mapping[str, object], ...],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored_turn: Final = (
        _stored_streamed_claude_turn(respx_mock, [_CODE_INTERPRETER], written)
        if first_turn_streamed
        else _stored_claude_turn(respx_mock, [_CODE_INTERPRETER], written)
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "Yes."})
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input=[{"role": "user", "content": "Is that right?"}],
            tools=[_CODE_INTERPRETER],
            reasoning={"effort": "high"},
            api_key="mock_api_key",
        )

    resent: Final = json.loads(route.calls.last.request.content)["messages"][1]["content"]
    assert [(block["type"], block.get("signature"), block.get("text")) for block in resent] == [
        (block["type"], block.get("signature"), block.get("text")) for block in written
    ]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_resent_reply_whose_thinking_was_signed_without_its_code_steps_is_sent_again_without_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    written: Final = (
        _thinking("sig-1"),
        {"type": "text", "text": "Let me run it."},
        _CODE_EXECUTION_USE,
        _CODE_EXECUTION_RESULT,
        _thinking("sig-2"),
        _CODE_EXECUTION_ANSWER,
    )
    signature_rejection: Final = httpx.Response(
        400,
        json={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "messages.1.content.4: Invalid `signature` in `thinking` block",
            },
        },
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[
            _anthropic_message(*written),
            signature_rejection,
            _anthropic_message({"type": "text", "text": "Yes."}),
        ]
    )
    asked: Final = {"role": "user", "content": "Compute 2**100 and check it."}
    request: Final = {
        "model": _MODEL,
        "tools": [_CODE_INTERPRETER],
        "reasoning": {"effort": "high"},
        "include": ["reasoning.encrypted_content"],
        "api_key": "mock_api_key",
    }

    first: Final = litellm.responses(input=[asked], **request)
    resent_input: Final = [
        asked,
        *(item.model_dump(exclude_none=True) for item in first.output),
        {"role": "user", "content": "Is that right?"},
    ]
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(litellm, "callbacks", [failure_log])
    second: Final = (
        asyncio.run(litellm.aresponses(input=resent_input, **request))
        if is_async
        else litellm.responses(input=resent_input, **request)
    )

    resent: Final = [json.loads(call.request.content)["messages"] for call in route.calls[1:]]
    assert [_server_tool_use_count(messages) for messages in resent] == [1, 0]
    assert second.output[-1].content[0].text == "Yes."
    assert failure_log.failures == (), "the rejected first attempt is not the request's outcome"


class _FailureLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[str, ...] = ()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures = (*self.failures, str(kwargs.get("exception")))

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures = (*self.failures, str(kwargs.get("exception")))


@pytest.mark.asyncio
async def test_a_previous_response_id_turn_whose_resend_would_match_it_answers_a_thinking_signature_400_after_one_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored_turn: Final = _stored_claude_turn(
        respx_mock,
        [_CODE_INTERPRETER],
        (
            _thinking("sig-1"),
            {"type": "text", "text": "Running it. "},
            _CODE_EXECUTION_USE,
            _CODE_EXECUTION_RESULT,
            _thinking("sig-2"),
        ),
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "messages.1.content.4: Invalid `signature` in `thinking` block",
                },
            },
        )
    )
    calls_before: Final = route.call_count
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(litellm, "callbacks", [failure_log])

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        with pytest.raises(litellm.BadRequestError):
            await litellm.aresponses(
                model=_MODEL,
                previous_response_id="chatcmpl-search-turn",
                input=[{"role": "user", "content": "Finish in two sentences."}],
                tools=[_CODE_INTERPRETER],
                reasoning={"effort": "high"},
                api_key="mock_api_key",
            )

    sent: Final = [json.loads(call.request.content)["messages"] for call in route.calls[calls_before:]]
    assert [_server_tool_use_count(messages) for messages in sent] == [1], "an identical resend cannot change the 400"
    assert len(failure_log.failures) == 1


@pytest.mark.asyncio
async def test_a_previous_response_id_turn_that_replays_a_claude_code_step_reads_its_stored_turns_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    code_turn: Final = _stored_claude_turn(
        respx_mock,
        [_CODE_INTERPRETER],
        (_thinking("sig-1"), _CODE_EXECUTION_USE, _CODE_EXECUTION_RESULT, _CODE_EXECUTION_ANSWER),
    )
    plain_turn: Final = _stored_claude_turn(
        respx_mock, [_CODE_INTERPRETER], (_thinking("sig-1"), {"type": "text", "text": "2**100 is large."})
    )
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_message({"type": "text", "text": "Yes."}))

    async def spend_log_reads(stored_turn: Mapping[str, object]) -> int:
        prisma_client: Final = _FakePrismaClient([stored_turn])
        with patch("litellm.proxy.proxy_server.prisma_client", prisma_client):
            await litellm.aresponses(
                model=_MODEL,
                previous_response_id="chatcmpl-search-turn",
                input=[{"role": "user", "content": "Is that right?"}],
                tools=[_CODE_INTERPRETER],
                reasoning={"effort": "high"},
                api_key="mock_api_key",
            )
        return prisma_client.db.queries

    assert await spend_log_reads(code_turn) == await spend_log_reads(plain_turn)


@pytest.mark.parametrize("step_listed_first", [False, True], ids=["function_call_first", "code_step_first"])
def test_a_resent_reply_with_a_code_step_and_a_client_tool_call_ends_its_claude_turn_on_the_tool_call(
    respx_mock: respx.MockRouter, step_listed_first: bool
) -> None:
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=_anthropic_message({"type": "text", "text": "Sunny, and 2**100 is large."})
    )
    code_step: Final = {
        "type": "code_interpreter_call",
        "id": "srvtoolu_run",
        "code": "python3 -c 'print(2**100)'",
        "container_id": "cntr_run",
        "status": "completed",
        "outputs": [{"type": "logs", "logs": "1267650600228229401496703205376\n"}],
    }
    function_call: Final = {
        "type": "function_call",
        "call_id": "toolu_weather",
        "name": "get_weather",
        "arguments": '{"city": "Tokyo"}',
    }

    litellm.responses(
        model=_MODEL,
        input=[
            {"role": "user", "content": "Compute 2**100 and check the weather in Tokyo."},
            *((code_step, function_call) if step_listed_first else (function_call, code_step)),
            {"type": "function_call_output", "call_id": "toolu_weather", "output": "sunny"},
        ],
        tools=[
            _CODE_INTERPRETER,
            {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        ],
        api_key="mock_api_key",
    )

    assistant_turn: Final = json.loads(route.calls.last.request.content)["messages"][1]["content"]
    assert [block["type"] for block in assistant_turn] == [
        "server_tool_use",
        "bash_code_execution_tool_result",
        "tool_use",
    ], "Anthropic needs the client tool call last, with its result in the next user turn"


def test_a_client_field_named_like_the_bridges_own_argument_reaches_claude_without_a_500(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(return_value=_anthropic_message({"type": "text", "text": "Hi."}))

    response: Final = litellm.responses(
        model=_MODEL, input="Say hi.", replays_claude_code_steps=False, api_key="mock_api_key"
    )

    assert response.output[-1].content[0].text == "Hi."


def _server_tool_use_count(messages: Sequence[Mapping[str, object]]) -> int:
    blocks: Final = chain.from_iterable(
        message["content"] if isinstance(message["content"], list) else () for message in messages
    )
    return sum(1 for block in blocks if block.get("type") == "server_tool_use")


@pytest.mark.asyncio
async def test_a_previous_response_id_turn_with_no_code_steps_answers_a_thinking_signature_400_after_one_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored_turn: Final = _stored_claude_turn(
        respx_mock, [_CODE_INTERPRETER], (_thinking("sig-2"), {"type": "text", "text": "2**100 is large."})
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "messages.1.content.0: Invalid `signature` in `thinking` block",
                },
            },
        )
    )
    calls_before: Final = route.call_count
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(litellm, "callbacks", [failure_log])

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        with pytest.raises(litellm.BadRequestError):
            await litellm.aresponses(
                model=_MODEL,
                previous_response_id="chatcmpl-search-turn",
                input=[{"role": "user", "content": "Is that right?"}],
                tools=[_CODE_INTERPRETER],
                reasoning={"effort": "high"},
                api_key="mock_api_key",
            )

    assert route.call_count - calls_before == 1, "a resend with no code step to leave out sends Claude the same request"
    assert len(failure_log.failures) == 1, "a 400 no resend follows is the request's own failure"


@pytest.mark.asyncio
async def test_a_previous_response_id_turn_whose_stored_thinking_was_signed_without_code_steps_is_sent_again_without_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stored_reply: Final = _stored_claude_turn(
        respx_mock, [_CODE_INTERPRETER], (_thinking("sig-2"), {"type": "text", "text": "It printed 2**100."})
    )
    earlier_step: Final = {
        "type": "code_interpreter_call",
        "id": "srvtoolu_run",
        "code": "python3 -c 'print(2**100)'",
        "container_id": "cntr_run",
        "status": "completed",
        "outputs": [{"type": "logs", "logs": "1267650600228229401496703205376\n"}],
    }
    stored_turn: Final = {
        **stored_reply,
        "proxy_server_request": {
            "model": _MODEL,
            "input": [
                {"role": "user", "content": "Compute 2**100."},
                earlier_step,
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
                {"role": "user", "content": "What did it print?"},
            ],
            "tools": [_CODE_INTERPRETER],
        },
    }
    signature_rejection: Final = httpx.Response(
        400,
        json={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "messages.3.content.0: Invalid `signature` in `thinking` block",
            },
        },
    )
    route: Final = respx_mock.post(_ANTHROPIC_MESSAGES_URL).mock(
        side_effect=[signature_rejection, _anthropic_message({"type": "text", "text": "Yes."})]
    )

    with patch("litellm.proxy.proxy_server.prisma_client", _FakePrismaClient([stored_turn])):
        reply: Final = await litellm.aresponses(
            model=_MODEL,
            previous_response_id="chatcmpl-search-turn",
            input=[{"role": "user", "content": "Is that right?"}],
            tools=[_CODE_INTERPRETER],
            reasoning={"effort": "high"},
            api_key="mock_api_key",
        )

    sent: Final = [json.loads(call.request.content)["messages"] for call in route.calls[-2:]]
    assert [_server_tool_use_count(messages) for messages in sent] == [1, 0]
    assert reply.output[-1].content[0].text == "Yes."
