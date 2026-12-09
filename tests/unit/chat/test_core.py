from typing import Final
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
from pydantic import BaseModel

import litellm
from litellm.chat import Chat, MCPToolset, PythonTool
from litellm.chat.stores import InMemoryChatStore, TurnConflict
from litellm.types.utils import ModelResponseStream

from .conftest import ProviderStream


@pytest.mark.asyncio
async def test_python_tool_receives_validated_model_arguments() -> None:
    class City(BaseModel):
        name: str

    def lookup(city: City) -> str:
        return city.name

    tool: Final = PythonTool.from_callable(lookup)
    assert await tool.execute('{"city":{"name":"Boston"}}') == '"Boston"'


@pytest.mark.asyncio
async def test_mcp_session_tool_definitions_and_execution() -> None:
    schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
    session: Final = Mock(
        list_tools=AsyncMock(return_value=ListToolsResult(tools=[Tool(name="lookup", input_schema=schema)])),
        call_tool=AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="Sunny")])),
    )
    (tool,) = await MCPToolset("weather", session).tools()
    assert tool.definition() == {
        "type": "function",
        "function": {"name": "weather__lookup", "description": "", "parameters": schema},
    }
    assert await tool.execute('{"city":"Boston"}') == "Sunny"
    session.call_tool.assert_awaited_once_with("lookup", {"city": "Boston"})


@pytest.mark.asyncio
async def test_model_turn_rejects_discovered_tool_name_collisions() -> None:
    def lookup(city: str) -> str:
        return city

    tool: Final = PythonTool.from_callable(lookup)
    toolset: Final = Mock(tools=AsyncMock(return_value=[tool]))
    chat: Final = Chat(default_model="default", store=InMemoryChatStore(), tools=[tool])
    record: Final = await chat.create_conversation(owner="owner")
    turn: Final = chat.stream_turn(
        owner="owner", conversation_id=record.id, message_id="first", text="Look up Boston", toolsets=[toolset]
    )
    with pytest.raises(ValueError, match="Tool names must be unique"):
        await anext(turn)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_round_text", ["", "Checking the renewal"])
async def test_tool_runs_before_result_then_history_replays_on_model_switch(
    monkeypatch: pytest.MonkeyPatch, tool_round_text: str
) -> None:
    calls: Final[list[str]] = []

    def lookup(account: str) -> str:
        calls.append(account)
        return "Renewal due Friday"

    def chunk(delta: dict[str, object], finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            model="provider-resolved", choices=[{"delta": delta, "finish_reason": finish_reason}]
        )

    completion: Final = AsyncMock(
        side_effect=[
            ProviderStream(
                chunk({"content": tool_round_text}),
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "lookup-1",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"account":',
                                },
                            }
                        ]
                    }
                ),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"example"}'}}]}, "tool_calls"),
            ),
            ProviderStream(chunk({"content": "Follow up Friday"}, "stop")),
            ProviderStream(chunk({"content": "Draft ready"}, "stop")),
        ]
    )
    monkeypatch.setattr(litellm, "acompletion", completion)
    store: Final = InMemoryChatStore()
    chat: Final = Chat(default_model="default", store=store, tools=[PythonTool.from_callable(lookup)])
    record: Final = await chat.create_conversation(owner="owner")
    events: Final = []
    async for event in chat.stream_turn(owner="owner", conversation_id=record.id, message_id="first", text="Find it"):
        if event.type == "tool-input-start":
            assert calls == []
        events.append(event.type)
    assert events == [
        "start",
        "start-step",
        *(["text-start", "text-delta", "text-end"] if tool_round_text else []),
        "tool-input-start",
        "tool-input-available",
        "tool-output-available",
        "finish-step",
        "start-step",
        "text-start",
        "text-delta",
        "text-end",
        "finish-step",
        "finish",
    ]
    assert calls == ["example"]
    followup: Final = [
        event
        async for event in chat.stream_turn(
            owner="owner", conversation_id=record.id, message_id="second", text="Draft it", model="override"
        )
    ]
    assert followup[-1].model is not None
    assert followup[-1].model.model_dump() == {"requested_model": "override", "resolved_model": "provider-resolved"}
    assert completion.call_args.kwargs["messages"] == [
        {"role": "user", "content": "Find it"},
        {
            "role": "assistant",
            **({"content": tool_round_text} if tool_round_text else {}),
            "tool_calls": [
                {
                    "id": "lookup-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"account":"example"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "lookup-1", "content": '"Renewal due Friday"'},
        {"role": "assistant", "content": "Follow up Friday"},
        {"role": "user", "content": "Draft it"},
    ]
    assert completion.call_args_list[1].kwargs["messages"] == completion.call_args.kwargs["messages"][:3]
    assert [call.kwargs["model"] for call in completion.call_args_list] == ["default", "default", "override"]
    assert [call.kwargs["fallbacks"] for call in completion.await_args_list] == [[], [], []]
    assert [call.kwargs["cache"] for call in completion.await_args_list] == [
        {"no-cache": True, "no-store": True},
    ] * 3


@pytest.mark.asyncio
async def test_closed_turn_consumes_id_without_replaying_aborted_history(monkeypatch: pytest.MonkeyPatch) -> None:
    completion: Final = AsyncMock()
    monkeypatch.setattr(litellm, "acompletion", completion)
    store: Final = InMemoryChatStore()
    chat: Final = Chat(default_model="default", store=store)
    record: Final = await chat.create_conversation(owner="owner")
    args: Final = {"owner": "owner", "conversation_id": record.id, "message_id": "first", "text": "Cancelled"}
    turn: Final = chat.stream_turn(**args)
    assert (await anext(turn)).type == "start"
    await turn.aclose()
    persisted: Final = await store.get_chat("owner", record.id)
    assert persisted is not None
    assert [message.status for message in persisted.messages] == ["aborted", "aborted"]
    with pytest.raises(TurnConflict, match="already been used"):
        await anext(chat.stream_turn(**args))
    completion.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["aborted", "failed"])
async def test_incomplete_turn_discards_buffered_assistant_parts(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    completion: Final = AsyncMock(
        return_value=ProviderStream(
            ModelResponseStream(
                model="resolved", choices=[{"delta": {"content": "Partial reply"}, "finish_reason": "tool_calls"}]
            )
        )
    )
    monkeypatch.setattr(litellm, "acompletion", completion)
    store: Final = InMemoryChatStore()
    chat: Final = Chat(default_model="default", store=store)
    record: Final = await chat.create_conversation(owner="owner")
    turn: Final = chat.stream_turn(owner="owner", conversation_id=record.id, message_id="prompt", text="Hello")
    async for event in turn:
        if status == "aborted" and event.type == "text-end":
            await turn.aclose()
            break
    persisted: Final = await store.get_chat("owner", record.id)
    assert persisted is not None
    user, assistant = persisted.messages
    assert (user.status, assistant.status, assistant.parts) == (status, status, ())
