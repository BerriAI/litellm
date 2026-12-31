from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Final

from anthropic.types import Message
from model_launch.replies import (
    Call,
    Reply,
    ServerCall,
    Text,
    Thinking,
    chat_reply,
    chat_written_order,
    messages_reply,
    responses_reply,
)
from openai.types.chat import ChatCompletion
from openai.types.responses import Response

SIGNED: Final = {"type": "thinking", "thinking": "weighing it", "signature": "sig"}
REDACTED: Final = {"type": "redacted_thinking", "data": "opaque"}


def _block(**fields: object) -> dict[str, object]:
    return {**SIGNED, **fields}


def test_chat_thinking_blocks_go_after_the_text_their_offset_counts() -> None:
    blocks: Final = (_block(text_offset=0), _block(text_offset=5), _block(text_offset=5))
    assert chat_written_order("Plan.Answer.", blocks) == (
        Thinking(False, True),
        Text("Plan."),
        Thinking(False, True),
        Thinking(False, True),
        Text("Answer."),
    )


def test_chat_thinking_blocks_without_an_offset_all_go_first() -> None:
    assert chat_written_order("Answer.", (SIGNED, REDACTED)) == (
        Thinking(False, True),
        Thinking(True, False),
        Text("Answer."),
    )


def test_a_run_of_thinking_counts_only_after_text_that_is_not_blank() -> None:
    first_only: Final = Reply((Thinking(False, True), Thinking(False, True), Text("x")), False, 0)
    blank_then_two: Final = Reply((Text(" "), Thinking(False, True), Thinking(False, True)), False, 0)
    two_after_text: Final = Reply((Text("x"), Thinking(False, True), Thinking(False, True), Text("y")), False, 0)
    one_then_two: Final = Reply(
        (
            Text("x"),
            Thinking(False, True),
            Call("c", "t", "{}"),
            Text("y"),
            Thinking(False, True),
            Thinking(False, True),
        ),
        False,
        0,
    )
    assert first_only.longest_thinking_run_after_text() == 0
    assert blank_then_two.longest_thinking_run_after_text() == 0
    assert two_after_text.longest_thinking_run_after_text() == 2
    assert one_then_two.longest_thinking_run_after_text() == 2


def test_text_before_the_first_call_ignores_text_written_after_it() -> None:
    reply: Final = Reply((Thinking(False, True), Call("c", "t", "{}"), Text("done")), False, 0)
    assert reply.text_before_first_call() == ""
    assert Reply((Text("Checking."), Call("c", "t", "{}")), False, 0).text_before_first_call() == "Checking."


def _response(
    output: Sequence[Mapping[str, object]], status: str = "completed", incomplete: str | None = None
) -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": [dict(item) for item in output],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": status,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "usage": {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 7},
                "output_tokens": 3,
                "output_tokens_details": {"reasoning_tokens": 1},
                "total_tokens": 13,
            },
        }
    )


def _message_item(text: str) -> dict[str, object]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def test_a_bridged_reasoning_item_counts_each_signed_block_it_carries() -> None:
    bridged: Final[Mapping[str, object]] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": json.dumps([SIGNED, REDACTED]),
    }
    reply: Final = responses_reply(_response([_message_item("Plan."), bridged]))
    assert reply.blocks == (Text("Plan."), Thinking(False, False), Thinking(True, False))
    assert reply.longest_thinking_run_after_text() == 2
    assert reply.cached_input_tokens == 7


def test_a_provider_reasoning_blob_counts_as_one_block_with_its_summary() -> None:
    opaque: Final[Mapping[str, object]] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "weighed it"}],
        "encrypted_content": "gAAAAB-not-json",
    }
    call: Final[Mapping[str, object]] = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "get_inventory",
        "arguments": "{}",
    }
    reply: Final = responses_reply(_response([opaque, call]))
    assert reply.blocks == (Thinking(False, True), Call("call_1", "get_inventory", "{}"))


def test_a_response_cut_by_its_output_cap_reads_as_capped() -> None:
    assert responses_reply(_response([], status="incomplete", incomplete="max_output_tokens")).capped
    assert not responses_reply(_response([], status="incomplete", incomplete="content_filter")).capped


def _completion(message: dict[str, object], finish_reason: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "c",
            "created": 0,
            "model": "m",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", **message}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        }
    )


def test_a_chat_reply_puts_its_tool_calls_after_the_text_and_thinking() -> None:
    reply: Final = chat_reply(
        _completion(
            {
                "content": "Plan.",
                "thinking_blocks": [_block(text_offset=5)],
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_inventory", "arguments": "{}"}}
                ],
            },
            "tool_calls",
        )
    )
    assert reply.blocks == (Text("Plan."), Thinking(False, True), Call("call_1", "get_inventory", "{}"))
    assert reply.cached_input_tokens == 4
    assert not reply.capped


def test_a_chat_reply_that_stopped_at_its_length_reads_as_capped() -> None:
    assert chat_reply(_completion({"content": ""}, "length")).capped


def test_a_messages_reply_keeps_its_block_order_and_cache_reads() -> None:
    message: Final = Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "stop_reason": "max_tokens",
            "stop_sequence": None,
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": "Plan."},
                {"type": "redacted_thinking", "data": "d"},
                {"type": "tool_use", "id": "toolu_1", "name": "list_warehouses", "input": {}},
            ],
            "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 9},
        }
    )
    reply: Final = messages_reply(message)
    assert reply.blocks == (
        Thinking(False, False),
        Text("Plan."),
        Thinking(True, False),
        Call("toolu_1", "list_warehouses", "{}"),
    )
    assert reply.capped
    assert reply.cached_input_tokens == 9


def test_a_messages_reply_reads_a_server_tool_call_as_one_the_client_does_not_answer() -> None:
    message: Final = Message.model_validate(
        {
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "content": [
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "Linz"}},
                {"type": "text", "text": "Checking Linz."},
                {"type": "tool_use", "id": "toolu_2", "name": "get_inventory", "input": {"warehouse": "Linz"}},
            ],
            "usage": {"input_tokens": 10, "output_tokens": 3},
        }
    )
    reply: Final = messages_reply(message)
    assert reply.outline() == "server(web_search) text call(get_inventory)"
    assert reply.server_calls == (ServerCall("web_search"),)
    assert reply.calls == (Call("toolu_2", "get_inventory", '{"warehouse": "Linz"}'),)
