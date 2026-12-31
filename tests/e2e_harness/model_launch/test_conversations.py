from __future__ import annotations

import json
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import MappingProxyType
from typing import Final

import anthropic
import openai
import pytest
from model_launch.conversations import (
    GET_INVENTORY,
    LIST_WAREHOUSES,
    MODEL_CHOICE_ATTEMPTS,
    WAREHOUSES,
    ModelRefused,
    ShapeNotProduced,
    Stock,
    Transcript,
    Turn,
    assert_agent_finishes,
    cache_breakpoints,
    hold_chat,
    hold_messages,
    hold_shaped,
)
from model_launch.replies import Call, Reply, Text, Thinking

UNITS: Final = 417
STOCK: Final = Stock(MappingProxyType(dict.fromkeys(WAREHOUSES, UNITS)), "R-1A2B3C")
CALL: Final = Call("call_1", GET_INVENTORY.name, '{"warehouse": "Linz"}')


def _reply(*blocks: Thinking | Text | Call) -> Reply:
    return Reply(blocks, capped=False, cached_input_tokens=0)


def _transcript(*answers: str, calls: int = 1) -> Transcript:
    tool_turn: Final = (_reply(Text("I will check Linz."), *(CALL,) * calls), _reply(Text(answers[0])))
    return Transcript(STOCK, (tool_turn, *((_reply(Text(answer)),) for answer in answers[1:])))


FINISHED: Final = _transcript("Linz has them.", f"{UNITS} units")
NO_TOOL_CALL: Final = _transcript("Wels", "Wels", calls=0)
LOST_TOOL_RESULT: Final = _transcript("Linz has them.", "I do not have that number")
TWO_CALLS: Final = _transcript("Both.", f"{UNITS} units", calls=2)


class ProviderRejected(Exception):
    pass


def _conversations(*outcomes: Transcript | Exception) -> tuple[Callable[[], Transcript], Callable[[], int]]:
    left: Final[Iterator[Transcript | Exception]] = iter(outcomes)
    held: Final[list[int]] = []  # mutable-ok: counts the conversations the helper asked for

    def hold() -> Transcript:
        held.append(1)
        outcome: Final = next(left)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return hold, lambda: len(held)


@pytest.mark.parametrize("first", [NO_TOOL_CALL, ModelRefused("filtered")], ids=["no_tool_call", "refusal"])
def test_a_model_that_skips_the_tool_or_refuses_once_gets_another_conversation(first: Transcript | Exception) -> None:
    hold, held = _conversations(first, FINISHED)
    assert_agent_finishes(hold)
    assert held() == 2


def test_a_model_that_never_calls_the_tool_fails_after_the_last_attempt() -> None:
    hold, held = _conversations(*(NO_TOOL_CALL,) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(AssertionError, match="never called the tool"):
        assert_agent_finishes(hold)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_a_model_that_refuses_every_time_fails_after_the_last_attempt() -> None:
    hold, held = _conversations(*(ModelRefused("filtered"),) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(ModelRefused):
        assert_agent_finishes(hold)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_a_lost_tool_result_fails_on_the_first_conversation() -> None:
    hold, held = _conversations(LOST_TOOL_RESULT, FINISHED)
    with pytest.raises(AssertionError, match="lost the tool result"):
        assert_agent_finishes(hold)
    assert held() == 1


def test_a_provider_error_fails_on_the_first_conversation() -> None:
    hold, held = _conversations(ProviderRejected("400 Invalid signature in thinking block"), FINISHED)
    with pytest.raises(ProviderRejected):
        assert_agent_finishes(hold)
    assert held() == 1


def _two_calls_at_once(transcript: Transcript) -> str | None:
    return None if len(transcript.turns[0][0].calls) >= 2 else "one call"


def test_a_case_shape_the_model_writes_on_a_later_try_passes_on_that_try() -> None:
    hold, held = _conversations(FINISHED, TWO_CALLS)
    assert hold_shaped(hold, _two_calls_at_once) is TWO_CALLS
    assert held() == 2


def test_a_case_shape_the_model_never_writes_fails_as_shape_not_produced_naming_what_it_wrote() -> None:
    hold, held = _conversations(*(FINISHED,) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(ShapeNotProduced, match=r"one call\. The last one wrote turn 1: \[text call\(get_inventory\)\]"):
        hold_shaped(hold, _two_calls_at_once)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_a_case_whose_extra_shape_is_missing_fails_even_when_the_tool_was_called() -> None:
    hold, held = _conversations(*(FINISHED,) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(ShapeNotProduced, match="one call"):
        assert_agent_finishes(hold, _two_calls_at_once)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_get_inventory_answers_the_units_of_the_warehouse_the_call_names() -> None:
    stock: Final = Stock(MappingProxyType({"Linz": 101, "Graz": 202, "Wels": 303, "Steyr": 404}), "R-9")
    assert stock.result(Call("c", GET_INVENTORY.name, '{"warehouse": "graz"}')) == json.dumps({"units": 202})
    assert '"units"' not in stock.result(Call("c", GET_INVENTORY.name, '{"warehouse": "Vienna"}'))


def test_list_warehouses_answers_every_warehouse_and_the_report_code() -> None:
    listed: Final = STOCK.result(Call("c", LIST_WAREHOUSES.name, "{}"))
    assert listed == json.dumps({"warehouses": list(WAREHOUSES), "report_code": STOCK.code})


def test_a_distinct_stock_gives_every_warehouse_its_own_count() -> None:
    assert len(set(Stock.distinct().units.values())) == len(WAREHOUSES)


def test_cache_breakpoints_mark_the_last_block_of_the_newest_assistant_and_user_messages() -> None:
    messages: Final = (
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "new"}]},
        {"role": "tool", "tool_call_id": "c", "content": "result"},
    )
    marked: Final = cache_breakpoints(messages, frozenset({"user", "tool"}))
    assert marked[:3] == messages[:3]
    assert marked[3]["content"] == [
        {"type": "thinking", "thinking": ""},
        {"type": "text", "text": "new", "cache_control": {"type": "ephemeral"}},
    ]
    assert marked[4]["content"] == [{"type": "text", "text": "result", "cache_control": {"type": "ephemeral"}}]


def test_cache_breakpoints_leave_an_assistant_message_that_ends_on_thinking_alone() -> None:
    ended_on_thinking: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "", "signature": "s"}],
    }
    marked: Final = cache_breakpoints(({"role": "user", "content": "q"}, ended_on_thinking), frozenset({"user"}))
    assert marked[1] == ended_on_thinking
    assert marked[0]["content"] == [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]


def test_a_reply_outline_names_each_block_in_written_order() -> None:
    reply: Final = Reply(
        (Thinking(False, True), Text("plan"), Thinking(True, False), Text(""), CALL), capped=True, cached_input_tokens=0
    )
    assert reply.outline() == "thinking text redacted text(empty) call(get_inventory) (cut)"


CUT_CHAT_CHUNKS: Final[tuple[dict[str, object], ...]] = (
    {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "one, two"}, "finish_reason": None}],
    },
    {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
    },
)
CUT_CHAT_STREAM: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in CUT_CHAT_CHUNKS) + "data: [DONE]\n\n"

CUT_MESSAGE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "one, two"}],
    "stop_reason": "max_tokens",
    "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 64},
}

SMALL_CAP: Final = 64


@contextmanager
def _gateway_answering(body: str, content_type: str) -> Generator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread: Final = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _cut_chat_stream(turn: Turn) -> Transcript:
    with _gateway_answering(CUT_CHAT_STREAM, "text/event-stream") as url:
        return hold_chat(openai.OpenAI(api_key="test", base_url=url), "m", (turn,), STOCK, stream=True)


def _cut_message(turn: Turn) -> Transcript:
    with _gateway_answering(json.dumps(CUT_MESSAGE), "application/json") as url:
        return hold_messages(anthropic.Anthropic(api_key="test", base_url=url), "m", (turn,), STOCK, stream=False)


@pytest.mark.parametrize("hold", [_cut_chat_stream, _cut_message], ids=["chat-stream", "messages"])
def test_a_reply_cut_at_the_default_output_limit_fails(hold: Callable[[Turn], Transcript]) -> None:
    with pytest.raises(AssertionError, match="stopped at the 16000-token output limit"):
        hold(Turn("Count to three hundred.", tools=()))


@pytest.mark.parametrize("hold", [_cut_chat_stream, _cut_message], ids=["chat-stream", "messages"])
def test_a_reply_cut_on_a_turn_that_set_a_small_cap_is_kept(hold: Callable[[Turn], Transcript]) -> None:
    transcript: Final = hold(Turn("Count to three hundred.", tools=(), max_output_tokens=SMALL_CAP))
    assert transcript.turns[0][-1].capped
