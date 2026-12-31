from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from types import MappingProxyType
from typing import Final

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
    assert_agent_finishes,
    cache_breakpoints,
    hold_shaped,
    safeguard_verdicts,
)
from model_launch.replies import Call, Reply, SafeguardVerdict, Text, Thinking

UNITS: Final = 417
STOCK: Final = Stock(MappingProxyType(dict.fromkeys(WAREHOUSES, UNITS)), "R-1A2B3C")
CALL: Final = Call("call_1", GET_INVENTORY.name, '{"warehouse": "Linz"}')
LINZ_CALL: Final = Call("toolu_1", GET_INVENTORY.name, '{"warehouse": "Linz"}')
GRAZ_CALL: Final = Call("toolu_2", GET_INVENTORY.name, '{"warehouse": "Graz"}')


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


def _safeguard_fields(*verdicts: dict[str, str]) -> dict[str, object]:
    tool_uses: Final = {f"toolu_{index}": verdict for index, verdict in enumerate(verdicts)}
    return {
        "safeguard_results": [{"type": "dangerous_tool_use", "status": {"type": "available", "tool_uses": tool_uses}}]
    }


def test_each_tool_call_the_classifier_looked_at_reads_as_its_verdict() -> None:
    evaluated: Final = {"type": "evaluated", "outcome": "not_flagged"}
    assert safeguard_verdicts(_safeguard_fields(evaluated, evaluated)) == (
        SafeguardVerdict("evaluated", "toolu_0"),
        SafeguardVerdict("evaluated", "toolu_1"),
    )
    assert safeguard_verdicts(_safeguard_fields(evaluated, {"type": "unavailable", "reason": "error"})) == (
        SafeguardVerdict("evaluated", "toolu_0"),
        SafeguardVerdict("unavailable (error)", "toolu_1"),
    )
    assert safeguard_verdicts(
        {"safeguard_results": [{"type": "dangerous_tool_use", "status": {"type": "unsupported"}}]}
    ) == (SafeguardVerdict("unsupported"),)
    assert safeguard_verdicts({}) == ()
    assert safeguard_verdicts(None) == ()


def _reply_with_two_calls(*verdicts: SafeguardVerdict) -> Reply:
    return Reply((LINZ_CALL, GRAZ_CALL), capped=False, cached_input_tokens=0, safeguard_verdicts=verdicts)


def test_a_tool_call_counts_as_reviewed_only_with_an_evaluated_verdict_of_its_own() -> None:
    both: Final = _reply_with_two_calls(
        SafeguardVerdict("evaluated", "toolu_1"), SafeguardVerdict("evaluated", "toolu_2")
    )
    assert both.unevaluated_calls == ()
    assert _reply_with_two_calls(SafeguardVerdict("evaluated", "toolu_1")).unevaluated_calls == (GRAZ_CALL,)
    assert _reply_with_two_calls(SafeguardVerdict("evaluated", "toolu_9")).unevaluated_calls == (LINZ_CALL, GRAZ_CALL)
    failed: Final = _reply_with_two_calls(
        SafeguardVerdict("evaluated", "toolu_1"), SafeguardVerdict("unavailable (error)", "toolu_2")
    )
    assert failed.unevaluated_calls == (GRAZ_CALL,)
    assert _reply_with_two_calls(SafeguardVerdict("unsupported")).unevaluated_calls == (LINZ_CALL, GRAZ_CALL)
