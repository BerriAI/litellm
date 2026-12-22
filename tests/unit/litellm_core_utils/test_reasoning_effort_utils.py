from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from itertools import chain
from typing import Final

import pytest

from litellm.litellm_core_utils.reasoning_effort_utils import with_persistent_reasoning_requirements

_PERSISTENT: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
_TIMING_TYPES: Final = ("reasoning_deadline", "current_time_reminder")


def _answer(text: str) -> Mapping[str, object]:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _text_only_history(first_user: str, turns: int) -> Mapping[str, object]:
    later: Final = tuple(
        chain.from_iterable(
            (_answer(f"answer {turn}"), {"role": "user", "content": f"question {turn}"}) for turn in range(turns - 1)
        )
    )
    return {"reasoning": _PERSISTENT, "input": [{"role": "user", "content": first_user}, *later]}


def _minted(request: Mapping[str, object], now: datetime) -> Sequence[Mapping[str, object]]:
    items: Final = with_persistent_reasoning_requirements(request, now=now)["input"]
    assert isinstance(items, list)
    return [item for item in items if item.get("type") in _TIMING_TYPES]


def test_every_turn_of_a_text_only_conversation_mints_the_same_timing_items_within_five_minutes():
    turn_two: Final = _minted(_text_only_history("hello", 2), datetime(2026, 12, 15, 10, 50, 7, tzinfo=timezone.utc))
    turn_four: Final = _minted(_text_only_history("hello", 4), datetime(2026, 12, 15, 10, 54, 59, tzinfo=timezone.utc))

    assert turn_two == turn_four
    deadline, reminder = turn_two
    assert reminder["current_time"] == "2026-12-15T10:50:00Z"
    assert deadline["deadline"] == "2026-12-16T10:50:00Z"
    assert str(deadline["id"]).startswith("rd_litellm_")
    assert str(reminder["id"]).startswith("ctr_litellm_")


def test_minted_timing_items_differ_across_five_minute_steps_and_conversations():
    ten_thirty: Final = datetime(2026, 12, 15, 10, 30, tzinfo=timezone.utc)
    minted_ids: Final = {item["id"] for item in _minted(_text_only_history("hello", 2), ten_thirty)}

    next_step: Final = _minted(_text_only_history("hello", 2), ten_thirty + timedelta(minutes=5))
    other_chat: Final = _minted(_text_only_history("something else", 2), ten_thirty)

    assert next_step[1]["current_time"] == "2026-12-15T10:35:00Z"
    assert minted_ids.isdisjoint(item["id"] for item in next_step)
    assert minted_ids.isdisjoint(item["id"] for item in other_chat)


def test_a_turn_without_persistent_reasoning_sends_none_of_the_earlier_timing_items():
    user: Final = {"role": "user", "content": "hello"}
    follow_up: Final = {"role": "user", "content": "again"}
    timing: Final = (
        {"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-16T10:00:00Z", "reason": "activated"},
        {"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-15T10:00:00Z"},
        {"type": "clock_call", "id": "cc_1", "call_id": "call_1"},
        {"type": "clock_call_output", "id": "cco_1", "call_id": "call_1", "output": "2026-12-15T10:00:01Z"},
    )
    reasoning: Final = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "blob"}

    sent: Final = with_persistent_reasoning_requirements(
        {"reasoning": {"effort": "high"}, "input": [user, *timing, reasoning, _answer("hi"), follow_up]}
    )

    assert sent["input"] == [user, reasoning, _answer("hi"), follow_up]


@pytest.mark.parametrize(
    ("field", "dropped"),
    [
        ("reasoning", "reasoning.experimental.persistent"),
        ("reasoning_effort", "reasoning_effort.experimental.persistent"),
        ("reasoning_effort", "reasoning.experimental.persistent"),
    ],
)
def test_a_drop_path_below_the_experimental_field_turns_off_the_persistent_setup(field: str, dropped: str):
    history: Final = _text_only_history("hello", 2)
    request: Final = {"input": history["input"], field: _PERSISTENT, "additional_drop_params": [dropped]}

    sent: Final = with_persistent_reasoning_requirements(request)

    assert sent["input"] == history["input"]
    assert "tools" not in sent


def test_a_drop_path_beside_the_persistent_setting_keeps_the_persistent_setup():
    history: Final = _text_only_history("hello", 2)
    request: Final = {**history, "additional_drop_params": ["reasoning.experimental.mode"]}

    sent: Final = with_persistent_reasoning_requirements(request)

    assert sent["tools"] == [{"type": "clock"}]
    assert [item.get("type") for item in sent["input"]][1:3] == list(_TIMING_TYPES)
