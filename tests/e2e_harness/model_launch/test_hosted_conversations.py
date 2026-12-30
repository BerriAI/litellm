from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from types import MappingProxyType
from typing import Final

import pytest
from model_launch.conversations import MODEL_CHOICE_ATTEMPTS, ConversationStalled, ModelRefused
from model_launch.hosted_conversations import (
    KnownBug,
    KnownBugHit,
    Recall,
    ShapeNotProduced,
    assert_case_holds,
    plain,
)

UNITS: Final = "417"
HELD: Final = Recall(last_answer=f"{UNITS} units", remembered=UNITS)
FORGOT: Final = Recall(last_answer="I do not have that number", remembered=UNITS)
STALL_BUG: Final = KnownBug(reason="drops the search turn", error=ConversationStalled, says="still calling tools")
SHAPE_BUG: Final = KnownBug(reason="drops the compaction item", error=ShapeNotProduced, says="no compaction")


class ProviderRejected(Exception):
    pass


def _conversations(*outcomes: Recall | Exception) -> tuple[Callable[[], Recall], Callable[[], int]]:
    left: Final[Iterator[Recall | Exception]] = iter(outcomes)
    held: Final[list[int]] = []  # mutable-ok: counts the conversations the helper asked for

    def hold() -> Recall:
        held.append(1)
        outcome: Final = next(left)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return hold, lambda: len(held)


@pytest.mark.parametrize(
    "first", [ShapeNotProduced("no search"), ModelRefused("filtered")], ids=["shape_not_produced", "refusal"]
)
def test_a_model_that_skips_the_shape_or_refuses_once_gets_another_conversation(first: Exception) -> None:
    hold, held = _conversations(first, HELD)
    assert_case_holds(hold)
    assert held() == 2


def test_a_model_that_never_writes_the_shape_fails_as_shape_not_produced_after_the_last_attempt() -> None:
    hold, held = _conversations(*(ShapeNotProduced("no search"),) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(ShapeNotProduced, match="no search"):
        assert_case_holds(hold)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_a_lost_earlier_turn_fails_on_the_first_conversation() -> None:
    hold, held = _conversations(FORGOT, HELD)
    with pytest.raises(AssertionError, match="does not repeat it"):
        assert_case_holds(hold)
    assert held() == 1


def test_a_provider_error_fails_on_the_first_conversation() -> None:
    hold, held = _conversations(ProviderRejected("400 Invalid signature in thinking block"), HELD)
    with pytest.raises(ProviderRejected):
        assert_case_holds(hold)
    assert held() == 1


def test_a_known_bug_raises_known_bug_hit_so_its_strict_xfail_holds() -> None:
    hold, _ = _conversations(ConversationStalled("e2e-model was still calling tools after 6 requests"))
    with pytest.raises(KnownBugHit, match="drops the search turn"):
        assert_case_holds(hold, STALL_BUG)


def test_a_known_bug_seen_as_a_missing_shape_is_still_tried_every_time_first() -> None:
    hold, held = _conversations(*(ShapeNotProduced("no compaction on turn 3"),) * MODEL_CHOICE_ATTEMPTS)
    with pytest.raises(KnownBugHit, match="drops the compaction item"):
        assert_case_holds(hold, SHAPE_BUG)
    assert held() == MODEL_CHOICE_ATTEMPTS


def test_another_error_of_the_known_bugs_type_fails_the_leg_instead_of_matching_its_xfail() -> None:
    hold, _ = _conversations(ConversationStalled("the proxy answered 500"))
    with pytest.raises(ConversationStalled, match="answered 500"):
        assert_case_holds(hold, STALL_BUG)


def test_a_leg_that_holds_despite_its_known_bug_passes_so_its_strict_xfail_turns_red() -> None:
    hold, _ = _conversations(HELD)
    assert_case_holds(hold, STALL_BUG)


def test_plain_turns_read_only_tools_and_tuples_into_json() -> None:
    tool: Final = MappingProxyType({"type": "function", "function": MappingProxyType({"name": "get_inventory"})})
    assert json.loads(json.dumps(plain({"tools": (tool,), "content": ("a", "b")}))) == {
        "tools": [{"type": "function", "function": {"name": "get_inventory"}}],
        "content": ["a", "b"],
    }
