from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Final

import pytest
from model_launch.conversations import MODEL_CHOICE_ATTEMPTS, Conversation, ModelRefused, assert_agent_finishes

UNITS: Final = 417
FINISHED: Final = Conversation(tool_calls=1, last_answer=f"{UNITS} units", units=UNITS)
NO_TOOL_CALL: Final = Conversation(tool_calls=0, last_answer="Wels", units=UNITS)
LOST_TOOL_RESULT: Final = Conversation(tool_calls=1, last_answer="I do not have that number", units=UNITS)


class ProviderRejected(Exception):
    pass


def _conversations(*outcomes: Conversation | Exception) -> tuple[Callable[[], Conversation], Callable[[], int]]:
    left: Final[Iterator[Conversation | Exception]] = iter(outcomes)
    held: Final[list[int]] = []  # mutable-ok: counts the conversations the helper asked for

    def hold() -> Conversation:
        held.append(1)
        outcome: Final = next(left)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return hold, lambda: len(held)


@pytest.mark.parametrize("first", [NO_TOOL_CALL, ModelRefused("filtered")], ids=["no_tool_call", "refusal"])
def test_a_model_that_skips_the_tool_or_refuses_once_gets_another_conversation(first: Conversation | Exception) -> None:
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
