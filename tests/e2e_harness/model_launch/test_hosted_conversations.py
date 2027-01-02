from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from model_launch.conversations import MODEL_CHOICE_ATTEMPTS, ConversationStalled, ModelRefused
from model_launch.launch_models import LAUNCH_MODELS
from model_launch.hosted_conversations import (
    KnownBug,
    KnownBugHit,
    Recall,
    ShapeNotProduced,
    assert_case_holds,
    plain,
)

pytest_plugins = ("pytester",)

UNITS: Final = "417"
HELD: Final = Recall(last_answer=f"{UNITS} units", remembered=UNITS)
FORGOT: Final = Recall(last_answer="I do not have that number", remembered=UNITS)
STALL_BUG: Final = KnownBug(reason="drops the search turn", error=ConversationStalled, says="still calling tools")
SHAPE_BUG: Final = KnownBug(reason="drops the compaction item", error=ShapeNotProduced, says="no compaction")
OPENAI_MODELS: Final = tuple(model for model, _ in LAUNCH_MODELS.launches(frozenset({"openai"})))
OPENAI_LEGS: Final = len(OPENAI_MODELS)
OVERRIDDEN: Final = OPENAI_MODELS[0]
E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
E2E_PYTEST_INI: Final = E2E_DIR / "pytest.ini"
LEGS: Final = """
from e2e_metadata import Mode, Route
from model_launch.conversations import ConversationStalled
from model_launch.hosted_conversations import KnownBug, Recall, assert_case_holds, launch_legs

BUG = KnownBug(reason="drops the search turn", error=ConversationStalled, says="still calling tools")


def hold_held():
    return Recall("417 units", "417")


def hold_stalled():
    raise ConversationStalled("the model was still calling tools after 6 requests")


@launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), (), bugs={"openai": BUG})
def test_fixed_bug(model, provider_route, bug):
    assert_case_holds(hold_held, bug)


@launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), (), bugs={"openai": BUG})
def test_open_bug(model, provider_route, bug):
    assert_case_holds(hold_stalled, bug)


@launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), (), bugs={"openai": BUG.on_some_runs()})
def test_bug_on_some_runs(model, provider_route, bug):
    assert_case_holds(hold_stalled, bug)


@launch_legs(Route.MESSAGES, Mode.STREAM, frozenset({"openai"}), (), bugs={"openai": BUG, "{model}-openai": None})
def test_model_without_the_bug(model, provider_route, bug):
    assert_case_holds(hold_stalled, bug)
"""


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


def test_a_known_bug_seen_as_its_other_error_still_raises_known_bug_hit() -> None:
    bug: Final = SHAPE_BUG.also_seen_as(ProviderRejected, "bound to a different conversation")
    hold, held = _conversations(ProviderRejected("400 thinking block bound to a different conversation"))
    with pytest.raises(KnownBugHit, match="drops the compaction item"):
        assert_case_holds(hold, bug)
    assert held() == 1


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


def test_a_known_bug_leg_is_a_strict_xfail_that_turns_red_once_the_bug_is_fixed(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(E2E_DIR))
    _ = (pytester.path / "pytest.ini").write_text(E2E_PYTEST_INI.read_text())
    _ = (pytester.path / "test_legs.py").write_text(LEGS.replace("{model}", OVERRIDDEN))

    run: Final = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:asyncio", "-rA")

    run.assert_outcomes(failed=OPENAI_LEGS + 1, xfailed=OPENAI_LEGS + OPENAI_LEGS - 1, skipped=OPENAI_LEGS)
    run.stdout.fnmatch_lines_random(
        [
            "*[[]XPASS(strict)[]] drops the search turn*",
            f"FAILED test_legs.py::test_model_without_the_bug[[]{OVERRIDDEN}-openai[]]*",
        ]
    )
