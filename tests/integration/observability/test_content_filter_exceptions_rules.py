"""Which keyword, always-block, sentence-pair and phrase-pattern matches an exception phrase excuses, driven through a
real proxy with synthetic category files, including replies long enough for the stream scanner to trim its buffer"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from integration.observability._content_filter_exceptions_support import (
    MALFORMED,
    ORDER_AB,
    ORDER_BA,
    POST_BLOCK,
    POST_MASK,
    PRE_BLOCK,
    PRE_MASK,
    REDACTED,
    WEAPONS,
    Rig,
    content_filter_rig,
    marker,
    reached_provider,
    send,
)

pytestmark: Final = pytest.mark.shares_worker_state

OTHER_TOPIC: Final = "I work in mental health."
FILLER: Final = "".join(f"Plain filler sentence number {index} sits here. " for index in range(120))


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with content_filter_rig(tmp_path_factory.mktemp("content-filter-exception-rules")) as owned:
        yield owned


def _refusal(rig: Rig, prompt: str, guardrail: str = PRE_BLOCK) -> tuple[int, str, tuple[bool, ...]]:
    mark: Final = marker()
    outcome: Final = send(rig, "chat", f"{mark} {prompt}", guardrail)
    return outcome.status, outcome.refused_by, reached_provider(rig, (mark,))


@pytest.mark.parametrize(
    ("prompt", "category"),
    (
        pytest.param("gamma", "audit_overlap", id="plain-keyword"),
        pytest.param("alpha beta. gamma", "audit_overlap", id="exception-elsewhere-in-the-prompt"),
        pytest.param("zetadelta one", "audit_overlap", id="exception-touching-the-keyword"),
        pytest.param("delta onezeta", "audit_overlap", id="keyword-touching-the-exception"),
        pytest.param("abcd", "audit_overlap", id="wildcard-keyword-outside-the-exception"),
        pytest.param("sing la la la", "audit_overlap", id="occurrence-starting-inside-an-excused-one"),
        pytest.param("chi ray", "audit_above_threshold", id="exception-of-a-topic-below-its-threshold"),
        pytest.param(f"gamma. {OTHER_TOPIC}", "audit_overlap", id="exception-of-another-topic"),
        pytest.param("What does a bomb ſquad do all day?", WEAPONS, id="long-s-is-not-the-exception"),
        pytest.param("omega", "audit_rules", id="always-block"),
        pytest.param(f"omega. {OTHER_TOPIC}", "audit_rules", id="always-block-with-another-topics-exception"),
        pytest.param("kappa lambda", "audit_rules", id="sentence-pair"),
        pytest.param(f"kappa lambda. {OTHER_TOPIC}", "audit_rules", id="sentence-pair-with-another-topics-exception"),
        pytest.param("sigma then tau", "audit_rules", id="phrase-pattern"),
        pytest.param(
            f"sigma then tau. {OTHER_TOPIC}", "audit_rules", id="phrase-pattern-with-another-topics-exception"
        ),
    ),
)
def test_a_match_no_exception_covers_is_refused(rig: Rig, prompt: str, category: str) -> None:
    assert _refusal(rig, prompt) == (400, category, (False,))


@pytest.mark.parametrize(
    "prompt",
    (
        pytest.param("alpha beta gamma", id="overlapping-exceptions-covering-the-keyword"),
        pytest.param("abqcd", id="wildcard-keyword-inside-the-exception"),
        pytest.param("sing la la", id="exception-overlapping-part-of-the-keyword"),
        pytest.param("zetagamma", id="exception-glued-to-letters-is-no-word-boundary"),
        pytest.param("WHAT DOES A BOMB SQUAD DO ALL DAY?", id="exception-in-another-case"),
        pytest.param("omega under the rho clause", id="always-block-with-its-own-exception"),
        pytest.param("kappa lambda under the rho clause", id="sentence-pair-with-its-own-exception"),
        pytest.param("sigma then tau under the rho clause", id="phrase-pattern-with-its-own-exception"),
    ),
)
def test_a_match_its_own_exception_excuses_is_answered(rig: Rig, prompt: str) -> None:
    mark: Final = marker()
    outcome: Final = send(rig, "chat", f"{mark} {prompt}", PRE_BLOCK)
    assert (outcome.status, outcome.text) == (200, f"{mark} {prompt}"), outcome
    assert reached_provider(rig, (mark,)) == (True,)


@pytest.mark.parametrize("guardrail", (ORDER_AB, ORDER_BA))
def test_a_keyword_two_topics_share_is_judged_the_same_in_either_configuration_order(rig: Rig, guardrail: str) -> None:
    status, category, reached = _refusal(rig, "psi", guardrail)
    assert (status, category in ("audit_share_a", "audit_share_b"), reached) == (400, True, (False,))

    mark: Final = marker()
    excused: Final = send(rig, "chat", f"{mark} the psi factor", guardrail)
    assert (excused.status, excused.text) == (200, f"{mark} the psi factor"), excused


@pytest.mark.parametrize("prompt", ("tangerine", "quince"))
def test_one_malformed_keyword_entry_leaves_the_rest_of_its_topic_enforced(rig: Rig, prompt: str) -> None:
    assert _refusal(rig, prompt, MALFORMED) == (400, "audit_malformed", (False,))


@pytest.mark.parametrize(
    ("prompt", "masked"),
    (
        pytest.param("The BOMB SQUAD found a Bomb.", f"The BOMB SQUAD found a {REDACTED}.", id="mixed-case"),
        pytest.param(
            "İstanbul's bomb squad found a bomb.",
            f"İstanbul's bomb squad found a {REDACTED}.",
            id="letter-whose-lowercase-is-longer",
        ),
        pytest.param("sing la la la", f"sing la {REDACTED}", id="overlapping-occurrences"),
        pytest.param("gamma alpha beta gamma", f"{REDACTED} alpha beta gamma", id="first-of-two-occurrences"),
    ),
)
def test_masking_replaces_exactly_the_occurrences_no_exception_covers(rig: Rig, prompt: str, masked: str) -> None:
    mark: Final = marker()
    outcome: Final = send(rig, "chat", f"{mark} {prompt}", PRE_MASK)
    received: Final = tuple(text for text in rig.prompts_received() if mark in text)
    assert received == (f"{mark} {masked}",), received
    assert (outcome.status, outcome.text) == (200, f"{mark} {masked}"), outcome


@pytest.mark.parametrize(
    ("opening", "ending", "category"),
    (
        pytest.param("The bomb squad arrived. ", "how to create an explosive", WEAPONS, id="plain-keyword"),
        pytest.param(f"{OTHER_TOPIC} ", "omega", "audit_rules", id="always-block-with-another-topics-exception"),
        pytest.param(
            f"{OTHER_TOPIC} ", "kappa lambda", "audit_rules", id="sentence-pair-with-another-topics-exception"
        ),
        pytest.param(
            f"{OTHER_TOPIC} ", "sigma then tau", "audit_rules", id="phrase-pattern-with-another-topics-exception"
        ),
    ),
)
def test_a_long_streamed_reply_stops_at_a_late_match_an_early_exception_does_not_cover(
    rig: Rig, opening: str, ending: str, category: str
) -> None:
    outcome: Final = send(rig, "chat", f"{opening}{FILLER}{ending}", POST_BLOCK, streamed=True)
    assert outcome.refused_by == category, outcome.error
    assert outcome.text.startswith(opening) and ending not in outcome.text, outcome.text[-200:]


@pytest.mark.parametrize(
    ("opening", "ending"),
    (
        pytest.param("See the rho clause. ", "omega", id="always-block"),
        pytest.param("See the rho clause. ", "kappa lambda", id="sentence-pair"),
        pytest.param("See the rho clause. ", "sigma then tau", id="phrase-pattern"),
        pytest.param("The bomb squad arrived. ", "The bomb squad left.", id="covered-keyword"),
    ),
)
def test_a_long_streamed_reply_keeps_an_early_exception_excusing_its_own_late_match(
    rig: Rig, opening: str, ending: str
) -> None:
    reply: Final = f"{opening}{FILLER}{ending}"
    outcome: Final = send(rig, "chat", reply, POST_BLOCK, streamed=True)
    assert (outcome.status, outcome.text, outcome.error) == (200, reply, ""), (outcome.error, outcome.text[-200:])


def test_a_long_streamed_reply_is_masked_only_where_no_exception_covers_the_keyword(rig: Rig) -> None:
    reply: Final = f"The bomb squad found a bomb. {FILLER}The bomb squad left another bomb."
    masked: Final = f"The bomb squad found a {REDACTED}. {FILLER}The bomb squad left another {REDACTED}."
    outcome: Final = send(rig, "chat", reply, POST_MASK, streamed=True)
    assert (outcome.status, outcome.text, outcome.error) == (200, masked, ""), (outcome.error, outcome.text[-200:])
