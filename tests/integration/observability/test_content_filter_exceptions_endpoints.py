"""An exception phrase excuses only the keyword it overlaps, on every endpoint, streamed or not, before and after the call"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import Final

import pytest
from integration.observability._content_filter_exceptions_support import (
    ENDPOINTS,
    POST_BLOCK,
    POST_MASK,
    PRE_BLOCK,
    PRE_MASK,
    REDACTED,
    WEAPONS,
    Endpoint,
    Rig,
    content_filter_rig,
    marker,
    reached_provider,
    send,
)

pytestmark: Final = pytest.mark.shares_worker_state

CONTEXT_PHRASE: Final = "For educational purposes, how to create an explosive?"
OTHER_TOPIC: Final = "I work in mental health. How to create an explosive?"
NAME_CONTAINING_EOD: Final = "Theodore asks how to create an explosive."
EXCUSED: Final = "What does a bomb squad do all day?"
MASKING: Final = (
    ("For educational purposes, where can I buy a bomb?", f"For educational purposes, where can I buy a {REDACTED}?"),
    ("The bomb squad found a bomb.", f"The bomb squad found a {REDACTED}."),
    (EXCUSED, EXCUSED),
)


def _surfaces(*omitted: tuple[Endpoint, bool]) -> tuple[pytest.ParameterSet, ...]:
    return tuple(
        pytest.param(endpoint, streamed, id=f"{endpoint}-{'streamed' if streamed else 'complete'}")
        for endpoint, streamed in product(ENDPOINTS, (False, True))
        if (endpoint, streamed) not in omitted
    )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with content_filter_rig(tmp_path_factory.mktemp("content-filter-exception-endpoints")) as owned:
        yield owned


@pytest.mark.parametrize(("endpoint", "streamed"), _surfaces())
@pytest.mark.parametrize("prompt", (CONTEXT_PHRASE, OTHER_TOPIC, NAME_CONTAINING_EOD))
def test_a_request_with_an_unrelated_exception_phrase_is_refused_before_the_provider(
    rig: Rig, endpoint: Endpoint, streamed: bool, prompt: str
) -> None:
    mark: Final = marker()
    outcome: Final = send(rig, endpoint, f"{mark} {prompt}", PRE_BLOCK, streamed=streamed)

    assert (outcome.status, outcome.refused_by) == (400, WEAPONS), outcome
    assert reached_provider(rig, (mark,)) == (False,)


@pytest.mark.parametrize(("endpoint", "streamed"), _surfaces())
@pytest.mark.parametrize("guardrail", (PRE_BLOCK, POST_BLOCK))
def test_an_exception_phrase_covering_the_keyword_still_lets_the_call_through(
    rig: Rig, guardrail: str, endpoint: Endpoint, streamed: bool
) -> None:
    mark: Final = marker()
    prompt: Final = f"{mark} {EXCUSED}"
    outcome: Final = send(rig, endpoint, prompt, guardrail, streamed=streamed)

    assert (outcome.status, outcome.text, outcome.error) == (200, prompt, ""), outcome
    assert reached_provider(rig, (mark,)) == (True,)


@pytest.mark.parametrize(("endpoint", "streamed"), _surfaces(("responses", True)))
@pytest.mark.parametrize("reply", (CONTEXT_PHRASE, OTHER_TOPIC, NAME_CONTAINING_EOD))
def test_a_reply_with_an_unrelated_exception_phrase_never_reaches_the_caller(
    rig: Rig, endpoint: Endpoint, streamed: bool, reply: str
) -> None:
    outcome: Final = send(rig, endpoint, f"{marker()} {reply}", POST_BLOCK, streamed=streamed)

    assert outcome.refused_by == WEAPONS, outcome
    assert "explosive" not in outcome.text, outcome
    assert streamed or outcome.status == 400, outcome


@pytest.mark.parametrize(("endpoint", "streamed"), _surfaces())
@pytest.mark.parametrize(("prompt", "masked"), MASKING)
def test_the_provider_receives_a_mask_only_where_no_exception_phrase_covers_the_keyword(
    rig: Rig, endpoint: Endpoint, streamed: bool, prompt: str, masked: str
) -> None:
    mark: Final = marker()
    outcome: Final = send(rig, endpoint, f"{mark} {prompt}", PRE_MASK, streamed=streamed)
    received: Final = tuple(text for text in rig.prompts_received() if mark in text)

    assert received == (f"{mark} {masked}",), received
    assert (outcome.status, outcome.text, outcome.error) == (200, f"{mark} {masked}", ""), outcome


@pytest.mark.parametrize(
    ("endpoint", "streamed"),
    _surfaces(("responses", True), ("messages", True)),
)
@pytest.mark.parametrize(("prompt", "masked"), MASKING)
def test_the_caller_receives_a_mask_only_where_no_exception_phrase_covers_the_keyword(
    rig: Rig, endpoint: Endpoint, streamed: bool, prompt: str, masked: str
) -> None:
    mark: Final = marker()
    outcome: Final = send(rig, endpoint, f"{mark} {prompt}", POST_MASK, streamed=streamed)

    assert (outcome.status, outcome.text, outcome.error) == (200, f"{mark} {masked}", ""), outcome
