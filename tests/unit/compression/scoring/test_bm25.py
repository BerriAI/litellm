import math
import sys
from types import FrameType
from typing import Final

import pytest

from litellm.compression.scoring.bm25 import bm25_score_messages


def _prefix_checks_while_scoring(query: str, messages: list[dict[str, str]]) -> int:
    checks: Final[list[object]] = []

    def count(_frame: FrameType, event: str, called: object) -> None:
        if event == "c_call" and getattr(called, "__name__", "") == "startswith":
            checks.append(called)

    sys.setprofile(count)
    try:
        bm25_score_messages(query, messages)
    finally:
        sys.setprofile(None)
    return len(checks)


def test_a_pasted_log_as_the_query_is_not_compared_with_every_word_of_every_message() -> None:
    log_terms: Final = [f"span_{line:04d}" for line in range(500)]
    messages: Final = [
        {"role": "user", "content": " ".join(f"module_{document}_{word:04d}" for word in range(500))}
        for document in range(4)
    ]

    checks: Final = _prefix_checks_while_scoring(" ".join(log_terms), messages)

    assert checks <= 2 * len(log_terms) * len(messages), checks


def test_a_query_word_counts_each_time_it_appears_and_matches_longer_words_it_starts() -> None:
    messages: Final = [
        {"role": "user", "content": "authentication tokens expire"},
        {"role": "user", "content": "auth header is missing"},
        {"role": "user", "content": "kubernetes ingress"},
    ]

    once: Final = bm25_score_messages("auth", messages)
    twice: Final = bm25_score_messages("auth auth", messages)

    only_the_second_holds_the_word_itself: Final = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1.0)
    assert once == pytest.approx(
        [
            only_the_second_holds_the_word_itself * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / 3)),
            only_the_second_holds_the_word_itself * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 4 / 3)),
            0.0,
        ]
    )
    assert twice == pytest.approx([2 * score for score in once])
