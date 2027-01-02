import math
from typing import Final

import pytest

from litellm.compression.scoring.bm25 import bm25_score_messages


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
