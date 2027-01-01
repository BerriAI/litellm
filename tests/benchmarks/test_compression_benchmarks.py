from typing import Final

import pytest

from litellm.compression.scoring.bm25 import bm25_score_messages

_PASTED_LOG: Final = " ".join(f"span_{line:04d} worker_{line % 7} exited" for line in range(800))
_HISTORY: Final = [
    {"role": "user", "content": " ".join(f"module_{message}_{word:04d}" for word in range(1500))}
    for message in range(12)
] + [{"role": "user", "content": "span_0001 exited early"}]


@pytest.mark.benchmark
def test_bm25_ranks_a_history_against_a_pasted_log() -> None:
    scores: Final = bm25_score_messages(_PASTED_LOG, _HISTORY)

    assert [score > 0 for score in scores] == [False] * 12 + [True]
