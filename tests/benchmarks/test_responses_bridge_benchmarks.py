from typing import Final

import pytest

from litellm.responses.litellm_completion_transformation.transformation import without_repeated_tool_call_turns

PARALLEL_CALLS: Final = 3000


def _call_turn(call_ids: tuple[str, ...]) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "shell", "arguments": "{}"}} for call_id in call_ids
        ],
    }


@pytest.mark.benchmark
def test_dropping_a_resent_large_parallel_tool_batch_from_stored_history() -> None:
    call_ids: Final = tuple(f"call_{index}" for index in range(PARALLEL_CALLS))
    call_turn: Final = _call_turn(call_ids)
    outputs: Final = tuple({"role": "tool", "tool_call_id": call_id, "content": "done"} for call_id in call_ids)
    history: Final = (
        {"role": "user", "content": "run them all"},
        call_turn,
        *outputs,
        call_turn,
        *outputs,
        {"role": "assistant", "content": "All done."},
    )

    kept: Final = without_repeated_tool_call_turns(history)

    assert kept == (*history[: 2 + PARALLEL_CALLS], *history[3 + PARALLEL_CALLS :])
