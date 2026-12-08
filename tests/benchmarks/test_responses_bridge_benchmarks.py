from typing import Final, cast

import pytest

from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
    without_repeated_tool_call_turns,
)
from litellm.types.llms.openai import AllMessageValues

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


@pytest.mark.benchmark
def test_pairing_a_large_parallel_tool_batch_whose_outputs_carry_no_call_ids() -> None:
    call_ids: Final = tuple(f"call_{index}" for index in range(PARALLEL_CALLS))
    messages: Final = [
        {"role": "user", "content": "run them all"},
        _call_turn(call_ids),
        *({"role": "tool", "content": "done"} for _ in call_ids),
    ]

    fixed: Final = LiteLLMCompletionResponsesConfig._ensure_tool_results_have_corresponding_tool_calls(
        messages=cast(list[AllMessageValues], messages)
    )

    assert [message_field(message, "tool_call_id") for message in fixed[2:]] == list(call_ids)
