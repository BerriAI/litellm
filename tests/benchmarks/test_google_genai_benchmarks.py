from itertools import chain
from typing import Final

import pytest

from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR

TAKEN_TOOL_CALL_IDS: Final = 1_000
THOUGHT_SIGNATURE_LENGTH: Final = 1_000_000


@pytest.mark.benchmark
def test_transform_contents_numbers_a_signed_id_that_collides_with_many_taken_ids() -> None:
    signature: Final = "s" * THOUGHT_SIGNATURE_LENGTH
    taken_ids: Final = ("x", *(f"x_{number}" for number in range(2, TAKEN_TOOL_CALL_IDS + 1)))
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": call_id, "name": "f", "args": {}}}
                for call_id in (*taken_ids, f"x{THOUGHT_SIGNATURE_SEPARATOR}{signature}")
            ],
        },
    ]

    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)

    calls: Final = tuple(
        chain.from_iterable(message.get("tool_calls") or () for message in messages if message["role"] == "assistant")
    )
    assert tuple(call["id"] for call in calls) == (
        *taken_ids,
        f"x_{TAKEN_TOOL_CALL_IDS + 1}{THOUGHT_SIGNATURE_SEPARATOR}{signature}",
    )
