from types import SimpleNamespace

from litellm.llms.bedrock.passthrough.transformation import (
    _with_choice_finish_reason,
)


def test_with_choice_finish_reason_handles_empty_choices():
    chunk = SimpleNamespace(choices=[])
    assert _with_choice_finish_reason(chunk, "stop") is chunk
