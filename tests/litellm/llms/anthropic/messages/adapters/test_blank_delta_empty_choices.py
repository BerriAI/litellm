from types import SimpleNamespace

from litellm.llms.anthropic.messages.adapters.streaming_iterator import (
    _is_blank_delta,
)


def test_is_blank_delta_handles_empty_choices():
    chunk = SimpleNamespace(choices=[])
    assert _is_blank_delta(chunk) is True
