from types import SimpleNamespace

from litellm.llms.anthropic.messages.context_management.editors.compact import (
    _extract_response_text,
)


def test_extract_response_text_empty_choices():
    assert _extract_response_text(SimpleNamespace(choices=[])) is None
