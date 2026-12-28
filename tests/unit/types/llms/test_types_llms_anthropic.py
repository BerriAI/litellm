from typing import Final

from pydantic import TypeAdapter

from litellm.types.llms.anthropic import AnthropicMessagesRequest


def test_an_anthropic_messages_request_validates_in_a_module_that_imports_none_of_its_content_types() -> None:
    request: Final = {"model": "claude", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}

    assert TypeAdapter(AnthropicMessagesRequest).validate_python(request) == request
