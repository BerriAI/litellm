from types import SimpleNamespace

from litellm.llms.anthropic.messages.adapters.transformation import (
    AnthropicMessagesAdapter,
)


def test_translate_streaming_openai_response_to_anthropic_empty_choices():
    adapter = AnthropicMessagesAdapter()
    response = SimpleNamespace(choices=[], usage=None)
    result = adapter.translate_streaming_openai_response_to_anthropic(
        response=response,
        current_content_block_index=0,
    )
    assert result["type"] == "content_block_delta"
    assert result["delta"]["text"] == ""
