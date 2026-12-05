from copy import deepcopy
from typing import Final

import pytest

from litellm.llms.nvidia_nim.chat.transformation import NvidiaNimConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionThinkingBlock,
)

_MODEL: Final = "thinkingmachines/inkling-2-small"
_THINKING: Final = "Check the weather in Taipei."
_TOOL_CALL: Final[ChatCompletionAssistantToolCall] = {
    "id": "toolu_taipei",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Taipei","unit":"celsius"}'},
}
_THINKING_BLOCK: Final[ChatCompletionThinkingBlock] = {
    "type": "thinking",
    "thinking": _THINKING,
    "signature": "",
}
_ASSISTANT: Final[ChatCompletionAssistantMessage] = {
    "role": "assistant",
    "content": None,
    "reasoning_content": _THINKING,
    "thinking_blocks": [_THINKING_BLOCK],
    "tool_calls": [_TOOL_CALL],
}
_EXPECTED: Final[ChatCompletionAssistantMessage] = {
    "role": "assistant",
    "content": None,
    "reasoning_content": _THINKING,
    "tool_calls": [_TOOL_CALL],
}


@pytest.mark.asyncio()
async def test_transform_messages_drops_thinking_blocks_and_keeps_reasoning_and_tool_calls() -> None:
    messages: Final[list[AllMessageValues]] = [deepcopy(_ASSISTANT)]
    sent: Final[list[AllMessageValues]] = deepcopy(messages)
    config: Final = NvidiaNimConfig()
    transform: Final = config._transform_messages  # pyright: ignore[reportPrivateUsage]  # override under test
    synced: Final = transform(messages, _MODEL, is_async=False)
    asynced: Final = await transform(messages, _MODEL, is_async=True)

    assert (synced, asynced) == ([_EXPECTED], [_EXPECTED])
    assert messages == sent
