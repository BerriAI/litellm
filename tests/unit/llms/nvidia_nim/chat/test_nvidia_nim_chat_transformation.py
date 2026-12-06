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
_THINKING_ONLY: Final[ChatCompletionAssistantMessage] = {
    "role": "assistant",
    "content": None,
    "thinking_blocks": [_THINKING_BLOCK],
}
_THINKING_ONLY_EXPECTED: Final[ChatCompletionAssistantMessage] = {
    "role": "assistant",
    "content": "",
}


async def _transformed(
    message: ChatCompletionAssistantMessage,
) -> tuple[list[AllMessageValues], list[AllMessageValues], list[AllMessageValues], list[AllMessageValues]]:
    messages: Final[list[AllMessageValues]] = [deepcopy(message)]
    sent: Final[list[AllMessageValues]] = deepcopy(messages)
    config: Final = NvidiaNimConfig()
    transform: Final = config._transform_messages  # pyright: ignore[reportPrivateUsage]  # override under test
    synced: Final = transform(messages, _MODEL, is_async=False)
    asynced: Final = await transform(messages, _MODEL, is_async=True)
    return synced, asynced, messages, sent


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("message", "expected"),
    (
        (_ASSISTANT, _EXPECTED),
        (_THINKING_ONLY, _THINKING_ONLY_EXPECTED),
    ),
    ids=("tool-call", "thinking-only"),
)
async def test_transform_messages_drops_thinking_blocks_and_keeps_reasoning_and_tool_calls(
    message: ChatCompletionAssistantMessage,
    expected: ChatCompletionAssistantMessage,
) -> None:
    synced, asynced, messages, sent = await _transformed(message)

    assert (synced, asynced) == ([expected], [expected])
    assert messages == sent
