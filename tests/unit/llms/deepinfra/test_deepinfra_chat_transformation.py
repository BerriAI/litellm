import asyncio
import copy
import json
import os
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add litellm to path
import litellm


def test_deepseek_supported_openai_params(monkeypatch):
    """
    Test "reasoning_effort" is an openai param supported for the DeepSeek model on deepinfra
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    # Ensure we're using the local model cost map
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    supported_openai_params = DeepInfraConfig().get_supported_openai_params(
        model="deepinfra/deepseek-ai/DeepSeek-V3.1"
    )
    print(supported_openai_params)
    assert "reasoning_effort" in supported_openai_params


def test_deepinfra_tool_message_content_transformation():
    """
    Test that DeepInfra transforms tool message content from array to string.

    This fixes the issue where LibreChat sends tool messages with content as an array:
    {"role": "tool", "content": [{"type": "text", "text": "20"}]}

    DeepInfra requires content to be a string, so we transform it to:
    {"role": "tool", "content": "20"}

    Related to issue #13982
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config = DeepInfraConfig()

    # Test case 1: Simple single text item in array (common case from LibreChat)
    messages_with_array_content = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"input": "10 + 10"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "calculator",
            "content": [{"type": "text", "text": "20"}],  # Array format from LibreChat
        },
    ]

    transformed_messages = config.transform_messages(
        messages=messages_with_array_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    # Verify the tool message content was converted to string
    tool_message = transformed_messages[2]
    assert tool_message["role"] == "tool"
    assert isinstance(tool_message["content"], str)
    assert tool_message["content"] == "20"
    print(f"✓ Test case 1 passed: {tool_message['content']}")

    # Test case 2: Complex content array (multiple items)
    messages_with_complex_content = [
        {"role": "user", "content": "Test"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_456",
                    "type": "function",
                    "function": {"name": "test", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_456",
            "content": [
                {"type": "text", "text": "Result 1"},
                {"type": "text", "text": "Result 2"},
            ],
        },
    ]

    transformed_messages_complex = config.transform_messages(
        messages=messages_with_complex_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    tool_message_complex = transformed_messages_complex[2]
    assert tool_message_complex["role"] == "tool"
    assert isinstance(tool_message_complex["content"], str)
    # For complex content, it should be JSON stringified
    parsed_content = json.loads(tool_message_complex["content"])
    assert len(parsed_content) == 2
    assert parsed_content[0]["text"] == "Result 1"
    print(f"✓ Test case 2 passed: {tool_message_complex['content']}")

    # Test case 3: Tool message with string content (should remain unchanged)
    messages_with_string_content = [
        {"role": "user", "content": "Test"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_789",
                    "type": "function",
                    "function": {"name": "test", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_789",
            "content": "Simple string result",  # Already a string
        },
    ]

    transformed_messages_string = config.transform_messages(
        messages=messages_with_string_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    tool_message_string = transformed_messages_string[2]
    assert tool_message_string["role"] == "tool"
    assert isinstance(tool_message_string["content"], str)
    assert tool_message_string["content"] == "Simple string result"
    print(f"✓ Test case 3 passed: {tool_message_string['content']}")

    print("\n✅ All DeepInfra tool message transformation tests passed!")


@pytest.mark.asyncio
async def test_deepinfra_tool_message_content_transformation_async():
    """
    Test that DeepInfra transforms tool message content from array to string in async mode.

    This ensures the async path works correctly when is_async=True.

    Related to issue #13982
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config = DeepInfraConfig()

    # Test async transformation with tool message containing array content
    messages_with_array_content = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"input": "10 + 10"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "calculator",
            "content": [{"type": "text", "text": "20"}],  # Array format from LibreChat
        },
    ]

    # Call with is_async=True
    transformed_messages = await config.transform_messages(
        messages=messages_with_array_content,
        model="deepinfra/Qwen/Qwen3-235B-A22B",
        is_async=True,
    )

    # Verify the tool message content was converted to string
    tool_message = transformed_messages[2]
    assert tool_message["role"] == "tool"
    assert isinstance(tool_message["content"], str)
    assert tool_message["content"] == "20"
    print(f"✓ Async test passed: {tool_message['content']}")

    print("\n✅ DeepInfra async tool message transformation test passed!")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_deepinfra_request_stringifies_tool_content_without_touching_the_callers_message(is_async: bool) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config: Final = DeepInfraConfig()
    messages: Final = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "20"}]},
    ]
    messages_before: Final = copy.deepcopy(messages)
    request_kwargs: Final = {
        "model": "deepseek-ai/DeepSeek-V3.2",
        "messages": messages,
        "optional_params": {},
        "litellm_params": {},
        "headers": {},
    }

    body: Final = (
        await config.async_transform_request(**request_kwargs)
        if is_async
        else config.transform_request(**request_kwargs)
    )

    assert body["messages"][2]["content"] == "20"
    assert messages == messages_before


@pytest.mark.parametrize(
    "model",
    (
        "deepseek-ai/DeepSeek-V4-Pro",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "moonshotai/Kimi-K3",
    ),
)
def test_deepinfra_reasoning_models_support_and_forward_reasoning_effort(
    model: str, local_model_cost_map: None
) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config: Final = DeepInfraConfig()
    assert litellm.supports_reasoning(model=model, custom_llm_provider="deepinfra") is True
    assert "reasoning_effort" in config.get_supported_openai_params(model=model)
    mapped: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert mapped == {"reasoning_effort": "low"}


def test_deepinfra_forwards_documented_seed() -> None:
    from litellm.utils import get_optional_params

    optional_params: Final = get_optional_params(
        model="meta-llama/Llama-3.3-70B-Instruct",
        custom_llm_provider="deepinfra",
        seed=7,
    )

    assert optional_params.get("seed") == 7, f"seed was not forwarded to DeepInfra: {optional_params}"


@pytest.mark.parametrize("seed", [0, 2**31 - 1, "7", 7.0, True])
def test_deepinfra_forwards_a_seed_in_the_supported_range(seed: object) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    optional_params: Final = DeepInfraConfig().map_openai_params(
        non_default_params={"seed": seed},
        optional_params={},
        model="meta-llama/Llama-3.3-70B-Instruct",
        drop_params=False,
    )

    assert optional_params == {"seed": seed}


UNSUPPORTED_SEEDS: Final = ("abc", 7.5, [7], 2**31, -1)


@pytest.mark.parametrize("seed", UNSUPPORTED_SEEDS)
def test_deepinfra_rejects_a_seed_outside_the_supported_range(seed: object) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig
    from litellm.utils import UnsupportedParamsError

    with pytest.raises(UnsupportedParamsError):
        DeepInfraConfig().map_openai_params(
            non_default_params={"seed": seed},
            optional_params={},
            model="meta-llama/Llama-3.3-70B-Instruct",
            drop_params=False,
        )


@pytest.mark.parametrize("seed", UNSUPPORTED_SEEDS)
def test_deepinfra_drops_a_seed_outside_the_supported_range_with_drop_params(seed: object) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    optional_params: Final = DeepInfraConfig().map_openai_params(
        non_default_params={"seed": seed, "max_tokens": 5},
        optional_params={},
        model="meta-llama/Llama-3.3-70B-Instruct",
        drop_params=True,
    )

    assert optional_params == {"max_tokens": 5}


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("seed", UNSUPPORTED_SEEDS)
def test_deepinfra_passes_any_seed_as_is_with_allowed_openai_params(seed: object, drop_params: bool) -> None:
    optional_params: Final = litellm.utils.get_optional_params(
        model="meta-llama/Llama-3.3-70B-Instruct",
        custom_llm_provider="deepinfra",
        seed=seed,
        drop_params=drop_params,
        allowed_openai_params=["seed"],
    )

    assert optional_params["seed"] == seed


@pytest.mark.parametrize("seed", UNSUPPORTED_SEEDS)
def test_deepinfra_rejects_a_seed_outside_the_supported_range_through_get_optional_params(seed: object) -> None:
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        litellm.utils.get_optional_params(
            model="meta-llama/Llama-3.3-70B-Instruct",
            custom_llm_provider="deepinfra",
            seed=seed,
        )
