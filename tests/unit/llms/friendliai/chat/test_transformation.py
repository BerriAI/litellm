from typing import Final

from litellm.llms.friendliai.chat.transformation import FriendliaiChatConfig
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.types.llms.openai import AllMessageValues

_TOOL_CALLS: Final = [
    {"id": "toolu_01", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "echo hi"}'}}
]


def _replayed_thinking_tool_turn() -> list[AllMessageValues]:
    return [
        {"role": "user", "content": "run echo hi"},
        {
            "role": "assistant",
            "thinking_blocks": [{"type": "thinking", "thinking": "run the Bash tool", "signature": ""}],
            "tool_calls": _TOOL_CALLS,
            "reasoning_content": "run the Bash tool",
            "provider_specific_fields": {},
        },
        {"role": "tool", "tool_call_id": "toolu_01", "content": "hi"},
    ]


async def test_transform_request_drops_internal_fields_friendliai_rejects():
    messages: Final = _replayed_thinking_tool_turn()
    config: Final = FriendliaiChatConfig()

    sync_request: Final = config.transform_request(
        model="zai-org/GLM-5.3", messages=messages, optional_params={}, litellm_params={}, headers={}
    )
    async_request: Final = await config.async_transform_request(
        model="zai-org/GLM-5.3", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    expected_assistant: Final = {
        "role": "assistant",
        "tool_calls": _TOOL_CALLS,
        "reasoning_content": "run the Bash tool",
    }
    assert sync_request["messages"] == async_request["messages"] == [messages[0], expected_assistant, messages[2]]
    assert messages == _replayed_thinking_tool_turn()


def test_get_supported_openai_params_excludes_unsupported_and_includes_reasoning_effort() -> None:
    params: Final = FriendliaiChatConfig().get_supported_openai_params(model="zai-org/GLM-5.4")

    assert "web_search_options" not in params
    assert "prompt_cache_key" in params
    assert "reasoning_effort" in params


def test_responses_bridge_drops_derived_web_search_options_for_friendliai() -> None:
    assert (
        LiteLLMCompletionResponsesConfig._should_drop_derived_web_search_options(
            model="zai-org/GLM-5.4",
            custom_llm_provider="friendliai",
        )
        is True
    )


def test_map_openai_params_forwards_reasoning_effort_and_drops_unsupported_params() -> None:
    mapped: Final = FriendliaiChatConfig().map_openai_params(
        non_default_params={
            "reasoning_effort": "low",
            "web_search_options": {"search_context_size": "medium"},
            "prompt_cache_key": "cache-key-1",
        },
        optional_params={},
        model="zai-org/GLM-5.4",
        drop_params=True,
    )

    assert mapped == {"reasoning_effort": "low", "prompt_cache_key": "cache-key-1"}
