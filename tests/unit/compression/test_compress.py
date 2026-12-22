"""
Unit tests for litellm.compression.compress helpers.

get_protected_indices is the shared policy for which messages a compressor may
never rewrite. It is consumed by compress() and by the Headroom guardrail, so
the two agree on what "never compress this" means.
"""

import json
from typing import Final

import httpx
import pytest
import respx

from litellm.compression.compress import compress, get_protected_indices
from litellm.types.utils import CallTypes


def test_protects_system_last_user_and_last_assistant():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "newer question"},
        {"role": "assistant", "content": "newer answer"},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 4, 5]


def test_history_is_not_protected():
    messages = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "tool", "tool_call_id": "t1", "content": "old tool output"},
        {"role": "user", "content": "live instruction"},
    ]

    protected = sorted(get_protected_indices(messages))

    assert protected == [1, 3]
    # The tool row and the older user turn stay compressible; protection that
    # covered everything would make compression a no-op.
    assert 0 not in protected
    assert 2 not in protected


def test_every_system_row_is_protected():
    messages = [
        {"role": "system", "content": "first"},
        {"role": "user", "content": "q"},
        {"role": "system", "content": "second, injected mid conversation"},
        {"role": "user", "content": "live"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 2, 3]


def test_no_user_or_assistant_rows():
    assert sorted(get_protected_indices([{"role": "system", "content": "sys"}])) == [0]
    assert get_protected_indices([]) == ()


def test_rows_before_last_cache_control_breakpoint_are_protected():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        {
            "role": "assistant",
            "content": "old answer",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "large file body"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "cached turn", "cache_control": {"type": "ephemeral"}}],
        },
        {
            "role": "assistant",
            "content": "ack",
            "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t2", "content": "later tool output"},
        {"role": "user", "content": "live instruction"},
    ]

    protected = sorted(get_protected_indices(messages))

    assert protected == [0, 1, 2, 3, 4, 5, 7]
    assert 6 not in protected


def test_cache_control_directly_on_message_protects_prefix():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "before", "content": "large file body"},
        {"role": "user", "content": "old question"},
        {
            "role": "tool",
            "tool_call_id": "marked",
            "content": "cached tool",
            "cache_control": {"type": "ephemeral"},
        },
        {"role": "tool", "tool_call_id": "after", "content": "later tool output"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "live instruction"},
    ]

    protected = sorted(get_protected_indices(messages))

    assert 1 in protected
    assert 3 in protected
    assert 4 not in protected


def test_no_cache_control_leaves_history_compressible():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "tool", "tool_call_id": "t1", "content": "large file body"},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 2, 4]


def test_non_mapping_content_parts_are_not_cache_control():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": ["not", "a", "dict"]},
        {"role": "assistant", "content": "old answer"},
        {"role": "tool", "tool_call_id": "t1", "content": "plain string"},
        {"role": "user", "content": "live instruction"},
    ]

    protected = sorted(get_protected_indices(messages))

    assert protected == [0, 2, 4]
    assert 1 not in protected
    assert 3 not in protected


def test_mid_history_cache_control_part_is_protected():
    messages = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a large cached tool result", "cache_control": {"type": "ephemeral"}},
            ],
        },
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 1, 2, 3, 4]


def test_cache_control_directly_on_message_is_protected():
    messages = [
        {"role": "user", "content": "old question", "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 1, 2]


def test_cache_control_protection_does_not_duplicate_already_protected_rows():
    # The last user row is already protected by role; marking it too must not
    # produce a duplicate index.
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "live", "cache_control": {"type": "ephemeral"}},
    ]

    protected = get_protected_indices(messages)

    assert sorted(protected) == [0, 1]
    assert len(protected) == len(set(protected))


def test_content_that_is_not_a_list_of_mappings_is_not_treated_as_cache_control():
    # Defensive: a plain string content, or a list of non-dict items, must not
    # raise or be misread as carrying a breakpoint.
    messages = [
        {"role": "assistant", "content": "plain string content"},
        {"role": "user", "content": ["not", "a", "dict", "list"]},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 2]


def test_compress_keeps_part_level_cache_control_row_verbatim():
    stale_log = {"role": "user", "content": [{"type": "text", "text": "stale log line " * 2000}]}
    pinned = {
        "role": "user",
        "content": [
            {"type": "text", "text": "cached tool result " * 2000, "cache_control": {"type": "ephemeral"}},
        ],
    }
    messages = [
        pinned,
        {"role": "assistant", "content": "old answer"},
        stale_log,
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "live instruction"},
    ]

    result = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
    )

    assert len(result["messages"]) == len(messages)
    assert result["messages"][0] == pinned
    assert result["messages"][2] != stale_log
    assert len(result["cache"]) >= 1


@pytest.mark.respx(assert_all_called=True)
def test_embedding_scorer(respx_mock: respx.MockRouter) -> None:
    auth_context: Final = "Authentication code " * 2000
    recipe_context: Final = "Unrelated cooking recipes " * 2000
    route: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                    {"object": "embedding", "index": 1, "embedding": [0.9, 0.1]},
                    {"object": "embedding", "index": 2, "embedding": [0.0, 1.0]},
                    {"object": "embedding", "index": 3, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )
    )

    result: Final = compress(
        [
            {"role": "user", "content": auth_context},
            {"role": "user", "content": recipe_context},
            {"role": "user", "content": "Fix auth"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=1000,
        embedding_model="text-embedding-3-small",
        embedding_model_params={"api_key": "sk-test"},
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "text-embedding-3-small",
        "input": [
            "Fix auth",
            auth_context[:15000] + "\n...\n" + auth_context[-15000:],
            recipe_context[:15000] + "\n...\n" + recipe_context[-15000:],
            "Fix auth",
        ],
    }
    assert result["messages"] == [
        {"role": "user", "content": auth_context},
        {
            "role": "user",
            "content": (
                "[Compressed: message_1 — 1 lines, text. Use litellm_content_retrieve tool to get full content.]"
            ),
        },
        {"role": "user", "content": "Fix auth"},
    ]
    assert result["cache"] == {"message_1": recipe_context}


def test_developer_role_is_protected() -> None:
    messages: Final = [
        {"role": "developer", "content": "Follow repo rules"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "live instruction"},
    ]

    assert sorted(get_protected_indices(messages)) == [0, 2, 3]


@pytest.mark.parametrize("call_type", [CallTypes.responses, CallTypes.aresponses, "responses", "aresponses"])
def test_compress_responses_api_agent_history(call_type: CallTypes | str) -> None:
    old_file_output: Final = "# legacy_recipes.py\n" + ("def bake_cake():\n    return 'sugar'\n" * 600)
    old_list_output: Final = "unrelated gardening tips " * 600
    old_assistant_text: Final = "Here is a long summary about gardening and baking. " * 400
    reasoning_item: Final = {
        "type": "reasoning",
        "id": "rs_123",
        "encrypted_content": "opaque_blob",
        "summary": [{"type": "summary_text", "text": "Checking legacy recipes"}],
    }
    fn_call_1: Final = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": '{"path": "legacy_recipes.py"}',
        "status": "completed",
    }
    fn_call_2: Final = {
        "type": "function_call",
        "id": "fc_2",
        "call_id": "call_2",
        "name": "search_notes",
        "arguments": '{"q": "garden"}',
        "status": "completed",
    }
    developer_msg: Final = {"role": "developer", "content": "You are a coding assistant."}
    latest_assistant: Final = {
        "type": "message",
        "id": "msg_latest",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Done checking.", "annotations": []}],
    }
    live_user: Final = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Fix the authentication token verification bug."}],
    }

    history: Final = [
        developer_msg,
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check recipes " * 400}]},
        reasoning_item,
        fn_call_1,
        {"type": "function_call_output", "call_id": "call_1", "output": old_file_output},
        fn_call_2,
        {
            "type": "function_call_output",
            "call_id": "call_2",
            "output": [{"type": "input_text", "text": old_list_output}],
        },
        {
            "type": "message",
            "id": "msg_old",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": old_assistant_text, "annotations": []}],
        },
        latest_assistant,
        live_user,
    ]

    result: Final = compress(
        messages=history,
        model="gpt-4o",
        call_type=call_type,
        compression_trigger=500,
        compression_target=80,
    )

    assert len(result["messages"]) == len(history)
    assert result["compressed_tokens"] < result["original_tokens"]
    assert result["compression_ratio"] > 0.0

    # Protected & structural Responses items stay verbatim
    assert result["messages"][0] == developer_msg
    assert result["messages"][2] == reasoning_item
    assert result["messages"][3] == fn_call_1
    assert result["messages"][5] == fn_call_2
    assert result["messages"][8] == latest_assistant
    assert result["messages"][9] == live_user

    # Structured user message preserves input_text block shape
    stubbed_user = result["messages"][1]
    assert stubbed_user["role"] == "user"
    assert isinstance(stubbed_user["content"], list)
    assert stubbed_user["content"][0]["type"] == "input_text"
    assert "litellm_content_retrieve" in stubbed_user["content"][0]["text"]

    # String function_call_output stubs `output` without adding illegal `content`
    stubbed_fn_out_1 = result["messages"][4]
    assert stubbed_fn_out_1["type"] == "function_call_output"
    assert stubbed_fn_out_1["call_id"] == "call_1"
    assert "content" not in stubbed_fn_out_1
    assert isinstance(stubbed_fn_out_1["output"], str)
    assert "legacy_recipes.py" in stubbed_fn_out_1["output"]
    assert result["cache"]["legacy_recipes.py"] == old_file_output

    # List function_call_output preserves list[input_text] shape
    stubbed_fn_out_2 = result["messages"][6]
    assert stubbed_fn_out_2["type"] == "function_call_output"
    assert stubbed_fn_out_2["call_id"] == "call_2"
    assert "content" not in stubbed_fn_out_2
    assert isinstance(stubbed_fn_out_2["output"], list)
    assert stubbed_fn_out_2["output"][0]["type"] == "input_text"
    assert "litellm_content_retrieve" in stubbed_fn_out_2["output"][0]["text"]

    # Older structured assistant message preserves output_text block shape
    stubbed_asst = result["messages"][7]
    assert stubbed_asst["role"] == "assistant"
    assert isinstance(stubbed_asst["content"], list)
    assert stubbed_asst["content"][0]["type"] == "output_text"
    assert stubbed_asst["content"][0]["annotations"] == []
    assert "litellm_content_retrieve" in stubbed_asst["content"][0]["text"]

    # Retrieval tool uses flat Responses API function tool schema (no nested `function` key)
    assert len(result["tools"]) == 1
    tool = result["tools"][0]
    assert tool["type"] == "function"
    assert tool["name"] == "litellm_content_retrieve"
    assert "function" not in tool
    assert set(tool["parameters"]["properties"]["key"]["enum"]) == set(result["cache"].keys())


def test_compress_responses_api_below_trigger_passes_through() -> None:
    history: Final = [
        {"role": "developer", "content": "Short system prompt"},
        {"type": "function_call", "call_id": "call_1", "name": "ping", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "pong"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
    ]

    result: Final = compress(
        messages=history,
        model="claude-sonnet-4-5",
        call_type=CallTypes.responses,
        compression_trigger=1000,
    )

    assert result["messages"] == history
    assert result["cache"] == {}
    assert result["tools"] == []
    assert result["compression_skipped_reason"] == "below_trigger"
    assert result["original_tokens"] > 0
    assert result["compressed_tokens"] == result["original_tokens"]


def test_compress_responses_api_truncates_relevant_function_call_output() -> None:
    relevant_lines: Final = "\n".join(
        f"auth_token_check_line_{i}: verify authentication token signature" for i in range(400)
    )
    history: Final = [
        {"type": "function_call", "call_id": "call_auth", "name": "read_file", "arguments": '{"path": "auth.py"}'},
        {"type": "function_call_output", "call_id": "call_auth", "output": relevant_lines},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix auth_token_check"}]},
    ]

    result: Final = compress(
        messages=history,
        model="gpt-4o",
        call_type=CallTypes.responses,
        compression_trigger=100,
        compression_target=300,
    )

    truncated_out = result["messages"][1]
    assert truncated_out["type"] == "function_call_output"
    assert truncated_out["call_id"] == "call_auth"
    assert "content" not in truncated_out
    assert isinstance(truncated_out["output"], str)
    assert "...[truncated for context window]..." in truncated_out["output"]
    assert result["compressed_tokens"] < result["original_tokens"]


def test_compress_responses_api_counts_reasoning_encrypted_content() -> None:
    encrypted_blob: Final = " ".join(f"enc_block_{i}_payload" for i in range(200))
    reasoning_item: Final = {
        "type": "reasoning",
        "id": "rs_enc",
        "summary": [],
        "encrypted_content": encrypted_blob,
    }
    history: Final = [
        {"role": "developer", "content": "Be helpful."},
        reasoning_item,
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": " ".join(f"garden_note_{i}" for i in range(120))}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix auth bug"}]},
    ]

    result: Final = compress(
        messages=history,
        model="gpt-4o",
        call_type=CallTypes.responses,
        compression_trigger=800,
        compression_target=100,
    )

    assert result.get("compression_skipped_reason") is None
    assert result["original_tokens"] >= 800
    assert result["messages"][1] == reasoning_item
    assert result["compressed_tokens"] < result["original_tokens"]


def test_compress_responses_api_preserves_structured_content_for_refusal_only_assistant() -> None:
    long_refusal: Final = " ".join(f"policy_refusal_detail_{i}" for i in range(200))
    history: Final = [
        {"role": "developer", "content": "Be helpful."},
        {
            "type": "message",
            "id": "msg_refusal",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": long_refusal}],
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Latest reply", "annotations": []}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix auth bug"}]},
    ]

    result: Final = compress(
        messages=history,
        model="gpt-4o",
        call_type=CallTypes.responses,
        compression_trigger=200,
        compression_target=80,
    )

    stubbed_refusal = result["messages"][1]
    assert stubbed_refusal["role"] == "assistant"
    assert isinstance(stubbed_refusal["content"], list)
    assert stubbed_refusal["content"][0]["type"] == "output_text"
    assert stubbed_refusal["content"][0]["annotations"] == []
    assert "litellm_content_retrieve" in stubbed_refusal["content"][0]["text"]
