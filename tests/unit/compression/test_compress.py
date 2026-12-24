"""
Unit tests for litellm.compression.compress helpers.

get_protected_indices is the shared policy for which messages a compressor may
never rewrite. It is consumed by compress() and by the Headroom guardrail, so
the two agree on what "never compress this" means.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.compression.compress import compress, get_protected_indices
from litellm.litellm_core_utils import get_llm_provider_logic
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.types.utils import CallTypes
from tests.unit.conftest import write_cost_map_field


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
        embedding_model_params={"api_key": "<API_KEY>"},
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


_TURN_ONE: Final = (
    {"role": "user", "content": "Gardening notes: tomatoes need sun. " * 300},
    {"role": "assistant", "content": "Noted."},
    {"role": "user", "content": "Astronomy notes: Jupiter has a storm. " * 300},
    {"role": "assistant", "content": "Noted."},
    {"role": "user", "content": "Call get_weather for the capital of France."},
)
_MODEL_TURN: Final = {
    "role": "assistant",
    "content": None,
    "thinking_blocks": [{"type": "thinking", "thinking": "Paris.", "signature": "sig"}],
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
}
_TOOL_RESULT: Final = {"role": "tool", "tool_call_id": "call_1", "content": "Rainy all week in Paris. " * 300}
_SHORT_TOOL_RESULT: Final = {"role": "tool", "tool_call_id": "call_1", "content": "Rainy all week in Paris."}


@pytest.mark.parametrize(
    ("binding_row", "model", "custom_llm_provider", "thinking_block_binding"),
    [
        ("gpt-4o", "openai/gpt-4o", None, None),
        ("azure/gpt-4o", "azure/gpt-4o", None, None),
        ("azure/gpt-4o", "gpt-4o", "azure", None),
        ("azure/gpt-4o", "gpt-4o", None, True),
    ],
)
def test_chat_completions_follow_up_keeps_the_history_before_replayed_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch,
    binding_row: str,
    model: str,
    custom_llm_provider: str | None,
    thinking_block_binding: bool | None,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", False)
    write_cost_map_field(monkeypatch, binding_row, "supports_thinking_block_binding", True)

    first: Final = compress(
        list(_TURN_ONE),
        model=model,
        compression_trigger=2000,
        compression_target=1000,
        custom_llm_provider=custom_llm_provider,
        thinking_block_binding=thinking_block_binding,
    )
    second: Final = compress(
        [*_TURN_ONE, _MODEL_TURN, _SHORT_TOOL_RESULT],
        model=model,
        compression_trigger=2000,
        compression_target=1000,
        custom_llm_provider=custom_llm_provider,
        thinking_block_binding=thinking_block_binding,
    )

    assert first["cache"]
    assert second["messages"] == [*first["messages"], _MODEL_TURN, _SHORT_TOOL_RESULT]
    assert second["compressed_tokens"] == token_counter(model=model, messages=second["messages"])
    assert second["compressed_tokens"] < second["original_tokens"]
    assert second["cache"] == first["cache"]
    assert second["tools"] == first["tools"]


@pytest.mark.parametrize(
    ("unbound_model", "cost_map_binding", "thinking_block_binding"),
    [
        ("gpt-4o", False, None),
        ("a-deployment-alias-no-provider-resolves", False, None),
        ("gpt-4o", True, False),
    ],
)
def test_follow_up_on_a_model_that_does_not_bind_thinking_compresses_as_before_and_keeps_its_thinking(
    monkeypatch: pytest.MonkeyPatch, unbound_model: str, cost_map_binding: bool, thinking_block_binding: bool | None
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", cost_map_binding)

    unbound: Final = compress(
        [*_TURN_ONE, _MODEL_TURN, _TOOL_RESULT],
        model=unbound_model,
        compression_trigger=2000,
        compression_target=1000,
        thinking_block_binding=thinking_block_binding,
    )

    assert _TOOL_RESULT not in unbound["messages"]
    assert _MODEL_TURN in unbound["messages"]
    assert "replayed_thinking_dropped" not in unbound


def _replays_any_thinking(messages: Sequence[Mapping[str, object]]) -> bool:
    return any(
        message.get("thinking_blocks")
        or (
            isinstance(message.get("content"), list)
            and any(
                isinstance(block, Mapping) and block.get("type") in ("thinking", "redacted_thinking")
                for block in message["content"]
            )
        )
        for message in messages
    )


@pytest.mark.parametrize(
    "thinking_block",
    [
        {"type": "thinking", "thinking": "Paris.", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
    ],
)
def test_bound_thinking_is_dropped_once_the_history_kept_with_it_is_over_the_trigger(
    monkeypatch: pytest.MonkeyPatch, thinking_block: dict[str, str]
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    messages: Final = [
        {"role": "user", "content": "Short question about the weather."},
        {"role": "assistant", "content": "Sure."},
        {"role": "user", "content": "Call get_weather for Paris."},
        {
            "role": "assistant",
            "content": [
                thinking_block,
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny. " * 3000}]},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
    )

    assert result["cache"]
    assert not _replays_any_thinking(result["messages"])
    assert result["messages"][-1] == messages[-1]


def _tool_round(call_id: str, output: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": f"Reading {call_id}.", "signature": f"sig-{call_id}"},
                {"type": "tool_use", "id": call_id, "name": "read_file", "input": {"path": call_id}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]},
    )


def test_bound_thinking_is_dropped_when_that_lets_a_long_session_compress_under_the_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    messages: Final = [
        {"role": "user", "content": "Project notes: the lexer splits text and the reporter emails a summary. " * 120},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Read the three files and tell me which one defines the parser."},
        *_tool_round("toolu_1", "def tokenize(text): return text.split() # lexer module. " * 150),
        *_tool_round("toolu_2", "SELECT name FROM users WHERE active = 1; -- reporting job. " * 150),
        *_tool_round("toolu_3", "def parse(tokens): return Tree(tokens)"),
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=2000,
        compression_target=700,
    )

    assert result["cache"]
    assert result["compressed_tokens"] <= 2000 < token_counter(model="gpt-4o", messages=messages)
    assert result["replayed_thinking_dropped"] is True
    assert not _replays_any_thinking(result["messages"])

    next_turn: Final = compress(
        [*messages, *_tool_round("toolu_4", "class Tree: pass  # the parser's output. " * 400)],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=2000,
        compression_target=700,
    )

    assert not _replays_any_thinking(next_turn["messages"])


@pytest.mark.parametrize(
    "model_turn",
    [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Paris.", "signature": "sig"},
                {"type": "text", "text": "Rainy."},
            ],
        },
        {
            "role": "assistant",
            "content": "Rainy.",
            "thinking_blocks": [{"type": "thinking", "thinking": "Paris.", "signature": "sig"}],
        },
    ],
)
def test_chat_completions_replayed_thinking_is_dropped_in_either_shape(
    monkeypatch: pytest.MonkeyPatch, model_turn: dict[str, object]
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)

    result: Final = compress(
        [
            {"role": "user", "content": "Gardening notes: tomatoes need sun. " * 30},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Is it raining in Paris?"},
            model_turn,
            {"role": "user", "content": "And tomorrow? " + "Rainy all week in Paris. " * 400},
        ],
        model="gpt-4o",
        compression_trigger=2000,
        compression_target=1000,
    )

    assert result["cache"]
    assert not _replays_any_thinking(result["messages"])


def test_history_a_moved_cache_marker_still_covers_is_sent_as_the_marked_turn_sent_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    history: Final = list(_TURN_ONE[:-1])
    marked_question: Final = {
        "role": "user",
        "content": [{"type": "text", "text": "Call get_weather for Paris.", "cache_control": {"type": "ephemeral"}}],
    }
    model_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Paris.", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    marked_tool_result: Final = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": "Sunny",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    unmarked_question: Final = {"role": "user", "content": [{"type": "text", "text": "Call get_weather for Paris."}]}

    first: Final = compress(
        [*history, marked_question],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=2000,
        compression_target=1000,
    )
    second: Final = compress(
        [*history, unmarked_question, model_turn, marked_tool_result],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=2000,
        compression_target=1000,
    )

    assert first["messages"] == [*history, marked_question]
    assert second["messages"] == [*history, unmarked_question, model_turn, marked_tool_result]
    assert second["compressed_tokens"] == second["original_tokens"]
    assert second["compression_skipped_reason"] == "replayed_thinking"


def test_bound_thinking_past_the_trigger_is_dropped_even_when_nothing_is_left_to_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    tool_use: Final = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
    tool_result: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny. " * 3000}],
    }

    result: Final = compress(
        [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Paris.", "signature": "sig"}, tool_use]},
            tool_result,
        ],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
    )

    assert result["messages"] == [{"role": "assistant", "content": [tool_use]}, tool_result]
    assert result["replayed_thinking_dropped"] is True
    assert result["cache"] == {}


def test_chat_completions_tool_call_turn_whose_only_content_was_thinking_keeps_its_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    tool_calls: Final = [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]
    model_turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "Paris.", "signature": "sig"}],
        "tool_calls": tool_calls,
    }

    result: Final = compress(
        [
            {"role": "user", "content": "Gardening notes: tomatoes need sun. " * 30},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Is it raining in Paris?"},
            model_turn,
            {"role": "tool", "tool_call_id": "call_1", "content": "Rainy all week in Paris. " * 400},
        ],
        model="gpt-4o",
        compression_trigger=2000,
        compression_target=1000,
    )

    assert result["cache"]
    assert not _replays_any_thinking(result["messages"])
    assert {"role": "assistant", "content": None, "tool_calls": tool_calls} in result["messages"]


def test_session_whose_first_compressed_turn_overshot_the_trigger_drops_thinking_once_it_grows_past_the_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    first: Final = compress(list(_TURN_ONE), model="gpt-4o", compression_trigger=2000, compression_target=1000)
    within_headroom: Final = compress(
        [*_TURN_ONE, _MODEL_TURN, _SHORT_TOOL_RESULT], model="gpt-4o", compression_trigger=2000, compression_target=1000
    )
    past_headroom: Final = compress(
        [*_TURN_ONE, _MODEL_TURN, _TOOL_RESULT], model="gpt-4o", compression_trigger=2000, compression_target=1000
    )

    assert first["compressed_tokens"] > 2000
    assert within_headroom["messages"] == [*first["messages"], _MODEL_TURN, _SHORT_TOOL_RESULT]
    assert "replayed_thinking_dropped" not in within_headroom
    assert past_headroom["replayed_thinking_dropped"] is True
    assert past_headroom["compression_ratio"] == round(
        1 - past_headroom["compressed_tokens"] / past_headroom["original_tokens"], 4
    )
    assert not _replays_any_thinking(past_headroom["messages"])
    assert past_headroom["compressed_tokens"] < token_counter(
        model="gpt-4o", messages=[*first["messages"], _MODEL_TURN, _TOOL_RESULT]
    )


def _embeddings_for_each_input(request: httpx.Request) -> httpx.Response:
    inputs: Final = json.loads(request.content)["input"]
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": index, "embedding": [1.0, float(index % 3)]}
                for index in range(len(inputs))
            ],
            "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)},
        },
    )


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("tool_result", [_SHORT_TOOL_RESULT, _TOOL_RESULT])
def test_a_bound_follow_up_makes_one_embedding_call_whether_it_keeps_or_drops_its_thinking(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, tool_result: dict[str, str]
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(side_effect=_embeddings_for_each_input)

    compress(
        [*_TURN_ONE, _MODEL_TURN, tool_result],
        model="gpt-4o",
        compression_trigger=2000,
        compression_target=1000,
        embedding_model="text-embedding-3-small",
        embedding_model_params={"api_key": "<API_KEY>"},
    )

    assert route.call_count == 1


@pytest.mark.respx(assert_all_called=False)
def test_a_bound_follow_up_with_nothing_left_to_cut_drops_its_thinking_without_an_embedding_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(side_effect=_embeddings_for_each_input)
    marked_notes: Final = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Gardening notes: tomatoes need sun. " * 300,
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    messages: Final = [
        marked_notes,
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Paris.", "signature": "sig"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny. " * 3000}]},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=2000,
        compression_target=1000,
        embedding_model="text-embedding-3-small",
        embedding_model_params={"api_key": "<API_KEY>"},
    )

    assert not _replays_any_thinking(result["messages"])
    assert result["replayed_thinking_dropped"] is True
    assert route.call_count == 0


def test_session_whose_first_thinking_turn_was_under_the_trigger_drops_thinking_as_soon_as_it_passes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    history: Final = [
        {"role": "user", "content": "Gardening notes: tomatoes need sun. " * 180},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Call get_weather for Paris."},
    ]
    model_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Paris.", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    tool_result: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rainy all week. " * 100}],
    }
    messages: Final = [*history, model_turn, tool_result]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1600,
        compression_target=1000,
    )

    assert token_counter(model="gpt-4o", messages=history) <= 1600 < token_counter(model="gpt-4o", messages=messages)
    assert result["replayed_thinking_dropped"] is True
    assert not _replays_any_thinking(result["messages"])


class _DeviceFlowStarted(BaseException):
    pass


@pytest.mark.parametrize("model", ["github_copilot/claude-opus-5.6", "chatgpt/gpt-5.5"])
def test_binding_check_never_starts_an_interactive_provider_sign_in(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    def _device_flow_tripwire(model: str, *args: object, **kwargs: object) -> None:
        raise _DeviceFlowStarted(f"get_llm_provider would run the OAuth device flow for {model}")

    monkeypatch.setattr(get_llm_provider_logic, "get_llm_provider", _device_flow_tripwire)
    monkeypatch.setattr(litellm, "get_llm_provider", _device_flow_tripwire)

    result: Final = compress(
        [*_TURN_ONE, _MODEL_TURN, _TOOL_RESULT],
        model=model,
        compression_trigger=2000,
        compression_target=1000,
    )

    assert result["cache"]
