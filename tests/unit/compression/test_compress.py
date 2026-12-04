"""
Unit tests for litellm.compression.compress helpers.

get_protected_indices is the shared policy for which messages a compressor may
never rewrite. It is consumed by compress() and by the Headroom guardrail, so
the two agree on what "never compress this" means.
"""

import json
from typing import Final, cast

import httpx
import pytest
import respx

from litellm.compression.compress import compress, get_protected_indices
from litellm.types.utils import CallTypes



def _truncation_marker(key: str) -> str:
    return f"\n...[Truncated: {key}. Use litellm_content_retrieve tool to get full content.]...\n"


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
    kept_head, kept_tail = cast(str, result["messages"][0]["content"]).split(_truncation_marker("message_0"))
    assert auth_context.startswith(kept_head) and auth_context.endswith(kept_tail)
    assert result["messages"][1:] == [
        {
            "role": "user",
            "content": (
                "[Compressed: message_1 — 1 lines, text. Use litellm_content_retrieve tool to get full content.]"
            ),
        },
        {"role": "user", "content": "Fix auth"},
    ]
    assert result["cache"] == {"message_0": auth_context, "message_1": recipe_context}


_TRUNCATION_TRIGGER: Final = 5_000
_TRUNCATION_TARGET: Final = 2_000
_ONE_LINE_RECORDS: Final = "".join(f"record {i} shipped; " for i in range(6_000))
_MANY_SHORT_LINES: Final = "\n".join(f"record {i} shipped to the warehouse" for i in range(3_000))


def _compress_single_relevant_message(history: str) -> str:
    result: Final = compress(
        [
            {"role": "user", "content": history},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )
    assert result["cache"] == {"message_0": history}, "the truncated message must stay retrievable in full"
    assert _TRUNCATION_TARGET * 4 // 5 < result["compressed_tokens"] <= _TRUNCATION_TARGET, (
        f"compressed to {result['compressed_tokens']} tokens, expected most of the {_TRUNCATION_TARGET} target used"
    )
    return cast(str, result["messages"][0]["content"])


@pytest.mark.parametrize(
    "history",
    [
        pytest.param(_ONE_LINE_RECORDS, id="single_line"),
        pytest.param(
            "\n".join(f"record {i} shipped" for i in range(20)) + "\n" + _ONE_LINE_RECORDS,
            id="one_giant_line_after_short_lines",
        ),
        pytest.param("```json\n" + _ONE_LINE_RECORDS + "\n```", id="giant_line_in_a_code_fence"),
        pytest.param(
            "Response from the records API:\n" + _ONE_LINE_RECORDS + "\nDone in 2.1s",
            id="giant_line_between_a_header_and_a_footer",
        ),
        pytest.param(_MANY_SHORT_LINES, id="many_short_lines"),
        pytest.param("这批记录已经发货。" * 6_000, id="one_line_of_chinese_text"),
        pytest.param(
            "这批记录已经发货。" * 1_000 + _ONE_LINE_RECORDS + "这批记录已经发货。" * 1_000,
            id="chinese_text_around_a_long_english_line",
        ),
    ],
)
def test_relevant_message_is_truncated_to_fill_the_budget(history: str) -> None:
    truncated: Final = _compress_single_relevant_message(history)

    head, tail = truncated.split(_truncation_marker("message_0"))
    assert history.startswith(head) and history.endswith(tail), "truncation must keep a verbatim head and tail"
    assert len(head) > len(tail) > len(head) // 4, f"expected a 70/30 head and tail, got {len(head)} and {len(tail)} chars"


def test_multi_line_message_is_cut_at_line_breaks() -> None:
    truncated: Final = _compress_single_relevant_message(_MANY_SHORT_LINES)

    head, tail = truncated.split(_truncation_marker("message_0"))
    whole_lines: Final = set(_MANY_SHORT_LINES.split("\n"))
    assert set(head.split("\n")) <= whole_lines, f"head ends mid-line: {head[-40:]!r}"
    assert set(tail.split("\n")) <= whole_lines, f"tail starts mid-line: {tail[:40]!r}"


def test_truncated_message_keeps_its_image() -> None:
    image: Final = {"type": "image_url", "image_url": {"url": "https://example.com/records.png"}}

    result: Final = compress(
        [
            {"role": "user", "content": [image, {"type": "text", "text": _ONE_LINE_RECORDS}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )

    kept_image, kept_text = cast(list[dict[str, object]], result["messages"][0]["content"])
    assert kept_image == image
    head, tail = cast(str, kept_text["text"]).split(_truncation_marker("message_0"))
    assert _ONE_LINE_RECORDS.startswith(head) and _ONE_LINE_RECORDS.endswith(tail)


def test_less_relevant_message_is_stubbed_once_truncation_fills_the_budget() -> None:
    unrelated: Final = "".join(f"weather note {i} sunny; " for i in range(6_000))

    result: Final = compress(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": unrelated},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )

    assert result["cache"] == {"message_0": _ONE_LINE_RECORDS, "message_1": unrelated}
    assert _truncation_marker("message_0") in cast(str, result["messages"][0]["content"])
    assert cast(str, result["messages"][1]["content"]).startswith("[Compressed: message_1 ")


def test_truncated_and_stubbed_messages_from_the_same_file_get_distinct_keys() -> None:
    relevant: Final = "# records.py\n" + _ONE_LINE_RECORDS
    unrelated: Final = "# records.py\n" + "".join(f"weather note {i} sunny; " for i in range(6_000))

    result: Final = compress(
        [
            {"role": "user", "content": relevant},
            {"role": "user", "content": unrelated},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )

    assert result["cache"] == {"records.py": relevant, "records.py_2": unrelated}


def test_budget_left_after_truncation_still_keeps_a_smaller_message() -> None:
    short_aside: Final = "the weather was sunny today"

    result: Final = compress(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": short_aside},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )

    assert _truncation_marker("message_0") in cast(str, result["messages"][0]["content"])
    assert result["messages"][1] == {"role": "user", "content": short_aside}
    assert result["cache"] == {"message_0": _ONE_LINE_RECORDS}
    assert result["compressed_tokens"] <= _TRUNCATION_TARGET
