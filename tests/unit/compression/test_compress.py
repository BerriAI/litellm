"""
Unit tests for litellm.compression.compress helpers.

get_protected_indices is the shared policy for which messages a compressor may
never rewrite. It is consumed by compress() and by the Headroom guardrail, so
the two agree on what "never compress this" means.
"""

import base64
import json
import struct
import zlib
from typing import Final, cast

import httpx
import pytest
import respx

from litellm.compression.compress import compress, get_protected_indices
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.types.utils import CallTypes


_TRUNCATION_MARKER: Final = "\n...[truncated for context window]...\n"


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
    kept_head, kept_tail = cast(str, result["messages"][0]["content"]).split(_TRUNCATION_MARKER)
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
    assert result["cache"] == {"message_1": recipe_context}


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
    assert result["truncated"] is True
    assert result["cache"] == {}, "a truncated message is not offered for retrieval"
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

    head, tail = truncated.split(_TRUNCATION_MARKER)
    assert history.startswith(head) and history.endswith(tail), "truncation must keep a verbatim head and tail"
    assert len(head) > len(tail) > len(head) // 4, (
        f"expected a 70/30 head and tail, got {len(head)} and {len(tail)} chars"
    )


def test_multi_line_message_is_cut_at_line_breaks() -> None:
    truncated: Final = _compress_single_relevant_message(_MANY_SHORT_LINES)

    head, tail = truncated.split(_TRUNCATION_MARKER)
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
    head, tail = cast(str, kept_text["text"]).split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(head) and _ONE_LINE_RECORDS.endswith(tail)


def _png(width: int, height: int) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows: Final = (b"\x00" + b"\x00\x00\xff" * width) * height
    header: Final = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png: Final = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def test_truncated_message_leaves_room_for_its_image() -> None:
    image: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png(1024, 768)}}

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
    assert _TRUNCATION_MARKER in cast(str, kept_text["text"])
    assert _TRUNCATION_TARGET * 9 // 10 < result["compressed_tokens"] <= _TRUNCATION_TARGET, (
        f"compressed to {result['compressed_tokens']} tokens with the image, expected most of the {_TRUNCATION_TARGET} target"
    )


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

    assert result["cache"] == {"message_1": unrelated}
    assert _TRUNCATION_MARKER in cast(str, result["messages"][0]["content"])
    assert cast(str, result["messages"][1]["content"]).startswith("[Compressed: message_1 ")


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

    assert _TRUNCATION_MARKER in cast(str, result["messages"][0]["content"])
    assert result["messages"][1] == {"role": "user", "content": short_aside}
    assert result["cache"] == {}
    assert result["compressed_tokens"] <= _TRUNCATION_TARGET


_WEATHER_TOOL_EXCHANGE: Final = (
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_weather", "name": "get_weather", "input": {"city": "Lisbon"}}],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_weather",
                "content": "Lisbon weather report: 31C and sunny. " * 30,
            }
        ],
    },
)


def _compress_anthropic(messages: list[dict[str, object]]) -> dict[str, object]:
    return dict(
        compress(
            messages,
            model="gpt-4o",
            call_type=CallTypes.anthropic_messages,
            compression_trigger=_TRUNCATION_TRIGGER,
            compression_target=_TRUNCATION_TARGET,
        )
    )


def test_truncation_leaves_room_for_a_less_relevant_tool_exchange() -> None:
    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            *_WEATHER_TOOL_EXCHANGE,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert _TRUNCATION_MARKER in cast(str, messages[0]["content"])
    assert tuple(messages[1:3]) == _WEATHER_TOOL_EXCHANGE, "the tool call and its result must survive the truncation"
    assert result["cache"] == {}
    assert cast(int, result["compressed_tokens"]) <= _TRUNCATION_TARGET


def test_message_ranked_between_truncation_and_tool_exchange_cannot_take_its_room() -> None:
    note: Final = "".join(f"weather note {i} sunny; " for i in range(40))

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": note},
            *_WEATHER_TOOL_EXCHANGE,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert tuple(messages[2:4]) == _WEATHER_TOOL_EXCHANGE
    assert result["cache"] == {"message_1": note}
    assert cast(int, result["compressed_tokens"]) <= _TRUNCATION_TARGET


def test_truncation_keeps_each_caption_next_to_its_image() -> None:
    def image(data: str) -> dict[str, object]:
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}

    caption_a: Final = {"type": "text", "text": "Screenshot A, the old dashboard:"}
    caption_b: Final = {"type": "text", "text": "Screenshot B, the new dashboard:"}

    result: Final = _compress_anthropic(
        [
            {
                "role": "user",
                "content": [
                    caption_a,
                    image("AAAA"),
                    {"type": "text", "text": _ONE_LINE_RECORDS},
                    caption_b,
                    image("BBBB"),
                ],
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    first, image_a, records, second, image_b = cast(list[dict[str, object]], result["messages"])[0]["content"]
    assert (first, image_a, second, image_b) == (caption_a, image("AAAA"), caption_b, image("BBBB"))
    head, tail = cast(str, records["text"]).split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(head) and _ONE_LINE_RECORDS.endswith(tail)


def test_text_block_in_the_cut_middle_is_dropped_but_an_image_there_is_kept() -> None:
    image: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}

    result: Final = _compress_anthropic(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _ONE_LINE_RECORDS},
                    {"type": "text", "text": "note between the two exports"},
                    image,
                    {"type": "text", "text": _ONE_LINE_RECORDS},
                ],
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    head_block, kept_image, tail_block = cast(list[dict[str, object]], result["messages"])[0]["content"]
    assert kept_image == image
    head, nothing = cast(str, head_block["text"]).split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(head) and nothing == ""
    assert _ONE_LINE_RECORDS.endswith(cast(str, tail_block["text"]))


def _tool_exchange(tool_use_id: str, result: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": tool_use_id, "name": "get_weather", "input": {"city": "Lisbon"}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": result}]},
    )


def test_tool_exchange_too_big_for_the_room_left_is_cut_while_a_smaller_one_stays_whole() -> None:
    hourly: Final = "".join(f"hour {h} humidity {h % 90} percent; " for h in range(600))
    too_big: Final = _tool_exchange("toolu_hourly", hourly)
    small: Final = _tool_exchange("toolu_now", "Lisbon weather report: 31C and sunny. " * 30)

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            *too_big,
            *small,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert _TRUNCATION_MARKER in cast(str, messages[0]["content"])
    assert messages[1] == too_big[0]
    (cut_result,) = cast(list[dict[str, object]], messages[2]["content"])
    assert cut_result["tool_use_id"] == "toolu_hourly"
    head, tail = cast(str, cut_result["content"]).split(_TRUNCATION_MARKER)
    assert hourly.startswith(head) and hourly.endswith(tail)
    assert tuple(messages[3:5]) == small
    assert result["cache"] == {}


def test_short_message_ranked_below_a_kept_tool_exchange_still_fits() -> None:
    short_aside: Final = "the weather was sunny today"
    exchange: Final = _tool_exchange("toolu_now", "Lisbon weather report: 31C and sunny. " * 30 + "No record shipped.")

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": short_aside},
            *exchange,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert messages[1] == {"role": "user", "content": short_aside}
    assert tuple(messages[2:4]) == exchange
    assert result["cache"] == {}


def test_second_relevant_message_is_cut_too_instead_of_stubbed() -> None:
    late_records: Final = "".join(f"record {i} shipped late from the north depot; " for i in range(3_000))

    result: Final = compress(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": late_records},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=_TRUNCATION_TRIGGER,
        compression_target=_TRUNCATION_TARGET,
    )

    first, second = (cast(str, message["content"]) for message in result["messages"][:2])
    first_head, first_tail = first.split(_TRUNCATION_MARKER)
    second_head, second_tail = second.split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(first_head) and _ONE_LINE_RECORDS.endswith(first_tail)
    assert late_records.startswith(second_head) and late_records.endswith(second_tail)
    assert len(first) > len(second), "the higher-ranked message keeps the larger share"
    assert result["cache"] == {}


def test_many_tool_exchanges_leave_the_cut_message_most_of_the_room() -> None:
    exchanges: Final = tuple(
        message
        for i in range(10)
        for message in _tool_exchange(f"toolu_{i}", f"def helper_{i}(x):\n    return x + {i}\n" * 25)
    )

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            *exchanges,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    cut: Final = cast(str, messages[0]["content"])
    assert _TRUNCATION_MARKER in cut
    assert token_counter(model="gpt-4o", text=cut) > _TRUNCATION_TARGET * 3 // 5
    assert tuple(messages[1:3]) == exchanges[:2], "the tool exchanges still get the rest of the room"


def test_oversized_tool_result_is_cut_and_keeps_its_tool_call() -> None:
    tool_call, tool_result = _tool_exchange("toolu_records", _ONE_LINE_RECORDS)

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": "fetch the shipping records"},
            tool_call,
            tool_result,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert messages[1] == tool_call
    (cut_result,) = cast(list[dict[str, object]], messages[2]["content"])
    assert cut_result["tool_use_id"] == "toolu_records"
    head, tail = cast(str, cut_result["content"]).split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(head) and _ONE_LINE_RECORDS.endswith(tail)
    assert result["truncated"] is True
    assert result["cache"] == {}
    assert result["compressed_tokens"] <= _TRUNCATION_TARGET


def test_every_parallel_tool_result_stays_when_the_cut_falls_between_them() -> None:
    def tool_use(tool_use_id: str) -> dict[str, object]:
        return {"type": "tool_use", "id": tool_use_id, "name": "get_records", "input": {}}

    def tool_result(tool_use_id: str, content: object) -> dict[str, object]:
        return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}

    result: Final = _compress_anthropic(
        [
            {
                "role": "assistant",
                "content": [tool_use(f"toolu_{letter}") for letter in "abced"],
            },
            {
                "role": "user",
                "content": [
                    tool_result("toolu_a", _ONE_LINE_RECORDS),
                    tool_result("toolu_b", "no records on page two"),
                    tool_result("toolu_c", [{"type": "text", "text": "page three is empty"}]),
                    tool_result("toolu_e", []),
                    tool_result("toolu_d", [{"type": "text", "text": _ONE_LINE_RECORDS}]),
                ],
            },
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    first, second, third, empty, fourth = cast(list[dict[str, object]], result["messages"][1]["content"])
    head, nothing = cast(str, first["content"]).split(_TRUNCATION_MARKER)
    assert _ONE_LINE_RECORDS.startswith(head) and nothing == ""
    assert second == tool_result("toolu_b", _TRUNCATION_MARKER.strip())
    assert third == tool_result("toolu_c", [{"type": "text", "text": _TRUNCATION_MARKER.strip()}])
    assert empty == tool_result("toolu_e", [])
    (kept_tail,) = cast(list[dict[str, object]], fourth["content"])
    assert fourth["tool_use_id"] == "toolu_d"
    assert _ONE_LINE_RECORDS.endswith(cast(str, kept_tail["text"]))


def test_tool_exchange_too_big_to_cut_because_its_result_has_no_text_is_dropped() -> None:
    explanation: Final = {"type": "text", "text": "Taking a screenshot of the dashboard. " * 400}
    screenshot: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {
                "role": "assistant",
                "content": [explanation, {"type": "tool_use", "id": "toolu_shot", "name": "screenshot", "input": {}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_shot", "content": [screenshot]}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert _TRUNCATION_MARKER in cast(str, messages[0]["content"])
    assert [message["content"] for message in messages[1:]] == ["ok", "which record shipped"]


def test_second_cut_gets_all_the_room_a_kept_tool_exchange_does_not_need() -> None:
    late_records: Final = "".join(f"record {i} shipped late from the north depot; " for i in range(3_000))

    result: Final = _compress_anthropic(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "user", "content": late_records},
            *_WEATHER_TOOL_EXCHANGE,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ]
    )

    messages: Final = cast(list[dict[str, object]], result["messages"])
    assert tuple(messages[2:4]) == _WEATHER_TOOL_EXCHANGE
    (weather_result,) = cast(list[dict[str, str]], _WEATHER_TOOL_EXCHANGE[1]["content"])
    kept_texts: Final = (cast(str, messages[0]["content"]), cast(str, messages[1]["content"]), weather_result["content"])
    assert all(_TRUNCATION_MARKER in text for text in kept_texts[:2])
    assert sum(token_counter(model="gpt-4o", text=text) for text in kept_texts) > _TRUNCATION_TARGET * 39 // 40

