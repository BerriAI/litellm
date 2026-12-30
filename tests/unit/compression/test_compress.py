"""
Unit tests for litellm.compression.compress helpers.

get_protected_indices is the shared policy for which messages a compressor may
never rewrite. It is consumed by compress() and by the Headroom guardrail, so
the two agree on what "never compress this" means.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.compression.compress import compress, get_protected_indices
from litellm.compression.message_stubbing import NON_TEXT_REMOVED_NOTE, stub_tool_result_text
from litellm.litellm_core_utils import get_llm_provider_logic
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.types.compression import CompressedResult
from litellm.types.utils import CallTypes
from tests.unit.conftest import write_cost_map_field


_COMPRESSED_STUB_KEY: Final = TypeAdapter(str)
_TOOL_RESULT_BLOCKS: Final = TypeAdapter(list[dict[str, object]])


def _stub_key(tool_result_stub: object) -> str:
    match: Final = re.search(r'on "([^"]+)"', _COMPRESSED_STUB_KEY.validate_python(tool_result_stub))
    assert match is not None, tool_result_stub
    return match.group(1)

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


def test_a_tool_exchange_left_out_of_the_budget_keeps_its_calls_with_retrievable_results() -> None:
    tool_calls: Final = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking both."},
            {"type": "tool_use", "id": "toolu_weather", "name": "get_weather", "input": {"city": "Paris"}},
            {"type": "tool_use", "id": "toolu_time", "name": "get_time", "input": {"city": "Tokyo"}},
        ],
    }
    weather_report: Final = "Wind gusts reach 47 km/h from the north-northwest. " * 150
    time_report: Final = "Local time 14:32, sunrise 06:41, sunset 16:38. " * 150
    reminder: Final = {"type": "text", "text": "Reminder: keep answers short."}
    messages: Final = [
        {"role": "user", "content": "Check the weather in Paris and the time in Tokyo."},
        tool_calls,
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_weather", "content": weather_report},
                {"type": "tool_result", "tool_use_id": "toolu_time", "content": [{"type": "text", "text": time_report}]},
                reminder,
            ],
        },
        {"role": "assistant", "content": "Bring a jacket, and it is still daytime in Tokyo."},
        {"role": "user", "content": "Now draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
    )

    weather_stub, time_stub, kept_reminder = result["messages"][2]["content"]
    weather_key: Final = _stub_key(weather_stub["content"])
    time_key: Final = _stub_key(time_stub["content"])
    retrievable_keys: Final = result["tools"][0]["input_schema"]["properties"]["key"]["enum"]
    assert result["messages"][1] == tool_calls
    assert (weather_stub["tool_use_id"], time_stub["tool_use_id"]) == ("toolu_weather", "toolu_time")
    assert (result["cache"][weather_key], result["cache"][time_key]) == (weather_report, time_report)
    assert {weather_key, time_key} <= set(retrievable_keys)
    assert kept_reminder == reminder
    assert result["compressed_tokens"] < token_counter(model="gpt-4o", messages=messages)


def test_a_left_out_tool_exchange_whose_result_turn_holds_a_bare_string_is_sent_unchanged() -> None:
    tool_call: Final = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
    }
    tool_result: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny. " * 2000}, "stray text"],
    }
    messages: Final = [
        {"role": "user", "content": "Check the weather in Paris."},
        tool_call,
        tool_result,
        {"role": "assistant", "content": "Sunny all day."},
        {"role": "user", "content": "Now draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
    )

    assert result["messages"][1:3] == [tool_call, tool_result]


def _tool_exchange(call_id: str, name: str, result: object) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": {"id": call_id}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": result}]},
    )


def _compress_anthropic(messages: Sequence[Mapping[str, object]], trigger: int, target: int) -> CompressedResult:
    return compress(
        messages, model="gpt-4o", call_type=CallTypes.anthropic_messages, compression_trigger=trigger, compression_target=target
    )


def test_compression_that_would_send_more_tokens_sends_the_session_unchanged() -> None:
    messages: Final = [
        *(
            {"role": "user" if turn % 2 == 0 else "assistant", "content": f"Status {turn} ok."}
            for turn in range(60)
        ),
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=500)

    assert result["messages"] == messages
    assert result["cache"] == {}
    assert result["tools"] == []


@pytest.mark.parametrize(
    "unshrinkable_result",
    [
        "ok",
        [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}}],
    ],
)
def test_a_left_out_tool_result_a_stub_cannot_shrink_or_read_back_is_sent_whole(unshrinkable_result: object) -> None:
    long_call, long_result = _tool_exchange("toolu_long", "read_log", "Disk usage climbed past 90 percent.\n" * 300)
    short_call, short_result = _tool_exchange("toolu_short", "take_screenshot", unshrinkable_result)
    messages: Final = [
        {"role": "user", "content": "Check the server."},
        long_call,
        long_result,
        short_call,
        short_result,
        {"role": "assistant", "content": "Both checks are done."},
        {"role": "user", "content": "Draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=500)

    assert result["messages"][2] != long_result
    assert result["messages"][3:5] == [short_call, short_result]


def test_a_web_search_turn_that_fits_the_budget_keeps_its_search_results() -> None:
    search_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I found pages on the Paris climate.\n" * 20},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "Paris climate"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "title": f"Paris climate guide part {page} with monthly rainfall and temperature tables",
                        "url": f"https://example.com/paris-climate/monthly-rainfall-and-temperature/part-{page}",
                        "encrypted_content": "opaque",
                    }
                    for page in range(40)
                ],
            },
        ],
    }
    messages: Final = [
        {"role": "user", "content": "Search the web for the Paris climate."},
        search_turn,
        {"role": "user", "content": "Here are my packing notes:\n" + "socks, shirts, chargers\n" * 400},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Which pages about the Paris climate did the search find?"},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=600)

    assert result["messages"][1] == search_turn


def test_a_web_search_whose_result_comes_after_a_parallel_tool_call_keeps_the_search_together() -> None:
    call_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "Paris rain"}},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    weather: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain all week.\n" * 300}],
    }
    search_result_turn: Final = {
        "role": "assistant",
        "content": [
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [{"type": "web_search_result", "title": "Paris rain", "url": "https://example.com/rain"}],
            },
            {"type": "text", "text": "It rains all week in Paris.\n" * 40},
        ],
    }
    messages: Final = [
        {"role": "user", "content": "Check the weather in Paris and search the web for its rainfall."},
        call_turn,
        weather,
        search_result_turn,
        {"role": "user", "content": "Here are my packing notes:\n" + "socks, shirts, chargers\n" * 400},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=300)

    assert result["messages"][2] != weather
    assert (result["messages"][1], result["messages"][3]) == (call_turn, search_result_turn)


_FLOOR_PLAN_TURNS: Final = (
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is the floor plan."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}},
        ],
    },
    {"role": "assistant", "content": "I see the floor plan."},
)
_WEB_SEARCH_TURNS: Final = (
    {"role": "user", "content": "Search the web for the Paris climate."},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I found pages on the Paris climate."},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "Paris climate"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "title": f"Paris climate guide part {page} with monthly rainfall and temperature tables",
                        "url": f"https://example.com/paris-climate/monthly-rainfall-and-temperature/part-{page}",
                        "encrypted_content": "opaque",
                    }
                    for page in range(25)
                ],
            },
        ],
    },
)


@pytest.mark.parametrize(
    ("turns", "kept_whole"), [(_FLOOR_PLAN_TURNS, 0), (_WEB_SEARCH_TURNS, 1)], ids=["image", "web_search_result"]
)
def test_an_image_or_search_result_kept_whole_counts_toward_the_compression_target(
    turns: tuple[dict[str, object], dict[str, object]], kept_whole: int
) -> None:
    plumber_notes: Final = {"role": "user", "content": "The plumber visits the kitchen on Tuesday.\n" * 30}
    messages: Final = [
        *turns,
        plumber_notes,
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Here is a log:\n" + "worker restarted cleanly\n" * 1500},
        {"role": "assistant", "content": "Logged."},
        {"role": "user", "content": "Which day does the plumber visit the kitchen?"},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=900)

    assert result["messages"][kept_whole] == turns[kept_whole]
    assert result["messages"][2] != plumber_notes, "the 300 token notes fit only if the kept turn counted as its text"
    assert result["compressed_tokens"] < 1000


def test_a_left_out_image_stays_until_the_request_could_overflow() -> None:
    floor_plan: Final = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is the floor plan."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}},
        ],
    }
    messages: Final = [
        floor_plan,
        {"role": "assistant", "content": "I see the floor plan."},
        {"role": "user", "content": "Here are my packing notes:\n" + "socks, shirts, chargers\n" * 400},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    def sent_floor_plan(stub_attachments_past_tokens: int | None) -> object:
        result: Final = compress(
            messages,
            model="gpt-4o",
            call_type=CallTypes.anthropic_messages,
            compression_trigger=1000,
            compression_target=300,
            stub_attachments_past_tokens=stub_attachments_past_tokens,
        )
        assert result["messages"][2] != messages[2]
        return result["messages"][0]

    assert sent_floor_plan(None) == floor_plan
    assert "iVBORw0KGgo" not in json.dumps(sent_floor_plan(1000))


def test_a_truncated_message_can_be_read_back_in_full() -> None:
    notes: Final = "Trip notes:\n" + "".join(f"Note {note}: receipt {1000 + note}\n" for note in range(300))
    messages: Final = [
        {"role": "user", "content": notes},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Which receipt number is on trip note 150?"},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=500)

    sent_notes: Final = _COMPRESSED_STUB_KEY.validate_python(result["messages"][0]["content"])
    key: Final = _stub_key(sent_notes)
    assert "Note 150: receipt 1150" not in sent_notes
    assert result["cache"][key] == notes


_ONE_LINE_RECORDS: Final = "".join(f"record {i} shipped; " for i in range(6_000))
_MANY_SHORT_LINES: Final = "\n".join(f"record {i} shipped to the warehouse" for i in range(3_000))
_CUT_MARKER: Final = re.compile(r"\n\.\.\.\[truncated for context window[^\]]*\]\.\.\.\n")


def _cut_single_relevant_message(history: str) -> tuple[str, str]:
    target: Final = 2_000
    result: Final = compress(
        [
            {"role": "user", "content": history},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=5_000,
        compression_target=target,
    )
    assert list(result["cache"].values()) == [history]
    assert target * 4 // 5 < result["compressed_tokens"] <= target
    head, tail = _CUT_MARKER.split(str(result["messages"][0]["content"]))
    return head, tail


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
def test_a_relevant_message_is_cut_to_fill_the_target_whatever_its_line_layout(history: str) -> None:
    head, tail = _cut_single_relevant_message(history)

    assert history.startswith(head) and history.endswith(tail)
    assert len(head) > len(tail) > len(head) // 4


def test_a_multi_line_message_is_cut_at_line_breaks() -> None:
    head, tail = _cut_single_relevant_message(_MANY_SHORT_LINES)

    whole_lines: Final = set(_MANY_SHORT_LINES.split("\n"))
    assert set(head.split("\n")) <= whole_lines
    assert set(tail.split("\n")) <= whole_lines


def test_a_cut_still_stubs_a_short_chat_completions_image_message() -> None:
    image_url: Final = "data:image/png;base64," + "iVBORw0KGgo" * 4000
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Here is the scan."},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        },
        {"role": "assistant", "content": "I see the scan."},
        {"role": "user", "content": _ONE_LINE_RECORDS},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "which record shipped"},
    ]

    result: Final = compress(
        messages, model="gpt-4o", call_type=CallTypes.completion, compression_trigger=1_000, compression_target=2_000
    )

    assert _CUT_MARKER.search(str(result["messages"][2]["content"]))
    assert image_url not in json.dumps(result["messages"])


def _incident_report(topic: str, root_cause: str) -> str:
    return f"{topic} incident report. Root cause: {root_cause}.\n" + "\n".join(
        f"Incident {topic} {i}: the billing service timed out while the payment gateway retried the charge."
        for i in range(1_000)
    )


def test_a_second_relevant_message_keeps_its_opening_line_in_the_room_the_first_cut_leaves() -> None:
    alpha: Final = _incident_report("Alpha", "a full disk on billing-db-3")
    beta: Final = _incident_report("Beta", "an expired TLS certificate on gateway-7")
    messages: Final = [
        {"role": "user", "content": alpha},
        {"role": "assistant", "content": "noted alpha"},
        {"role": "user", "content": beta},
        {"role": "assistant", "content": "noted beta"},
        {"role": "user", "content": "What was the root cause of the alpha and beta incidents where billing timed out?"},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=5_000,
        compression_target=14_000,
    )

    sent: Final = [str(message["content"]) for message in result["messages"]]
    assert "a full disk on billing-db-3" in sent[0] and _CUT_MARKER.search(sent[0])
    assert "an expired TLS certificate on gateway-7" in sent[2] and _CUT_MARKER.search(sent[2])
    assert result["compressed_tokens"] <= 14_000


@pytest.mark.parametrize(
    "attachment",
    [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 4000}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x" * 4000}},
    ],
    ids=["image", "document"],
)
def test_past_the_attachment_threshold_a_cut_still_stubs_a_short_attachment_message(
    attachment: dict[str, object],
) -> None:
    scan: Final = {"role": "user", "content": [{"type": "text", "text": "Here is the scan."}, attachment]}
    messages: Final = [
        scan,
        {"role": "assistant", "content": "I see the scan."},
        {"role": "user", "content": _ONE_LINE_RECORDS},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "which record shipped"},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1_000,
        compression_target=2_000,
        stub_attachments_past_tokens=1_000,
    )

    assert _CUT_MARKER.search(str(result["messages"][2]["content"]))
    assert json.dumps(attachment["source"]) not in json.dumps(result["messages"])


@pytest.mark.parametrize(
    "server_call",
    [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "Paris rain"}},
        {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "create_ticket", "server_name": "tracker", "input": {}},
    ],
)
def test_a_left_out_server_tool_turn_keeps_its_call(server_call: dict[str, object]) -> None:
    result_block: Final = {
        "type": "web_search_tool_result" if server_call["type"] == "server_tool_use" else "mcp_tool_result",
        "tool_use_id": server_call["id"],
        "content": [{"type": "text", "text": "Done.\n" * 200}],
    }
    server_turn: Final = {
        "role": "assistant",
        "content": [{"type": "text", "text": "On it."}, server_call, result_block],
    }
    messages: Final = [
        {"role": "user", "content": "Do the task."},
        server_turn,
        {"role": "user", "content": "Here are my packing notes:\n" + "socks, shirts, chargers\n" * 400},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=100)

    assert result["messages"][2] != messages[2]
    assert result["messages"][1] == server_turn


def test_a_request_past_the_attachment_threshold_stubs_image_results_too() -> None:
    screenshot_call, screenshot_result = _tool_exchange(
        "toolu_1",
        "take_screenshot",
        [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}}],
    )
    messages: Final = [
        {"role": "user", "content": "Take a screenshot."},
        screenshot_call,
        screenshot_result,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    def sent_screenshot(stub_attachments_past_tokens: int | None) -> object:
        result: Final = compress(
            messages,
            model="gpt-4o",
            call_type=CallTypes.anthropic_messages,
            compression_trigger=1000,
            compression_target=300,
            stub_attachments_past_tokens=stub_attachments_past_tokens,
        )
        return _TOOL_RESULT_BLOCKS.validate_python(result["messages"][2]["content"])[0]["content"]

    assert sent_screenshot(None) == screenshot_result["content"][0]["content"]
    assert sent_screenshot(1000) != screenshot_result["content"][0]["content"]


def test_past_the_attachment_threshold_an_image_result_keeps_its_text() -> None:
    quota_text: Final = {"type": "text", "text": "QUOTA EXCEEDED for team blue"}
    screenshot_call, screenshot_result = _tool_exchange(
        "toolu_1",
        "take_screenshot",
        [
            quota_text,
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}},
        ],
    )
    messages: Final = [
        {"role": "user", "content": "Take a screenshot."},
        screenshot_call,
        screenshot_result,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=300,
        stub_attachments_past_tokens=1000,
    )

    sent: Final = _TOOL_RESULT_BLOCKS.validate_python(
        _TOOL_RESULT_BLOCKS.validate_python(result["messages"][2]["content"])[0]["content"]
    )
    assert sent[0] == quota_text
    assert "iVBORw0KGgo" not in json.dumps(sent)


def test_a_session_of_left_out_tool_calls_stays_within_its_target() -> None:
    exchanges: Final = [
        message
        for call in range(40)
        for message in _tool_exchange(f"toolu_{call}", "read_file", f"Line {call} of the config.\n" * 120)
    ]
    messages: Final = [
        {"role": "user", "content": "Read every config file."},
        *exchanges,
        {"role": "assistant", "content": "All files are read."},
        {"role": "user", "content": "Draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = _compress_anthropic(messages, trigger=20_000, target=10_000)

    assert result["cache"]
    assert result["compressed_tokens"] <= 10_000


def test_compression_whose_retrieval_tool_costs_more_than_it_saves_sends_the_session_unchanged() -> None:
    messages: Final = [
        {"role": "user", "content": "Context:\n" + "a short note\n" * 20},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Summarize this log:\n" + "worker restarted cleanly\n" * 1500},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=500)

    assert result["messages"] == messages
    assert (result["cache"], result["tools"]) == ({}, [])


def test_a_stubbed_tool_result_and_a_stubbed_message_naming_the_same_file_read_back_their_own_text() -> None:
    file_call, file_result = _tool_exchange("toolu_1", "read_file", "# auth.py\n" + "def login(): pass\n" * 300)
    notes: Final = "# auth.py\n" + "Notes: rotate the session secret.\n" * 300
    messages: Final = [
        {"role": "user", "content": "Read the auth module."},
        file_call,
        file_result,
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": notes},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = _compress_anthropic(messages, trigger=1000, target=100)

    result_key: Final = _stub_key(_TOOL_RESULT_BLOCKS.validate_python(result["messages"][2]["content"])[0]["content"])
    notes_key: Final = _COMPRESSED_STUB_KEY.validate_python(result["messages"][4]["content"]).split()[1]
    assert result_key != notes_key
    assert (result["cache"][result_key], result["cache"][notes_key]) == (
        "# auth.py\n" + "def login(): pass\n" * 300,
        notes,
    )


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
    kept_head, kept_tail = _CUT_MARKER.split(str(result["messages"][0]["content"]))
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
        {"role": "user", "content": "Notes on the garden: " + "Tomatoes need six hours of sun. " * 80},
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
    turn_one: Final = (
        *_TURN_ONE[:-1],
        {"role": "user", "content": "Call get_weather for the capital of France. " + "Forecast notes for Paris. " * 400},
    )
    first: Final = compress(list(turn_one), model="gpt-4o", compression_trigger=2000, compression_target=1000)
    within_headroom: Final = compress(
        [*turn_one, _MODEL_TURN, _SHORT_TOOL_RESULT], model="gpt-4o", compression_trigger=2000, compression_target=1000
    )
    past_headroom: Final = compress(
        [*turn_one, _MODEL_TURN, _TOOL_RESULT], model="gpt-4o", compression_trigger=2000, compression_target=1000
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


def test_a_route_compressed_as_before_drops_a_left_out_tool_exchange_whole_and_offers_nothing_to_read_back() -> None:
    weather_report: Final = "Wind gusts reach 47 km/h from the north-northwest.\n" * 150
    opening: Final = {"role": "user", "content": "Check the weather in Paris."}
    tail: Final = (
        {"role": "assistant", "content": "Bring a jacket."},
        {"role": "user", "content": "Which month should I book the plumber for?"},
    )

    result: Final = compress(
        [
            opening,
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": weather_report}],
            },
            *tail,
        ],
        model="github_copilot/claude-sonnet-4-5",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=500,
        drops_left_out_tool_exchanges=True,
    )

    assert result["messages"] == [opening, *tail]
    assert result["cache"] == {}
    assert result["tools"] == []
    assert result.get("compression_skipped_reason") is None



def test_tool_calls_that_fill_the_target_leave_the_opening_request_whole() -> None:
    opening: Final = {"role": "user", "content": "Migrate every billing table. Standing rule: end each reply with ZEBRA."}
    exchanges: Final = [
        message
        for call in range(40)
        for message in (
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{call}",
                        "name": "write_rows",
                        "input": {"rows": f"{call} 48213 77120 90411 " * 40},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": f"toolu_{call}", "content": f"Wrote table {call}.\n" * 60}
                ],
            },
        )
    ]
    messages: Final = [opening, *exchanges, {"role": "user", "content": "Continue with the next table."}]

    result: Final = _compress_anthropic(messages, trigger=10_000, target=7_000)

    assert result["cache"], "the session was not compressed"
    assert result["messages"][0] == opening


def test_a_left_out_search_result_is_stubbed_with_text_the_model_can_read_back() -> None:
    finding: Final = "The harbour bridge closes for repairs on 14 March.\n" * 300
    search_call, search_result = _tool_exchange(
        "toolu_search",
        "search",
        [
            {
                "type": "search_result",
                "source": "https://example.com/bridge",
                "title": "Bridge works",
                "content": [{"type": "text", "text": finding}],
            }
        ],
    )
    messages: Final = [
        {"role": "user", "content": "Search for the bridge works."},
        search_call,
        search_result,
        {"role": "assistant", "content": "Found them."},
        {"role": "user", "content": "Draft a packing list for a beach holiday in Bali."},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=300,
        stub_attachments_past_tokens=1000,
    )

    sent: Final = _TOOL_RESULT_BLOCKS.validate_python(result["messages"][2]["content"])[0]["content"]
    read_back: Final = f"Bridge works\nhttps://example.com/bridge\n{finding}"
    assert list(result["cache"].values()) == [read_back]
    assert sent == stub_tool_result_text(read_back, next(iter(result["cache"])))


def test_a_search_result_clear_of_the_context_window_keeps_its_source_link() -> None:
    search_call, search_result = _tool_exchange(
        "toolu_search",
        "search",
        [
            {
                "type": "search_result",
                "source": "https://example.com/bridge",
                "title": "Bridge works",
                "content": [{"type": "text", "text": "The harbour bridge closes for repairs on 14 March.\n" * 300}],
                "citations": {"enabled": True},
            }
        ],
    )
    chatter: Final = [
        {"role": "user" if turn % 2 == 0 else "assistant", "content": f"Ferry timetable row {turn}.\n" * 40}
        for turn in range(1, 9)
    ]
    messages: Final = [
        {"role": "user", "content": "Search for the bridge works."},
        search_call,
        search_result,
        *chatter,
        {"role": "user", "content": "Which page says when the bridge closes? Give the link."},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=1000,
        compression_target=300,
        stub_attachments_past_tokens=100_000,
    )

    assert result["cache"], "the session was not compressed"
    assert result["messages"][2] == search_result


def test_search_results_kept_whole_leave_room_for_earlier_user_notes() -> None:
    def search_turn(turn: int) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": f"Note for later: my desk {turn} number is {48213 + turn}. Now search again."},
            *_tool_exchange(
                f"toolu_{turn}",
                "search",
                [
                    {
                        "type": "search_result",
                        "source": f"https://example.com/works/{turn}",
                        "title": f"Works report {turn}",
                        "content": [{"type": "text", "text": f"Crews stay on site for report {turn}.\n" * 120}],
                        "citations": {"enabled": True},
                    }
                ],
            ),
            {"role": "assistant", "content": f"Report {turn} says the crews stay on site.\n" * 100},
        ]

    notes: Final = [message for turn in range(9) for message in search_turn(turn)[:1]]
    messages: Final = [
        {"role": "user", "content": "Help me research city works. I will also give you numbers to remember."},
        {"role": "assistant", "content": "Sure, send them over."},
        *(message for turn in range(9) for message in search_turn(turn)),
        {"role": "user", "content": "What is my desk 0 number?"},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=10_000,
        compression_target=7_000,
        stub_attachments_past_tokens=100_000,
    )

    assert result["cache"], "the session was not compressed"
    assert [note for note in notes if note not in result["messages"]] == []
    assert sum("https://example.com/works/" in json.dumps(message) for message in result["messages"]) == 9


def test_search_results_sent_beside_a_stubbed_tool_result_leave_room_for_earlier_user_notes() -> None:
    def search_turn(turn: int) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": f"Note for later: my desk {turn} number is {48213 + turn}. Now search again."},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": f"toolu_search_{turn}", "name": "search", "input": {"turn": turn}},
                    {"type": "tool_use", "id": f"toolu_read_{turn}", "name": "read_log", "input": {"turn": turn}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_search_{turn}",
                        "content": [
                            {
                                "type": "search_result",
                                "source": f"https://example.com/works/{turn}",
                                "title": f"Works report {turn}",
                                "content": [{"type": "text", "text": f"Crews stay on site for report {turn}.\n" * 120}],
                                "citations": {"enabled": True},
                            }
                        ],
                    },
                    {"type": "tool_result", "tool_use_id": f"toolu_read_{turn}", "content": f"Log row {turn}.\n" * 60},
                ],
            },
            {"role": "assistant", "content": f"Report {turn} says the crews stay on site.\n" * 100},
        ]

    notes: Final = [message for turn in range(9) for message in search_turn(turn)[:1]]
    messages: Final = [
        {"role": "user", "content": "Help me research city works. I will also give you numbers to remember."},
        {"role": "assistant", "content": "Sure, send them over."},
        *(message for turn in range(9) for message in search_turn(turn)),
        {"role": "user", "content": "What is my desk 0 number?"},
    ]

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=10_000,
        compression_target=7_000,
        stub_attachments_past_tokens=100_000,
    )

    assert any("Log row" in original for original in result["cache"].values()), "no text tool result was stubbed"
    assert [note for note in notes if note not in result["messages"]] == []
    assert sum("https://example.com/works/" in json.dumps(message) for message in result["messages"]) == 9


def test_an_opening_request_kept_whole_leaves_room_for_a_later_user_note() -> None:
    opening: Final = {"role": "user", "content": "Project brief for the whole session.\n" + "Keep every table tidy.\n" * 900}
    exchanges: Final = [
        message
        for call in range(12)
        for message in (
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{call}",
                        "name": "write_rows",
                        "input": {"rows": f"{call} 48213 77120 90411 " * 40},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": f"toolu_{call}", "content": f"Wrote table {call}.\n" * 60}
                ],
            },
        )
    ]
    note: Final = {"role": "user", "content": "Note for later: the deploy ticket number for Halcyon is 731904."}
    messages: Final = [
        opening,
        *exchanges,
        {"role": "assistant", "content": "Stage one is done."},
        note,
        {"role": "assistant", "content": "All stages are done."},
        {"role": "user", "content": "What is the deploy ticket number for Halcyon?"},
    ]

    result: Final = _compress_anthropic(messages, trigger=10_000, target=7_000)

    assert result["cache"], "the session was not compressed"
    assert result["messages"][0] == opening
    assert note in result["messages"]
