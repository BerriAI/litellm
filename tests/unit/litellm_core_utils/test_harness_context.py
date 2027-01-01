import pytest

from litellm.litellm_core_utils.prompt_templates.factory import resolve_structured_messages
from litellm.litellm_core_utils.harness_context import (
    CODEX_MARKERS,
    OPENCODE_MARKERS,
    SYSTEM_REMINDER_MARKERS,
    human_text,
    iter_human_asks_newest_first,
    message_text,
    reminder_markers_for_request,
    strip_marked_blocks,
    without_harness_context,
    without_marked_blocks,
)

_REMINDER = "<system-reminder>\nContents of AGENTS.md\n</system-reminder>"


def test_text_after_a_character_that_lowercases_longer_keeps_its_own_characters() -> None:
    text = f"İstanbul {_REMINDER} weather today"

    assert strip_marked_blocks(text) == "İstanbul weather today"
    assert without_marked_blocks(text, SYSTEM_REMINDER_MARKERS) == "İstanbul\n\nweather today"


@pytest.mark.parametrize(
    "text",
    ["  plain text with trailing space \n", "an unclosed <system-reminder> tag stays", "</system-reminder> alone"],
)
def test_text_with_no_complete_block_is_left_byte_for_byte(text: str) -> None:
    assert without_marked_blocks(text, SYSTEM_REMINDER_MARKERS) == text


def test_a_conversation_without_harness_blocks_is_unchanged() -> None:
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": [{"type": "text", "text": "  keep my spacing  "}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "function": {"name": "ls"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "a.txt"},
    ]

    assert without_harness_context(messages, CODEX_MARKERS) == messages


def test_reminders_leave_every_message_and_tool_result_but_the_conversation_stays_whole() -> None:
    messages = [
        {"role": "user", "content": [{"type": "text", "text": _REMINDER}, {"type": "text", "text": "fix the bug"}]},
        {"role": "assistant", "content": _REMINDER, "tool_calls": [{"id": "call-1", "function": {"name": "ls"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": _REMINDER},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call-2", "content": f"a.txt\n\n{_REMINDER}"}],
        },
        {"type": "function_call_output", "call_id": "call-3", "output": f"b.txt {_REMINDER}"},
        {"role": "user", "content": _REMINDER},
        {"role": "user", "content": [{"type": "text", "text": _REMINDER}]},
    ]

    assert without_harness_context(messages, SYSTEM_REMINDER_MARKERS) == [
        {"role": "user", "content": [{"type": "text", "text": "fix the bug"}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "function": {"name": "ls"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": ""},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call-2", "content": "a.txt"}]},
        {"type": "function_call_output", "call_id": "call-3", "output": "b.txt"},
    ]


def test_a_codex_instruction_message_is_dropped_while_its_markers_are_only_used_when_asked_for() -> None:
    agents_md = {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": "# AGENTS.md instructions for /work\n\n<INSTRUCTIONS>\nUse tabs.\n</INSTRUCTIONS>",
            }
        ],
    }
    typed = {"role": "user", "content": [{"type": "input_text", "text": "count the words"}]}

    assert without_harness_context([agents_md, typed], CODEX_MARKERS) == [typed]
    assert without_harness_context([agents_md, typed], SYSTEM_REMINDER_MARKERS) == [agents_md, typed]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (f"hello {_REMINDER}", "hello"),
        (None, None),
        ({"not": "a list"}, {"not": "a list"}),
        (["raw string item", 3], ["raw string item", 3]),
    ],
)
def test_messages_that_are_not_a_list_of_objects_pass_through(messages: object, expected: object) -> None:
    assert without_harness_context(messages, SYSTEM_REMINDER_MARKERS) == expected


def test_iter_human_asks_newest_first_walks_past_tool_results_and_reminders() -> None:
    messages = [
        {"role": "user", "content": "first ask"},
        {"role": "user", "content": [{"type": "text", "text": _REMINDER}, {"type": "text", "text": "second ask"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "output"}]},
        {"role": "user", "content": _REMINDER},
    ]

    assert list(iter_human_asks_newest_first(messages)) == ["second ask", "first ask"]
    assert message_text([{"type": "input_text", "text": "hi"}, {"type": "image_url", "image_url": {}}]) == "hi"
    assert human_text(f"{_REMINDER} live ask") == "live ask"


def test_a_resent_reasoning_summary_is_never_the_newest_human_ask_on_responses() -> None:
    messages = resolve_structured_messages(
        None,
        {
            "litellm_metadata": {"user_api_key_request_route": "/v1/responses"},
            "input": [
                {"role": "user", "content": "Plan the trip, then check the weather in Paris"},
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "Drafting the weather note"}],
                    "content": [],
                    "encrypted_content": "gAAAA",
                },
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"},
            ],
        },
    )

    assert messages is not None
    assert next(iter_human_asks_newest_first(messages)) == "Plan the trip, then check the weather in Paris"


@pytest.mark.parametrize(
    ("request_kwargs", "expected"),
    [
        ({"litellm_metadata": {"user_agent": "codex_cli_rs/0.50.0"}}, CODEX_MARKERS),
        ({"metadata": {"user_agent": "opencode/1.2.3"}}, OPENCODE_MARKERS),
        ({"litellm_metadata": {"user_agent": "claude-cli/2.1.0"}}, SYSTEM_REMINDER_MARKERS),
        ({}, SYSTEM_REMINDER_MARKERS),
    ],
)
def test_reminder_markers_for_request_selects_agent_markers(
    request_kwargs: dict[str, object], expected: tuple[tuple[str, str], ...]
) -> None:
    assert reminder_markers_for_request(request_kwargs) == expected
