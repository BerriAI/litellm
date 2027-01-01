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


_SEARCH_CALL: Final[Mapping[str, object]] = {
    "role": "assistant",
    "content": [{"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}],
}
_SEARCH_RESULT: Final[Mapping[str, object]] = {
    "type": "tool_result",
    "tool_use_id": "toolu_1",
    "content": "kubernetes ingress certificate",
}
_SCREENSHOT_URL: Final = "https://example.com/screenshot.png"
_SCREENSHOT: Final[Mapping[str, object]] = {"type": "image", "source": {"type": "url", "url": _SCREENSHOT_URL}}


def _document(topic: str, lines: int = 400) -> str:
    return "\n".join(f"{topic} alpha bravo charlie delta echo foxtrot golf hotel {line}" for line in range(lines))


def _tokens(text: str) -> int:
    return token_counter(model="gpt-4o", text=text)


@pytest.mark.parametrize(
    "turns_after_the_documents",
    [
        ({"role": "user", "content": "Fix the rounding"},),
        (
            {"role": "user", "content": "Fix the rounding"},
            _SEARCH_CALL,
            {"role": "user", "content": [_SEARCH_RESULT]},
        ),
        (
            _SEARCH_CALL,
            {"role": "user", "content": [_SEARCH_RESULT, {"type": "text", "text": "Fix the rounding"}]},
        ),
        (
            {"role": "user", "content": "Fix the rounding"},
            {"role": "assistant", "content": "Can you share a screenshot?"},
            {"role": "user", "content": [_SCREENSHOT]},
            _SEARCH_CALL,
            {"role": "user", "content": [_SEARCH_RESULT]},
        ),
    ],
    ids=["no tool call", "tool result after the request", "tool result beside the request", "image after the request"],
)
def test_history_is_ranked_against_the_users_request_not_a_tool_result(
    turns_after_the_documents: tuple[Mapping[str, object], ...],
) -> None:
    billing: Final = _document("billing invoice rounding")
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": billing},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _document("memo")},
        {"role": "assistant", "content": "ok"},
        *turns_after_the_documents,
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(billing),
        compression_target=_tokens(billing) * 5 // 4,
    )["messages"]

    assert sent[2]["content"] == billing
    assert sent[0]["content"] != messages[0]["content"]


_REQUEST: Final = "\n".join(
    ("Fix the billing invoice ledger. Do not touch the production database.", _document("requirement", 150))
)


@pytest.mark.parametrize(
    "request_turns",
    [
        ({"role": "user", "content": _REQUEST},),
        ({"role": "user", "content": [{"type": "text", "text": _REQUEST}]},),
        (
            {"role": "user", "content": _REQUEST},
            {"role": "assistant", "content": "Can you share a screenshot?"},
            {"role": "user", "content": [_SCREENSHOT]},
        ),
    ],
    ids=["string", "text block", "screenshot sent after it"],
)
def test_the_users_request_is_sent_whole_while_the_agent_calls_tools(
    request_turns: tuple[Mapping[str, object], ...],
) -> None:
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        *request_turns,
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=_tokens(_REQUEST) * 2,
    )["messages"]

    assert sent[2] == messages[2]
    assert sent[0]["content"] != messages[0]["content"]


def test_a_harness_reminder_beside_a_tool_result_is_not_taken_for_the_users_request() -> None:
    reminder: Final = {"type": "text", "text": "<system-reminder>Keep the todo list current.</system-reminder>"}
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT, reminder]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=_tokens(_REQUEST) * 2,
    )["messages"]

    assert sent[2] == messages[2]
    assert sent[0]["content"] != messages[0]["content"]


@pytest.mark.parametrize("limit_share_of_the_result", [2.0, 0.5], ids=["fits beside it", "past the limit alone"])
def test_a_short_request_is_sent_whole_when_a_large_tool_result_fills_the_target(
    limit_share_of_the_result: float,
) -> None:
    request: Final = "Fix the billing invoice ledger. Do not touch the production database."
    messages: Final = (
        {"role": "user", "content": request},
        _SEARCH_CALL,
        {"role": "user", "content": [{**_SEARCH_RESULT, "content": _document("old listing")}]},
        _SEARCH_CALL,
        {"role": "user", "content": [{**_SEARCH_RESULT, "content": _document("new listing")}]},
    )
    tool_result_tokens: Final = _tokens(_document("new listing"))

    result: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=tool_result_tokens,
        compression_target=tool_result_tokens // 2,
        stub_attachments_past_tokens=int(tool_result_tokens * limit_share_of_the_result),
    )

    assert result["compressed_tokens"] < result["original_tokens"]
    assert result["messages"][0]["content"] == request


@pytest.mark.parametrize(
    ("room_past_the_kept_rows", "request_whole"),
    [(100, True), (-100, False)],
    ids=["fits under the overflow limit", "would pass the overflow limit"],
)
def test_a_request_is_kept_whole_only_while_it_fits_beside_the_rows_already_kept(
    room_past_the_kept_rows: int, request_whole: bool
) -> None:
    latest_result: Final = {"role": "user", "content": [{**_SEARCH_RESULT, "content": _document("new listing")}]}
    messages: Final = (
        {"role": "user", "content": _document("old notes")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        latest_result,
    )
    limit: Final = token_counter(model="gpt-4o", messages=[dict(m) for m in messages[2:]]) + room_past_the_kept_rows

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=limit,
    )["messages"]

    assert (sent[2]["content"] == _REQUEST) is request_whole
    assert sent[4] == latest_result


@pytest.mark.parametrize(
    ("model", "request_whole"),
    [("gpt-4o", True), ("my-unmapped-house-model", False)],
    ids=["half the model's window", "the trigger for a model the cost map lacks"],
)
def test_without_an_overflow_limit_the_request_is_capped_by_the_models_window(model: str, request_whole: bool) -> None:
    request: Final = "\n".join(("Fix the billing invoice ledger.", _document("requirement", 40)))
    messages: Final = (
        {"role": "user", "content": _document("old notes", 300)},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": request},
        _SEARCH_CALL,
        {"role": "user", "content": [{**_SEARCH_RESULT, "content": _document("new listing")}]},
    )
    trigger: Final = _tokens(_document("new listing")) * 4 // 5

    sent: Final = compress(
        messages,
        model=model,
        call_type=CallTypes.anthropic_messages,
        compression_trigger=trigger,
        compression_target=trigger,
    )["messages"]

    assert (sent[2]["content"] == request) is request_whole
    assert sent[0]["content"] != messages[0]["content"]


def test_tool_calls_sent_with_stubbed_results_count_against_the_request_limit() -> None:
    writes: Final = tuple(
        message
        for index in range(3)
        for message in (
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_w{index}",
                        "name": "write",
                        "input": {"text": _document("draft", 80)},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"toolu_w{index}", "content": "saved"}],
            },
        )
    )
    request_and_latest: Final = (
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )
    messages: Final = (
        {"role": "user", "content": _document("old notes")},
        {"role": "assistant", "content": "ok"},
        request_and_latest[0],
        *writes,
        *request_and_latest[1:],
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=token_counter(model="gpt-4o", messages=[dict(m) for m in request_and_latest])
        + 100,
    )["messages"]

    assert sent[2]["content"] != _REQUEST
    assert [m for m in sent if m in writes[::2]] == list(writes[::2])


def test_a_search_result_kept_whole_counts_once_against_the_request_limit() -> None:
    sources: Final = _document("billing invoice source")
    search_call: Final = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_s", "name": "search", "input": {}}],
    }
    search_result: Final = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_s",
                "content": [
                    {
                        "type": "search_result",
                        "source": "https://example.com/billing",
                        "title": "Billing",
                        "content": [{"type": "text", "text": sources}],
                    }
                ],
            }
        ],
    }
    request_and_latest: Final = (
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )
    messages: Final = (
        {"role": "user", "content": _document("old notes", 200)},
        {"role": "assistant", "content": "ok"},
        search_call,
        search_result,
        *request_and_latest,
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=token_counter(model="gpt-4o", messages=[dict(m) for m in messages]) + 100,
    )["messages"]

    assert sent[3] == search_result
    assert sent[4]["content"] == _REQUEST


def test_a_request_bigger_than_the_trigger_is_compressed_as_before() -> None:
    messages: Final = (
        {"role": "user", "content": _document("old notes")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) // 2,
        compression_target=_tokens(_REQUEST) // 2,
        stub_attachments_past_tokens=_tokens(_REQUEST) * 10,
    )["messages"]

    assert sent[2]["content"] != _REQUEST
    assert sent[4] == messages[4]


def test_a_request_holding_an_image_is_left_to_the_attachment_rules() -> None:
    request: Final = {"role": "user", "content": [{"type": "text", "text": _REQUEST}, _SCREENSHOT]}
    messages: Final = (
        {"role": "user", "content": _document("old notes")},
        {"role": "assistant", "content": "ok"},
        request,
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )
    request_and_latest: Final = token_counter(model="gpt-4o", messages=[dict(m) for m in messages[2:]])

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=request_and_latest + 100,
    )["messages"]

    assert sent[2] != request


def test_environment_details_beside_tool_results_are_not_taken_for_the_users_request() -> None:
    def details(listing: str) -> Mapping[str, object]:
        return {"type": "text", "text": f"<environment_details>\n{listing}\n</environment_details>"}

    request: Final = {
        "role": "user",
        "content": [{"type": "text", "text": _REQUEST}, details("Current time: 09:00")],
    }
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        request,
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT, details("Current time: 09:01")]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=_tokens(_REQUEST) * 10,
    )["messages"]

    assert sent[2] == request
    assert sent[0]["content"] != messages[0]["content"]


def test_a_task_notification_beside_a_tool_result_is_not_taken_for_the_users_request() -> None:
    notice: Final = {
        "type": "text",
        "text": "\n".join(
            (
                "<task-notification>",
                "<status>completed</status>",
                "<summary>Build finished</summary>",
                "</task-notification>",
            )
        ),
    }
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT, notice]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=_tokens(_REQUEST) * 10,
    )["messages"]

    assert sent[2] == messages[2]
    assert sent[0]["content"] != messages[0]["content"]


@pytest.mark.parametrize(
    ("call_type", "screenshot", "request_whole"),
    [
        (CallTypes.anthropic_messages, _SCREENSHOT, True),
        (CallTypes.completion, {"type": "image_url", "image_url": {"url": _SCREENSHOT_URL}}, False),
    ],
    ids=["anthropic messages", "chat completions as before"],
)
def test_a_question_before_a_screenshot_is_the_request_only_on_anthropic_messages(
    call_type: CallTypes, screenshot: Mapping[str, object], request_whole: bool
) -> None:
    messages: Final = (
        {"role": "user", "content": _document("billing invoice rounding")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        {"role": "assistant", "content": "Can you share a screenshot?"},
        {"role": "user", "content": [screenshot]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=call_type,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
    )["messages"]

    assert (sent[2]["content"] == _REQUEST) is request_whole


@pytest.mark.parametrize(
    ("drops_left_out_tool_exchanges", "request_whole"),
    [(False, True), (True, False)],
    ids=["keeps left-out tool calls", "drops them as before"],
)
def test_a_route_that_drops_left_out_tool_exchanges_keeps_the_last_user_message_as_the_request(
    drops_left_out_tool_exchanges: bool, request_whole: bool
) -> None:
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": _REQUEST},
        _SEARCH_CALL,
        {"role": "user", "content": [_SEARCH_RESULT]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(_REQUEST) * 2,
        compression_target=_tokens(_REQUEST),
        stub_attachments_past_tokens=_tokens(_REQUEST) * 10,
        drops_left_out_tool_exchanges=drops_left_out_tool_exchanges,
    )["messages"]

    assert (sent[2]["content"] == _REQUEST) is request_whole


def test_with_no_tool_call_history_is_ranked_against_the_whole_last_message() -> None:
    billing: Final = _document("billing invoice rounding")
    reminder: Final = "<system-reminder>This repo is the billing invoice rounding service.</system-reminder>"
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": billing},
        {"role": "assistant", "content": "ok"},
        {
            "role": "user",
            "content": [{"type": "text", "text": reminder}, {"type": "text", "text": "Fix the failing test"}],
        },
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(billing),
        compression_target=_tokens(billing) * 5 // 4,
    )["messages"]

    assert sent[2]["content"] == billing
    assert sent[0]["content"] != messages[0]["content"]


@pytest.mark.parametrize("approval", ["ok", "sounds good", "yes", "lgtm"])
def test_the_task_is_sent_whole_in_the_tool_turn_after_a_short_approval(approval: str) -> None:
    task: Final = "\n".join(("Fix the billing invoice rounding.", _document("billing invoice rounding")))
    messages: Final = (
        {"role": "user", "content": _document("kubernetes ingress certificate")},
        {"role": "assistant", "content": "What should I do?"},
        {"role": "user", "content": task},
        {"role": "assistant", "content": "Shall I read the billing module first?"},
        {"role": "user", "content": approval},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "billing.py"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "# billing invoice rounding\nround(total)"}
            ],
        },
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(task),
        compression_target=_tokens(task) * 5 // 4,
    )["messages"]

    assert sent[2]["content"] == task
    assert sent[0]["content"] != messages[0]["content"]


def test_text_beside_an_earlier_tool_result_stays_while_that_result_is_stubbed() -> None:
    listing: Final = _document("old listing")
    note: Final = {"type": "text", "text": "Also check the rounding"}
    messages: Final = (
        {"role": "user", "content": "Fix the billing invoice ledger"},
        _SEARCH_CALL,
        {"role": "user", "content": [{**_SEARCH_RESULT, "content": listing}, note]},
        {**_SEARCH_CALL, "content": [{"type": "tool_use", "id": "toolu_2", "name": "search", "input": {}}]},
        {"role": "user", "content": [{**_SEARCH_RESULT, "tool_use_id": "toolu_2", "content": "kubernetes ingress"}]},
    )

    sent: Final = compress(
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=_tokens(listing) // 2,
    )["messages"]

    result_turn: Final = _TOOL_RESULT_BLOCKS.validate_python(sent[2]["content"])
    assert result_turn[1] == note
    assert result_turn[0]["content"] != listing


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
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_time",
                    "content": [{"type": "text", "text": time_report}],
                },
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
        messages,
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=trigger,
        compression_target=target,
    )


def test_compression_that_would_send_more_tokens_sends_the_session_unchanged() -> None:
    messages: Final = [
        *({"role": "user" if turn % 2 == 0 else "assistant", "content": f"Status {turn} ok."} for turn in range(60)),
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


_ONE_LINE_RECORDS: Final = "".join(f"record {i} shipped; " for i in range(6_000))
_MANY_SHORT_LINES: Final = "\n".join(f"record {i} shipped to the warehouse" for i in range(3_000))
_CUT_MARKER: Final = re.compile(r"\n\.\.\.\[truncated for context window[^\]]*\]\.\.\.\n")
_CUT_TARGET: Final = 2_000


def _cut_single_relevant_message(history: str, compression_target: int = _CUT_TARGET) -> tuple[str, str, int]:
    result: Final = compress(
        [
            {"role": "user", "content": history},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.completion,
        compression_trigger=5_000,
        compression_target=compression_target,
    )
    assert list(result["cache"].values()) == [history]
    head, tail = _CUT_MARKER.split(str(result["messages"][0]["content"]))
    return head, tail, result["compressed_tokens"]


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
        pytest.param("这批记录已经发货。" * 6_000, id="one_line_of_chinese_text"),
        pytest.param(
            "\n".join(_ONE_LINE_RECORDS[start : start + 1_000] for start in range(0, 5_000, 1_000))
            + "\n"
            + _MANY_SHORT_LINES,
            id="long_lines_ahead_of_many_short_ones",
        ),
    ],
)
def test_a_relevant_message_with_lines_too_long_to_keep_whole_is_cut_to_the_target(history: str) -> None:
    head, tail, compressed_tokens = _cut_single_relevant_message(history)

    assert history.startswith(head) and history.endswith(tail)
    assert len(head) > len(tail) > len(head) // 4
    assert _CUT_TARGET * 4 // 5 < compressed_tokens <= _CUT_TARGET * 11 // 10


def test_a_long_line_mixing_dense_and_sparse_text_is_cut_to_the_target() -> None:
    history: Final = "这批记录已经发货。" * 1_000 + _ONE_LINE_RECORDS + "这批记录已经发货。" * 1_000

    head, tail, compressed_tokens = _cut_single_relevant_message(history)

    assert history.startswith(head) and history.endswith(tail)
    assert compressed_tokens <= _CUT_TARGET * 11 // 10


def test_dense_text_with_fewer_characters_than_three_per_token_of_the_target_is_still_cut() -> None:
    target: Final = 4_000
    history: Final = "这批记录已经发货。" * 1_200

    head, tail, compressed_tokens = _cut_single_relevant_message(history, compression_target=target)

    assert history.startswith(head) and history.endswith(tail)
    assert compressed_tokens <= target * 11 // 10


def test_a_character_cut_keeps_the_same_bytes_as_the_conversation_grows() -> None:
    first_turn: Final = [
        {"role": "user", "content": _ONE_LINE_RECORDS},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "which record shipped"},
    ]
    later_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": "Record 0 shipped."},
        {"role": "user", "content": "and which record shipped right after that one?"},
    ]

    cuts: Final = [
        str(
            compress(
                turn,
                model="gpt-4o",
                call_type=CallTypes.completion,
                compression_trigger=5_000,
                compression_target=_CUT_TARGET,
            )["messages"][0]["content"]
        )
        for turn in (first_turn, later_turn)
    ]

    assert _CUT_MARKER.search(cuts[0])
    assert cuts[0] == cuts[1], "a provider's prompt cache only matches a cut that stays byte-identical"


def test_a_continued_conversation_sends_every_message_up_to_its_cut_byte_identical() -> None:
    chatter: Final = [
        {
            "role": "user" if day % 2 == 0 else "assistant",
            "content": f"chit chat about the weather on day {day}. " * 300,
        }
        for day in range(6)
    ]
    first_turn: Final = [
        *chatter,
        {"role": "user", "content": _ONE_LINE_RECORDS},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "which record shipped on day 0"},
    ]
    later_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": "Record 0 shipped."},
        {"role": "user", "content": "and which record shipped on day 1"},
    ]

    sent: Final = [
        compress(
            turn,
            model="gpt-4o",
            call_type=CallTypes.completion,
            compression_trigger=5_000,
            compression_target=_CUT_TARGET,
        )["messages"][: len(chatter) + 1]
        for turn in (first_turn, later_turn)
    ]

    assert _CUT_MARKER.search(str(sent[0][-1]["content"]))
    assert sent[0] == sent[1], "a provider's prompt cache misses from the first message that differs"


@pytest.mark.parametrize("cuts_by_characters", [True, False])
def test_a_one_line_message_is_cut_by_characters_only_where_the_caller_allows_it(cuts_by_characters: bool) -> None:
    result: Final = compress(
        [
            {"role": "user", "content": _ONE_LINE_RECORDS},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "which record shipped"},
        ],
        model="gpt-4o",
        call_type=CallTypes.anthropic_messages,
        compression_trigger=5_000,
        compression_target=_CUT_TARGET,
        drops_left_out_tool_exchanges=True,
        cuts_by_characters=cuts_by_characters,
    )

    assert (result["messages"][0]["content"] != _ONE_LINE_RECORDS) is cuts_by_characters


def test_a_multi_line_message_is_still_cut_at_line_breaks() -> None:
    head, tail, compressed_tokens = _cut_single_relevant_message(_MANY_SHORT_LINES)

    whole_lines: Final = set(_MANY_SHORT_LINES.split("\n"))
    assert set(head.split("\n")) <= whole_lines
    assert set(tail.split("\n")) <= whole_lines
    assert compressed_tokens <= _CUT_TARGET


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
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Paris.", "signature": "sig"}, tool_use],
            },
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
        {
            "role": "user",
            "content": "Call get_weather for the capital of France. " + "Forecast notes for Paris. " * 400,
        },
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
def test_binding_check_never_starts_an_interactive_provider_sign_in(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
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
    opening: Final = {
        "role": "user",
        "content": "Migrate every billing table. Standing rule: end each reply with ZEBRA.",
    }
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
    opening: Final = {
        "role": "user",
        "content": "Project brief for the whole session.\n" + "Keep every table tidy.\n" * 900,
    }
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


def _search_session(opening: Mapping[str, object], answer_lines: int) -> list[Mapping[str, object]]:
    def search_turn(turn: int) -> list[Mapping[str, object]]:
        return [
            {"role": "user", "content": f"Now search for works report {turn}."},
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
            {"role": "assistant", "content": f"Works report {turn} says the crews stay on site.\n" * answer_lines},
        ]

    return [
        opening,
        {"role": "assistant", "content": "Sure, send the first topic."},
        *(message for turn in range(9) for message in search_turn(turn)),
        {"role": "user", "content": "Is works report 0 on schedule?"},
    ]


def test_search_results_kept_whole_leave_an_opening_request_below_the_target_whole() -> None:
    opening: Final = {
        "role": "user",
        "content": "Help me research city works.\n"
        + "Background: our office files every memo by section.\n" * 150
        + "Standing rule: end each reply with ZEBRA.\n"
        + "Background: our office labels every folder by year.\n" * 150,
    }
    messages: Final = _search_session(opening, answer_lines=300)

    result: Final = _compress_anthropic(messages, trigger=10_000, target=7_000)

    assert result["cache"], "the session was not compressed"
    assert result["messages"][0] == opening
    assert sum("https://example.com/works/" in json.dumps(message) for message in result["messages"]) == 9


def test_search_results_kept_whole_do_not_keep_an_opening_request_above_the_target_whole() -> None:
    opening: Final = {
        "role": "user",
        "content": "Help me research city works.\n" + "Background: our office files every memo by section.\n" * 1200,
    }
    messages: Final = _search_session(opening, answer_lines=20)

    result: Final = _compress_anthropic(messages, trigger=10_000, target=7_000)

    assert result["cache"], "the session was not compressed"
    assert result["messages"][0] != opening
    assert (
        result["compressed_tokens"]
        < result["original_tokens"] - token_counter(model="gpt-4o", text=str(opening["content"])) // 2
    )
    assert sum("https://example.com/works/" in json.dumps(message) for message in result["messages"]) == 9
