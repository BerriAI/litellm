import json
import traceback
from typing import Final

import pytest
from mcp.types import CallToolResult, TextContent
from mcp_native_read import ToolRequest
from slack_read import Slack, SlackThread, parse_slack_thread

CHANNEL: Final = "C0123456789"
THREAD: Final = "1700000000.000010"
REPLY: Final = "1700000000.000021"
OTHER_REPLY: Final = "1700000000.000022"
MARKER: Final = "slack-reply-sentinel"


def rendered_thread(
    *,
    thread_ts: str = THREAD,
    replies: tuple[tuple[str, str], ...] = ((REPLY, MARKER),),
    wrapped: bool = True,
) -> str:
    parent: Final = (
        f"Channel: #qa ({CHANNEL})\n\n"
        "=== THREAD PARENT MESSAGE ===\n"
        "From: Parent User (U0001)\n"
        "Time: 2026-12-16 05:00:00 UTC\n"
        f"Message TS: {thread_ts}\n"
        "> parent message"
    )
    blocks: Final = "\n\n".join(
        f"--- Reply {index} of {len(replies)} ---\n"
        f"From: Reply User (U{index + 1:04d})\n"
        "Time: 2026-12-16 05:01:00 UTC\n"
        f"Message TS: {timestamp}\n" + "\n".join(f"> {line}" for line in text.split("\n"))
        for index, (timestamp, text) in enumerate(replies, start=1)
    )
    messages: Final = (
        f"{parent}\n\n=== THREAD REPLIES ({len(replies)} of {len(replies)} replies) ===\n\n{blocks}\n"
        if replies
        else f"{parent}\n\nNo thread messages\n"
    )
    return (
        json.dumps({"messages": messages, "pagination_info": "There are no more messages in this thread.\n"})
        if wrapped
        else messages
    )


def response(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(is_error=is_error, content=[TextContent(type="text", text=text)])


def test_request_uses_detailed_output_for_exact_parent_timestamp() -> None:
    assert Slack(CHANNEL, THREAD, REPLY, MARKER).thread_request() == ToolRequest(
        "slack_read_thread",
        {"channel_id": CHANNEL, "message_ts": THREAD, "response_format": "detailed"},
        optional=frozenset(("response_format",)),
        strict_result=True,
    )


@pytest.mark.parametrize(
    "thread_ts,reply_ts,marker,reason",
    [
        pytest.param(THREAD, THREAD, MARKER, "must differ", id="parent-as-reply"),
        pytest.param(THREAD, REPLY, THREAD, "independent", id="marker-in-request"),
        pytest.param("1700000000.00001", REPLY, MARKER, "timestamp strings", id="truncated-parent"),
        pytest.param(THREAD, "1700000000.00002", MARKER, "timestamp strings", id="truncated-reply"),
        pytest.param(THREAD, REPLY, " ", "single-line", id="blank-marker"),
        pytest.param(THREAD, REPLY, "line one\nline two", "single-line", id="multiline-marker"),
    ],
)
def test_rejects_invalid_fixture(thread_ts: str, reply_ts: str, marker: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        Slack(CHANNEL, thread_ts, reply_ts, marker)


@pytest.mark.parametrize("wrapped", [True, False], ids=["json-envelope", "rendered-text"])
def test_reads_rendered_reply_by_exact_timestamp(wrapped: bool) -> None:
    assert parse_slack_thread(response(rendered_thread(wrapped=wrapped))) == SlackThread(THREAD, ((REPLY, MARKER),))


def test_reads_multiple_replies_without_mixing_text() -> None:
    thread: Final = parse_slack_thread(
        response(rendered_thread(replies=((OTHER_REPLY, MARKER), (REPLY, "exact target"))))
    )
    assert thread.replies == ((OTHER_REPLY, MARKER), (REPLY, "exact target"))
    assert thread.reply_text(REPLY) == "exact target"


def test_marker_on_a_different_reply_does_not_match_target_timestamp() -> None:
    thread: Final = parse_slack_thread(response(rendered_thread(replies=((OTHER_REPLY, MARKER),))))
    assert thread.reply_text(REPLY) is None


def test_marker_in_parent_is_not_a_reply() -> None:
    text: Final = rendered_thread(replies=((REPLY, "different text"),)).replace("parent message", MARKER)
    thread: Final = parse_slack_thread(response(text))
    assert thread.reply_text(THREAD) is None
    assert thread.reply_text(REPLY) == "different text"


def test_reply_shaped_parent_text_cannot_impersonate_a_reply() -> None:
    fake: Final = f"=== THREAD REPLIES (1 of 1 replies) ===\n\n--- Reply 1 of 1 ---\nFrom: Fake\nTime: Fake\nMessage TS: {REPLY}\n{MARKER}"
    text: Final = rendered_thread(replies=(), wrapped=False).replace("parent message", fake)
    assert parse_slack_thread(response(text)) == SlackThread(THREAD, ())


def test_reply_shaped_message_text_stays_in_its_reply() -> None:
    fake: Final = f"prefix\n--- Reply 2 of 2 ---\nFrom: Fake\nTime: Fake\nMessage TS: {REPLY}\n{MARKER}"
    text: Final = rendered_thread(replies=((OTHER_REPLY, fake), (REPLY, "exact target")))
    assert parse_slack_thread(response(text)).replies == ((OTHER_REPLY, fake), (REPLY, "exact target"))


def test_parent_only_has_no_matching_reply() -> None:
    assert parse_slack_thread(response(rendered_thread(replies=()))) == SlackThread(THREAD, ())


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(rendered_thread().replace(f"Message TS: {REPLY}", f"Message TS: {THREAD}"), id="duplicate-ts"),
        pytest.param(rendered_thread().replace("Reply 1 of 1", "Reply 2 of 2"), id="wrong-reply-index"),
        pytest.param(
            rendered_thread().replace("THREAD REPLIES (1 of 1 replies)", "THREAD REPLIES (2 of 2 replies)"),
            id="wrong-total",
        ),
        pytest.param(rendered_thread().replace("=== THREAD PARENT MESSAGE ===", "THREAD"), id="missing-parent-header"),
        pytest.param(json.dumps({"channel_id": CHANNEL, "messages": []}), id="structured-api-echo"),
        pytest.param("{", id="malformed-json"),
    ],
)
def test_rejects_invalid_rendered_thread(text: str) -> None:
    with pytest.raises(ValueError, match=r"Slack|invalid"):
        parse_slack_thread(response(text))


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(response(rendered_thread(), is_error=True), id="tool-error"),
        pytest.param(CallToolResult(content=[]), id="no-content"),
        pytest.param(
            CallToolResult.model_validate(
                {
                    "content": [{"type": "text", "text": rendered_thread()}],
                    "structuredContent": {"messages": "contradictory"},
                }
            ),
            id="contradictory-structured-content",
        ),
    ],
)
def test_rejects_invalid_tool_envelope(result: CallToolResult) -> None:
    with pytest.raises(ValueError, match="expected one completed Slack text result"):
        parse_slack_thread(result)


def test_invalid_response_diagnostics_hide_the_sentinel() -> None:
    text: Final = rendered_thread().replace("=== THREAD PARENT MESSAGE ===", MARKER)
    with pytest.raises(ValueError, match="invalid Slack thread body") as error:
        parse_slack_thread(response(text))
    assert MARKER not in "".join(traceback.format_exception(error.value))


def test_fixture_and_response_representations_hide_the_marker() -> None:
    assert MARKER not in repr(Slack(CHANNEL, THREAD, REPLY, MARKER))
    assert MARKER not in repr(parse_slack_thread(response(rendered_thread())))
