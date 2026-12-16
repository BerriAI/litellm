from __future__ import annotations

import json
import re
from dataclasses import dataclass
from json import JSONDecodeError
from typing import TYPE_CHECKING, Final

from mcp_native_read import ToolRequest
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mcp.types import CallToolResult

_TIMESTAMP_PATTERN: Final = r"[0-9]+\.[0-9]{6}"
_PARENT_HEADER: Final = re.compile(
    rf"\A(?:Channel: [^\n]*\n\n)?=== THREAD PARENT MESSAGE ===\n"
    rf"From: [^\n]*\nTime: [^\n]*\nMessage TS: (?P<ts>{_TIMESTAMP_PATTERN})\n"
)
_REPLIES_HEADER: Final = re.compile(
    r"\n\n=== THREAD REPLIES \((?P<declared>[1-9][0-9]*) of [1-9][0-9]* replies\) ===\n\n"
)
_REPLY_HEADER: Final = re.compile(
    rf"(?m)^--- Reply (?P<index>[1-9][0-9]*) of (?P<total>[1-9][0-9]*) ---\n"
    rf"From: [^\n]*\nTime: [^\n]*\nMessage TS: (?P<ts>{_TIMESTAMP_PATTERN})\n"
)
_NO_REPLIES: Final = "\n\nNo thread messages\n"


@dataclass(frozen=True, slots=True, repr=False)
class Slack:
    channel_id: str
    thread_ts: str
    reply_ts: str
    marker: str

    def __post_init__(self) -> None:
        if not self.channel_id.strip() or not self.marker.strip() or "\n" in self.marker:
            raise ValueError("expected a Slack channel and single-line reply marker")
        if not all(re.fullmatch(_TIMESTAMP_PATTERN, ts) for ts in (self.thread_ts, self.reply_ts)):
            raise ValueError("expected Slack timestamp strings")
        if self.reply_ts == self.thread_ts:
            raise ValueError("Slack reply must differ from the parent message")
        if self.marker in self.channel_id or self.marker in self.thread_ts:
            raise ValueError("Slack reply marker must be independent of the request")

    def thread_request(self) -> ToolRequest:
        return ToolRequest(
            "slack_read_thread",
            {"channel_id": self.channel_id, "message_ts": self.thread_ts, "response_format": "detailed"},
            optional=frozenset(("response_format",)),
            strict_result=True,
        )


class _RenderedEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)
    messages: str = Field(min_length=1, repr=False)
    pagination_info: str = Field(min_length=1, repr=False)


@dataclass(frozen=True, slots=True, repr=False)
class SlackThread:
    thread_ts: str
    replies: tuple[tuple[str, str], ...]

    def reply_text(self, reply_ts: str) -> str | None:
        return next((text for ts, text in self.replies if ts == reply_ts), None)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: Final = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate Slack field")
    return fields


def _rendered_text(raw: str) -> str:
    if not raw.lstrip().startswith("{"):
        return raw
    try:
        json.loads(raw, object_pairs_hook=_unique_fields)
        return _RenderedEnvelope.model_validate_json(raw).messages
    except (JSONDecodeError, ValueError):
        raise ValueError("invalid Slack thread body") from None


def _message_text(segment: str) -> str:
    return "\n".join(line.removeprefix("> ") for line in segment.strip("\n").split("\n"))


def _reply_rows(reply_text: str, matches: tuple[re.Match[str], ...], declared: int) -> tuple[tuple[str, str], ...]:
    totals: Final = tuple(int(match.group("total")) for match in matches)
    indices: Final = tuple(int(match.group("index")) for match in matches)
    expected: Final = tuple(range(1, len(matches) + 1))
    if totals != (len(matches),) * len(matches) or indices != expected or declared != len(matches):
        raise ValueError("invalid Slack thread body")
    return tuple(
        (
            match.group("ts"),
            _message_text(reply_text[match.end() : matches[index + 1].start() if index + 1 < len(matches) else None]),
        )
        for index, match in enumerate(matches)
    )


def parse_slack_thread(result: CallToolResult) -> SlackThread:
    from mcp.types import TextContent

    structured: Final[object] = result.model_dump(include={"structured_content"}).get("structured_content")
    if (
        result.is_error
        or result.result_type != "complete"
        or len(result.content) != 1
        or not isinstance(result.content[0], TextContent)
        or structured is not None
    ):
        raise ValueError("expected one completed Slack text result")

    rendered: Final = _rendered_text(result.content[0].text)
    parent: Final = _PARENT_HEADER.match(rendered)
    if parent is None:
        raise ValueError("invalid Slack thread body")
    if rendered.endswith(_NO_REPLIES):
        return SlackThread(parent.group("ts"), ())
    sections: Final = tuple(_REPLIES_HEADER.finditer(rendered, parent.end()))
    if len(sections) != 1:
        raise ValueError("invalid Slack thread body")
    section: Final = sections[0]
    reply_text: Final = rendered[section.end() :]
    replies: Final = tuple(_REPLY_HEADER.finditer(reply_text))
    rows: Final = _reply_rows(reply_text, replies, int(section.group("declared")))
    timestamps: Final = (parent.group("ts"), *(timestamp for timestamp, _ in rows))
    if len(frozenset(timestamps)) != len(timestamps):
        raise ValueError("Slack response has duplicate message timestamps")
    return SlackThread(parent.group("ts"), rows)
