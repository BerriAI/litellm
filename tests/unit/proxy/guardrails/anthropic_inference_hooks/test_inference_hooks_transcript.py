import json
from typing import Final

import pytest
from pydantic import JsonValue

from litellm.proxy.guardrails.anthropic_inference_hooks.transcript import (
    MalformedFrame,
    TranscriptFrame,
    UnscannedFrame,
    anthropic_request,
    parse_frame,
)


def _message(*blocks: JsonValue, role: str = "user") -> dict[str, JsonValue]:
    return {"role": role, "content": list(blocks)}


def _transcript(*messages: JsonValue, frame_type: str = "prompt") -> TranscriptFrame:
    frame: Final = parse_frame(json.dumps({"type": frame_type, "messages": list(messages)}).encode())
    assert isinstance(frame, TranscriptFrame), frame
    return frame


def _text(text: str) -> dict[str, JsonValue]:
    return {"type": "text", "text": text}


def test_every_known_block_becomes_the_anthropic_messages_block_guardrails_read() -> None:
    call: Final = {"filters": [{"name": "Ana", "limit": 5}], "note": None}
    frame: Final = _transcript(
        _message(
            _text("hello"),
            {"type": "attachment", "file_name": "q2.txt", "media_type": "text/plain", "size_bytes": 3, "text": "Q2"},
        ),
        _message({"type": "tool_use", "id": "toolu_1", "tool_name": "search", "input": call}, role="assistant"),
        _message({"type": "tool_result", "content": "row 1", "is_error": True, "tool_use_id": "toolu_1"}),
    )
    assert anthropic_request(frame)["messages"] == [
        _message(_text("hello"), _text("q2.txt\nQ2")),
        _message(
            _text("filters\nname\nAna\nlimit\n5\nnote"),
            {"type": "tool_use", "id": "toolu_1", "name": "search", "input": call},
            role="assistant",
        ),
        _message({"type": "tool_result", "tool_use_id": "toolu_1", "content": "row 1", "is_error": True}),
    ]


def test_null_fields_are_read_as_missing() -> None:
    frame: Final = _transcript(
        _message({"type": "attachment", "file_name": None, "media_type": None, "size_bytes": None, "text": None}),
        _message({"type": "tool_use", "id": None, "tool_name": None, "input": None}, role="assistant"),
        _message({"type": "tool_result", "content": "x", "is_error": False, "tool_name": None, "tool_use_id": None}),
    )
    assert anthropic_request(frame)["messages"] == [
        _message({"type": "tool_use", "id": "", "name": "", "input": {}}, role="assistant"),
        _message({"type": "tool_result", "tool_use_id": "", "content": "x", "is_error": False}),
    ]


def test_unknown_blocks_fields_and_roles_are_tolerated() -> None:
    frame: Final = _transcript(
        _message({"type": "hologram", "text": 7}, {**_text("kept"), "later_field": {}}, role="operator"),
        _message({"type": "hologram"}),
    )
    assert anthropic_request(frame)["messages"] == [_message(_text("kept"))]


def test_a_tool_call_frame_is_read_from_its_last_message() -> None:
    earlier, latest = _message(_text("earlier")), _message(_text("latest"), role="assistant")
    assert anthropic_request(_transcript(earlier, latest, frame_type="tool_call"))["messages"] == [latest]
    assert anthropic_request(_transcript(earlier, latest))["messages"] == [earlier, latest]


@pytest.mark.parametrize("frame_type", ["file", "session_end"])
def test_a_frame_of_another_type_is_not_a_transcript_whatever_it_holds(frame_type: str) -> None:
    frame: Final = parse_frame(json.dumps({"type": frame_type, "messages": 1, "file": {}}).encode())
    assert isinstance(frame, UnscannedFrame), frame
    assert frame.type == frame_type


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"[]",
        b"{}",
        b'{"type": 1}',
        b'{"type": "prompt"}',
        b'{"type": "prompt", "messages": [{"role": "user", "content": [{"type": "text"}]}]}',
        b'{"type": "prompt", "messages": [{"role": "user", "content": ["SECRET-VALUE"]}]}',
        b'{"type": "tool_call", "messages": [{"role": "user", "content": [{"type": "tool_result", "content": 1}]}]}',
    ],
)
def test_a_body_whose_text_cannot_be_read_is_malformed(body: bytes) -> None:
    frame: Final = parse_frame(body)
    assert isinstance(frame, MalformedFrame), frame
    assert frame.reason and "SECRET-VALUE" not in frame.reason
