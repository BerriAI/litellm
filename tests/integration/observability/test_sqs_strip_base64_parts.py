"""`sqs_strip_base64_files` across attachment kinds and conversation shapes: SQS is sent the conversation
without its attachments, and a second callback keeps every part it was sent, in either callback order.

Logs carry a base64 payload longer than 64 characters as a size placeholder, so the expected logged
attachment is the placeholder, and the short payloads here are logged whole."""

import json
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from _sqs_strip_support import (
    ACCEPTED,
    BLOB,
    IMAGE_URI,
    OPENAI_MODEL,
    ORDERS,
    PDF_URI,
    SMALL_URI,
    TRUNCATED,
    Rig,
    attachments,
    chat_request,
    image_part,
    part_types,
    sqs_rig,
)
from integration._support.client import JsonValue

pytestmark: Final = pytest.mark.timeout(300)

LOGGED_PDF_URI: Final = f"data:application/pdf;base64,{TRUNCATED}"
LOGGED_IMAGE_URI: Final = f"data:image/png;base64,{TRUNCATED}"
AUDIO: Final[dict[str, JsonValue]] = {"type": "input_audio", "input_audio": {"data": BLOB, "format": "wav"}}
SENT: Final[dict[str, dict[str, JsonValue]]] = {
    "file": {"type": "file", "file": {"filename": "scan.pdf", "file_data": PDF_URI}},
    "audio": AUDIO,
    "pdf_url": image_part(PDF_URI),
}
LOGGED: Final[dict[str, dict[str, JsonValue]]] = {
    "file": {"type": "file", "file": {"filename": "scan.pdf", "file_data": LOGGED_PDF_URI}},
    "audio": {"type": "input_audio", "input_audio": {"data": TRUNCATED, "format": "wav"}},
    "pdf_url": image_part(LOGGED_PDF_URI),
}


@pytest.fixture(scope="module", params=ORDERS)
def rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with sqs_rig(
        tmp_path_factory.mktemp(f"sqs-strip-parts-{request.param}"),
        request.param,
        {"sqs_strip_base64_files": True},
    ) as owned:
        yield owned


@pytest.mark.parametrize("kind", SENT)
def test_sqs_strip_keeps_the_attachment_for_the_other_callback(rig: Rig, kind: str) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    text: Final[dict[str, JsonValue]] = {"type": "text", "text": marker}
    answered: Final = rig.send("chat", chat_request(marker, [{"role": "user", "content": [text, SENT[kind]]}]))
    assert answered.status_code == 200, answered.text
    assert rig.provider_attachments(marker) == [1]

    queued: Final = rig.delivered_once(marker)
    assert queued["messages"] == [{"role": "user", "content": [text]}]

    logged: Final = [{"role": "user", "content": [text, LOGGED[kind]]}]
    handed: Final = rig.handed_once(marker)
    assert handed["current"]["messages"] == logged

    held: Final = rig.held_after_sqs_ran(marker)
    assert [payload["messages"] for payload in held] == [logged] * len(held)


def _conversation(marker: str, image: str) -> list[JsonValue]:
    """Five turns: two user turns with three images between them, and a tool call and tool result that each
    carry a short data URI in a string."""
    call: Final = {
        "id": "call_sqs_strip",
        "type": "function",
        "function": {"name": "render", "arguments": json.dumps({"picture": SMALL_URI})},
    }
    return [
        {"role": "system", "content": "Describe what you are shown"},
        {"role": "user", "content": [{"type": "text", "text": marker}, image_part(image)]},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_sqs_strip", "content": f"rendered {SMALL_URI}"},
        {"role": "user", "content": [image_part(image), {"type": "text", "text": "and this one"}, image_part(image)]},
    ]


def test_sqs_strip_keeps_every_turn_of_a_conversation_for_the_other_callback(rig: Rig) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    answered: Final = rig.send("chat", chat_request(marker, _conversation(marker, IMAGE_URI)))
    assert answered.status_code == 200, answered.text
    assert rig.provider_attachments(marker) == [5]

    queued: Final = rig.delivered_once(marker)
    assert part_types(queued["messages"]) == ["str", ["text"], "NoneType", "str", ["text"]], queued["messages"]
    assert attachments(queued) == 0, queued
    assert json.dumps(queued["messages"]).count("[BASE64_REDACTED]") == 2, queued["messages"]

    logged: Final = _conversation(marker, LOGGED_IMAGE_URI)
    handed: Final = rig.handed_once(marker)
    assert handed["current"]["messages"] == logged

    held: Final = rig.held_after_sqs_ran(marker)
    assert [payload["messages"] for payload in held] == [logged] * len(held)


def test_sqs_strip_keeps_a_data_uri_in_text_content_for_the_other_callback(rig: Rig) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    messages: Final[list[JsonValue]] = [{"role": "user", "content": f"{marker} {SMALL_URI}"}]
    answered: Final = rig.send("chat", chat_request(marker, messages))
    assert answered.status_code == 200, answered.text
    assert rig.provider_attachments(marker) == [1]

    queued: Final = rig.delivered_once(marker)
    assert queued["messages"] == [{"role": "user", "content": f"{marker} [BASE64_REDACTED]"}]

    handed: Final = rig.handed_once(marker)
    assert handed["current"]["messages"] == messages

    held: Final = rig.held_after_sqs_ran(marker)
    assert [payload["messages"] for payload in held] == [messages] * len(held)


def test_sqs_strip_leaves_an_embedding_input_alone(rig: Rig) -> None:
    marker: Final = f"{ACCEPTED}-{uuid.uuid4().hex}"
    answered: Final = rig.send("embeddings", {"model": OPENAI_MODEL, "user": marker, "input": [marker, "more text"]})
    assert answered.status_code == 200, answered.text

    logged: Final = [{"role": "user", "content": marker}, {"role": "user", "content": "more text"}]
    queued: Final = rig.delivered_once(marker)
    assert queued["messages"] == logged

    handed: Final = rig.handed_once(marker)
    assert handed["current"]["messages"] == logged

    held: Final = rig.held_after_sqs_ran(marker)
    assert [payload["messages"] for payload in held] == [logged] * len(held)
