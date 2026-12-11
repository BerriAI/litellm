import base64
import json
from email.message import Message
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from typing import Final

import pytest
from integration._support.wire import Reply, Request, wire_server

import litellm

_PNG_BYTES: Final = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff"
    b"\x89\x99=\x1d\x00\x00\x00\x00IEND\xaeB`\x82"
)
_IMAGE_B64: Final = base64.b64encode(_PNG_BYTES).decode()
_PROMPT: Final = "a plain blue square"
_GPT_IMAGE_FIELDS: Final = {"output_format": "webp", "moderation": "low"}


def _one_image(request: Request) -> Reply:
    assert request.method == "POST", request.method
    return Reply(body=json.dumps({"created": 1700000000, "data": [{"b64_json": _IMAGE_B64}]}).encode())


def _multipart_parts(request: Request) -> tuple[Message, ...]:
    envelope: Final = f"content-type: {request.headers['content-type']}\r\n\r\n".encode() + request.body
    parsed: Final = BytesParser(policy=HTTP).parsebytes(envelope)
    assert parsed.is_multipart(), request.headers["content-type"]
    return tuple(parsed.iter_parts())


def _text_part(part: Message) -> tuple[str, str]:
    name: Final = part.get_param("name", header="content-disposition")
    payload: Final = part.get_payload(decode=True)
    assert isinstance(name, str) and isinstance(payload, bytes), (name, type(payload))
    return (name, payload.decode())


def _text_parts(parts: tuple[Message, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(_text_part(part) for part in parts if part.get_filename() is None))


def _file_part_count(parts: tuple[Message, ...]) -> int:
    return sum(1 for part in parts if part.get_filename() is not None)


def test_sync_image_generation_sends_gpt_image_output_format_and_moderation_to_openai() -> None:
    with wire_server(_one_image) as wire:
        result: Final = litellm.image_generation(
            model="openai/gpt-image-1",
            prompt=_PROMPT,
            size="1024x1024",
            quality="medium",
            api_base=wire.url,
            api_key="synthetic-openai-key",
            **_GPT_IMAGE_FIELDS,
        )
        received: Final = wire.drain()

    assert [(request.method, request.target) for request in received] == [("POST", "/images/generations")]
    assert json.loads(received[0].body) == {
        "model": "gpt-image-1",
        "prompt": _PROMPT,
        "size": "1024x1024",
        "quality": "medium",
        **_GPT_IMAGE_FIELDS,
    }, "a direct output_format or moderation param must reach OpenAI's JSON body"
    assert [image.b64_json for image in result.data or ()] == [_IMAGE_B64]


@pytest.mark.parametrize("passed_as", ("direct_params", "extra_body"))
def test_sync_image_edit_sends_gpt_image_output_format_and_moderation_in_the_multipart_form(
    tmp_path: Path, passed_as: str
) -> None:
    reference: Final = tmp_path / "reference.png"
    reference.write_bytes(_PNG_BYTES)
    fields: Final = {"extra_body": dict(_GPT_IMAGE_FIELDS)} if passed_as == "extra_body" else dict(_GPT_IMAGE_FIELDS)
    with wire_server(_one_image) as wire, reference.open("rb") as image:
        result: Final = litellm.image_edit(
            model="openai/gpt-image-1",
            image=image,
            prompt=_PROMPT,
            size="1024x1024",
            quality="medium",
            api_base=wire.url,
            api_key="synthetic-openai-key",
            **fields,
        )
        received: Final = wire.drain()

    assert [(request.method, request.target) for request in received] == [("POST", "/images/edits")]
    parts: Final = _multipart_parts(received[0])
    assert _text_parts(parts) == (
        ("model", "gpt-image-1"),
        ("moderation", "low"),
        ("output_format", "webp"),
        ("prompt", _PROMPT),
        ("quality", "medium"),
        ("size", "1024x1024"),
    ), f"output_format and moderation passed as {passed_as} must reach OpenAI's edit form once each"
    assert _file_part_count(parts) == 1
    assert [image.b64_json for image in result.data or ()] == [_IMAGE_B64]
