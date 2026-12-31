import base64
from collections.abc import Mapping

import pytest

from litellm.decisions.google_format import systemone_request
from litellm.llms.bedrock.guardrail_attachments import find_request_attachments
from litellm.types.utils import CallTypes

PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png").decode()
JPEG_B64 = base64.b64encode(b"\xff\xd8\xfffake-jpeg").decode()
WEBP_B64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WEBPVP8 fake-webp").decode()
GIF_B64 = base64.b64encode(b"GIF89afake-gif").decode()
OVERSIZE_PNG_B64 = base64.b64encode(b"\x89PNG" + b"\0" * (4 * 1024 * 1024)).decode()
PDF_B64 = base64.b64encode(b"%PDF-1.4 fake").decode()


def _png_item(encoded: str = PNG_B64) -> dict:
    return {"image": {"format": "png", "source": {"bytes": encoded}}}


def _jpeg_item() -> dict:
    return {"image": {"format": "jpeg", "source": {"bytes": JPEG_B64}}}


def _chat(*blocks: object, role: str = "user") -> dict:
    return {"messages": [{"role": role, "content": list(blocks)}]}


def _converse(*blocks: object, endpoint: str = "model/haiku/converse", provider: str = "bedrock") -> dict:
    return {
        "endpoint": endpoint,
        "custom_llm_provider": provider,
        "data": {"messages": [{"role": "user", "content": list(blocks)}]},
    }


TEXT = {"type": "text", "text": "hello"}


@pytest.mark.parametrize(
    "data, call_type, images, unscannable",
    [
        pytest.param(_chat(TEXT), CallTypes.acompletion.value, [], [], id="chat-text-only"),
        pytest.param(
            {"messages": [{"role": "user", "content": "hi"}]},
            CallTypes.acompletion.value,
            [],
            [],
            id="chat-string-content",
        ),
        pytest.param(
            _chat(TEXT, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}),
            CallTypes.acompletion.value,
            [_png_item()],
            [],
            id="chat-png-data-uri-after-text",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": f"data:image/jpeg;base64,{JPEG_B64}"}),
            CallTypes.completion.value,
            [_jpeg_item()],
            [],
            id="chat-jpeg-string-url",
        ),
        pytest.param(
            _chat(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}},
                TEXT,
                {"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{JPEG_B64}"}},
            ),
            CallTypes.acompletion.value,
            [_png_item(), _jpeg_item()],
            [],
            id="chat-two-images",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}),
            CallTypes.acompletion.value,
            [],
            ["image_url (remote URL or file id)"],
            id="chat-remote-image",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": f"data:image/gif;base64,{GIF_B64}"}}),
            CallTypes.acompletion.value,
            [],
            ["image_url (image/gif)"],
            id="chat-gif",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": "data:image/png;base64,***not-base64***"}}),
            CallTypes.acompletion.value,
            [],
            ["image_url (invalid base64)"],
            id="chat-malformed-base64",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{OVERSIZE_PNG_B64}"}}),
            CallTypes.acompletion.value,
            [],
            ["image_url (over 4 MB)"],
            id="chat-image-over-4mb",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}),
            CallTypes.acompletion.value,
            [],
            ["image_url (invalid base64)"],
            id="chat-empty-base64",
        ),
        pytest.param(
            _chat(
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{JPEG_B64}"},
                {"type": "input_file", "file_id": "file-1"},
            ),
            CallTypes.acompletion.value,
            [_png_item(), _jpeg_item()],
            ["input_file"],
            id="chat-anthropic-and-responses-shaped-parts",
        ),
        pytest.param(
            {"input": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]},
            CallTypes.aresponses.value,
            [],
            ["image_url (remote URL or file id)"],
            id="responses-chat-shaped-image-url",
        ),
        pytest.param(
            _converse({"audio": {"format": "mp3", "source": {"bytes": PDF_B64}}}),
            CallTypes.allm_passthrough_route.value,
            [],
            ["audio"],
            id="converse-audio",
        ),
        pytest.param(
            _chat(TEXT, {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{PDF_B64}"}}),
            CallTypes.acompletion.value,
            [],
            ["file"],
            id="chat-pdf-file",
        ),
        pytest.param(
            _chat(
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
            ),
            CallTypes.acompletion.value,
            [],
            ["input_audio", "video_url"],
            id="chat-audio-and-video",
        ),
        pytest.param(
            _chat(
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64}},
            ),
            CallTypes.anthropic_messages.value,
            [_png_item()],
            ["document"],
            id="anthropic-image-and-document",
        ),
        pytest.param(
            _chat({"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}),
            CallTypes.anthropic_messages.value,
            [],
            ["image (url or file source)"],
            id="anthropic-url-image",
        ),
        pytest.param(
            {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "hi"},
                            {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_B64}"},
                            {"type": "input_file", "file_data": f"data:application/pdf;base64,{PDF_B64}"},
                        ],
                    }
                ]
            },
            CallTypes.aresponses.value,
            [_png_item()],
            ["input_file"],
            id="responses-image-and-file",
        ),
        pytest.param({"input": "just text"}, CallTypes.responses.value, [], [], id="responses-string-input"),
        pytest.param(
            _converse({"text": "hi"}, _png_item(), {"document": {"format": "pdf", "source": {"bytes": PDF_B64}}}),
            CallTypes.allm_passthrough_route.value,
            [_png_item()],
            ["document"],
            id="converse-image-and-document",
        ),
        pytest.param(
            _converse({"image": {"format": "png", "source": {"s3Location": {"uri": "s3://b/k.png"}}}}),
            CallTypes.allm_passthrough_route.value,
            [],
            ["image (no inline bytes)"],
            id="converse-s3-image",
        ),
        pytest.param(
            _converse(
                {"video": {"format": "mp4", "source": {"bytes": PDF_B64}}}, endpoint="model/haiku/converse-stream"
            ),
            CallTypes.allm_passthrough_route.value,
            [],
            ["video"],
            id="converse-stream-video",
        ),
        pytest.param(
            _converse(_png_item(), endpoint="model/haiku/invoke"),
            CallTypes.allm_passthrough_route.value,
            [],
            [],
            id="bedrock-invoke-not-converse",
        ),
        pytest.param(
            _converse(_png_item(), provider="vertex_ai"),
            CallTypes.allm_passthrough_route.value,
            [],
            [],
            id="non-bedrock-passthrough",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": f"data:image/PNG;BASE64,{PNG_B64}"}}),
            CallTypes.acompletion.value,
            [_png_item()],
            [],
            id="chat-uppercase-data-uri",
        ),
        pytest.param(
            _chat(
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}},
                        {"type": "document", "source": {"type": "url", "url": "https://example.com/r.pdf"}},
                    ],
                }
            ),
            CallTypes.anthropic_messages.value,
            [_png_item()],
            ["document"],
            id="anthropic-tool-result-image-and-document",
        ),
        pytest.param(
            {
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": [
                            {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_B64}"},
                            {"type": "input_file", "file_id": "file-1"},
                        ],
                    },
                    {"type": "function_call_output", "call_id": "call_2", "output": "plain text"},
                ]
            },
            CallTypes.aresponses.value,
            [_png_item()],
            ["input_file"],
            id="responses-function-call-output-image-and-file",
        ),
        pytest.param(
            {
                "input": [
                    {
                        "type": "computer_call_output",
                        "call_id": "call_1",
                        "output": {"type": "computer_screenshot", "image_url": f"data:image/png;base64,{PNG_B64}"},
                    },
                    {
                        "type": "computer_call_output",
                        "call_id": "call_2",
                        "output": {"type": "computer_screenshot", "file_id": "file-1"},
                    },
                ]
            },
            CallTypes.responses.value,
            [_png_item()],
            ["computer_screenshot (remote URL or file id)"],
            id="responses-computer-screenshot",
        ),
        pytest.param(
            _converse(
                {
                    "toolResult": {
                        "toolUseId": "t1",
                        "content": [{"document": {"format": "pdf", "source": {"bytes": PDF_B64}}}, _png_item()],
                    }
                }
            ),
            CallTypes.allm_passthrough_route.value,
            [_png_item()],
            ["document"],
            id="converse-tool-result-document-and-image",
        ),
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}),
            CallTypes.call_mcp_tool.value,
            [],
            [],
            id="mcp-call-type-ignored",
        ),
    ],
)
def test_find_request_attachments(data, call_type, images, unscannable):
    found = find_request_attachments(data, call_type, skip_tool_messages=False, latest_user_message_only=False)

    assert list(found.images) == images
    assert list(found.unscannable) == unscannable


def test_whitespace_in_base64_is_stripped_before_sending():
    wrapped = PNG_B64[:8] + "\n" + PNG_B64[8:]
    data = _chat({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{wrapped}"}})

    found = find_request_attachments(data, CallTypes.acompletion.value, False, False)

    assert list(found.images) == [_png_item()]


def test_tool_messages_skipped_only_when_asked():
    data = {
        "messages": [
            {"role": "user", "content": [TEXT]},
            {"role": "tool", "content": [{"type": "file", "file": {"file_id": "file-1"}}]},
        ]
    }

    scanned = find_request_attachments(data, CallTypes.acompletion.value, False, False)
    skipped = find_request_attachments(data, CallTypes.acompletion.value, True, False)

    assert scanned.unscannable == ("file",)
    assert skipped.unscannable == ()


def test_scan_only_tool_results_keeps_only_tool_output():
    data = _chat(
        {"type": "document", "source": {"type": "url", "url": "https://example.com/user.pdf"}},
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "document", "source": {}}]},
    )

    everything = find_request_attachments(data, CallTypes.anthropic_messages.value, False, False)
    tool_only = find_request_attachments(data, CallTypes.anthropic_messages.value, False, False, True)
    skip_tool = find_request_attachments(data, CallTypes.anthropic_messages.value, True, False)

    assert everything.unscannable == ("document", "document")
    assert tool_only.unscannable == ("document",)
    assert skip_tool.unscannable == ("document",)
    assert find_request_attachments(data, CallTypes.anthropic_messages.value, True, False, True).unscannable == ()


def test_long_mime_is_truncated_in_label():
    data = _chat({"type": "image_url", "image_url": {"url": f"data:image/{'x' * 500};base64,{WEBP_B64}"}})

    found = find_request_attachments(data, CallTypes.acompletion.value, False, False)

    assert found.unscannable == (f"image_url (image/{'x' * 34})",)


def test_latest_user_message_only():
    data = {
        "messages": [
            {"role": "user", "content": [{"type": "file", "file": {"file_id": "old"}}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "image_url", "image_url": f"data:image/png;base64,{PNG_B64}"}]},
        ]
    }

    found = find_request_attachments(data, CallTypes.acompletion.value, False, True)

    assert list(found.images) == [_png_item()]
    assert found.unscannable == ()


def test_non_string_role_and_type_do_not_raise():
    data = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": f"data:image/png;base64,{PNG_B64}"}]},
            {"role": ["tool"], "type": {"x": 1}, "content": [{"type": "file", "file": {"file_id": "f"}}]},
            {"role": {"r": "tool"}, "type": ["function_call_output"], "content": [{"type": "file", "file": {}}]},
        ]
    }

    found = find_request_attachments(data, CallTypes.acompletion.value, True, False)

    assert list(found.images) == [_png_item()]
    assert found.unscannable == ("file", "file")


def test_converse_null_document_is_not_an_attachment():
    data = _converse(_png_item(), {"document": None}, {"video": None, "audio": None}, {"audio": {"format": "mp3"}})

    found = find_request_attachments(data, CallTypes.allm_passthrough_route.value, False, False)

    assert list(found.images) == [_png_item()]
    assert found.unscannable == ("audio",)


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "hi"}}, id="text"
        ),
        pytest.param(
            {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "hi"}]}},
            id="content",
        ),
        pytest.param({"type": "document", "source": {"type": "content", "content": "hi"}}, id="content-string"),
    ],
)
@pytest.mark.parametrize(
    "call_type", [CallTypes.anthropic_messages.value, CallTypes.acompletion.value], ids=["messages", "chat"]
)
def test_text_source_document_is_not_an_attachment(block, call_type):
    pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64}}

    found = find_request_attachments(_chat(TEXT, block, pdf), call_type, False, False)

    assert found.images == ()
    assert found.unscannable == ("document",)
    assert found.document_texts == ("hi",)


def test_unpadded_and_url_safe_base64_are_sent_as_standard_base64():
    raw = b"\x89PNG\r\n\x1a\n\xfb\xff\xfe-fake"
    standard = base64.b64encode(raw).decode()
    unpadded = standard.rstrip("=")
    url_safe = base64.urlsafe_b64encode(raw).decode().rstrip("=")
    data = _chat(
        *(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
            for encoded in (unpadded, url_safe)
        )
    )

    found = find_request_attachments(data, CallTypes.acompletion.value, False, False)

    assert unpadded != standard
    assert set("-_") & set(url_safe)
    assert list(found.images) == [_png_item(standard), _png_item(standard)]
    assert found.unscannable == ()


def test_oversize_base64_is_refused_by_length_before_decoding():
    encoded = "!" * (len(OVERSIZE_PNG_B64) + 4)
    data = _chat({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})

    found = find_request_attachments(data, CallTypes.acompletion.value, False, False)

    assert found.unscannable == ("image_url (over 4 MB)",)


@pytest.mark.parametrize(
    "call_type", [CallTypes.anthropic_messages.value, CallTypes.acompletion.value], ids=["messages", "chat"]
)
def test_images_inside_a_content_source_document_are_scanned(call_type):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}}
    pdf = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64}}
    block = {"type": "document", "source": {"type": "content", "content": [TEXT, image, pdf]}}

    found = find_request_attachments(_chat(block), call_type, False, False)

    assert list(found.images) == [_png_item()]
    assert found.unscannable == ("document",)
    assert found.document_texts == ("hello",)


def test_document_images_inside_a_tool_result_follow_the_tool_scope():
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}}
    document = {"type": "document", "source": {"type": "content", "content": [image]}}
    data = _chat({"type": "tool_result", "tool_use_id": "t1", "content": [document]})

    scanned = find_request_attachments(data, CallTypes.anthropic_messages.value, False, False)
    skipped = find_request_attachments(data, CallTypes.anthropic_messages.value, True, False)

    assert list(scanned.images) == [_png_item()]
    assert skipped.images == ()


def test_document_title_and_context_are_scanned_as_text():
    text_doc = {
        "type": "document",
        "title": "record",
        "context": "SSN 123-45-6789",
        "source": {"type": "text", "media_type": "text/plain", "data": "body"},
    }
    pdf = {
        "type": "document",
        "context": "note",
        "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64},
    }

    found = find_request_attachments(_chat(text_doc, pdf), CallTypes.anthropic_messages.value, False, False)

    assert found.document_texts == ("record\nSSN 123-45-6789\nbody", "note")
    assert found.unscannable == ("document",)


def _content_document(*inner: object) -> dict:
    return {"type": "document", "source": {"type": "content", "content": list(inner)}}


def test_nested_documents_are_scanned_and_deep_nesting_is_refused():
    inner_text = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "inner"}}
    nested = _content_document(inner_text, _content_document({"type": "text", "text": "deeper"}))
    too_deep = _content_document(_content_document(_content_document(_content_document(TEXT))))

    found = find_request_attachments(_chat(nested, too_deep), CallTypes.anthropic_messages.value, False, False)

    assert found.document_texts == ("inner", "deeper")
    assert found.unscannable == ("document (nested too deep)",)


def _png_bytes(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02"


def _jpeg_bytes(width: int, height: int) -> bytes:
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = b"\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x03"
    return b"\xff\xd8" + app0 + b"\xff" + sof0


def _image_url(mime: str, raw: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(raw).decode()}"}}


@pytest.mark.parametrize(
    "mime, raw, sent_format",
    [
        pytest.param("image/png", _jpeg_bytes(256, 256), "jpeg", id="jpeg-labeled-png"),
        pytest.param("image/jpeg", _png_bytes(256, 256), "png", id="png-labeled-jpeg"),
        pytest.param("image/png", _png_bytes(8000, 8000), "png", id="png-at-pixel-limit"),
        pytest.param("image/jpeg", _jpeg_bytes(8000, 10), "jpeg", id="jpeg-at-pixel-limit"),
    ],
)
def test_image_format_is_taken_from_the_bytes(mime, raw, sent_format):
    found = find_request_attachments(_chat(_image_url(mime, raw)), CallTypes.acompletion.value, False, False)

    assert [item["image"]["format"] for item in found.images] == [sent_format]
    assert found.unscannable == ()


@pytest.mark.parametrize(
    ("data", "call_type"),
    [
        pytest.param(
            _chat({"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{PNG_B64}"}}),
            CallTypes.acompletion.value,
            id="chat",
        ),
        pytest.param(
            {"state": "Invoice", "images": [{"content_type": "image/gif", "base64": PNG_B64}]},
            CallTypes.aextraction.value,
            id="extraction",
        ),
        pytest.param(
            {"state": "Label the image", "images": [f"data:image/webp;base64,{PNG_B64}"]},
            CallTypes.asystemone.value,
            id="systemone",
        ),
    ],
)
def test_png_bytes_under_another_image_type_are_sent_to_bedrock(data: dict, call_type: str) -> None:
    found = find_request_attachments(data, call_type, False, False)

    assert (found.images, found.unscannable) == ((_png_item(),), ())


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(f" data:image/png;base64,{PNG_B64}", id="leading-space"),
        pytest.param(f"\tdata:image/png;base64,{PNG_B64}", id="leading-tab"),
        pytest.param(f"DATA:IMAGE/PNG;BASE64,{PNG_B64}", id="whole-header-in-capitals"),
        pytest.param(f"data:image/png;base64;x=y,{PNG_B64}", id="base64-flag-before-another-parameter"),
        pytest.param(f"data:image/png; base64,{PNG_B64}", id="space-before-the-base64-flag"),
    ],
)
def test_a_data_url_the_chat_parser_reads_is_sent_to_bedrock(url: str) -> None:
    found = find_request_attachments(
        _chat({"type": "image_url", "image_url": {"url": url}}), CallTypes.acompletion.value, False, False
    )

    assert (found.images, found.unscannable) == ((_png_item(),), ())


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(f"data:image/png;base64=1,{PNG_B64}", id="base64-flag-with-a-value"),
        pytest.param(f"data:image/png,{PNG_B64}", id="no-base64-flag"),
    ],
)
def test_png_bytes_behind_a_header_the_chat_parser_rejects_are_sent_to_bedrock(url: str) -> None:
    found = find_request_attachments(
        _chat({"type": "image_url", "image_url": {"url": url}}), CallTypes.acompletion.value, False, False
    )

    assert (found.images, found.unscannable) == ((_png_item(),), ())


def test_a_text_data_url_without_the_base64_flag_stays_unscannable() -> None:
    url = "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>"
    found = find_request_attachments(
        _chat({"type": "image_url", "image_url": {"url": url}}), CallTypes.acompletion.value, False, False
    )

    assert (found.images, found.unscannable) == ((), ("image_url (not base64)",))


def test_text_before_the_data_scheme_is_not_read_as_an_image() -> None:
    url = f"see data:image/png;base64,{PNG_B64}"
    found = find_request_attachments(
        _chat({"type": "image_url", "image_url": {"url": url}}), CallTypes.acompletion.value, False, False
    )

    assert (found.images, found.unscannable) == ((), ("image_url (remote URL or file id)",))


@pytest.mark.parametrize(
    "mime, raw, label",
    [
        pytest.param("image/png", _png_bytes(8001, 10), "image_url (over 8000 pixels)", id="png-too-wide"),
        pytest.param("image/png", _png_bytes(10, 9000), "image_url (over 8000 pixels)", id="png-too-tall"),
        pytest.param("image/jpeg", _jpeg_bytes(9000, 10), "image_url (over 8000 pixels)", id="jpeg-too-wide"),
        pytest.param("image/jpeg", _jpeg_bytes(10, 8001), "image_url (over 8000 pixels)", id="jpeg-too-tall"),
        pytest.param("image/png", b"GIF89a\x01\x00\x01\x00", "image_url (not PNG or JPEG data)", id="gif-labeled-png"),
    ],
)
def test_images_bedrock_cannot_scan_are_unscannable(mime, raw, label):
    data = _chat(_image_url("image/png", _png_bytes(16, 16)), _image_url(mime, raw))

    found = find_request_attachments(data, CallTypes.acompletion.value, False, False)

    assert len(found.images) == 1
    assert found.unscannable == (label,)


def _converse_document(source: dict, **fields: str) -> dict:
    return {"document": {"format": "txt", "name": "notes", **fields, "source": source}}


@pytest.mark.parametrize(
    "block, document_texts",
    [
        pytest.param(_converse_document({"text": "SSN 123-45-6789"}), ("notes\nSSN 123-45-6789",), id="text"),
        pytest.param(
            _converse_document({"text": "body"}, context="SSN 123-45-6789"),
            ("notes\nSSN 123-45-6789\nbody",),
            id="text-with-context",
        ),
        pytest.param(
            _converse_document({"content": [{"text": "first"}, {"text": "SSN 123-45-6789"}, {"text": "last"}]}),
            ("notes\nfirst\nSSN 123-45-6789\nlast",),
            id="content",
        ),
        pytest.param(_converse_document({"text": ""}, name=""), (), id="empty-text"),
    ],
)
def test_converse_text_source_document_is_scanned_as_text(block, document_texts):
    found = find_request_attachments(
        _converse({"text": "hi"}, block), CallTypes.allm_passthrough_route.value, False, False
    )

    assert found.document_texts == document_texts
    assert found.images == ()
    assert found.unscannable == ()


@pytest.mark.parametrize(
    "source",
    [
        pytest.param({"bytes": PDF_B64}, id="bytes"),
        pytest.param({"s3Location": {"uri": "s3://b/k.txt"}}, id="s3"),
        pytest.param({"text": "hi", "bytes": PDF_B64}, id="text-and-bytes"),
        pytest.param({"content": [{"text": "hi"}, {"image": {"format": "png"}}]}, id="content-with-non-text"),
        pytest.param({"content": [{"text": "hi"}, "raw"]}, id="content-with-string"),
        pytest.param({"content": "hi"}, id="content-not-a-list"),
        pytest.param({}, id="no-source-fields"),
    ],
)
def test_converse_document_without_text_source_stays_unscannable(source):
    found = find_request_attachments(
        _converse(_converse_document(source)), CallTypes.allm_passthrough_route.value, False, False
    )

    assert found.document_texts == ("notes",)
    assert found.unscannable == ("document",)


def test_converse_binary_document_name_and_context_are_still_scanned_as_text():
    data = _converse(
        _converse_document({"bytes": PDF_B64}, context="SSN 123-45-6789"),
        {"toolResult": {"toolUseId": "t1", "content": [_converse_document({"s3Location": {"uri": "s3://b/k.pdf"}})]}},
    )

    found = find_request_attachments(data, CallTypes.allm_passthrough_route.value, False, False)

    assert found.document_texts == ("notes\nSSN 123-45-6789", "notes")
    assert found.unscannable == ("document", "document")


def test_converse_text_document_in_tool_result_follows_the_tool_scope():
    data = _converse({"toolResult": {"toolUseId": "t1", "content": [_converse_document({"text": "SSN 123-45-6789"})]}})

    scanned = find_request_attachments(data, CallTypes.allm_passthrough_route.value, False, False)
    skipped = find_request_attachments(data, CallTypes.allm_passthrough_route.value, True, False)

    assert scanned.document_texts == ("notes\nSSN 123-45-6789",)
    assert skipped.document_texts == ()


def test_converse_guard_content_image_is_scanned():
    data = _converse(
        {"guardContent": {"image": _png_item()["image"]}},
        {"guardContent": {"image": {"format": "png", "source": {"s3Location": {"uri": "s3://b/k.png"}}}}},
        {"guardContent": {"text": {"text": "hi"}}},
    )

    found = find_request_attachments(data, CallTypes.allm_passthrough_route.value, False, False)

    assert list(found.images) == [_png_item()]
    assert found.unscannable == ("image (no inline bytes)",)


@pytest.mark.parametrize("action", ["invoke", "invoke-with-response-stream"])
def test_invoke_separates_search_result_text_from_an_unscannable_pdf(action: str) -> None:
    data = _converse(
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64}},
        {"type": "search_result", "source": "catalog", "title": "Result", "content": [TEXT]},
        endpoint=f"model/claude/{action}",
    )
    data["data"]["anthropic_version"] = "bedrock-2023-05-31"
    attachments = find_request_attachments(data, CallTypes.allm_passthrough_route.value, False, False)
    assert attachments.unscannable == ("document",)
    assert attachments.document_texts == ("catalog\nResult\nhello",)


@pytest.mark.parametrize("call_type", [CallTypes.decisions.value, CallTypes.adecisions.value])
def test_decisions_input_file_and_documents_are_flagged_as_unscannable(call_type: str) -> None:
    data = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "check invoice"},
                    {"type": "input_file", "file_data": f"data:application/pdf;base64,{PDF_B64}"},
                ],
            }
        ],
        "documents": [f"data:application/pdf;base64,{PDF_B64}"],
    }

    attachments = find_request_attachments(data, call_type, False, False)

    assert attachments.unscannable == ("input_file", "document")


@pytest.mark.parametrize("call_type", [CallTypes.systemone.value, CallTypes.asystemone.value])
def test_systemone_documents_are_flagged_as_unscannable(call_type: str) -> None:
    data = {
        "state": "check invoice",
        "documents": [f"data:application/pdf;base64,{PDF_B64}", "https://example.com/a.pdf"],
    }

    attachments = find_request_attachments(data, call_type, False, False)

    assert attachments.unscannable == ("document", "document")


DECISIONS_CALL_TYPES = [
    CallTypes.decisions.value,
    CallTypes.adecisions.value,
    CallTypes.systemone.value,
    CallTypes.asystemone.value,
]


@pytest.mark.parametrize("call_type", DECISIONS_CALL_TYPES)
@pytest.mark.parametrize(
    "field, value, unscannable",
    [
        pytest.param("images", ["https://example.com/cat.png"], ("image (remote URL or file id)",), id="image-link"),
        pytest.param("images", [f"data:image/webp;base64,{WEBP_B64}"], ("image (image/webp)",), id="webp-data-url"),
        pytest.param("images", [{"content_type": "image/gif", "base64": GIF_B64}], ("image (image/gif)",), id="gif"),
        pytest.param(
            "assets",
            {"img1": {"format": "png", "data_base64": WEBP_B64}},
            ("image (not PNG or JPEG data)",),
            id="asset-bytes-not-png",
        ),
        pytest.param("audio", ["data:audio/wav;base64,UklGRg=="], ("audio",), id="audio"),
        pytest.param(
            "videos",
            [{"content_type": "video/mp4", "base64": "AAAA"}, "data:video/mp4;base64,AAAA"],
            ("video", "video"),
            id="videos",
        ),
    ],
)
def test_decisions_top_level_media_bedrock_cannot_scan_is_refused(
    call_type: str, field: str, value: object, unscannable: tuple[str, ...]
) -> None:
    attachments = find_request_attachments({"state": "check this", field: value}, call_type, False, False)

    assert attachments.images == ()
    assert attachments.unscannable == unscannable


@pytest.mark.parametrize("call_type", DECISIONS_CALL_TYPES)
@pytest.mark.parametrize(
    "field, value, image",
    [
        pytest.param("images", [f"data:image/png;base64,{PNG_B64}"], _png_item(), id="png-data-url"),
        pytest.param("images", [{"content_type": "image/jpeg", "base64": JPEG_B64}], _jpeg_item(), id="jpeg"),
        pytest.param("assets", {"img1": {"format": "jpg", "data_base64": JPEG_B64}}, _jpeg_item(), id="jpg-asset"),
    ],
)
def test_decisions_top_level_png_and_jpeg_are_sent_to_bedrock(
    call_type: str, field: str, value: object, image: dict
) -> None:
    attachments = find_request_attachments({"state": "check this", field: value}, call_type, False, False)

    assert attachments.images == (image,)
    assert attachments.unscannable == ()


@pytest.mark.parametrize("call_type", [CallTypes.decisions.value, CallTypes.adecisions.value])
@pytest.mark.parametrize(
    "field, value",
    [
        pytest.param("images", ["https://example.com/cat.png"], id="image-link"),
        pytest.param("images", [f"data:image/png;base64,{PNG_B64}"], id="png-data-url"),
        pytest.param("assets", {"img1": {"format": "png", "data_base64": WEBP_B64}}, id="asset-bytes-not-png"),
        pytest.param("assets", {"img1": {"format": "jpg", "data_base64": JPEG_B64}}, id="jpg-asset"),
    ],
)
def test_openai_format_decisions_never_send_images_or_assets_so_only_the_sent_media_is_checked(
    call_type: str, field: str, value: object
) -> None:
    data = {"input": "check this", "audio": ["data:audio/wav;base64,UklGRg=="], field: value}

    attachments = find_request_attachments(data, call_type, False, False)

    assert attachments.images == ()
    assert attachments.unscannable == ("audio",)


@pytest.mark.parametrize("call_type", [CallTypes.systemone.value, CallTypes.asystemone.value])
def test_systemone_always_sends_images_so_they_are_checked_without_state(call_type: str) -> None:
    attachments = find_request_attachments({"images": ["https://example.com/cat.png"]}, call_type, False, False)

    assert attachments.unscannable == ("image (remote URL or file id)",)


@pytest.mark.parametrize("call_type", [CallTypes.extraction.value, CallTypes.aextraction.value])
@pytest.mark.parametrize(
    "images, scanned, unscannable",
    [
        pytest.param([f"data:image/png;base64,{PNG_B64}"], (_png_item(),), (), id="png-data-url"),
        pytest.param([f"DATA:image/png;base64,{PNG_B64}"], (_png_item(),), (), id="png-data-url-uppercase-scheme"),
        pytest.param(
            [f"Data:image/webp;base64,{WEBP_B64}"], (), ("image (image/webp)",), id="webp-data-url-mixed-case-scheme"
        ),
        pytest.param([{"content_type": "image/jpeg", "base64": JPEG_B64}], (_jpeg_item(),), (), id="jpeg"),
        pytest.param([f"data:image/webp;base64,{WEBP_B64}"], (), ("image (image/webp)",), id="webp-data-url"),
        pytest.param([{"content_type": "image/gif", "base64": GIF_B64}], (), ("image (image/gif)",), id="gif"),
    ],
)
def test_extraction_images_reach_the_bedrock_attachment_check(
    call_type: str, images: list[object], scanned: tuple[dict, ...], unscannable: tuple[str, ...]
) -> None:
    attachments = find_request_attachments(
        {"state": "Invoice", "fields": {"vendor": {"type": "text"}}, "images": images}, call_type, False, False
    )

    assert attachments.images == scanned
    assert attachments.unscannable == unscannable


def test_extraction_images_are_not_checked_when_only_tool_results_are_scanned() -> None:
    attachments = find_request_attachments(
        {"state": "Invoice", "images": [f"data:image/webp;base64,{WEBP_B64}"]},
        CallTypes.aextraction.value,
        False,
        False,
        scan_only_tool_results=True,
    )

    assert attachments.images == ()
    assert attachments.unscannable == ()


@pytest.mark.parametrize("call_type", DECISIONS_CALL_TYPES)
def test_decisions_top_level_media_is_not_checked_when_only_tool_results_are_scanned(call_type: str) -> None:
    data = {
        "state": "check this",
        "images": ["https://example.com/cat.png", f"data:image/png;base64,{PNG_B64}"],
        "audio": ["data:audio/wav;base64,UklGRg=="],
        "documents": ["https://example.com/a.pdf"],
    }

    attachments = find_request_attachments(data, call_type, False, False, scan_only_tool_results=True)

    assert (attachments.images, attachments.unscannable) == ((), ())


@pytest.mark.parametrize(
    "block, images, unscannable",
    [
        pytest.param(
            {"type": "image", "uri": "https://example.com/cat.png", "mime_type": "image/png"},
            (),
            ("image (remote URL or file id)",),
            id="image-uri",
        ),
        pytest.param({"type": "image", "data": PNG_B64, "mime_type": "image/png"}, (_png_item(),), (), id="inline-png"),
        pytest.param({"type": "audio", "data": "UklGRg==", "mime_type": "audio/wav"}, (), ("audio",), id="audio"),
        pytest.param(
            {"type": "audio", "uri": "https://example.com/clip.wav", "mime_type": "audio/wav"},
            (),
            ("audio",),
            id="audio-uri",
        ),
        pytest.param({"type": "video", "uri": "https://www.youtube.com/watch?v=abc"}, (), ("video",), id="video-uri"),
        pytest.param({"type": "audio", "data": "UklGRg=="}, (), ("audio",), id="audio-without-mime-type"),
        pytest.param({"type": "image", "data": WEBP_B64}, (), ("image",), id="image-without-mime-type"),
        pytest.param({"type": "image", "data": PNG_B64}, (_png_item(),), (), id="png-without-mime-type"),
        pytest.param({"type": "audio", "uri": "gs://bucket/clip.wav"}, (), (), id="non-http-audio-is-never-sent"),
        pytest.param({"type": "video"}, (), (), id="block-with-no-media"),
    ],
)
def test_google_decisions_media_blocks_reach_the_bedrock_attachment_check(
    block: dict, images: tuple[dict, ...], unscannable: tuple[str, ...]
) -> None:
    translated = systemone_request(
        {
            "model": "gemini-decision-2",
            "input": [{"type": "text", "text": "check this"}, block],
            "questions": {"answer": {"type": "noul", "instructions": "Is anything attached?"}},
        }
    )
    assert isinstance(translated, Mapping)

    attachments = find_request_attachments(translated, CallTypes.asystemone.value, False, False)

    assert (attachments.images, attachments.unscannable) == (images, unscannable)


def test_google_decisions_media_is_not_checked_when_only_tool_results_are_scanned() -> None:
    translated = systemone_request(
        {
            "model": "gemini-decision-2",
            "input": [
                {"type": "text", "text": "check this"},
                {"type": "audio", "uri": "https://example.com/clip.wav", "mime_type": "audio/wav"},
            ],
            "questions": {"answer": {"type": "noul", "instructions": "Is anything attached?"}},
        }
    )
    assert isinstance(translated, Mapping)

    attachments = find_request_attachments(
        translated, CallTypes.asystemone.value, False, False, scan_only_tool_results=True
    )

    assert (attachments.images, attachments.unscannable) == ((), ())
