"""
Tests for the proxy OCR endpoint helpers that select the response format
(`x-req-format: native | litellm`) and return the provider's native payload.
"""

import io
from collections.abc import Callable
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import meteorjson
import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse
from litellm.proxy.ocr_endpoints.endpoints import OCRRequestError, _native_response, _parse_ocr_request

AZURE_NATIVE_OPERATION = {
    "status": "succeeded",
    "createdDateTime": "2026-07-02T00:00:00Z",
    "analyzeResult": {
        "content": "Invoice",
        "pages": [{"pageNumber": 1, "words": [{"content": "Invoice", "confidence": 0.99}]}],
        "paragraphs": [{"content": "Invoice"}],
    },
}


def _json_request(body: dict, headers: dict[str, str]) -> MagicMock:
    request = MagicMock()
    request.headers = {"content-type": "application/json", **headers}
    request.body = AsyncMock(return_value=meteorjson.dumps(body))
    request._form = None
    return request


def _ocr_response(native_payload: dict[str, object] | None) -> OCRResponse:
    response = OCRResponse(pages=[OCRPage(index=0, markdown="Invoice")], model="azure-prebuilt-layout")
    if native_payload is not None:
        response.set_provider_native_response(native_payload)
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("header_value", ["native", "NATIVE", " native "])
async def test_should_read_req_format_from_header(header_value):
    request = _json_request(
        {"model": "azure-prebuilt-layout", "document": {"type": "document_url", "document_url": "https://x/y.pdf"}},
        {"x-req-format": header_value},
    )

    assert (await _parse_ocr_request(request))["req_format"] == "native"


@pytest.mark.asyncio
async def test_should_prefer_body_req_format_over_header():
    request = _json_request(
        {
            "model": "azure-prebuilt-layout",
            "document": {"type": "document_url", "document_url": "https://x/y.pdf"},
            "req_format": "litellm",
        },
        {"x-req-format": "native"},
    )

    assert (await _parse_ocr_request(request))["req_format"] == "litellm"


@pytest.mark.asyncio
async def test_should_omit_req_format_when_header_absent():
    request = _json_request(
        {"model": "azure-prebuilt-layout", "document": {"type": "document_url", "document_url": "https://x/y.pdf"}},
        {},
    )

    assert "req_format" not in await _parse_ocr_request(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body_format, headers",
    [
        (None, {"x-req-format": "azure"}),
        ("azure", {}),
        ("azure", {"x-req-format": "native"}),
    ],
)
async def test_should_reject_unknown_req_format(body_format, headers):
    body = {"model": "azure-prebuilt-layout", "document": {"type": "document_url", "document_url": "https://x/y.pdf"}}
    request = _json_request(
        body if body_format is None else {**body, "req_format": body_format},
        headers,
    )

    with pytest.raises(HTTPException) as exc_info:
        await _parse_ocr_request(request)

    assert exc_info.value.status_code == 400
    assert "Invalid `req_format`" in f"{exc_info.value.detail}"


def test_should_return_native_payload_with_litellm_response_headers():
    fastapi_response = MagicMock()
    fastapi_response.headers = {"x-litellm-response-cost": "0.0015"}

    native = _native_response(_ocr_response(AZURE_NATIVE_OPERATION), fastapi_response)

    assert native is not None
    assert meteorjson.loads(native.body) == AZURE_NATIVE_OPERATION
    assert native.headers["x-litellm-response-cost"] == "0.0015"


def test_should_return_normalized_response_when_no_native_payload():
    assert _native_response(_ocr_response(None), MagicMock()) is None


def test_upload_builds_a_file_document_for_rust_mime_inference():
    from litellm.proxy.ocr_endpoints.endpoints import (
        _build_document_from_upload,  # pyright: ignore[reportPrivateUsage]  # tests the upload projection
    )

    document = _build_document_from_upload(b"%PDF-1.4", "receipt.pdf", None)

    assert document["type"] == "file"
    upload = document["file"]
    assert upload.read() == b"%PDF-1.4"
    assert upload.name == "receipt.pdf"
    assert "mime_type" not in document


def test_upload_keeps_the_supplied_content_type_over_filename_inference():
    from litellm.proxy.ocr_endpoints.endpoints import (
        _build_document_from_upload,  # pyright: ignore[reportPrivateUsage]  # tests the upload projection
    )

    document = _build_document_from_upload(b"data", "photo.bin", "image/png; charset=binary")

    assert document["mime_type"] == "image/png"
    assert document["file"].name == "photo.bin"


def test_upload_octet_stream_content_type_falls_back_to_filename_inference():
    from litellm.proxy.ocr_endpoints.endpoints import (
        _build_document_from_upload,  # pyright: ignore[reportPrivateUsage]  # tests the upload projection
    )

    document = _build_document_from_upload(b"%PDF-1.4", "receipt.pdf", "application/octet-stream")

    assert "mime_type" not in document
    assert document["file"].name == "receipt.pdf"


def _multipart_request(form: dict[str, object]) -> MagicMock:
    request: Final = MagicMock()
    request.headers = {"content-type": "multipart/form-data; boundary=x"}
    request.form = AsyncMock(return_value=form)
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "form, message",
    [
        ({"model": "mistral-ocr"}, "must include a 'file' field"),
        (
            {"model": "mistral-ocr", "file": UploadFile(file=io.BytesIO(b""), filename="empty.pdf")},
            "Uploaded file is empty",
        ),
    ],
    ids=["missing-file", "empty-file"],
)
async def test_malformed_multipart_upload_is_a_400_on_the_file_param(form: dict[str, object], message: str) -> None:
    with pytest.raises(OCRRequestError) as exc_info:
        await _parse_ocr_request(_multipart_request(form))

    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"
    assert exc_info.value.param == "file"
    assert message in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "form_pages, pages",
    [("-2", "-2"), ("3", "3"), ("27-", "27-"), ("[0, 2]", [0, 2]), ('"1-3"', "1-3")],
    ids=["open-start-range", "bare-page", "open-end-range", "index-list", "quoted-range"],
)
async def test_multipart_pages_keeps_a_bare_number_as_page_range_text(form_pages: str, pages: object) -> None:
    form: Final = {
        "model": "azure-doc-intelligence",
        "file": UploadFile(file=io.BytesIO(b"%PDF-1.7"), filename="scan.pdf"),
        "pages": form_pages,
        "image_limit": "5",
    }

    data: Final = await _parse_ocr_request(_multipart_request(form))

    assert data["pages"] == pages
    assert data["image_limit"] == 5


@pytest.mark.asyncio
async def test_unparseable_multipart_form_is_a_400() -> None:
    request: Final = _multipart_request({})
    request.form = AsyncMock(side_effect=ValueError("missing boundary"))

    with pytest.raises(OCRRequestError) as exc_info:
        await _parse_ocr_request(request)

    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"
    assert "Failed to parse multipart form data: missing boundary" in exc_info.value.message


@pytest.mark.asyncio
async def test_multipart_file_over_the_size_limit_is_a_400_on_the_file_param(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.ocr_endpoints.endpoints._MAX_FILE_BYTES", 4)
    form: Final = {"model": "mistral-ocr", "file": UploadFile(file=io.BytesIO(b"12345"), filename="big.pdf")}

    with pytest.raises(OCRRequestError) as exc_info:
        await _parse_ocr_request(_multipart_request(form))

    assert exc_info.value.code == "400"
    assert exc_info.value.param == "file"
    assert exc_info.value.message == "OCR file exceeds the size limit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, message",
    [
        (b"", "Empty request body."),
        (b"{not json", "Invalid JSON in request body:"),
        (
            meteorjson.dumps({"model": "mistral-ocr", "document": {"type": "file", "file": "/etc/passwd"}}),
            "document type 'file' is not supported through the JSON API.",
        ),
    ],
    ids=["empty-body", "invalid-json", "document-type-file"],
)
async def test_malformed_json_ocr_request_is_a_400(body: bytes, message: str) -> None:
    request: Final = _json_request({}, {})
    request.body = AsyncMock(return_value=body)

    with pytest.raises(OCRRequestError) as exc_info:
        await _parse_ocr_request(request)

    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"
    assert exc_info.value.message.startswith(message)


def test_an_unsupported_ocr_document_logs_the_ocr_call_type(
    admin_proxy_client: TestClient, failed_spend_row: Callable[[], tuple[str, str]]
) -> None:
    response: Final = admin_proxy_client.post(
        "/v1/ocr", json={"model": "mistral-ocr", "document": {"type": "file", "file": "/etc/passwd"}}
    )

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", "aocr")
