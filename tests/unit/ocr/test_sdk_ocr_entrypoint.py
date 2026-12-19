from __future__ import annotations

import base64
from collections.abc import Iterator

import pytest

import litellm
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec, recording_service

TEST_API_KEY = "test-ocr-key"
PNG_1X1_B64 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
).decode("ascii")


def _ocr_response_body(*, model: str = "mistral-ocr-latest", markdown: str = "# Invoice\nTotal: $10") -> dict[str, object]:
    return {
        "model": model,
        "pages": [
            {
                "index": 0,
                "markdown": markdown,
                "images": [
                    {
                        "id": "img-0.png",
                        "top_left_x": 0,
                        "top_left_y": 0,
                        "bottom_right_x": 10,
                        "bottom_right_y": 10,
                        "image_base64": PNG_1X1_B64,
                    }
                ],
                "dimensions": {"dpi": 200, "height": 1000, "width": 800},
            }
        ],
        "usage_info": {"pages_processed": 1, "doc_size_bytes": 4096},
    }


@pytest.fixture()
def ocr_server() -> Iterator[RecordingServer]:
    with recording_service() as server:
        yield server


def test_ocr_mistral_sync_document_url_with_pages_and_headers(ocr_server: RecordingServer) -> None:
    ocr_server.enqueue(ResponseSpec(body=_ocr_response_body()))

    response = litellm.ocr(
        model="mistral/mistral-ocr-latest",
        document={"type": "document_url", "document_url": "https://example.test/invoice.pdf"},
        pages=[0, 1],
        include_image_base64=True,
        api_key=TEST_API_KEY,
        api_base=ocr_server.base_url,
        extra_headers={"X-OCR-Trace": "trace-ocr-1"},
    )

    assert isinstance(response, OCRResponse)
    assert response.model == "mistral-ocr-latest"
    assert len(response.pages) == 1
    assert response.pages[0].index == 0
    assert response.pages[0].markdown == "# Invoice\nTotal: $10"
    assert response.pages[0].images[0].id == "img-0.png"
    assert response.usage_info.pages_processed == 1

    recorded = ocr_server.requests[0]
    assert recorded.method == "POST"
    assert recorded.path == "/v1/ocr"
    assert recorded.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert recorded.headers["x-ocr-trace"] == "trace-ocr-1"
    assert isinstance(recorded.body, dict)
    assert recorded.body["model"] == "mistral-ocr-latest"
    assert recorded.body["document"] == {
        "type": "document_url",
        "document_url": "https://example.test/invoice.pdf",
    }
    assert recorded.body["pages"] == [0, 1]
    assert recorded.body["include_image_base64"] is True


@pytest.mark.asyncio
async def test_aocr_mistral_base64_image_document(ocr_server: RecordingServer) -> None:
    ocr_server.enqueue(ResponseSpec(body=_ocr_response_body(markdown="Receipt text")))
    data_uri = f"data:image/png;base64,{PNG_1X1_B64}"

    response = await litellm.aocr(
        model="mistral/mistral-ocr-latest",
        document={"type": "image_url", "image_url": data_uri},
        include_image_base64=False,
        api_key=TEST_API_KEY,
        api_base=ocr_server.base_url,
    )

    assert isinstance(response, OCRResponse)
    assert response.pages[0].markdown == "Receipt text"
    recorded = ocr_server.requests[0]
    assert isinstance(recorded.body, dict)
    assert recorded.body["document"] == {"type": "image_url", "image_url": data_uri}
    assert recorded.body["include_image_base64"] is False


@pytest.mark.asyncio
async def test_ocr_with_aocr_flag_returns_awaitable_response(ocr_server: RecordingServer) -> None:
    ocr_server.enqueue(ResponseSpec(body=_ocr_response_body(markdown="Flagged async")))

    coro = litellm.ocr(
        model="mistral/mistral-ocr-latest",
        document={"type": "document_url", "document_url": "https://example.test/flag.pdf"},
        api_key=TEST_API_KEY,
        api_base=ocr_server.base_url,
        aocr=True,
    )
    response = await coro

    assert isinstance(response, OCRResponse)
    assert response.pages[0].markdown == "Flagged async"


def test_ocr_azure_ai_routes_with_bearer_auth(ocr_server: RecordingServer) -> None:
    ocr_server.enqueue(ResponseSpec(body=_ocr_response_body(model="mistral-ocr-2503", markdown="Azure OCR")))
    pdf_b64 = base64.b64encode(b"%PDF-1.4 sample").decode("ascii")

    response = litellm.ocr(
        model="azure_ai/mistral-ocr-2503",
        document={"type": "document_url", "document_url": f"data:application/pdf;base64,{pdf_b64}"},
        api_key=TEST_API_KEY,
        api_base=f"{ocr_server.base_url}/providers/mistral/azure/ocr",
    )

    assert isinstance(response, OCRResponse)
    assert response.pages[0].markdown == "Azure OCR"
    recorded = ocr_server.requests[0]
    assert recorded.path == "/providers/mistral/azure/ocr"
    assert recorded.headers["authorization"] == f"Bearer {TEST_API_KEY}"


def test_ocr_missing_required_arguments_raises_type_error() -> None:
    with pytest.raises(TypeError, match="ocr\\(\\)"):
        litellm.ocr(model="mistral/mistral-ocr-latest")


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ],
)
def test_ocr_maps_upstream_http_errors(
    ocr_server: RecordingServer,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    ocr_server.enqueue(
        ResponseSpec(
            status=status_code,
            body={"message": f"ocr error {status_code}"},
        )
    )

    with pytest.raises(expected_exc):
        litellm.ocr(
            model="mistral/mistral-ocr-latest",
            document={"type": "document_url", "document_url": "https://example.test/fail.pdf"},
            api_key=TEST_API_KEY,
            api_base=ocr_server.base_url,
        )
