import json
import re
from io import BytesIO
from typing import Final

import pytest
from pydantic import JsonValue

import litellm
from litellm.constants import DROP_UNSUPPORTED_PARAMS_HINT
from litellm.types.utils import admin_api_key_secret_reference
from tests.test_litellm_rust.ocr.data import (
    OCR_DOCUMENT,
    OCR_RESPONSE,
    call,
    call_aocr,
    call_ocr,
)
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

NACE_SOURCE: Final = {"type": "url", "url": "https://docs.example/report.pdf", "file_name": "report.pdf"}
NACE_JOB: Final = {
    "job_id": "job-1",
    "status": "succeeded",
    "source": NACE_SOURCE,
    "units": 2,
    "result": {
        "document": {"markdown": "--- Page 1 ---\none\n\n--- Page 2 ---\ntwo", "page_count": 2, "blocks": []},
        "disclosures": [],
    },
}
NACE_CALL: Final = {
    "model": "nace/parse-medium",
    "document": {"type": "document_url", "document_url": NACE_SOURCE["url"]},
    "name": "report",
}
NACE_BODY: Final = {
    "source": NACE_SOURCE,
    "parse_mode": "medium",
    "output": {"include_page_markers": True},
    "name": "report",
}
COHERE_IMAGE: Final = {"type": "image_url", "image_url": "data:image/png;base64,YWJj"}
COHERE_CALL: Final = {"model": "cohere/parse-v5.0", "document": COHERE_IMAGE}
TEXTRACT_CALL: Final = {
    "model": "aws_textract/analyze-document",
    "aws_access_key_id": "test-access-key-id",
    "aws_secret_access_key": "test-secret-access-key",
    "aws_region_name": "us-east-1",
}
DI_MODEL: Final = "azure_ai/doc-intelligence/prebuilt-layout"
DROP_SETTINGS: Final = pytest.mark.parametrize(
    "drop_params,global_drop_params",
    [(True, False), (" TRUE ", False), (None, True), (False, True)],
    ids=["per_call", "per_call_spelled", "global", "global_wins"],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("model", ["mistral/mistral-ocr-latest", "azure_ai/mistral-ocr-latest", "reducto/parse-v3"])
async def test_ocr_contract_native_format_supported(
    server: RecordingServer,
    asynchronous: bool,
    model: str,
) -> None:
    server.expected_requests = None
    payload: Final = (
        {"result": {"chunks": [{"content": "native OCR response"}]}, "usage": {"num_pages": 1}}
        if model.startswith("reducto/")
        else OCR_RESPONSE
    )
    server.default_response = ResponseSpec(body=payload)
    arguments: Final = {
        "model": model,
        "req_format": "native",
        "num_retries": 0,
        "document": {"type": "document_url", "document_url": "reducto://ready.pdf"}
        if model.startswith("reducto/")
        else OCR_DOCUMENT,
    }
    response: Final = await call_aocr(server, **arguments) if asynchronous else call_ocr(server, **arguments)
    assert response.pages[0].markdown == "native OCR response"
    assert response.get_provider_native_response() == payload
    assert len(server.requests) == 1
    assert_served_natively(server, response)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_nace_parses_a_public_link_into_pages(
    server: RecordingServer,
    asynchronous: bool,
) -> None:
    server.expected_requests = 2
    server.default_response = ResponseSpec(body=NACE_JOB)
    response: Final = await call(
        server,
        asynchronous,
        model="nace/parse-medium",
        document={"type": "document_url", "document_url": NACE_SOURCE["url"]},
        num_retries=0,
    )
    assert [page.markdown for page in response.pages] == ["one", "two"]
    assert response.usage_info is not None and response.usage_info.pages_processed == 2
    sent: Final = server.requests[0]
    assert sent.path.startswith("/v1/documents/parse?wait_seconds=")
    assert sent.headers["authorization"] == "Bearer test-key"
    assert sent.body == {"source": NACE_SOURCE, "parse_mode": "medium", "output": {"include_page_markers": True}}
    assert (server.requests[1].method, server.requests[1].path) == ("DELETE", "/v1/documents/jobs/job-1")
    assert_served_natively(server, count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_unknown_reducto_model_reaches_provider(
    server: RecordingServer,
    asynchronous: bool,
) -> None:
    server.default_response = ResponseSpec(body={"result": {"chunks": [{"content": "future model response"}]}})
    arguments: Final = {
        "model": "reducto/future-parse-model",
        "document": {"type": "document_url", "document_url": "reducto://ready.pdf"},
        "num_retries": 0,
    }
    response: Final = await call_aocr(server, **arguments) if asynchronous else call_ocr(server, **arguments)
    assert response.model == "future-parse-model"
    assert response.pages[0].markdown == "future model response"
    assert len(server.requests) == 1
    assert server.requests[0].path == "/parse"
    assert server.requests[0].body == {"input": "reducto://ready.pdf"}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_azure_ocr_uses_token_provider_result_as_bearer_token(
    server: RecordingServer, isolated_azure_auth: None, asynchronous: bool
) -> None:
    calls: Final = []

    def token_provider() -> str:
        calls.append("token")
        return "callback-token"

    arguments: Final = {
        "model": "azure_ai/mistral-ocr-latest",
        "api_key": None,
        "azure_ad_token_provider": token_provider,
    }
    response: Final = await call_aocr(server, **arguments) if asynchronous else call_ocr(server, **arguments)

    assert calls == ["token"]
    assert response.pages[0].markdown == "native OCR response"
    assert_served_natively(server, response)
    assert server.requests[0].headers["authorization"] == "Bearer callback-token"


def test_native_ocr_encodes_python_file_input_and_drops_unknown_arguments(server: RecordingServer) -> None:
    response: Final = call_ocr(
        server,
        document={"type": "file", "file": BytesIO(b"abc"), "mime_type": "image/png"},
        opaque_extension=object(),
    )

    assert response.pages[0].markdown == "native OCR response"
    assert_served_natively(server, response)
    assert server.requests[0].body == {
        "model": "mistral-ocr-latest",
        "document": {"type": "image_url", "image_url": "data:image/png;base64,YWJj"},
    }


@DROP_SETTINGS
@pytest.mark.parametrize(
    "option,value",
    [("outputContentFormat", "html"), ("pages", [-1]), ("features", [1])],
    ids=["output_content_format", "negative_page", "numeric_feature"],
)
def test_azure_document_intelligence_drop_params_drops_an_invalid_option(
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    drop_params: object,
    global_drop_params: bool,
    option: str,
    value: JsonValue,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    server.default_response = ResponseSpec(
        body={"status": "succeeded", "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "hello"}]}]}}
    )

    response: Final = call_ocr(
        server,
        model=DI_MODEL,
        drop_params=drop_params,
        **{option: value},
    )

    assert_served_natively(server, response)
    assert response.pages[0].markdown == "hello"
    assert f"{option}=" not in server.requests[0].path
    assert "drop_params" not in server.requests[0].path


@DROP_SETTINGS
@pytest.mark.parametrize(
    "arguments,provider_response,sent_body,markdown,requests",
    [
        (NACE_CALL | {"pages": [-1]}, NACE_JOB, NACE_BODY, "one", 2),
        (NACE_CALL | {"page_ranges": [{"start": 0, "end": 1}]}, NACE_JOB, NACE_BODY, "one", 2),
        (NACE_CALL | {"output": "figures"}, NACE_JOB, NACE_BODY, "one", 2),
        (
            COHERE_CALL | {"output_format": "html"},
            {"pages": [{"index": 0, "markdown": {"content": "receipt"}}]},
            {"model": "parse-v5.0", "document": COHERE_IMAGE, "output_format": "markdown"},
            "receipt",
            1,
        ),
        (
            TEXTRACT_CALL | {"feature_types": ["BOGUS"]},
            {"DocumentMetadata": {"Pages": 1}, "Blocks": [{"Id": "l1", "BlockType": "LINE", "Text": "hello"}]},
            {"Document": {"Bytes": "YWJj"}, "FeatureTypes": ["LAYOUT", "TABLES"]},
            "hello",
            1,
        ),
    ],
    ids=["nace_negative_page", "nace_page_zero_range", "nace_output_text", "cohere_html", "textract_bogus_feature"],
)
def test_ocr_drop_params_sends_the_request_without_only_the_invalid_option(
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    drop_params: object,
    global_drop_params: bool,
    arguments: dict[str, object],
    provider_response: JsonValue,
    sent_body: JsonValue,
    markdown: str,
    requests: int,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    server.expected_requests = requests
    server.default_response = ResponseSpec(body=provider_response)

    response: Final = call_ocr(server, drop_params=drop_params, num_retries=0, **arguments)

    assert_served_natively(server, count=requests)
    assert response.pages[0].markdown == markdown
    assert json.loads(server.requests[0].raw_body) == sent_body


@pytest.mark.parametrize(
    "arguments",
    [
        {"model": DI_MODEL, "outputContentFormat": "html"},
        {"model": DI_MODEL, "pages": [-1]},
        {"model": DI_MODEL, "pages": "27-"},
        {"model": DI_MODEL, "features": [1]},
        {"model": DI_MODEL, "locale": ["en-US", "fr-FR"]},
        {"model": DI_MODEL, "queryFields": "Total,,Vendor"},
        {"model": DI_MODEL, "stringIndexType": "bytes"},
        NACE_CALL | {"pages": [-1]},
        NACE_CALL | {"page_ranges": [{"start": 0, "end": 1}]},
        NACE_CALL | {"output": "figures"},
        COHERE_CALL | {"output_format": "html"},
        TEXTRACT_CALL | {"feature_types": ["BOGUS"]},
    ],
    ids=[
        "azure_di_output_content_format",
        "azure_di_negative_page",
        "azure_di_open_page_range",
        "azure_di_numeric_feature",
        "azure_di_locale_list",
        "azure_di_blank_query_field",
        "azure_di_string_index_type",
        "nace_negative_page",
        "nace_page_zero_range",
        "nace_output_text",
        "cohere_html",
        "textract_bogus_feature",
    ],
)
def test_ocr_invalid_option_without_drop_params_is_a_400_naming_both_drop_settings(
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
) -> None:
    server.expected_requests = 0
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match=re.escape(DROP_UNSUPPORTED_PARAMS_HINT) + "$"):
        call_ocr(server, num_retries=0, **arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_sends_the_token_behind_an_admin_oidc_env_api_key(
    server: RecordingServer, asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MISTRAL_SA_TOKEN", "env-token")
    reference: Final = admin_api_key_secret_reference(
        {"api_key": "oidc/env/MISTRAL_SA_TOKEN", "api_base": server.base_url}
    )["api_key"]

    response: Final = await call(server, asynchronous, api_key=reference)

    assert server.requests[0].headers["authorization"] == "Bearer env-token"
    assert_served_natively(server, response)
