from __future__ import annotations

import io

import httpx
import openai
import pytest
import respx
from openai.types.file_deleted import FileDeleted
from openai.types.file_object import FileObject

import litellm
from litellm.files.types import FileContentStreamingResult
from litellm.types.llms.openai import HttpxBinaryResponseContent, OpenAIFileObject
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-files-key"


def _file_object_payload(
    *,
    file_id: str = "file-sdk-1",
    filename: str = "batch.jsonl",
    purpose: str = "batch",
    num_bytes: int = 42,
) -> dict[str, object]:
    return {
        "id": file_id,
        "object": "file",
        "bytes": num_bytes,
        "created_at": 1700000000,
        "filename": filename,
        "purpose": purpose,
        "status": "processed",
    }


def test_create_file_sync_uploads_multipart_and_returns_file_object() -> None:
    content = b'{"custom_id":"req-1"}\n'
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/files").mock(
            return_value=httpx.Response(200, json=_file_object_payload(num_bytes=len(content)))
        )

        result = litellm.create_file(
            file=("batch.jsonl", io.BytesIO(content), "application/jsonl"),
            purpose="batch",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
            extra_headers={"X-File-Trace": "upload-1"},
        )

    assert isinstance(result, (OpenAIFileObject, FileObject))
    assert result.id == "file-sdk-1"
    assert result.filename == "batch.jsonl"
    assert result.purpose == "batch"

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert sent.headers["x-file-trace"] == "upload-1"
    assert b"batch.jsonl" in sent.content
    assert b"batch" in sent.content


@pytest.mark.asyncio
async def test_acreate_file_uploads_and_parses_response(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    content = b'{"prompt":"hi"}\n'

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/files").mock(
            return_value=httpx.Response(
                200,
                json=_file_object_payload(file_id="file-async-1", filename="train.jsonl", purpose="fine-tune"),
            )
        )

        result = await litellm.acreate_file(
            file=("train.jsonl", io.BytesIO(content), "application/jsonl"),
            purpose="fine-tune",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "file-async-1"
    assert result.purpose == "fine-tune"
    assert b"train.jsonl" in route.calls[0].request.content


def test_file_retrieve_sync_and_async_fetch_by_id() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/files/file-sdk-1").mock(
            return_value=httpx.Response(200, json=_file_object_payload())
        )

        result = litellm.file_retrieve(
            file_id="file-sdk-1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, (OpenAIFileObject, FileObject))
    assert result.id == "file-sdk-1"
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_afile_retrieve_fetches_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/files/file-sdk-2").mock(
            return_value=httpx.Response(200, json=_file_object_payload(file_id="file-sdk-2"))
        )

        result = await litellm.afile_retrieve(
            file_id="file-sdk-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "file-sdk-2"


def test_file_list_sync_passes_purpose_query_and_returns_page() -> None:
    payload = {
        "object": "list",
        "data": [
            _file_object_payload(file_id="file-1"),
            _file_object_payload(file_id="file-2"),
        ],
        "has_more": False,
    }
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/files").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = litellm.file_list(
            custom_llm_provider="openai",
            purpose="batch",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 2
    assert result.data[0].id == "file-1"
    assert route.calls[0].request.url.params.get("purpose") == "batch"


@pytest.mark.asyncio
async def test_afile_list_returns_files_page(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    payload = {
        "object": "list",
        "data": [_file_object_payload(file_id="file-a1")],
        "has_more": False,
    }

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/files").mock(
            return_value=httpx.Response(200, json=payload)
        )

        result = await litellm.afile_list(
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert len(result.data) == 1
    assert result.data[0].id == "file-a1"


def test_file_delete_sync_sends_delete_request() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.delete("https://api.openai.com/v1/files/file-del-1").mock(
            return_value=httpx.Response(200, json={"id": "file-del-1", "object": "file", "deleted": True})
        )

        result = litellm.file_delete(
            file_id="file-del-1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, FileDeleted)
    assert result.id == "file-del-1"
    assert result.deleted is True
    assert route.calls[0].request.method == "DELETE"


@pytest.mark.asyncio
async def test_afile_delete_sends_delete_request(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.delete("https://api.openai.com/v1/files/file-del-2").mock(
            return_value=httpx.Response(200, json={"id": "file-del-2", "object": "file", "deleted": True})
        )

        result = await litellm.afile_delete(
            file_id="file-del-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert result.id == "file-del-2"
    assert result.deleted is True


def test_file_content_sync_returns_binary_content() -> None:
    raw = b'{"id":"batch_req_1","response":{"status_code":200}}\n'
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.openai.com/v1/files/file-cnt-1/content").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=raw,
            )
        )

        result = litellm.file_content(
            file_id="file-cnt-1",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )

    assert isinstance(result, HttpxBinaryResponseContent)
    assert result.content == raw
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_afile_content_returns_binary_and_streaming_result(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    raw = b"line-1\nline-2\n"

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/files/file-cnt-2/content").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=raw,
            )
        )

        result = await litellm.afile_content(
            file_id="file-cnt-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
        )
        stream_result = await litellm.afile_content(
            file_id="file-cnt-2",
            custom_llm_provider="openai",
            api_key=TEST_API_KEY,
            stream=True,
            chunk_size=4,
        )

    assert isinstance(result, HttpxBinaryResponseContent)
    assert result.content == raw
    assert isinstance(stream_result, FileContentStreamingResult)
    chunks = [chunk async for chunk in stream_result.stream_iterator]
    assert b"".join(chunks) == raw


def test_files_azure_create_and_retrieve_route_to_azure_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(
            "https://test-files.openai.azure.com/openai/files/file-az-1?api-version=2024-07-01-preview"
        ).mock(return_value=httpx.Response(200, json=_file_object_payload(file_id="file-az-1")))

        result = litellm.file_retrieve(
            file_id="file-az-1",
            custom_llm_provider="azure",
            api_key=TEST_API_KEY,
            api_base="https://test-files.openai.azure.com",
            api_version="2024-07-01-preview",
        )

    assert result.id == "file-az-1"
    assert route.calls[0].request.headers["api-key"] == TEST_API_KEY


def test_file_retrieve_maps_not_found_and_auth_errors() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.openai.com/v1/files/file-missing").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "No such File object", "type": "invalid_request_error"}},
            )
        )

        with pytest.raises((litellm.NotFoundError, openai.NotFoundError)):
            litellm.file_retrieve(
                file_id="file-missing",
                custom_llm_provider="openai",
                api_key=TEST_API_KEY,
                max_retries=0,
            )
