import asyncio
import email.policy
import io
import itertools
import json
import tempfile
import tracemalloc
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email.parser import BytesParser
from types import SimpleNamespace
from typing import IO, Final, List, Optional
from urllib.parse import quote
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
import respx
import httpx
import openai
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pytest_mock import MockerFixture


import litellm
from litellm import CreateFileRequest, Router
from litellm.constants import ANTHROPIC_DEFAULT_FILE_LIST_LIMIT
from litellm.files.types import FileContentStreamingResult
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import rewrite_rows_naming_model
from litellm.litellm_core_utils.prompt_templates.file_id_utils import extract_file_data
from litellm.llms.openai.common_utils import CreatedOnSomeDeployments
from litellm.models.managed_files import LiteLLM_ManagedFileTable
from litellm.proxy._types import LiteLLM_UserTableFiltered, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.hooks import get_proxy_hook
from litellm.proxy.management_endpoints.internal_user_endpoints import ui_view_users
from litellm.proxy.openai_files_endpoints.file_content_streaming_handler import (
    FileContentStreamingHandler,
)
from litellm.proxy.openai_files_endpoints.files_endpoints import route_create_file
from litellm.proxy.proxy_server import app
from litellm.router_api import ChangeSet
from litellm.types.llms.openai import (
    FileListPage,
    FileTypes,
    HttpxBinaryResponseContent,
    OpenAIFileObject,
)
from litellm.types.router import Deployment
from litellm.types.utils import ExtractedFileData

client = TestClient(app)
from litellm.caching.caching import DualCache
from litellm.proxy.proxy_server import hash_token
from litellm.proxy.utils import ProxyLogging

VALID_BATCH_LINE = (
    b'{"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions",'
    b' "body": {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}]}}\n'
)


@pytest.fixture
def llm_router() -> Router:
    llm_router = Router(
        model_list=[
            {
                "model_name": "azure-gpt-3-5-turbo",
                "litellm_params": {
                    "model": "azure/chatgpt-v-2",
                    "api_key": "AZURE_AI_API_KEY",
                    "api_base": "AZURE_AI_API_BASE",
                    "api_version": "azure_api_version",
                },
                "model_info": {
                    "id": "azure-gpt-3-5-turbo-id",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "openai_api_key",
                },
                "model_info": {
                    "id": "gpt-3.5-turbo-id",
                },
            },
            {
                "model_name": "gemini-2.0-flash",
                "litellm_params": {
                    "model": "gemini/gemini-2.0-flash",
                },
                "model_info": {
                    "id": "gemini-2.0-flash-id",
                },
            },
        ]
    )
    return llm_router


def setup_proxy_logging_object(monkeypatch, llm_router: Router) -> ProxyLogging:
    proxy_logging_object = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_object._add_proxy_hooks(llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_object
    )
    return proxy_logging_object


@pytest.mark.asyncio
async def test_stream_file_content_with_logging_closes_inner_iterator_on_early_exit():
    class MockStreamIterator:
        def __init__(self) -> None:
            self._chunks = iter([b"hello", b"world"])
            self.aclose = AsyncMock()

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._chunks)
            except StopIteration:
                raise StopAsyncIteration

    stream_iterator = MockStreamIterator()
    proxy_logging_obj = AsyncMock()

    generator = FileContentStreamingHandler.stream_file_content_with_logging(
        stream_iterator=stream_iterator,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=AsyncMock(),
        data={"litellm_call_id": "call-123"},
    )

    assert await generator.__anext__() == b"hello"

    await generator.aclose()

    stream_iterator.aclose.assert_awaited_once()
    proxy_logging_obj.update_request_status.assert_not_called()


def test_resolve_streaming_request_params_non_routed_returns_original_values():
    data = {"file_id": "file-abc123", "metadata": {"k": "v"}}

    (
        resolved_custom_llm_provider,
        resolved_file_id,
        resolved_streaming_data,
    ) = FileContentStreamingHandler.resolve_streaming_request_params(
        custom_llm_provider="openai",
        file_id="file-abc123",
        data=data,
        should_route=False,
        original_file_id=None,
        credentials=None,
    )

    assert resolved_custom_llm_provider == "openai"
    assert resolved_file_id == "file-abc123"
    assert resolved_streaming_data is data


def test_resolve_streaming_request_params_routed_uses_credentials_and_original_file_id():
    data = {
        "file_id": "file-encoded-123",
        "model": "azure-gpt-3-5-turbo",
        "metadata": {"k": "v"},
    }
    credentials = {
        "custom_llm_provider": "azure",
        "api_key": "azure-key",
        "api_base": "https://azure.example.com",
    }

    (
        resolved_custom_llm_provider,
        resolved_file_id,
        resolved_streaming_data,
    ) = FileContentStreamingHandler.resolve_streaming_request_params(
        custom_llm_provider="openai",
        file_id="file-encoded-123",
        data=data,
        should_route=True,
        original_file_id="file-original-123",
        credentials=credentials,
    )

    assert resolved_custom_llm_provider == "azure"
    assert resolved_file_id == "file-original-123"
    assert resolved_streaming_data["file_id"] == "file-original-123"
    assert resolved_streaming_data["api_key"] == "azure-key"
    assert resolved_streaming_data["api_base"] == "https://azure.example.com"
    assert "custom_llm_provider" not in resolved_streaming_data
    assert "model" not in resolved_streaming_data
    assert data["file_id"] == "file-encoded-123"
    assert data["model"] == "azure-gpt-3-5-turbo"


def test_resolve_streaming_request_params_routed_preserves_input_data_object():
    data = {
        "file_id": "file-encoded-123",
        "model": "openai/gpt-4o",
    }
    credentials = {
        "custom_llm_provider": "openai",
        "api_key": "sk-test",
    }

    (
        _resolved_custom_llm_provider,
        _resolved_file_id,
        resolved_streaming_data,
    ) = FileContentStreamingHandler.resolve_streaming_request_params(
        custom_llm_provider="openai",
        file_id="file-encoded-123",
        data=data,
        should_route=True,
        original_file_id=None,
        credentials=credentials,
    )

    assert resolved_streaming_data is not data
    assert data == {
        "file_id": "file-encoded-123",
        "model": "openai/gpt-4o",
    }


def test_invalid_purpose(mocker: MockerFixture, monkeypatch, llm_router: Router):
    """
    Asserts 'create_file' is called with the correct arguments
    """
    # Create a simple test file content
    test_file_content = b"test audio content"
    test_file = ("test.wav", test_file_content, "audio/wav")

    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "my-bad-purpose",
            # "target_model_names": ["azure-gpt-3-5-turbo", "gpt-3.5-turbo"],
            "target_model_names": "gpt-3-5-turbo",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 400
    print(f"response: {response.json()}")
    error = response.json()["error"]
    assert "Invalid purpose: my-bad-purpose" in error["message"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "purpose"


RAW_GCS_OUTPUT_FILE_ID: Final = (
    "gs://my-gcs-bucket/litellm-vertex-files/publishers/google/models/gemini-3.8-flash/"
    "prediction-model-2026-09-10T20:27:18.178864Z/predictions.jsonl"
)
RAW_S3_OUTPUT_FILE_ID: Final = "s3://my-bucket/litellm-batch-outputs/job-123/input.jsonl.out"


def _ids_a_server_hands_the_route_for(raw_id: str, provider: str) -> tuple[tuple[str, str], ...]:
    encoded_once: Final = quote(raw_id, safe="")
    return ((raw_id, provider), (encoded_once, provider), (quote(encoded_once, safe=""), provider))


RAW_CLOUD_FILE_IDS_AS_THE_ROUTE_RECEIVES_THEM: Final = _ids_a_server_hands_the_route_for(
    RAW_GCS_OUTPUT_FILE_ID, "vertex_ai"
) + _ids_a_server_hands_the_route_for(RAW_S3_OUTPUT_FILE_ID, "bedrock")


def _testclient_path_segment_delivering(route_file_id: str) -> str:
    return quote(quote(route_file_id, safe=""), safe="")


def _override_auth(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, llm_router: Router, user_role: LitellmUserRoles
) -> ProxyLogging:
    import litellm.proxy.proxy_server as ps

    proxy_logging_obj: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=user_role, user_id="test-user"
    )
    return proxy_logging_obj


@pytest.mark.parametrize(("route_file_id", "provider"), RAW_CLOUD_FILE_IDS_AS_THE_ROUTE_RECEIVES_THEM)
def test_get_file_content_answers_403_for_a_raw_cloud_id_from_a_non_admin_key(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    route_file_id: str,
    provider: str,
):
    import litellm.proxy.proxy_server as ps

    _override_auth(monkeypatch, mocker, llm_router, LitellmUserRoles.INTERNAL_USER)
    afile_content: Final = mocker.AsyncMock()
    monkeypatch.setattr(litellm, "afile_content", afile_content)

    try:
        response: Final = client.get(
            f"/v1/files/{_testclient_path_segment_delivering(route_file_id)}/content?provider={provider}",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 403, response.text
    assert "proxy admin" in response.json()["error"]["message"]
    afile_content.assert_not_called()


@pytest.mark.parametrize(("route_file_id", "provider"), RAW_CLOUD_FILE_IDS_AS_THE_ROUTE_RECEIVES_THEM)
def test_get_file_content_forwards_a_raw_cloud_id_from_a_proxy_admin_key(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    route_file_id: str,
    provider: str,
):
    import litellm.proxy.proxy_server as ps

    _override_auth(monkeypatch, mocker, llm_router, LitellmUserRoles.PROXY_ADMIN)
    content: Final = b'{"custom_id": "request-1"}\n'

    async def _stream():
        yield content

    async def _provider_file_content(**kwargs: object) -> FileContentStreamingResult | HttpxBinaryResponseContent:
        if kwargs.get("stream"):
            return FileContentStreamingResult(stream_iterator=_stream(), headers={"content-length": str(len(content))})
        return HttpxBinaryResponseContent(
            response=httpx.Response(
                status_code=200, content=content, headers={"content-type": "application/octet-stream"}
            )
        )

    afile_content: Final = mocker.AsyncMock(side_effect=_provider_file_content)
    monkeypatch.setattr(litellm, "afile_content", afile_content)

    try:
        response: Final = client.get(
            f"/v1/files/{_testclient_path_segment_delivering(route_file_id)}/content?provider={provider}",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == content
    afile_content.assert_called_once()
    assert afile_content.call_args.kwargs["custom_llm_provider"] == provider
    assert afile_content.call_args.kwargs["file_id"] == route_file_id


def test_mock_create_audio_file(mocker: MockerFixture, monkeypatch, llm_router: Router):
    """
    Asserts 'create_file' is called with the correct arguments
    """
    import litellm
    import litellm.proxy.proxy_server as ps
    from litellm import Router
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)

    # Mock create_file as an async function
    mock_create_file = mocker.patch(
        "litellm.files.main.create_file", new=mocker.AsyncMock()
    )

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )

    proxy_logging_obj._add_proxy_hooks(llm_router)

    # Add managed_files hook to ensure the test reaches the mocked function
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Handle both dict and object forms of create_file_request
            if isinstance(create_file_request, dict):
                file_data = create_file_request.get("file")
                purpose_data = create_file_request.get("purpose")
            else:
                file_data = create_file_request.file
                purpose_data = create_file_request.purpose

            # Call the mocked litellm.files.main.create_file to ensure asserts work
            await litellm.files.main.create_file(
                custom_llm_provider="azure",
                model="azure/chatgpt-v-2",
                api_key="AZURE_AI_API_KEY",
                file=file_data[1],
                purpose=purpose_data,
            )
            await litellm.files.main.create_file(
                custom_llm_provider="openai",
                model="openai/gpt-3.5-turbo",
                api_key="openai_api_key",
                file=file_data[1],
                purpose=purpose_data,
            )
            # Return a dummy response object as needed by the test
            from litellm.types.llms.openai import OpenAIFileObject

            return OpenAIFileObject(
                id="dummy-id",
                object="file",
                bytes=len(file_data[1]) if file_data else 0,
                created_at=1234567890,
                filename=file_data[0] if file_data else "test.wav",
                purpose=purpose_data,
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    # Manually add the hook to the proxy_hook_mapping
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()

    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        # Create a simple test file content
        test_file_content = b"test audio content"
        test_file = ("test.wav", test_file_content, "audio/wav")

        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "user_data",
                "target_model_names": "azure-gpt-3-5-turbo, gpt-3.5-turbo",
            },
            headers={"Authorization": "Bearer test-key"},
        )

        assert response.status_code == 200

        # Get all calls made to create_file
        calls = mock_create_file.call_args_list

        # Check for Azure call
        azure_call_found = False
        for call in calls:
            kwargs = call.kwargs
            if (
                kwargs.get("custom_llm_provider") == "azure"
                and kwargs.get("model") == "azure/chatgpt-v-2"
                and kwargs.get("api_key") == "AZURE_AI_API_KEY"
            ):
                azure_call_found = True
                break
        assert (
            azure_call_found
        ), f"Azure call not found with expected parameters. Calls: {calls}"

        # Check for OpenAI call
        openai_call_found = False
        for call in calls:
            kwargs = call.kwargs
            if (
                kwargs.get("custom_llm_provider") == "openai"
                and kwargs.get("model") == "openai/gpt-3.5-turbo"
                and kwargs.get("api_key") == "openai_api_key"
            ):
                openai_call_found = True
                break
        assert openai_call_found, "OpenAI call not found with expected parameters"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


def test_create_file_batch_streams_from_upload_spool(monkeypatch, llm_router: Router):
    """
    Batch uploads must be passed downstream as the upload's streamable file handle
    (Starlette's already-spooled file), not read into an in-memory bytes object, so
    the proxy never buffers the whole payload. Non-batch uploads keep the bytes path.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.openai_files_endpoints import files_endpoints as fe
    from litellm.types.llms.openai import OpenAIFileObject

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    captured: dict = {}

    async def fake_route_create_file(*, _create_file_request, **kwargs):
        file_elem = _create_file_request["file"][1]
        captured["file_elem"] = file_elem
        if hasattr(file_elem, "read") and hasattr(file_elem, "seek"):
            file_elem.seek(0)
            captured["streamed_content"] = file_elem.read()
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    content = (
        b'{"custom_id":"r-0","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"hi"}]}}\n'
    )
    try:
        resp = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", content, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
        assert resp.status_code == 200, resp.text
        file_elem = captured["file_elem"]
        assert not isinstance(
            file_elem, (bytes, bytearray)
        ), "batch upload must be a streamable handle, not in-memory bytes"
        assert hasattr(file_elem, "read") and hasattr(
            file_elem, "seek"
        ), "batch upload must be a seekable file handle"
        assert (
            captured["streamed_content"] == content
        ), "the handle must stream the uploaded bytes"

        captured.clear()
        resp = client.post(
            "/v1/files",
            files={"file": ("data.jsonl", content, "application/jsonl")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
        assert resp.status_code == 200, resp.text
        assert isinstance(
            captured["file_elem"], (bytes, bytearray)
        ), "non-batch upload must stay in-memory bytes"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


_UPSTREAM_FILE_UPLOAD: Final = httpx.Request("POST", "https://api.openai.com/v1/files")


def _raised_from(error: Exception, cause: Exception) -> Exception:
    try:
        raise error from cause
    except Exception as raised:
        return raised


_FILE_MAY_EXIST_NOTICE: Final = (
    "\n\nThe provider may already have created this file, so check your newest files before you send it again"
)


@pytest.mark.parametrize(
    "upload_error, status_code, should_retry",
    [
        pytest.param(
            lambda: _raised_from(
                openai.APITimeoutError(request=_UPSTREAM_FILE_UPLOAD), httpx.ReadTimeout("no answer in time")
            ),
            500,
            "false",
            id="read-timeout",
        ),
        pytest.param(
            lambda: _raised_from(
                openai.APIConnectionError(request=_UPSTREAM_FILE_UPLOAD),
                httpx.RemoteProtocolError("the server closed the connection before it answered"),
            ),
            500,
            "false",
            id="connection-dropped",
        ),
        pytest.param(
            lambda: openai.InternalServerError(
                "the gateway gave up waiting", response=httpx.Response(504, request=_UPSTREAM_FILE_UPLOAD), body=None
            ),
            504,
            "false",
            id="504",
        ),
        pytest.param(
            lambda: _raised_from(
                openai.APITimeoutError(request=_UPSTREAM_FILE_UPLOAD), httpx.ConnectTimeout("no connection in time")
            ),
            500,
            None,
            id="connect-timeout",
        ),
        pytest.param(
            lambda: openai.RateLimitError(
                "slow down", response=httpx.Response(429, request=_UPSTREAM_FILE_UPLOAD), body=None
            ),
            429,
            None,
            id="rate-limited",
        ),
        pytest.param(
            lambda: openai.AuthenticationError(
                "invalid x-api-key",
                response=httpx.Response(401, headers={"x-should-retry": "false"}, request=_UPSTREAM_FILE_UPLOAD),
                body=None,
            ),
            401,
            None,
            id="rejected-with-should-retry-false",
        ),
        pytest.param(
            lambda: _raised_from(
                openai.APIConnectionError(request=_UPSTREAM_FILE_UPLOAD),
                CreatedOnSomeDeployments(openai.APIConnectionError(request=_UPSTREAM_FILE_UPLOAD)),
            ),
            500,
            "false",
            id="refused-by-one-deployment-after-another-created-it",
        ),
    ],
)
def test_create_file_tells_the_caller_not_to_resend_only_an_upload_the_provider_may_have_made(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    upload_error: Callable[[], Exception],
    status_code: int,
    should_retry: str | None,
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.openai_files_endpoints import files_endpoints as fe

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    error: Final = upload_error()

    async def failing_route_create_file(**_: object) -> OpenAIFileObject:
        raise error

    monkeypatch.setattr(fe, "route_create_file", failing_route_create_file)
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    response: Final = client.post(
        "/v1/files",
        files={
            "file": (
                "batch.jsonl",
                b'{"custom_id": "r-0", "method": "POST", "url": "/v1/chat/completions",'
                b' "body": {"model": "gpt-batch", "messages": [{"role": "user", "content": "hi"}]}}\n',
                "application/jsonl",
            )
        },
        data={"purpose": "batch"},
        headers={"Authorization": "Bearer test-key"},
    )

    notice: Final = _FILE_MAY_EXIST_NOTICE if should_retry == "false" else ""
    assert response.status_code == status_code
    assert response.headers.get("x-should-retry") == should_retry
    assert response.json()["error"]["message"] == getattr(error, "message", str(error)) + notice


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/v1/files/file-abc123"),
        ("GET", "/v1/files/file-abc123/content"),
        ("DELETE", "/v1/files/file-abc123"),
        ("GET", "/v1/files"),
    ],
    ids=["lookup", "download", "delete", "list"],
)
def test_a_guardrails_retry_after_reaches_the_caller_of_every_file_route(
    monkeypatch: pytest.MonkeyPatch, llm_router: Router, method: str, route: str
):
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(
        proxy_logging,
        "pre_call_hook",
        AsyncMock(
            side_effect=HTTPException(
                status_code=429, detail="busy", headers={"Retry-After": "3", "Authorization": "<GUARDRAIL_CREDENTIAL>"}
            )
        ),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    response: Final = client.request(method, route)

    assert response.status_code == 429, response.text
    assert response.headers.get("retry-after") == "3"
    assert "authorization" not in response.headers


def test_a_guardrails_retry_after_reaches_the_uploader(monkeypatch: pytest.MonkeyPatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(
        proxy_logging,
        "pre_call_hook",
        AsyncMock(
            side_effect=HTTPException(
                status_code=429, detail="busy", headers={"Retry-After": "3", "Authorization": "<GUARDRAIL_CREDENTIAL>"}
            )
        ),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    response: Final = client.post(
        "/v1/files",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"purpose": "user_data"},
    )

    assert response.status_code == 429
    assert response.headers.get("retry-after") == "3"
    assert "authorization" not in response.headers


@pytest.mark.flaky(retries=3, delay=2)
def test_target_storage_invokes_storage_backend(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Ensure target_storage is parsed and invokes the storage backend service.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    async_mock = mocker.AsyncMock(
        return_value=OpenAIFileObject(
            id="file-test",
            object="file",
            purpose="user_data",
            created_at=0,
            bytes=3,
            filename="abc.txt",
            status="uploaded",
        )
    )
    mocker.patch(
        "litellm.proxy.openai_files_endpoints.storage_backend_service.StorageBackendFileService.upload_file_to_storage_backend",
        new=async_mock,
    )

    try:
        test_file_content = b"abc"
        test_file = ("abc.txt", test_file_content, "text/plain")

        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "user_data",
                "target_storage": "azure_storage",
            },
            headers={"Authorization": "Bearer test-key"},
        )

        assert response.status_code == 200, response.text
        async_mock.assert_awaited_once()
        called_kwargs = async_mock.call_args.kwargs
        assert called_kwargs["target_storage"] == "azure_storage"
        assert called_kwargs["target_model_names"] == []
        assert called_kwargs["purpose"] == "user_data"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


@pytest.mark.flaky(retries=3, delay=2)
def test_target_storage_with_target_models(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Ensure target_storage and target_model_names are parsed and passed through.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    async_mock = mocker.AsyncMock(
        return_value=OpenAIFileObject(
            id="file-test",
            object="file",
            purpose="user_data",
            created_at=0,
            bytes=3,
            filename="abc.txt",
            status="uploaded",
        )
    )
    mocker.patch(
        "litellm.proxy.openai_files_endpoints.storage_backend_service.StorageBackendFileService.upload_file_to_storage_backend",
        new=async_mock,
    )

    try:
        test_file_content = b"abc"
        test_file = ("abc.txt", test_file_content, "text/plain")

        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "user_data",
                "target_storage": "azure_storage",
                "target_model_names": "gemini-2.0-flash",
            },
            headers={"Authorization": "Bearer test-key"},
        )

        assert response.status_code == 200, response.text
        async_mock.assert_awaited_once()
        called_kwargs = async_mock.call_args.kwargs
        assert called_kwargs["target_storage"] == "azure_storage"
        assert called_kwargs["target_model_names"] == ["gemini-2.0-flash"]
        assert called_kwargs["purpose"] == "user_data"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


BATCH_JSONL_LINE = (
    b'{"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions", '
    b'"body": {"model": "my-vllm", "messages": [{"role": "user", "content": "hi"}]}}\n'
)


def _router_with_executed_batch_model(default_litellm_params: dict[str, object] | None = None) -> Router:
    return Router(
        default_litellm_params=default_litellm_params,
        model_list=[
            {
                "model_name": "my-vllm",
                "litellm_params": {
                    "model": "hosted_vllm/qwen",
                    "api_key": "sk-vllm",
                    "api_base": "http://vllm.test/v1",
                },
                "model_info": {"id": "my-vllm-id"},
            },
            {
                "model_name": "gemini-2.0-flash",
                "litellm_params": {"model": "gemini/gemini-2.0-flash"},
                "model_info": {"id": "gemini-2.0-flash-id"},
            },
            {
                "model_name": "vertex-batch-drop",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "drop_params": True},
                "model_info": {"id": "vertex-batch-drop-id"},
            },
            {
                "model_name": "vertex-batch-keep",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "drop_params": False},
                "model_info": {"id": "vertex-batch-keep-id"},
            },
            {
                "model_name": "gpt-5.4-nano-batch",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "sk-openai"},
                "model_info": {"id": "gpt-5.4-nano-batch-id"},
            },
            {
                "model_name": "azure-batch",
                "litellm_params": {
                    "model": "azure/my-deployment",
                    "api_key": "sk-azure",
                    "api_base": "https://azure.test",
                },
                "model_info": {"id": "azure-batch-id"},
            },
        ]
    )


@pytest.fixture
def batch_upload_proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import litellm.proxy.proxy_server as ps

    llm_router: Final = _router_with_executed_batch_model()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )
    try:
        yield
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


@pytest.fixture
def batch_upload_seams(batch_upload_proxy: None, mocker: MockerFixture):
    uploaded = OpenAIFileObject(
        id="file-kept",
        object="file",
        purpose="batch",
        created_at=0,
        bytes=len(BATCH_JSONL_LINE),
        filename="batch.jsonl",
        status="uploaded",
    )
    stored = mocker.patch(  # test-quality-ok: the route calls the storage service directly with no injection seam
        "litellm.proxy.openai_files_endpoints.storage_backend_service.StorageBackendFileService.upload_file_to_storage_backend",
        new=mocker.AsyncMock(return_value=uploaded),
    )
    provider_upload = mocker.patch(  # test-quality-ok: the route calls litellm.acreate_file directly with no injection seam
        "litellm.acreate_file", new=mocker.AsyncMock(return_value=uploaded)
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream_files_route = upstream.get("http://vllm.test/v1/files").mock(
            return_value=httpx.Response(404, json={"detail": "Not Found"})
        )
        yield stored, provider_upload, upstream_files_route


def _upload_batch_file(headers: dict[str, str], form: dict[str, str], content: bytes = BATCH_JSONL_LINE):
    return client.post(
        "/v1/files",
        files={"file": ("batch.jsonl", content, "application/jsonl")},
        data={"purpose": "batch", **form},
        headers={"Authorization": "Bearer test-key", **headers},
    )


@pytest.mark.parametrize(
    "headers, form",
    [({"x-litellm-model": "my-vllm"}, {}), ({}, {"target_model_names": "my-vllm"})],
    ids=["x-litellm-model header", "target_model_names form field"],
)
def test_batch_upload_for_a_litellm_executed_model_is_kept_by_litellm(
    batch_upload_seams, headers: dict[str, str], form: dict[str, str]
):
    stored, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file(headers, form)

    assert response.status_code == 200, response.text
    provider_upload.assert_not_awaited()
    stored.assert_awaited_once()
    kwargs = stored.call_args.kwargs
    assert kwargs["target_storage"] == "litellm_db"
    assert tuple(kwargs["target_model_names"]) == ("my-vllm",)
    assert kwargs["purpose"] == "batch"


@pytest.mark.parametrize(
    "headers, form",
    [({"x-litellm-model": "my-vllm"}, {}), ({}, {"target_model_names": "my-vllm"})],
    ids=["x-litellm-model header", "target_model_names form field"],
)
def test_batch_upload_for_a_litellm_executed_model_the_key_cannot_call_is_refused_before_the_server_is_probed(
    batch_upload_seams, headers: dict[str, str], form: dict[str, str]
):
    import litellm.proxy.proxy_server as ps

    stored, provider_upload, upstream_files_route = batch_upload_seams
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="restricted-user", models=["gemini-2.0-flash"]
    )

    response = _upload_batch_file(headers, form)

    assert response.status_code == 403, response.text
    assert "my-vllm" in response.text
    assert upstream_files_route.call_count == 0
    stored.assert_not_awaited()
    provider_upload.assert_not_awaited()


def test_batch_upload_naming_an_executed_and_a_provider_model_is_rejected(batch_upload_seams):
    stored, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({}, {"target_model_names": "my-vllm,gemini-2.0-flash"})

    assert response.status_code == 400, response.text
    assert "my-vllm" in response.text
    assert "target_model_names" in response.text
    stored.assert_not_awaited()
    provider_upload.assert_not_awaited()


@pytest.mark.parametrize("purpose", ["assistants", "user_data"])
def test_non_batch_upload_for_a_litellm_executed_model_is_rejected_with_the_purpose_to_use(
    batch_upload_seams, purpose: str
):
    stored, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({"x-litellm-model": "my-vllm"}, {"purpose": purpose})

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "purpose"
    assert "purpose=batch" in error["message"]
    assert f"purpose={purpose}" in error["message"]
    stored.assert_not_awaited()
    provider_upload.assert_not_awaited()


@pytest.mark.parametrize("purpose", ["batch", "assistants"])
@pytest.mark.parametrize(
    "upstream_answer",
    [httpx.Response(200, json={"object": "list", "data": []}), httpx.Response(405), httpx.ConnectError("refused")],
    ids=["lists files", "files route without list", "unreachable"],
)
def test_upload_for_a_litellm_executed_model_goes_to_the_provider_unless_the_server_lacks_a_files_api(
    batch_upload_seams, upstream_answer: httpx.Response | httpx.ConnectError, purpose: str
):
    stored, provider_upload, upstream_files_route = batch_upload_seams
    upstream_files_route.mock(side_effect=[upstream_answer])

    response = _upload_batch_file({"x-litellm-model": "my-vllm"}, {"purpose": purpose})

    assert response.status_code == 200, response.text
    stored.assert_not_awaited()
    provider_upload.assert_awaited_once()
    assert provider_upload.call_args.kwargs["custom_llm_provider"] == "hosted_vllm"
    assert provider_upload.call_args.kwargs["api_base"] == "http://vllm.test/v1"


@pytest.mark.parametrize(
    "form",
    [{}, {"target_model_names": "my-vllm"}, {"target_model_names": "gemini-2.0-flash"}],
    ids=["no model", "litellm-executed model", "provider model"],
)
def test_upload_naming_litellm_db_as_target_storage_is_rejected(batch_upload_seams, form: dict[str, str]):
    stored, provider_upload, upstream_files_route = batch_upload_seams

    response = _upload_batch_file({}, {**form, "target_storage": "litellm_db"})

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "target_storage"
    assert "litellm_db" in error["message"]
    assert upstream_files_route.call_count == 0
    stored.assert_not_awaited()
    provider_upload.assert_not_awaited()


@pytest.mark.parametrize("purpose", ["user_data", "batch"])
def test_upload_with_an_explicit_target_storage_goes_where_the_caller_said_without_probing_the_server(
    batch_upload_seams, purpose: str
):
    stored, provider_upload, upstream_files_route = batch_upload_seams

    response = _upload_batch_file(
        {}, {"purpose": purpose, "target_model_names": "my-vllm", "target_storage": "azure_storage"}
    )

    assert response.status_code == 200, response.text
    assert upstream_files_route.call_count == 0
    provider_upload.assert_not_awaited()
    stored.assert_awaited_once()
    kwargs = stored.call_args.kwargs
    assert kwargs["target_storage"] == "azure_storage"
    assert tuple(kwargs["target_model_names"]) == ("my-vllm",)
    assert kwargs["purpose"] == purpose


def test_upload_with_an_explicit_target_storage_still_refuses_a_key_without_the_executed_model(batch_upload_seams):
    import litellm.proxy.proxy_server as ps

    stored, provider_upload, upstream_files_route = batch_upload_seams
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="restricted-user", models=["gemini-2.0-flash"]
    )

    response = _upload_batch_file({}, {"target_model_names": "my-vllm", "target_storage": "azure_storage"})

    assert response.status_code == 403, response.text
    assert "my-vllm" in response.text
    assert upstream_files_route.call_count == 0
    stored.assert_not_awaited()
    provider_upload.assert_not_awaited()


def test_batch_upload_for_a_provider_model_still_goes_to_the_provider(batch_upload_seams):
    stored, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({"x-litellm-model": "gemini-2.0-flash"}, {})

    assert response.status_code == 200, response.text
    stored.assert_not_awaited()
    provider_upload.assert_awaited_once()
    assert provider_upload.call_args.kwargs["custom_llm_provider"] == "gemini"


def _upload_as_team_a(bucket: str | None):
    import litellm.proxy.proxy_server as ps

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="sk-team-a", team_id="team-a", team_metadata={"allowed_s3_buckets": ["team-a-bucket"]}
    )
    return _upload_batch_file(
        {"x-litellm-model": "gemini-2.0-flash"}, {} if bucket is None else {"s3_bucket_name": bucket}
    )


def test_batch_upload_from_a_team_with_an_allowlist_and_no_bucket_leaves_the_bucket_to_the_model(batch_upload_seams):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_as_team_a(None)

    assert response.status_code == 200, response.text
    assert "s3_bucket_name" not in provider_upload.call_args.kwargs


def test_batch_upload_sends_a_bucket_on_the_team_allowlist_to_the_provider_upload(batch_upload_seams):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_as_team_a("team-a-bucket")

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["s3_bucket_name"] == "team-a-bucket"


def test_batch_upload_rejects_a_bucket_off_the_team_allowlist_before_the_provider_upload(batch_upload_seams):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_as_team_a("team-b-bucket")

    assert response.status_code == 401, response.text
    assert "s3_bucket_name is not allowed in request body" in response.text
    provider_upload.assert_not_awaited()


@pytest.mark.parametrize(
    "model, expected_drop_params",
    [("vertex-batch-drop", True), ("vertex-batch-keep", False)],
)
def test_batch_upload_for_a_provider_model_carries_the_deployment_drop_params(
    batch_upload_seams, model: str, expected_drop_params: bool
):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({"x-litellm-model": model}, {})

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["drop_params"] is expected_drop_params


def test_batch_upload_for_a_provider_model_without_deployment_drop_params_sends_no_drop_params(batch_upload_seams):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({"x-litellm-model": "gemini-2.0-flash"}, {})

    assert response.status_code == 200, response.text
    assert "drop_params" not in provider_upload.call_args.kwargs


@pytest.mark.parametrize("model", ["vertex-batch-keep", "gemini-2.0-flash"])
def test_batch_upload_carries_the_router_default_drop_params_over_the_deployment(
    batch_upload_seams, monkeypatch, model: str
):
    _, provider_upload, _ = batch_upload_seams
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router", _router_with_executed_batch_model({"drop_params": True})
    )

    response = _upload_batch_file({"x-litellm-model": model}, {})

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["drop_params"] is True


@pytest.mark.parametrize(
    ("router_default", "expected"),
    [({"drop_params": True}, {"drop_params": True}), ({"drop_params": False}, {"drop_params": False}), (None, {})],
    ids=["router-drops", "router-keeps", "router-unset"],
)
def test_batch_upload_without_a_model_carries_the_router_default_drop_params(
    batch_upload_seams, monkeypatch, router_default: dict[str, object] | None, expected: dict[str, object]
):
    _, provider_upload, _ = batch_upload_seams
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router_with_executed_batch_model(router_default))

    response = client.post(
        "/vertex_ai/v1/files",
        files={"file": ("batch.jsonl", BATCH_JSONL_LINE, "application/jsonl")},
        data={"purpose": "batch"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["custom_llm_provider"] == "vertex_ai"
    assert {key: value for key, value in provider_upload.call_args.kwargs.items() if key == "drop_params"} == expected


def test_batch_upload_without_a_model_gives_a_null_files_settings_drop_params_the_router_default(
    batch_upload_seams, monkeypatch
):
    _, provider_upload, _ = batch_upload_seams
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router", _router_with_executed_batch_model({"drop_params": True})
    )
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai", "api_key": "sk-test", "drop_params": None}],
    )

    response = client.post(
        "/openai/v1/files",
        files={"file": ("batch.jsonl", BATCH_JSONL_LINE, "application/jsonl")},
        data={"purpose": "batch"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["custom_llm_provider"] == "openai"
    assert provider_upload.call_args.kwargs["drop_params"] is True


def test_batch_upload_keeps_the_callers_drop_params_over_the_deployment(batch_upload_seams):
    _, provider_upload, _ = batch_upload_seams

    response = _upload_batch_file({"x-litellm-model": "vertex-batch-keep", "user-agent": "claude-cli/2.1.0"}, {})

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["drop_params"] is True


_ANTHROPIC_FILES_SETTINGS: Final = [{"custom_llm_provider": "anthropic", "api_key": "<API_KEY>"}]


@pytest.mark.parametrize(
    ("path", "params", "form", "expected_purpose"),
    [
        ("/anthropic/v1/files", {}, {}, "messages"),
        ("/v1/files", {"custom_llm_provider": "anthropic"}, {}, "messages"),
        ("/anthropic/v1/files", {}, {"purpose": "assistants"}, "assistants"),
    ],
    ids=["provider-in-path", "provider-in-query", "explicit-purpose-kept"],
)
def test_anthropic_upload_without_a_purpose_is_sent_as_a_messages_file(
    batch_upload_seams,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    params: dict[str, str],
    form: dict[str, str],
    expected_purpose: str,
):
    _, provider_upload, _ = batch_upload_seams
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config", _ANTHROPIC_FILES_SETTINGS
    )

    response = client.post(
        path,
        params=params,
        files={"file": ("notes.pdf", b"%PDF-1.4 notes", "application/pdf")},
        data=form,
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200, response.text
    assert provider_upload.call_args.kwargs["custom_llm_provider"] == "anthropic"
    assert provider_upload.call_args.kwargs["purpose"] == expected_purpose


@pytest.mark.parametrize("path", ["/v1/files", "/files", "/openai/v1/files", "/vertex_ai/v1/files"])
def test_upload_without_a_purpose_is_still_refused_for_other_providers(batch_upload_seams, path: str):
    _, provider_upload, _ = batch_upload_seams

    response = client.post(
        path,
        files={"file": ("notes.pdf", b"%PDF-1.4 notes", "application/pdf")},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 422, response.text
    assert [(error["type"], error["loc"]) for error in response.json()["detail"]] == [("missing", ["body", "purpose"])]
    provider_upload.assert_not_called()


def _batch_row(custom_id: str, model: str) -> bytes:
    return json.dumps(
        {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": model, "messages": [{"role": "user", "content": "hi"}]},
        }
    ).encode()


def _file_part_of(request: httpx.Request) -> ExtractedFileData:
    form: Final = BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
    )
    part: Final = next(p for p in form.iter_parts() if p.get_param("name", header="content-disposition") == "file")
    return ExtractedFileData(
        filename=part.get_filename(),
        content=part.get_payload(decode=True),
        content_type=part.get_content_type(),
        headers={},
    )


@pytest.fixture
def uploads_at_the_provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[ExtractedFileData]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    received: Final[list[ExtractedFileData]] = []

    def read_the_upload_like_a_provider(request: httpx.Request) -> httpx.Response:
        received.append(_file_part_of(request))
        return httpx.Response(
            200,
            json={
                "id": "file-kept",
                "object": "file",
                "purpose": "batch",
                "created_at": 0,
                "bytes": 0,
                "filename": "batch.jsonl",
                "status": "uploaded",
            },
        )

    with respx.mock(assert_all_called=False) as provider:
        provider.post("https://api.openai.com/v1/files").mock(side_effect=read_the_upload_like_a_provider)
        provider.post(url__startswith="https://azure.test/").mock(side_effect=read_the_upload_like_a_provider)
        yield received


@pytest.fixture
def files_the_provider_received(
    batch_upload_proxy: None, uploads_at_the_provider: list[ExtractedFileData]
) -> list[ExtractedFileData]:
    return uploads_at_the_provider


@pytest.fixture
def files_handed_to_the_vertex_upload(
    batch_upload_seams: tuple[AsyncMock, AsyncMock, respx.Route],
) -> list[ExtractedFileData]:
    _, provider_upload, _ = batch_upload_seams
    received: Final[list[ExtractedFileData]] = []

    async def read_the_upload_like_a_provider(**kwargs: object) -> OpenAIFileObject:
        received.append(extract_file_data(kwargs["file"]))
        return provider_upload.return_value

    provider_upload.side_effect = read_the_upload_like_a_provider
    return received


def _compact_batch_row(custom_id: str, model: str) -> bytes:
    return json.dumps(
        {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": model, "messages": [{"role": "user", "content": "日本語"}]},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def _models_named_by_rows(received: ExtractedFileData) -> list[str]:
    return [json.loads(line)["body"]["model"] for line in received["content"].splitlines() if line.strip()]


@pytest.mark.parametrize(
    "headers, form",
    [({"x-litellm-model": "gpt-5.4-nano-batch"}, {}), ({}, {"model": "gpt-5.4-nano-batch"})],
    ids=["x-litellm-model header", "model form field"],
)
def test_model_routed_batch_upload_names_the_deployment_model_on_rows_naming_the_alias(
    files_the_provider_received: list[ExtractedFileData], headers: dict[str, str], form: dict[str, str]
):
    content: Final = _batch_row("first", "gpt-5.4-nano-batch") + b"\n" + _batch_row("second", "gpt-5.4-nano-batch")

    response: Final = _upload_batch_file(headers, form, content)

    assert response.status_code == 200, response.text
    assert _models_named_by_rows(files_the_provider_received[0]) == ["gpt-5.4-nano", "gpt-5.4-nano"]


def test_model_routed_batch_upload_leaves_a_row_naming_another_model_for_the_limiter_to_check(
    files_the_provider_received: list[ExtractedFileData],
):
    content: Final = _batch_row("alias", "gpt-5.4-nano-batch") + b"\n" + _batch_row("other", "another-model")

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, content)

    assert response.status_code == 200, response.text
    assert _models_named_by_rows(files_the_provider_received[0]) == ["gpt-5.4-nano", "another-model"]


def test_model_routed_batch_upload_without_an_alias_row_reaches_the_provider_byte_for_byte(
    files_the_provider_received: list[ExtractedFileData],
):
    content: Final = (
        '{"custom_id":"r","method":"POST","url":"/v1/chat/completions",'
        '"body":{"model":"gpt-5.4-nano","messages":[{"role":"user","content":"こんにちは"}]}}\r\n'
    ).encode()

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, content)

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["content"] == content


def test_model_routed_batch_upload_changes_only_the_model_of_alias_rows_and_keeps_other_rows_as_written(
    files_the_provider_received: list[ExtractedFileData],
):
    alias_row: Final = (
        '{"custom_id":"alias","method":"POST","url":"/v1/chat/completions",'
        '"body":{"model":"gpt-5.4-nano-batch","messages":[{"role":"user","content":"日本語"}]}}'
    ).encode()
    other_row: Final = (
        '{"custom_id": "other", "method": "POST", "url": "/v1/chat/completions", '
        '"body": {"model": "another-model", "messages": [{"role": "user", "content": "日本語"}]}}'
    ).encode()

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, alias_row + b"\n" + other_row)

    assert response.status_code == 200, response.text
    rewritten_row, kept_row = files_the_provider_received[0]["content"].splitlines()
    assert kept_row == other_row
    assert rewritten_row == alias_row.replace(b'"model":"gpt-5.4-nano-batch"', b'"model":"gpt-5.4-nano"')


def test_model_routed_batch_upload_strips_the_provider_prefix_from_the_deployment_model(
    files_the_provider_received: list[ExtractedFileData],
):
    response: Final = _upload_batch_file({"x-litellm-model": "azure-batch"}, {}, _batch_row("r", "azure-batch"))

    assert response.status_code == 200, response.text
    assert _models_named_by_rows(files_the_provider_received[0]) == ["my-deployment"]


@pytest.mark.parametrize(
    "deployment_name, requested_model",
    [("*", "gpt-x"), ("openai/*", "openai/gpt-x")],
    ids=["catch-all", "provider wildcard"],
)
def test_wildcard_routed_batch_upload_names_the_requested_model(
    files_the_provider_received: list[ExtractedFileData],
    monkeypatch: pytest.MonkeyPatch,
    deployment_name: str,
    requested_model: str,
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": deployment_name,
                    "litellm_params": {"model": "openai/*", "api_key": "sk-openai"},
                    "model_info": {"id": "wildcard-id"},
                }
            ]
        ),
    )

    response: Final = _upload_batch_file({"x-litellm-model": requested_model}, {}, _batch_row("r", requested_model))

    assert response.status_code == 200, response.text
    assert _models_named_by_rows(files_the_provider_received[0]) == ["gpt-x"]


def test_model_routed_batch_upload_keeps_the_callers_filename_and_content_type(
    files_the_provider_received: list[ExtractedFileData],
):
    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, _batch_row("r", "gpt-5.4-nano-batch"))

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["filename"] == "batch.jsonl"
    assert files_the_provider_received[0]["content_type"] == "application/jsonl"


def test_model_routed_upload_with_another_purpose_keeps_the_callers_bytes(
    files_the_provider_received: list[ExtractedFileData],
):
    content: Final = b'{"body":   {"model":   "gpt-5.4-nano-batch"}}\n'

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {"purpose": "assistants"}, content)

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["content"] == content


def test_model_routed_passthrough_upload_keeps_the_callers_bytes(
    files_handed_to_the_vertex_upload: list[ExtractedFileData],
):
    content: Final = b'{"request":   {"contents": []}, "body":   {"model": "native"}}\n'

    response: Final = _upload_batch_file({"x-litellm-model": "vertex-batch-keep"}, {"passthrough": "true"}, content)

    assert response.status_code == 200, response.text
    assert files_handed_to_the_vertex_upload[0]["content"] == content


def _alias_rows_around_blank_lines(model: str) -> bytes:
    return (
        _compact_batch_row("first", model)
        + b"\r\n\r\n"
        + _batch_row("other", "another-model")
        + b"\r\n"
        + _compact_batch_row("second", model)
        + b"\n"
    )


def test_model_routed_batch_upload_keeps_blank_lines_and_line_endings_around_the_rewritten_rows(
    files_the_provider_received: list[ExtractedFileData],
):
    content: Final = _alias_rows_around_blank_lines("gpt-5.4-nano-batch")

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, content)

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["content"] == content.replace(
        b'"model":"gpt-5.4-nano-batch"', b'"model":"gpt-5.4-nano"'
    )


def test_vertex_routed_batch_upload_keeps_blank_lines_and_line_endings_around_the_rewritten_rows(
    files_handed_to_the_vertex_upload: list[ExtractedFileData],
):
    content: Final = _alias_rows_around_blank_lines("vertex-batch-keep")

    response: Final = _upload_batch_file({"x-litellm-model": "vertex-batch-keep"}, {}, content)

    assert response.status_code == 200, response.text
    assert files_handed_to_the_vertex_upload[0]["content"] == content.replace(
        b'"model":"vertex-batch-keep"', b'"model":"gemini-2.5-flash"'
    )


def test_batch_upload_routed_by_a_model_named_like_its_deployment_reaches_the_provider_byte_for_byte(
    files_the_provider_received: list[ExtractedFileData], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "gpt-5.4-mini",
                    "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-openai"},
                    "model_info": {"id": "same-name-id"},
                }
            ]
        ),
    )
    content: Final = _batch_row("r", "gpt-5.4-mini") + b"\n"

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-mini"}, {}, content)

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["content"] == content


def test_model_routed_batch_upload_refuses_a_key_without_the_alias_before_uploading(
    files_the_provider_received: list[ExtractedFileData],
):
    import litellm.proxy.proxy_server as ps

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="restricted-user", models=["gemini-2.0-flash"]
    )

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {})

    assert response.status_code == 403, response.text
    assert "gpt-5.4-nano-batch" in response.text
    assert files_the_provider_received == []


@pytest.mark.parametrize(
    "encoding",
    ["utf-16", "utf-16-le"],
    ids=["with a byte order mark", "without a byte order mark"],
)
def test_batch_upload_the_rewrite_cannot_read_reaches_the_provider_whole(
    files_the_provider_received: list[ExtractedFileData], encoding: str
):
    content: Final = _batch_row("r", "gpt-5.4-nano-batch").decode().encode(encoding)

    response: Final = _upload_batch_file({"x-litellm-model": "gpt-5.4-nano-batch"}, {}, content)

    assert response.status_code == 200, response.text
    assert files_the_provider_received[0]["content"] == content


async def _route_model_upload(uploads_at_the_provider: list[ExtractedFileData], file: FileTypes) -> ExtractedFileData:
    await _route_alias_upload(_router_with_executed_batch_model(), file)
    return uploads_at_the_provider[-1]


async def _route_alias_upload(llm_router: Router, file: FileTypes) -> None:
    await route_create_file(
        llm_router=llm_router,
        _create_file_request=CreateFileRequest(file=file, purpose="batch"),
        purpose="batch",
        proxy_logging_obj=MagicMock(get_proxy_hook=MagicMock(return_value=None)),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
        target_model_names_list=[],
        is_router_model=False,
        router_model=None,
        custom_llm_provider="openai",
        model="gpt-5.4-nano-batch",
    )


class _FirstLoggedId(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.id: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()

    async def async_log_success_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        if not self.id.done():
            self.id.set_result(getattr(response_obj, "id", None))


@pytest.mark.asyncio
async def test_model_routed_upload_is_logged_under_the_file_id_the_caller_receives(
    uploads_at_the_provider: Collection[ExtractedFileData], monkeypatch: pytest.MonkeyPatch
):
    logged: Final = _FirstLoggedId()
    monkeypatch.setattr(litellm, "callbacks", [logged])

    uploaded: Final = await route_create_file(
        llm_router=_router_with_executed_batch_model(),
        _create_file_request=CreateFileRequest(file=("batch.jsonl", b"{}\n", "application/jsonl"), purpose="batch"),
        purpose="batch",
        proxy_logging_obj=MagicMock(get_proxy_hook=MagicMock(return_value=None)),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
        target_model_names_list=[],
        is_router_model=False,
        router_model=None,
        custom_llm_provider="openai",
        model="gpt-5.4-nano-batch",
    )

    assert uploaded.id != "file-kept"
    assert await asyncio.wait_for(logged.id, timeout=5) == uploaded.id


MALFORMED_TRAILING_BATCH_CONTENT: Final = (
    _compact_batch_row("complete", "gpt-5.4-nano-batch") + b'\n{"custom_id": "truncated", "body": {"model": "gpt-5.4-nano-batch"'
)


@pytest.mark.parametrize(
    "file",
    [
        ("batch.jsonl", io.BytesIO(MALFORMED_TRAILING_BATCH_CONTENT), "application/jsonl"),
        io.BytesIO(MALFORMED_TRAILING_BATCH_CONTENT),
        ("batch.jsonl", MALFORMED_TRAILING_BATCH_CONTENT, "application/jsonl"),
    ],
    ids=["tuple handle", "bare handle", "tuple bytes"],
)
@pytest.mark.asyncio
async def test_route_create_file_rewrites_complete_alias_rows_and_keeps_malformed_trailing_content_as_written(
    uploads_at_the_provider: list[ExtractedFileData], file: FileTypes
):
    received: Final = await _route_model_upload(uploads_at_the_provider, file)

    assert received["content"] == MALFORMED_TRAILING_BATCH_CONTENT.replace(
        b'"model":"gpt-5.4-nano-batch"', b'"model":"gpt-5.4-nano"', 1
    )


@pytest.mark.asyncio
async def test_route_create_file_rewrites_a_bare_upload_to_the_deployment_model(
    uploads_at_the_provider: list[ExtractedFileData],
):
    received: Final = await _route_model_upload(uploads_at_the_provider, _batch_row("r", "gpt-5.4-nano-batch"))

    assert _models_named_by_rows(received) == ["gpt-5.4-nano"]


@pytest.mark.asyncio
async def test_route_create_file_rewrites_a_large_upload_on_disk_and_discards_it_after_the_upload(
    mocker: MockerFixture,
):
    row: Final = _batch_row("r", "gpt-5.4-nano-batch").replace(b'"hi"', b'"' + b"x" * 4096 + b'"')
    rows: Final = 4096
    rows_per_model: Final[list[Counter[str]]] = []
    uploaded_handles: Final[list[IO[bytes]]] = []
    upload_allocations: Final[list[int]] = []
    upload_filters: Final[list[tracemalloc.Filter]] = [
        tracemalloc.Filter(True, function.__code__.co_filename, all_frames=True)
        for function in (route_create_file, rewrite_rows_naming_model)
    ]

    def record_upload_allocations() -> None:
        snapshot: Final = tracemalloc.take_snapshot().filter_traces(upload_filters)
        upload_allocations.append(sum(trace.size for trace in snapshot.traces))

    rollover: Final[Callable[[tempfile.SpooledTemporaryFile[bytes]], None]] = tempfile.SpooledTemporaryFile.rollover

    def record_before_rollover(spool: tempfile.SpooledTemporaryFile[bytes]) -> None:
        record_upload_allocations()
        rollover(spool)

    async def stream_the_upload_like_a_provider(*, file: tuple[str, IO[bytes], str], **_: object) -> OpenAIFileObject:
        if tracemalloc.is_tracing():
            record_upload_allocations()
        uploaded_handles.append(file[1])
        rows_per_model.append(Counter(json.loads(line)["body"]["model"] for line in file[1]))
        return OpenAIFileObject(
            id="file-kept",
            object="file",
            purpose="batch",
            created_at=0,
            bytes=0,
            filename="batch.jsonl",
            status="uploaded",
        )

    mocker.patch(  # test-quality-ok: the memory bound needs the handle the route passes on, and an HTTP mock reads the whole body into memory
        "litellm.acreate_file", new=stream_the_upload_like_a_provider
    )
    llm_router: Final = _router_with_executed_batch_model()
    await _route_alias_upload(llm_router, ("warm-up.jsonl", io.BytesIO(row), "application/jsonl"))
    mocker.patch.object(tempfile.SpooledTemporaryFile, "rollover", new=record_before_rollover)
    with tempfile.TemporaryFile() as upload:
        upload.write(b"\n".join(itertools.repeat(row, rows)))
        upload_size: Final = upload.tell()
        upload.seek(0)
        tracemalloc.start(10)
        try:
            await _route_alias_upload(llm_router, ("batch.jsonl", upload, "application/jsonl"))
            peak: Final = max(upload_allocations)
        finally:
            tracemalloc.stop()

    assert rows_per_model[-1] == Counter({"gpt-5.4-nano": rows})
    assert peak < upload_size // 4
    assert uploaded_handles[-1].closed


@pytest.mark.skip(reason="mock respx fails on ci/cd - unclear why")
def test_create_file_and_call_chat_completion_e2e(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    1. Create a file
    2. Call a chat completion with the file
    3. Assert the file is used in the chat completion
    """
    # Create and enable respx mock instance
    mock = respx.mock()
    mock.start()
    try:
        from litellm.types.llms.openai import OpenAIFileObject

        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
        proxy_logging_object = setup_proxy_logging_object(monkeypatch, llm_router)

        # Create a simple test file content
        test_file_content = b"test audio content"
        test_file = ("test.wav", test_file_content, "audio/wav")

        # Mock the file creation response
        mock_file_response = OpenAIFileObject(
            id="test-file-id",
            object="file",
            bytes=123,
            created_at=1234567890,
            filename="test.wav",
            purpose="user_data",
            status="uploaded",
        )
        mock_file_response._hidden_params = {"model_id": "gemini-2.0-flash-id"}
        mocker.patch.object(llm_router, "acreate_file", return_value=mock_file_response)

        # Mock the Gemini API call using respx
        mock_gemini_response = {
            "candidates": [
                {"content": {"parts": [{"text": "This is a test audio file"}]}}
            ]
        }

        # Mock the Gemini API endpoint with a more flexible pattern
        gemini_route = mock.post(
            url__regex=r".*generativelanguage\.googleapis\.com.*"
        ).mock(
            return_value=respx.MockResponse(status_code=200, json=mock_gemini_response),
        )

        # Print updated mock setup
        print("\nAfter Adding Gemini Route:")
        print("==========================")
        print(f"Number of mocked routes: {len(mock.routes)}")
        for route in mock.routes:
            print(f"Mocked Route: {route}")
            print(f"Pattern: {route.pattern}")

        ## CREATE FILE
        file = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "user_data",
                "target_model_names": "gemini-2.0-flash, gpt-3.5-turbo",
            },
            headers={"Authorization": "Bearer test-key"},
        )

        print("\nAfter File Creation:")
        print("====================")
        print(f"File creation status: {file.status_code}")
        print(f"Recorded calls so far: {len(mock.calls)}")
        for call in mock.calls:
            print(f"Call made to: {call.request.method} {call.request.url}")

        assert file.status_code == 200
        assert file.json()["id"] != "test-file-id"  # unified file id used

        ## USE FILE IN CHAT COMPLETION
        try:
            completion = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-2.0-flash",
                    "modalities": ["text", "audio"],
                    "audio": {"voice": "alloy", "format": "wav"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What is in this recording?"},
                                {
                                    "type": "file",
                                    "file": {
                                        "file_id": file.json()["id"],
                                        "filename": "my-test-name",
                                        "format": "audio/wav",
                                    },
                                },
                            ],
                        },
                    ],
                    "drop_params": True,
                },
                headers={"Authorization": "Bearer test-key"},
            )
        except Exception as e:
            print(f"error: {e}")

        print("\nError occurred during chat completion:")
        print("=====================================")
        print("\nFinal Mock State:")
        print("=================")
        print(f"Total mocked routes: {len(mock.routes)}")
        for route in mock.routes:
            print(f"\nMocked Route: {route}")
            print(f"  Called: {route.called}")

        print("\nActual Requests Made:")
        print("=====================")
        print(f"Total calls recorded: {len(mock.calls)}")
        for idx, call in enumerate(mock.calls):
            print(f"\nCall {idx + 1}:")
            print(f"  Method: {call.request.method}")
            print(f"  URL: {call.request.url}")
            print(f"  Headers: {dict(call.request.headers)}")
            try:
                print(f"  Body: {call.request.content.decode()}")
            except:
                print("  Body: <could not decode>")

        # Verify Gemini API was called
        assert gemini_route.called, "Gemini API was not called"

        # Print the call details
        print("\nGemini API Call Details:")
        print(f"URL: {gemini_route.calls.last.request.url}")
        print(f"Method: {gemini_route.calls.last.request.method}")
        print(f"Headers: {dict(gemini_route.calls.last.request.headers)}")
        print(f"Content: {gemini_route.calls.last.request.content.decode()}")
        print(f"Response: {gemini_route.calls.last.response.content.decode()}")

        assert "test-file-id" in gemini_route.calls.last.request.content.decode()
    finally:
        # Stop the mock
        mock.stop()


@pytest.mark.skip(reason="function migrated to litellm/proxy/hooks/managed_files.py")
def test_create_file_for_each_model(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that create_file_for_each_model creates files for each target model and returns a unified file ID
    """
    import asyncio

    from litellm import CreateFileRequest
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.openai_files_endpoints.files_endpoints import (
        create_file_for_each_model,
    )
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.llms.openai import OpenAIFileObject, OpenAIFilesPurpose

    # Setup proxy logging
    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    # Mock user API key dict
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="test-team",
        team_alias="test-team-alias",
        parent_otel_span=None,
    )

    # Create test file request
    test_file_content = b"test file content"
    test_file = ("test.txt", test_file_content, "text/plain")
    _create_file_request = CreateFileRequest(file=test_file, purpose="user_data")

    # Mock the router's acreate_file method
    mock_file_response = OpenAIFileObject(
        id="test-file-id",
        object="file",
        bytes=123,
        created_at=1234567890,
        filename="test.txt",
        purpose="user_data",
        status="uploaded",
    )
    mock_file_response._hidden_params = {"model_id": "test-model-id"}
    mocker.patch.object(llm_router, "acreate_file", return_value=mock_file_response)

    # Call the function
    target_model_names_list = ["azure-gpt-3-5-turbo", "gpt-3.5-turbo"]
    response = asyncio.run(
        create_file_for_each_model(
            llm_router=llm_router,
            _create_file_request=_create_file_request,
            target_model_names_list=target_model_names_list,
            purpose="user_data",
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
    )

    # Verify the response
    assert isinstance(response, OpenAIFileObject)
    assert response.id is not None
    assert response.purpose == "user_data"
    assert response.filename == "test.txt"

    # Verify acreate_file was called for each model
    assert llm_router.acreate_file.call_count == len(target_model_names_list)

    # Get all calls made to acreate_file
    calls = llm_router.acreate_file.call_args_list

    # Verify Azure call
    azure_call_found = False
    for call in calls:
        kwargs = call.kwargs
        if (
            kwargs.get("model") == "azure-gpt-3-5-turbo"
            and kwargs.get("file") == test_file
            and kwargs.get("purpose") == "user_data"
        ):
            azure_call_found = True
            break
    assert azure_call_found, "Azure call not found with expected parameters"

    # Verify OpenAI call
    openai_call_found = False
    for call in calls:
        kwargs = call.kwargs
        if (
            kwargs.get("model") == "gpt-3.5-turbo"
            and kwargs.get("file") == test_file
            and kwargs.get("purpose") == "user_data"
        ):
            openai_call_found = True
            break
    assert openai_call_found, "OpenAI call not found with expected parameters"


def test_create_file_with_expires_after(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that expires_after is properly parsed and passed through when creating a file
    """
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.types.llms.openai import OpenAIFileObject

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Verify expires_after is in the request
            if isinstance(create_file_request, dict):
                expires_after = create_file_request.get("expires_after")
            else:
                expires_after = getattr(create_file_request, "expires_after", None)

            # Verify expires_after was passed correctly
            assert expires_after is not None, "expires_after should be in the request"
            assert expires_after["anchor"] == "created_at"
            assert expires_after["seconds"] == 2592000

            # Return a dummy response
            return OpenAIFileObject(
                id="file-abc123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="mydata.jsonl",
                purpose="fine-tune",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    # Create test file content
    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("mydata.jsonl", test_file_content, "application/json")

    # Test with expires_after
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "target_model_names": "gpt-3.5-turbo",
            "expires_after[anchor]": "created_at",
            "expires_after[seconds]": "2592000",  # 30 days
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["id"] == "file-abc123"
    assert result["purpose"] == "fine-tune"


def test_create_file_with_expires_after_missing_anchor(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that an error is returned when expires_after[anchor] is missing
    """
    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("mydata.jsonl", test_file_content, "application/json")

    # Test with only expires_after[seconds], missing anchor
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "expires_after[seconds]": "2592000",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 400
    error_detail = response.json()
    assert (
        "expires_after" in error_detail["error"]["message"].lower()
        or "both" in error_detail["error"]["message"].lower()
    )


def test_create_file_with_expires_after_missing_seconds(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that an error is returned when expires_after[seconds] is missing
    """
    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("mydata.jsonl", test_file_content, "application/json")

    # Test with only expires_after[anchor], missing seconds
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "expires_after[anchor]": "created_at",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 400
    error_detail = response.json()
    assert (
        "expires_after" in error_detail["error"]["message"].lower()
        or "both" in error_detail["error"]["message"].lower()
    )


def test_create_file_with_expires_after_valid_values(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that expires_after works with valid anchor and seconds values
    """
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.types.llms.openai import OpenAIFileObject

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Verify expires_after is in the request
            if isinstance(create_file_request, dict):
                expires_after = create_file_request.get("expires_after")
            else:
                expires_after = getattr(create_file_request, "expires_after", None)

            # Verify expires_after was passed correctly
            assert expires_after is not None, "expires_after should be in the request"
            assert expires_after["anchor"] == "created_at"
            assert expires_after["seconds"] == 3600

            return OpenAIFileObject(
                id="file-abc123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="mydata.jsonl",
                purpose="fine-tune",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("mydata.jsonl", test_file_content, "application/json")

    # Test with valid expires_after values
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "target_model_names": "gpt-3.5-turbo",
            "expires_after[anchor]": "created_at",
            "expires_after[seconds]": "3600",  # Minimum valid value (1 hour)
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["id"] == "file-abc123"
    assert result["purpose"] == "fine-tune"


def test_create_file_without_expires_after(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that file creation works normally without expires_after
    """
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.types.llms.openai import OpenAIFileObject

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Verify expires_after is None when not provided
            if isinstance(create_file_request, dict):
                expires_after = create_file_request.get("expires_after")
            else:
                expires_after = getattr(create_file_request, "expires_after", None)

            # expires_after should be None when not provided
            assert (
                expires_after is None
            ), "expires_after should be None when not provided"

            return OpenAIFileObject(
                id="file-abc123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="mydata.jsonl",
                purpose="fine-tune",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("mydata.jsonl", test_file_content, "application/json")

    # Test without expires_after
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "target_model_names": "gpt-3.5-turbo",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["id"] == "file-abc123"
    assert result["purpose"] == "fine-tune"


def test_managed_files_with_loadbalancing(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that managed files work with loadbalancing when both target_model_names
    and enable_loadbalancing_on_batch_endpoints are enabled.

    This ensures that the priority order is correct:
    - managed files should take precedence over deprecated loadbalancing
    - managed files internally use llm_router.acreate_file() which provides loadbalancing
    """
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.types.llms.openai import OpenAIFileObject

    # Enable loadbalancing on batch endpoints
    monkeypatch.setattr("litellm.enable_loadbalancing_on_batch_endpoints", True)

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    # Track calls to verify loadbalancing through router
    router_acreate_file_calls = []

    class ManagedFilesWithLoadbalancing(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Verify we receive the target model names
            assert (
                len(target_model_names_list) > 0
            ), "Should have target_model_names_list"

            # Simulate what managed files does - call llm_router.acreate_file for each model
            # This is where loadbalancing happens internally
            for model in target_model_names_list:
                router_acreate_file_calls.append({"model": model, "via_router": True})

            # Return a managed file ID (base64 encoded)
            return OpenAIFileObject(
                id="litellm_managed_file_abc123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="batch_data.jsonl",
                purpose="batch",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = (
        ManagedFilesWithLoadbalancing()
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)

    # Override auth to avoid dependence on shared proxy state in parallel CI
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN
    )

    try:
        # Create batch file content
        test_file_content = b'{"custom_id": "request-1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "Hello"}]}}'
        test_file = ("batch_data.jsonl", test_file_content, "application/jsonl")

        # Make request with both target_model_names AND enable_loadbalancing_on_batch_endpoints
        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "batch",
                "target_model_names": "azure-gpt-3-5-turbo,gpt-3.5-turbo",  # Multiple models
            },
            headers={"Authorization": "Bearer test-key"},
        )

        # Verify success
        assert response.status_code == 200, response.text
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
    result = response.json()
    assert result["id"] == "litellm_managed_file_abc123"
    assert result["purpose"] == "batch"

    # Verify that managed files was called (via router for loadbalancing)
    # This proves that managed files took precedence over deprecated loadbalancing
    assert (
        len(router_acreate_file_calls) == 2
    ), "Should have called router for both models"
    assert router_acreate_file_calls[0]["model"] == "azure-gpt-3-5-turbo"
    assert router_acreate_file_calls[1]["model"] == "gpt-3.5-turbo"
    assert all(
        call["via_router"] for call in router_acreate_file_calls
    ), "All calls should go through router"


def test_create_file_with_nested_litellm_metadata(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that nested litellm_metadata is correctly parsed from form data in bracket notation.

    Regression test for: litellm_metadata[spend_logs_metadata][owner] format should be
    correctly parsed into nested dictionary structure.
    """
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.types.llms.openai import OpenAIFileObject

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    captured_litellm_metadata = {}

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            # Capture litellm_metadata for verification
            if isinstance(create_file_request, dict):
                captured_litellm_metadata.update(
                    create_file_request.get("litellm_metadata", {})
                )
            else:
                captured_litellm_metadata.update(
                    getattr(create_file_request, "litellm_metadata", {})
                )

            return OpenAIFileObject(
                id="file-test-123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="test.jsonl",
                purpose="fine-tune",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    test_file_content = b'{"prompt": "Hello", "completion": "Hi"}'
    test_file = ("test.jsonl", test_file_content, "application/jsonl")

    # Test with nested litellm_metadata in bracket notation
    response = client.post(
        "/v1/files",
        files={"file": test_file},
        data={
            "purpose": "fine-tune",
            "target_model_names": "gpt-3.5-turbo",
            "litellm_metadata[spend_logs_metadata][owner]": "john_doe",
            "litellm_metadata[spend_logs_metadata][team]": "engineering",
            "litellm_metadata[environment]": "prod",
        },
        headers={"Authorization": "Bearer test-key"},
    )

    # Verify success
    assert response.status_code == 200
    result = response.json()
    assert result["id"] == "file-test-123"

    # Verify nested metadata was correctly parsed.
    # Note: caller-supplied `tags` is stripped by default; test removed
    # to keep the parsing test focused on parser correctness.
    assert "spend_logs_metadata" in captured_litellm_metadata
    assert captured_litellm_metadata["spend_logs_metadata"]["owner"] == "john_doe"
    assert captured_litellm_metadata["spend_logs_metadata"]["team"] == "engineering"
    assert captured_litellm_metadata["environment"] == "prod"


def test_create_file_with_deep_nested_litellm_metadata(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Test that deeply nested litellm_metadata is correctly parsed from form data.

    Regression test for: litellm_metadata[a][b][c] format should be correctly parsed.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles
    from litellm.types.llms.openai import OpenAIFileObject

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    proxy_logging_obj._add_proxy_hooks(llm_router)

    captured_litellm_metadata = {}

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            if isinstance(create_file_request, dict):
                captured_litellm_metadata.update(
                    create_file_request.get("litellm_metadata", {})
                )
            else:
                captured_litellm_metadata.update(
                    getattr(create_file_request, "litellm_metadata", {})
                )

            return OpenAIFileObject(
                id="file-test-456",
                object="file",
                bytes=50,
                created_at=1234567890,
                filename="nested.jsonl",
                purpose="batch",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError("Not implemented for test")

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError("Not implemented for test")

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        test_file_content = b'{"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-3.5-turbo"}}'
        test_file = ("nested.jsonl", test_file_content, "application/jsonl")

        # Test with deeply nested metadata
        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data={
                "purpose": "batch",
                "target_model_names": "gpt-3.5-turbo",
                "litellm_metadata[config][database][host]": "localhost",
                "litellm_metadata[config][database][port]": "5432",
                "litellm_metadata[config][cache][enabled]": "true",
            },
            headers={"Authorization": "Bearer test-key"},
        )

        # Verify success
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["id"] == "file-test-456"

        # Verify deeply nested metadata was correctly parsed
        assert "config" in captured_litellm_metadata
        assert "database" in captured_litellm_metadata["config"]
        assert captured_litellm_metadata["config"]["database"]["host"] == "localhost"
        assert captured_litellm_metadata["config"]["database"]["port"] == "5432"
        assert "cache" in captured_litellm_metadata["config"]
        assert captured_litellm_metadata["config"]["cache"]["enabled"] == "true"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


# ---------------------------------------------------------------------------
# Team-level enforced_file_expires_after tests
# ---------------------------------------------------------------------------


def _make_capturing_managed_files():
    """Create a DummyManagedFiles that captures the expires_after from the request."""
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints

    captured = {}

    class CapturingManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            if isinstance(create_file_request, dict):
                captured["expires_after"] = create_file_request.get("expires_after")
            else:
                captured["expires_after"] = getattr(
                    create_file_request, "expires_after", None
                )
            return OpenAIFileObject(
                id="file-abc123",
                object="file",
                bytes=100,
                created_at=1234567890,
                filename="mydata.jsonl",
                purpose="batch",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

    return CapturingManagedFiles(), captured


def _post_file_with_team_metadata(
    monkeypatch,
    llm_router: Router,
    team_metadata: dict,
    form_data: dict,
):
    """POST /v1/files with given team_metadata, return captured expires_after."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    dummy, captured = _make_capturing_managed_files()
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = dummy
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    user_key = UserAPIKeyAuth(api_key="test-key", team_metadata=team_metadata)
    app.dependency_overrides[user_api_key_auth] = lambda: user_key

    test_file = ("mydata.jsonl", VALID_BATCH_LINE, "application/jsonl")
    try:
        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data=form_data,
            headers={"Authorization": "Bearer test-key"},
        )
        assert response.status_code == 200
    finally:
        app.dependency_overrides.clear()

    return captured["expires_after"]


def test_file_team_override_overrides_caller(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Team enforced_file_expires_after wins over caller-provided value."""
    expires_after = _post_file_with_team_metadata(
        monkeypatch,
        llm_router,
        team_metadata={
            "enforced_file_expires_after": {
                "anchor": "created_at",
                "seconds": 3600,
            }
        },
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
            "expires_after[anchor]": "created_at",
            "expires_after[seconds]": "86400",
        },
    )
    assert expires_after["anchor"] == "created_at"
    assert expires_after["seconds"] == 3600


def test_file_no_team_setting_preserves_caller(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """No team setting = caller-provided expires_after passes through."""
    expires_after = _post_file_with_team_metadata(
        monkeypatch,
        llm_router,
        team_metadata={},
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
            "expires_after[anchor]": "created_at",
            "expires_after[seconds]": "86400",
        },
    )
    assert expires_after["anchor"] == "created_at"
    assert expires_after["seconds"] == 86400


def test_file_team_injects_when_caller_sends_nothing(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Team enforcement applies even when caller sends no expiry."""
    expires_after = _post_file_with_team_metadata(
        monkeypatch,
        llm_router,
        team_metadata={
            "enforced_file_expires_after": {
                "anchor": "created_at",
                "seconds": 3600,
            }
        },
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
        },
    )
    assert expires_after["anchor"] == "created_at"
    assert expires_after["seconds"] == 3600


# ---------------------------------------------------------------------------
# Team-level enforced_file_expires_after validation error tests
# ---------------------------------------------------------------------------


def _post_file_raw(
    monkeypatch, llm_router: Router, team_metadata: dict, form_data: dict
):
    """POST /v1/files and return the raw response (no status assertion)."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    proxy_logging_obj = ProxyLogging(
        user_api_key_cache=DualCache(default_in_memory_ttl=1)
    )
    dummy, _ = _make_capturing_managed_files()
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = dummy
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj
    )

    user_key = UserAPIKeyAuth(api_key="test-key", team_metadata=team_metadata)
    app.dependency_overrides[user_api_key_auth] = lambda: user_key

    test_file = ("mydata.jsonl", VALID_BATCH_LINE, "application/jsonl")
    try:
        response = client.post(
            "/v1/files",
            files={"file": test_file},
            data=form_data,
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.clear()

    return response


def test_file_missing_anchor_key_returns_500(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Missing 'anchor' key in team metadata returns 500."""
    response = _post_file_raw(
        monkeypatch,
        llm_router,
        team_metadata={
            "enforced_file_expires_after": {"seconds": 3600},
        },
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
        },
    )
    assert response.status_code == 500
    assert "malformed" in response.json()["error"]["message"]


def test_file_missing_seconds_key_returns_500(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Missing 'seconds' key in team metadata returns 500."""
    response = _post_file_raw(
        monkeypatch,
        llm_router,
        team_metadata={
            "enforced_file_expires_after": {"anchor": "created_at"},
        },
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
        },
    )
    assert response.status_code == 500
    assert "malformed" in response.json()["error"]["message"]


def test_file_invalid_anchor_returns_500(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Invalid anchor value in team metadata returns 500."""
    response = _post_file_raw(
        monkeypatch,
        llm_router,
        team_metadata={
            "enforced_file_expires_after": {
                "anchor": "updated_at",
                "seconds": 3600,
            },
        },
        form_data={
            "purpose": "batch",
            "target_model_names": "gpt-3.5-turbo",
        },
    )
    assert response.status_code == 500
    assert "created_at" in response.json()["error"]["message"]


def test_get_file_content_streams_openai_direct_path(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs = {}

    async def _mock_afile_content(**kwargs):
        captured_kwargs.update(kwargs)

        async def _stream():
            yield b"hello "
            yield b"world"

        return FileContentStreamingResult(
            stream_iterator=_stream(),
            headers={"content-length": "11"},
        )

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(return_value=(False, None, None, None)),
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files/file-abc123/content",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == b"hello world"
    assert response.headers["content-type"].startswith("application/octet-stream")
    assert response.headers["content-length"] == "11"
    assert captured_kwargs["custom_llm_provider"] == "openai"
    assert captured_kwargs["file_id"] == "file-abc123"
    assert captured_kwargs["stream"] is True
    proxy_logging_obj.update_request_status.assert_awaited_once()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


@respx.mock
def test_get_file_content_forwards_upstream_download_headers(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    body: Final = b'{"prompt": "Hello", "completion": "Hi"}'
    upstream_filename: Final = "mydata.jsonl"
    upstream_request_id: Final = "req_upstream_123"
    upstream_route: Final = respx.get("https://api.openai.com/v1/files/file-abc123/content").mock(
        return_value=httpx.Response(
            status_code=200,
            content=body,
            headers={
                "content-type": "application/octet-stream",
                "content-length": str(len(body)),
                "content-disposition": f'attachment; filename="{upstream_filename}"',
                "x-request-id": upstream_request_id,
            },
        )
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )
    try:
        response: Final = client.get(
            "/v1/files/file-abc123/content",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert upstream_route.call_count == 1
    assert response.content == body
    assert response.headers["content-type"].startswith("application/octet-stream")
    assert int(response.headers["content-length"]) == len(response.content)
    assert upstream_filename in response.headers["content-disposition"]
    assert response.headers["x-request-id"] == upstream_request_id


def test_get_file_content_routed_provider_skips_streaming_when_resolved_provider_is_not_supported(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs = {}

    async def _mock_afile_content(**kwargs):
        captured_kwargs.update(kwargs)
        return HttpxBinaryResponseContent(
            response=httpx.Response(
                status_code=200,
                content=b"azure-bytes",
                headers={
                    "content-type": "application/octet-stream",
                    "content-length": "11",
                },
            )
        )

    mock_streaming_response = mocker.AsyncMock()

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)
    monkeypatch.setattr(
        FileContentStreamingHandler,
        "get_streaming_file_content_response",
        mock_streaming_response,
    )
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(
            return_value=(
                True,
                "azure-gpt-3-5-turbo",
                "file-original-123",
                {
                    "custom_llm_provider": "azure",
                    "api_key": "azure-key",
                    "api_base": "https://azure.example.com",
                },
            )
        ),
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files/file-abc123/content",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == b"azure-bytes"
    assert captured_kwargs["custom_llm_provider"] == "azure"
    assert captured_kwargs["file_id"] == "file-original-123"
    assert captured_kwargs["api_key"] == "azure-key"
    assert captured_kwargs["api_base"] == "https://azure.example.com"
    assert "stream" not in captured_kwargs
    mock_streaming_response.assert_not_awaited()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_get_file_content_non_openai_provider_skips_streaming_handler(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs = {}

    async def _mock_afile_content(**kwargs):
        captured_kwargs.update(kwargs)
        return HttpxBinaryResponseContent(
            response=httpx.Response(
                status_code=200,
                content=b"azure-bytes",
                headers={
                    "content-type": "application/octet-stream",
                    "content-length": "11",
                },
            )
        )

    mock_streaming_response = mocker.AsyncMock()

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)
    monkeypatch.setattr(
        FileContentStreamingHandler,
        "get_streaming_file_content_response",
        mock_streaming_response,
    )
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(return_value=(False, None, None, None)),
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files/file-abc123/content",
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "azure",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == b"azure-bytes"
    assert captured_kwargs["custom_llm_provider"] == "azure"
    assert "stream" not in captured_kwargs
    mock_streaming_response.assert_not_awaited()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_require_managed_files_rejects_missing_target_model_names(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    mock_acreate_file = mocker.patch("litellm.acreate_file", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("test.txt", b"abc", "text/plain")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 400, response.text
    error_message = response.json()["error"]["message"]
    assert error_message.startswith("target_model_names is required")
    assert not error_message.startswith("{")
    mock_acreate_file.assert_not_called()


def test_require_managed_files_allows_managed_file_upload(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            return OpenAIFileObject(
                id="litellm_managed_file_abc123",
                object="file",
                bytes=3,
                created_at=1234567890,
                filename="test.txt",
                purpose="user_data",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()

    mock_acreate_file = mocker.patch("litellm.acreate_file", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("test.txt", b"abc", "text/plain")},
            data={
                "purpose": "user_data",
                "target_model_names": "gpt-3.5-turbo",
            },
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 200, response.text
    assert response.json()["id"] == "litellm_managed_file_abc123"
    mock_acreate_file.assert_not_called()


def test_require_managed_files_rejects_model_param_bypass(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    Supplying model alongside target_model_names must not bypass managed files:
    route_create_file would otherwise take the model branch and call
    litellm.acreate_file directly instead of the managed-files hook.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    mock_acreate_file = mocker.patch("litellm.acreate_file", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("test.txt", b"abc", "text/plain")},
            data={
                "purpose": "user_data",
                "target_model_names": "gpt-3.5-turbo",
                "model": "gpt-3.5-turbo",
            },
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 400, response.text
    error_message = response.json()["error"]["message"]
    assert error_message.startswith("model is not allowed")
    mock_acreate_file.assert_not_called()


def test_require_managed_files_accepts_target_model_names_bracket_form(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    OpenAI SDK sends list extra_body as target_model_names[] in multipart form.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            assert target_model_names_list == ["gpt-3.5-turbo"]
            return OpenAIFileObject(
                id="litellm_managed_file_bracket",
                object="file",
                bytes=3,
                created_at=1234567890,
                filename="test.txt",
                purpose="user_data",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("test.txt", b"abc", "text/plain")},
            data={
                "purpose": "user_data",
                "target_model_names[]": "gpt-3.5-turbo",
            },
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 200, response.text
    assert response.json()["id"] == "litellm_managed_file_bracket"


def test_require_managed_files_accepts_repeated_target_model_names_bracket_form(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """
    The OpenAI SDK serialises a list extra_body as repeated target_model_names[]
    fields. dict(form_data) keeps only the last one, so every value must survive.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)

    received_target_model_names: List[str] = []

    class DummyManagedFiles(BaseFileEndpoints):
        async def acreate_file(
            self,
            llm_router,
            create_file_request,
            target_model_names_list,
            litellm_parent_otel_span,
            user_api_key_dict,
        ):
            received_target_model_names.extend(target_model_names_list)
            return OpenAIFileObject(
                id="litellm_managed_file_repeated",
                object="file",
                bytes=3,
                created_at=1234567890,
                filename="test.txt",
                purpose="user_data",
                status="uploaded",
            )

        async def afile_retrieve(self, file_id, litellm_parent_otel_span, llm_router):
            raise NotImplementedError

        async def afile_list(
            self,
            purpose,
            litellm_parent_otel_span,
            user_api_key_dict,
            limit=None,
            after=None,
            **data,
        ):
            raise NotImplementedError

        async def afile_delete(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

        async def afile_content(
            self, file_id, litellm_parent_otel_span, llm_router, **data
        ):
            raise NotImplementedError

    proxy_logging_obj.proxy_hook_mapping["managed_files"] = DummyManagedFiles()

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("test.txt", b"abc", "text/plain")},
            data={
                "purpose": "user_data",
                "target_model_names[]": ["azure-gpt-3-5-turbo", "gpt-3.5-turbo"],
            },
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 200, response.text
    assert response.json()["id"] == "litellm_managed_file_repeated"
    assert received_target_model_names == ["azure-gpt-3-5-turbo", "gpt-3.5-turbo"]


def test_list_files_resolves_wildcard_deployment_credentials(
    mocker: MockerFixture, monkeypatch
):
    """
    GET /v1/files?target_model_names=<model> must resolve the upstream api_key
    from the matching (wildcard) deployment. Regression for the path routing
    through llm_router.afile_list(model=...), which reached OpenAI without an
    api_key and failed with "api_key client option must be set".
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    wildcard_router = Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "wildcard-openai-key",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, wildcard_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", wildcard_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files?target_model_names=gpt-4o",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("api_key") == "wildcard-openai-key"
    assert captured_kwargs.get("custom_llm_provider") == "openai"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_list_files_by_model_returns_an_openai_page_for_a_provider_listing(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.types.llms.openai import FileListPage

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    listed_files = [
        OpenAIFileObject(
            id=f"file-{index}",
            bytes=index,
            created_at=index,
            filename=f"{index}.jsonl",
            object="file",
            purpose="batch",
            status="uploaded",
        )
        for index in (1, 2)
    ]

    async def _mock_afile_list(**kwargs):
        return list(listed_files)

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files?target_model_names=gpt-3.5-turbo",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "list"
    assert [listed["id"] for listed in body["data"]] == ["file-1", "file-2"]
    assert (body["first_id"], body["last_id"], body["has_more"]) == ("file-1", "file-2", False)
    hook_response = proxy_logging_obj.post_call_success_hook.call_args.kwargs["response"]
    assert isinstance(hook_response, FileListPage)
    assert [listed.id for listed in hook_response.data] == ["file-1", "file-2"]


def test_list_files_model_routing_does_not_forward_custom_llm_provider_twice(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(
            return_value=(
                True,
                "azure-gpt-4o",
                None,
                {
                    "custom_llm_provider": "azure",
                    "api_key": "azure-key",
                },
            )
        ),
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs["custom_llm_provider"] == "azure"
    assert captured_kwargs["api_key"] == "azure-key"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_list_files_without_target_model_names_uses_team_openai_deployment(
    mocker: MockerFixture, monkeypatch
):
    """
    Plain GET /v1/files (no target_model_names) must resolve the upstream openai
    api_key from the team's openai deployment instead of falling through to a
    keyless OpenAI client. Regression for "api_key client option must be set".
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    wildcard_router = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "team-openai-key",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, wildcard_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", wildcard_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="test-team",
        team_models=["openai/*"],
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("api_key") == "team-openai-key"
    assert captured_kwargs.get("custom_llm_provider") == "openai"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_unscoped_list_files_uses_managed_file_store(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    managed_file = OpenAIFileObject(
        id="unified-file-id",
        object="file",
        bytes=100,
        created_at=1700000000,
        filename="output.jsonl",
        purpose="batch_output",
        status="processed",
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    managed_files = mocker.MagicMock(spec=BaseFileEndpoints)
    managed_files.afile_list = mocker.AsyncMock(
        return_value={
            "object": "list",
            "data": [managed_file],
            "first_id": managed_file.id,
            "last_id": managed_file.id,
            "has_more": False,
        }
    )
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    provider_list = mocker.patch.object(litellm, "afile_list", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["id"] == "unified-file-id"
    managed_files.afile_list.assert_awaited_once()
    assert managed_files.afile_list.await_args.kwargs["user_api_key_dict"].user_id == "test-user"
    assert managed_files.afile_list.await_args.kwargs["limit"] is None
    assert managed_files.afile_list.await_args.kwargs["after"] is None
    provider_list.assert_not_awaited()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_unscoped_list_files_forwards_limit_and_after_to_the_managed_file_store(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    second_page_file = OpenAIFileObject(
        id="unified-file-id-2",
        object="file",
        bytes=100,
        created_at=1700000000,
        filename="output.jsonl",
        purpose="batch",
        status="processed",
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    managed_files = mocker.MagicMock(spec=BaseFileEndpoints)
    managed_files.afile_list = mocker.AsyncMock(
        return_value={
            "object": "list",
            "data": [second_page_file],
            "first_id": second_page_file.id,
            "last_id": second_page_file.id,
            "has_more": True,
        }
    )
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    provider_list = mocker.patch.object(litellm, "afile_list", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files?limit=2&after=unified-file-id-1&purpose=batch",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["id"] == "unified-file-id-2"
    assert response.json()["has_more"] is True
    call_kwargs = managed_files.afile_list.await_args.kwargs
    assert call_kwargs["limit"] == 2
    assert call_kwargs["after"] == "unified-file-id-1"
    assert call_kwargs["purpose"] == "batch"
    provider_list.assert_not_awaited()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router: Router, afile_list):
    """Wire GET /v1/files to the managed file store, with afile_list as the store."""
    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    managed_files = mocker.MagicMock(spec=BaseFileEndpoints)
    managed_files.afile_list = mocker.AsyncMock(side_effect=afile_list)
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    mocker.patch.object(litellm, "afile_list", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )
    return managed_files


def _get_list_files(path: str):
    try:
        return client.get(path, headers={"Authorization": "Bearer test-key"})
    finally:
        import litellm.proxy.proxy_server as ps

        app.dependency_overrides.pop(ps.user_api_key_auth, None)


def _get_unscoped_list_files(query: str):
    return _get_list_files(f"/v1/files{query}")


_EMPTY_FILE_LIST_PAGE: Final = {
    "object": "list",
    "data": [],
    "first_id": None,
    "last_id": None,
    "has_more": False,
}


async def _validating_afile_list(**kwargs):
    """Stand in for the managed file store, applying the real request validation."""
    from litellm.proxy.openai_files_endpoints.common_utils import (
        validate_file_list_limit,
        validate_file_list_purpose,
    )

    validate_file_list_limit(kwargs.get("limit"))
    validate_file_list_purpose(kwargs.get("purpose"))
    return FileListPage(**_EMPTY_FILE_LIST_PAGE)


async def _permissive_afile_list(**kwargs):
    """Stand in for a file store that validates nothing, so only the route can reject."""
    return FileListPage(**_EMPTY_FILE_LIST_PAGE)


@pytest.mark.parametrize(
    "limit, bound, expected_range",
    [
        (0, "below minimum", ">= 1"),
        (-1, "below minimum", ">= 1"),
        (10001, "above maximum", "<= 10000"),
    ],
)
def test_unscoped_list_files_returns_400_for_a_limit_outside_the_openai_range(
    mocker: MockerFixture, monkeypatch, llm_router: Router, limit, bound, expected_range
):
    """An out-of-range limit is the caller's mistake, so it must not read as a 500 the SDK retries."""
    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _validating_afile_list)

    response = _get_unscoped_list_files(f"?limit={limit}")

    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": {
            "message": (
                f"Invalid 'limit': integer {bound} value. "
                f"Expected a value {expected_range}, but got {limit} instead."
            ),
            "type": "invalid_request_error",
            "param": "limit",
            "code": "400",
        }
    }


@pytest.mark.parametrize("limit", [1, 10000])
def test_unscoped_list_files_accepts_the_ends_of_the_openai_limit_range(
    mocker: MockerFixture, monkeypatch, llm_router: Router, limit
):
    managed_files = _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _validating_afile_list)

    response = _get_unscoped_list_files(f"?limit={limit}")

    assert response.status_code == 200, response.text
    assert response.json()["data"] == []
    assert managed_files.afile_list.await_args.kwargs["limit"] == limit


@pytest.mark.parametrize(
    "path",
    [
        "/v1/files?limit=0",
        "/v1/files?limit=0&target_model_names=gpt-3.5-turbo",
        "/openai/v1/files?limit=0",
    ],
    ids=["managed-file-store", "target-model-names", "provider-route"],
)
def test_list_files_validates_the_limit_on_every_branch(
    mocker: MockerFixture, monkeypatch, llm_router: Router, path
):
    """The limit is a route-level contract, so the scoped and provider branches reject it too."""
    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _permissive_afile_list)

    response = _get_list_files(path)

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "limit"
    assert response.json()["error"]["message"] == (
        "Invalid 'limit': integer below minimum value. Expected a value >= 1, but got 0 instead."
    )


def test_unscoped_list_files_returns_400_for_an_unknown_after_cursor(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    from litellm.proxy._types import ProxyException

    async def _unknown_cursor(**kwargs):
        raise ProxyException(
            message=f"Invalid 'after' cursor: no file found with id '{kwargs['after']}'.",
            type="invalid_request_error",
            param="after",
            code=400,
            openai_code="invalid_value",
        )

    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _unknown_cursor)

    response = _get_unscoped_list_files("?after=file-does-not-exist-xyz")

    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": {
            "message": "Invalid 'after' cursor: no file found with id 'file-does-not-exist-xyz'.",
            "type": "invalid_request_error",
            "param": "after",
            "code": "400",
        }
    }


def _managed_file(file_id: str) -> OpenAIFileObject:
    return OpenAIFileObject(
        id=file_id,
        bytes=17,
        created_at=1700000000,
        filename="batch_input.jsonl",
        object="file",
        purpose="batch",
        status="uploaded",
    )


def test_unscoped_list_files_hands_post_call_hooks_a_page_object(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Logging callbacks read ``response.data`` off a listing, so the managed
    branch has to hand them the same page shape the provider branch does. A bare
    mapping turns every registered callback into a 500 on this route."""
    import litellm.proxy.proxy_server as ps

    seen_by_callback: list[list[str]] = []

    async def _reads_response_data(data, user_api_key_dict, response):
        seen_by_callback.append([file.id for file in response.data])
        return None

    async def _one_managed_file(**kwargs):
        return FileListPage(
            data=[_managed_file("unified-file-id")],
            first_id="unified-file-id",
            last_id="unified-file-id",
        )

    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _one_managed_file)
    ps.proxy_logging_obj.post_call_success_hook = _reads_response_data

    response = _get_unscoped_list_files("")

    assert response.status_code == 200, response.text
    assert seen_by_callback == [["unified-file-id"]]
    body = response.json()
    assert list(body) == ["object", "data", "first_id", "last_id", "has_more"]
    assert body["object"] == "list"
    assert [file["id"] for file in body["data"]] == ["unified-file-id"]
    assert body["has_more"] is False


@pytest.mark.parametrize("purpose", ["nonexistent_purpose", "EVALS", "batch "])
def test_unscoped_list_files_returns_400_for_a_purpose_the_api_never_accepts(
    mocker: MockerFixture, monkeypatch, llm_router: Router, purpose
):
    """An unknown purpose matches nothing, so reporting an empty page would dress
    a bad request up as a successful one. The provider-backed branches reject the
    same values, and so does the upload route."""
    from urllib.parse import quote

    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _validating_afile_list)

    response = _get_list_files(f"/v1/files?purpose={quote(purpose)}")

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "purpose"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["message"].startswith(f"Invalid purpose: {purpose}. Must be one of: ")


@pytest.mark.parametrize("purpose", ["batch", "assistants", "fine-tune"])
def test_unscoped_list_files_accepts_every_documented_purpose(
    mocker: MockerFixture, monkeypatch, llm_router: Router, purpose
):
    managed_files = _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _validating_afile_list)

    response = _get_list_files(f"/v1/files?purpose={purpose}")

    assert response.status_code == 200, response.text
    assert managed_files.afile_list.await_args.kwargs["purpose"] == purpose


def test_list_files_reports_a_bad_target_model_names_as_a_400(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """The exception tail answers with the OpenAI error object a client can branch on:
    the type its 400 status stands for, and a JSON null param rather than the literal
    string "None" no OpenAI SDK has a case for."""
    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _permissive_afile_list)

    response = _get_list_files("/v1/files?target_model_names=gpt-3.5-turbo,gpt-4o")

    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": {
            "message": "target_model_names on list files must be a list of one model name. Example: ['gpt-4o']",
            "type": "invalid_request_error",
            "param": None,
            "code": "400",
        }
    }


def test_list_files_reports_an_unexpected_file_store_error_as_a_500(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    async def _blows_up(**kwargs):
        raise RuntimeError("managed file table is unreachable")

    _setup_unscoped_list_files_route(mocker, monkeypatch, llm_router, _blows_up)

    response = _get_unscoped_list_files("")

    assert response.status_code == 500, response.text
    assert response.json()["error"]["message"] == "managed file table is unreachable"


def test_list_files_restricted_team_does_not_leak_global_openai_credentials(
    mocker: MockerFixture, monkeypatch
):
    """
    A team whose allowlist only grants anthropic must NOT resolve a global
    openai deployment's api_key for plain GET /v1/files. Regression for the
    last-resort scan that ignored team access control.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "global-openai-key",
                },
            },
            {
                "model_name": "claude-opus-4-6",
                "litellm_params": {
                    "model": "anthropic/claude-opus-4-6",
                    "api_key": "anthropic-key",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="anthropic-only-team",
        team_models=["claude-opus-4-6"],
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("api_key") != "global-openai-key"


def test_list_files_prefers_team_byok_over_global_openai_deployment(
    mocker: MockerFixture, monkeypatch
):
    """
    When a team has its own BYOK openai deployment (model_info.team_id set), plain
    GET /v1/files must use the team's key, not a shared/global openai deployment.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "global-openai-key",
                },
            },
            {
                "model_name": "team-gpt-4o",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "team-byok-openai-key",
                },
                "model_info": {
                    "id": "team-byok-deployment-id",
                    "team_id": "test-team",
                    "team_public_model_name": "team-gpt-4o",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="test-team",
        team_models=["team-gpt-4o"],
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("api_key") == "team-byok-openai-key"
    assert captured_kwargs.get("custom_llm_provider") == "openai"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_list_files_with_all_proxy_models_team_uses_openai_deployment(
    mocker: MockerFixture, monkeypatch
):
    """
    Teams with all-proxy-models (or empty models) must still resolve openai
    credentials for plain GET /v1/files.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles, SpecialModelNames

    wildcard_router = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "team-openai-key",
                },
            },
            {
                "model_name": "claude-opus-4-6",
                "litellm_params": {
                    "model": "anthropic/claude-opus-4-6",
                    "api_key": "anthropic-key",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, wildcard_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", wildcard_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="test-team",
        team_models=[SpecialModelNames.all_proxy_models.value],
    )

    try:
        response = client.get(
            "/v1/files",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("api_key") == "team-openai-key"
    assert captured_kwargs.get("custom_llm_provider") == "openai"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def _setup_vertex_named_credential_router(monkeypatch) -> Router:
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="vertex-named-cred",
                credential_info={},
                credential_values={
                    "vertex_project": "customer-project",
                    "vertex_location": "us-central1",
                    "vertex_credentials": "/creds/customer-sa.json",
                },
            )
        ],
    )
    return Router(
        model_list=[
            {
                "model_name": "gemini-2.5-pro",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-pro",
                    "litellm_credential_name": "vertex-named-cred",
                },
            }
        ]
    )


def _assert_vertex_named_credentials_attached(captured_kwargs: dict) -> None:
    assert captured_kwargs.get("custom_llm_provider") == "vertex_ai"
    assert captured_kwargs.get("vertex_project") == "customer-project"
    assert captured_kwargs.get("vertex_location") == "us-central1"
    assert captured_kwargs.get("vertex_credentials") == "/creds/customer-sa.json"
    assert captured_kwargs.get("model") is None


def test_create_file_provider_only_resolves_named_vertex_credentials(
    mocker: MockerFixture, monkeypatch
):
    """
    POST /v1/files with only a custom-llm-provider header (no model, no
    target_model_names) must attach the configured named vertex credential to
    the upstream call instead of falling through to google.auth.default(),
    which uploads into the hosting environment's GCP project.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = _setup_vertex_named_credential_router(monkeypatch)
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_acreate_file(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="file-vertex-123",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "acreate_file", _mock_acreate_file)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch"},
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "vertex_ai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    _assert_vertex_named_credentials_attached(captured_kwargs)
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_get_file_provider_only_resolves_named_vertex_credentials(
    mocker: MockerFixture, monkeypatch
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = _setup_vertex_named_credential_router(monkeypatch)
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_retrieve(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="file-abc123",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "afile_retrieve", _mock_afile_retrieve)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files/file-abc123",
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "vertex_ai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("file_id") == "file-abc123"
    _assert_vertex_named_credentials_attached(captured_kwargs)
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_get_file_content_provider_only_resolves_named_vertex_credentials(
    mocker: MockerFixture, monkeypatch
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = _setup_vertex_named_credential_router(monkeypatch)
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_content(**kwargs):
        captured_kwargs.update(kwargs)

        async def _stream():
            yield b"vertex-"
            yield b"bytes"

        return FileContentStreamingResult(
            stream_iterator=_stream(),
            headers={"content-type": "application/octet-stream"},
        )

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files/file-abc123/content",
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "vertex_ai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == b"vertex-bytes"
    assert captured_kwargs.get("file_id") == "file-abc123"
    assert captured_kwargs.get("stream") is True
    _assert_vertex_named_credentials_attached(captured_kwargs)
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_delete_file_provider_only_resolves_named_vertex_credentials(
    mocker: MockerFixture, monkeypatch
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = _setup_vertex_named_credential_router(monkeypatch)
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_delete(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="file-abc123",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "afile_delete", _mock_afile_delete)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.delete(
            "/v1/files/file-abc123",
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "vertex_ai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("file_id") == "file-abc123"
    _assert_vertex_named_credentials_attached(captured_kwargs)
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_create_file_provider_only_skips_other_team_vertex_deployment(
    mocker: MockerFixture, monkeypatch
):
    """
    Regression: with a team-scoped vertex deployment indexed before a global
    one under the same model name, a provider-only upload from a different
    team must use the global deployment's credentials, never the other
    team's.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    router = Router(
        model_list=[
            {
                "model_name": "gemini-2.5-pro",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-pro",
                    "vertex_project": "team-b-project",
                },
                "model_info": {
                    "id": "team-b-vertex",
                    "team_id": "team-b",
                    "team_public_model_name": "gemini-2.5-pro",
                },
            },
            {
                "model_name": "gemini-2.5-pro",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-pro",
                    "vertex_project": "shared-project",
                },
            },
        ]
    )
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_acreate_file(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="file-vertex-456",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "acreate_file", _mock_acreate_file)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="team-a",
        team_models=["gemini-2.5-pro"],
    )

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch"},
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "vertex_ai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("vertex_project") == "shared-project"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def _team_openai_plus_global_anthropic_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "team-gpt",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "team-openai-key",
                },
                "model_info": {
                    "id": "team-a-openai",
                    "team_id": "team-a",
                    "team_public_model_name": "team-gpt",
                },
            },
            {
                "model_name": "claude-opus-4-6",
                "litellm_params": {
                    "model": "anthropic/claude-opus-4-6",
                    "api_key": "anthropic-key",
                },
            },
        ]
    )


def _list_files_captured_kwargs(
    mocker: MockerFixture, monkeypatch, router: Router, key_models: list
) -> dict:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="team-a",
        team_models=["team-gpt", "claude-opus-4-6"],
        models=key_models,
    )

    try:
        response = client.get(
            "/v1/files",
            headers={
                "Authorization": "Bearer test-key",
                "custom-llm-provider": "openai",
            },
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    return captured_kwargs


def test_list_files_key_restricted_to_other_provider_does_not_leak_team_openai_credentials(
    mocker: MockerFixture, monkeypatch
):
    """
    Regression: a key restricted to an anthropic model on a team that also has
    an openai deployment must not attach the team's openai credentials to a
    provider-only openai files call; key-level model restrictions apply to
    credential resolution, not just completions.
    """
    captured_kwargs = _list_files_captured_kwargs(
        mocker, monkeypatch, _team_openai_plus_global_anthropic_router(), ["claude-opus-4-6"]
    )
    assert captured_kwargs.get("api_key") != "team-openai-key"


def test_list_files_key_allowed_openai_model_still_resolves_team_credentials(
    mocker: MockerFixture, monkeypatch
):
    """
    A key whose allowlist includes the team's openai model keeps resolving that
    deployment's credentials for provider-only openai files calls.
    """
    captured_kwargs = _list_files_captured_kwargs(
        mocker, monkeypatch, _team_openai_plus_global_anthropic_router(), ["team-gpt"]
    )
    assert captured_kwargs.get("api_key") == "team-openai-key"


@pytest.mark.parametrize(
    "http_method, url, patched_litellm_call",
    [
        ("get", "/v1/files/file-victim-abc123", "litellm.afile_retrieve"),
        ("get", "/v1/files/file-victim-abc123/content", "litellm.afile_content"),
        ("delete", "/v1/files/file-victim-abc123", "litellm.afile_delete"),
    ],
)
def test_require_managed_files_rejects_raw_provider_file_id(
    mocker: MockerFixture,
    monkeypatch,
    llm_router: Router,
    http_method: str,
    url: str,
    patched_litellm_call: str,
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    mock_call = mocker.patch(patched_litellm_call, new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id="attacker-user"
    )

    try:
        response = getattr(client, http_method)(
            url, headers={"Authorization": "Bearer test-key"}
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        monkeypatch.setattr("litellm.require_managed_files", False)

    assert response.status_code == 400, response.text
    mock_call.assert_not_called()


def test_get_file_content_model_routed_reads_from_the_deployment_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A managed batch output id routes by model, so Bedrock batch output retrieval only
    works when the deployment's s3_bucket_name reaches the SDK. Without it every
    retrieval fails with "S3 bucket_name is required"."""
    import base64

    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.types.utils import SpecialEnums

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    router = Router(
        model_list=[
            {
                "model_name": "anthropic.batch.claude-4.5-haiku",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
                    "aws_access_key_id": "AKIAEXAMPLE",
                    "aws_secret_access_key": "secret",
                    "aws_region_name": "us-east-1",
                    "s3_bucket_name": "configured-batch-bucket",
                },
                "model_info": {"id": "bedrock-batch-deployment-id"},
            }
        ]
    )

    from unittest.mock import MagicMock

    managed_file_row = MagicMock()
    managed_file_row.created_by = "test-user"
    managed_file_row.team_id = None
    managed_file_row.storage_backend = None
    managed_file_row.storage_url = None
    prisma_stub = MagicMock()
    prisma_stub.db.litellm_managedfiletable.find_first = AsyncMock(return_value=managed_file_row)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_stub)
    setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    unified_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/jsonl",
        "unified-output-id",
        "anthropic.batch.claude-4.5-haiku",
        "s3://configured-batch-bucket/litellm-batch-outputs/job/output.jsonl",
        "bedrock-batch-deployment-id",
    )
    encoded_id = base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )
    try:
        with respx.mock(assert_all_called=False) as s3:
            s3_read: Final = s3.get(url__regex=r"https://.*amazonaws\.com/.*").mock(
                return_value=httpx.Response(200, content=b'{"recordId":"req-1"}')
            )
            response = client.get(
                f"/v1/files/{encoded_id}/content",
                headers={"Authorization": "Bearer test-key", "custom-llm-provider": "bedrock"},
            )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.content == b'{"recordId":"req-1"}'
    assert [call.request.url.path for call in s3_read.calls] == [
        "/configured-batch-bucket/litellm-batch-outputs/job/output.jsonl"
    ]


def _unified_managed_file_id() -> str:
    import base64

    from litellm.types.utils import SpecialEnums

    unified_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/json", "victim-unified-id", "gpt-3.5-turbo", "file-victim-abc123", "gpt-3.5-turbo-id"
    )
    return base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")


class _ManagedResourceAccessCheckerStub:
    async def can_user_call_unified_file_id(
        self,
        unified_file_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        return True

    async def can_user_call_unified_object_id(
        self,
        unified_object_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        return True


@pytest.mark.asyncio
async def test_require_managed_files_allows_owned_unified_managed_file_id(monkeypatch):
    from litellm.proxy.openai_files_endpoints.common_utils import (
        validate_managed_id_requirement,
    )

    monkeypatch.setattr("litellm.require_managed_files", True)

    await validate_managed_id_requirement(
        resource_id=_unified_managed_file_id(),
        resource_kind="file",
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="owner-user"),
        managed_files_obj=_ManagedResourceAccessCheckerStub(),
    )


@pytest.mark.asyncio
async def test_managed_file_id_requirement_is_opt_in(monkeypatch):
    from litellm.proxy.openai_files_endpoints.common_utils import (
        validate_managed_id_requirement,
    )

    monkeypatch.setattr("litellm.require_managed_files", False)

    await validate_managed_id_requirement(
        resource_id="file-victim-abc123",
        resource_kind="file",
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        managed_files_obj=None,
    )


def test_raw_provider_file_id_retrieve_allowed_when_managed_files_not_required(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr("litellm.require_managed_files", False)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    mock_retrieve = mocker.patch(
        "litellm.afile_retrieve",
        new=mocker.AsyncMock(
            return_value=OpenAIFileObject(
                id="file-victim-abc123",
                object="file",
                bytes=3,
                created_at=1234567890,
                filename="test.txt",
                purpose="user_data",
                status="uploaded",
            )
        ),
    )

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id="some-user"
    )

    try:
        response = client.get(
            "/v1/files/file-victim-abc123", headers={"Authorization": "Bearer test-key"}
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    mock_retrieve.assert_called_once()


def _setup_batch_upload_endpoint(monkeypatch, llm_router: Router) -> list:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.openai_files_endpoints import files_endpoints as fe

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)

    forwarded_calls: list = []

    async def fake_route_create_file(**kwargs):
        forwarded_calls.append(kwargs)
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )
    return forwarded_calls


def _teardown_batch_upload_endpoint():
    import litellm.proxy.proxy_server as ps

    app.dependency_overrides.pop(ps.user_api_key_auth, None)


def test_create_file_batch_over_max_batch_file_size_mb_rejected_before_forwarding(
    monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "max_batch_file_size_mb", 1)

    oversized = VALID_BATCH_LINE * (2 * 1024 * 1024 // len(VALID_BATCH_LINE) + 1)
    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", oversized, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 413, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert "max_batch_file_size_mb" in error["message"]
    assert "1 MB" in error["message"]
    assert forwarded_calls == []


def test_create_file_batch_under_max_batch_file_size_mb_forwards(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "max_batch_file_size_mb", 1)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1


FIXED_NOW: Final = 20_000 * 86400 + 3600 + 15


def _pin_file_usage_clock(monkeypatch) -> None:
    from functools import partial

    from litellm.proxy.openai_files_endpoints import file_usage_caps
    from litellm.proxy.openai_files_endpoints import files_endpoints as fe

    monkeypatch.setattr(
        fe,
        "enforce_batch_file_upload_limit",
        partial(file_usage_caps.enforce_batch_file_upload_limit, clock=lambda: FIXED_NOW),
    )
    monkeypatch.setattr(
        fe,
        "enforce_file_download_limit",
        partial(file_usage_caps.enforce_file_download_limit, clock=lambda: FIXED_NOW),
    )


def _upload_batch(content: bytes):
    return client.post(
        "/v1/files",
        files={"file": ("batch.jsonl", content, "application/jsonl")},
        data={"purpose": "batch"},
        headers={"Authorization": "Bearer test-key"},
    )


def test_create_file_batch_over_max_batch_file_records_rejected_before_forwarding(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "max_batch_file_records", 2)

    try:
        over = _upload_batch(VALID_BATCH_LINE * 3)
        at_limit = _upload_batch(VALID_BATCH_LINE * 2)
    finally:
        _teardown_batch_upload_endpoint()

    assert over.status_code == 413, over.text
    error = over.json()["error"]
    assert error["param"] == "file"
    assert "max_batch_file_records of 2 set in general_settings" in error["message"]
    assert at_limit.status_code == 200, at_limit.text
    assert len(forwarded_calls) == 1


def test_create_file_batch_uploads_over_daily_limit_get_429_and_only_valid_files_count(
    monkeypatch, llm_router: Router
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    _pin_file_usage_clock(monkeypatch)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="hashed-caller-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        metadata={"max_batch_file_uploads_per_day": 2},
    )

    try:
        invalid = _upload_batch(b"not json\n")
        malformed_expiry = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "expires_after[anchor]": "created_at"},
            headers={"Authorization": "Bearer test-key"},
        )
        allowed = [_upload_batch(VALID_BATCH_LINE) for _ in range(2)]
        rejected = _upload_batch(VALID_BATCH_LINE)
    finally:
        _teardown_batch_upload_endpoint()

    assert invalid.status_code == 400, invalid.text
    assert malformed_expiry.status_code == 400, malformed_expiry.text
    assert [response.status_code for response in allowed] == [200, 200]
    assert rejected.status_code == 429, rejected.text
    assert rejected.headers["retry-after"] == str(86400 - 3615)
    error = rejected.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert "max_batch_file_uploads_per_day is 2 for this key (set in this key's metadata)" in error["message"]
    assert len(forwarded_calls) == 2


def test_get_file_content_over_per_minute_download_limit_gets_429_per_file(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setitem(ps.general_settings, "max_file_downloads_per_minute", 2)
    _pin_file_usage_clock(monkeypatch)
    provider_calls: list = []

    async def _mock_afile_content(**kwargs):
        provider_calls.append(kwargs["file_id"])

        async def _stream():
            yield b"output"

        return FileContentStreamingResult(stream_iterator=_stream(), headers={"content-length": "6"})

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(return_value=(False, None, None, None)),
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="hashed-caller-key", user_role=LitellmUserRoles.INTERNAL_USER, user_id="test-user"
    )

    try:
        same_file = [
            client.get("/v1/files/file-out/content", headers={"Authorization": "Bearer test-key"}) for _ in range(3)
        ]
        other_file = client.get("/v1/files/file-other/content", headers={"Authorization": "Bearer test-key"})
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert [response.status_code for response in same_file] == [200, 200, 429]
    assert same_file[2].headers["retry-after"] == "45"
    error = same_file[2].json()["error"]
    assert error["type"] == "rate_limit_error"
    assert "Download limit reached for file file-out" in error["message"]
    assert other_file.status_code == 200, other_file.text
    assert provider_calls == ["file-out", "file-out", "file-other"]


def test_download_counters_for_many_files_do_not_evict_rate_limit_state(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging = setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setitem(ps.general_settings, "max_file_downloads_per_minute", 1000)
    _pin_file_usage_clock(monkeypatch)

    async def _mock_afile_content(**kwargs):
        async def _stream():
            yield b"output"

        return FileContentStreamingResult(stream_iterator=_stream(), headers={"content-length": "6"})

    monkeypatch.setattr(litellm, "afile_content", _mock_afile_content)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.handle_model_based_routing",
        AsyncMock(return_value=(False, None, None, None)),
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="hashed-caller-key", user_role=LitellmUserRoles.INTERNAL_USER, user_id="test-user"
    )
    rate_limit_cache: Final = proxy_logging.internal_usage_cache.dual_cache
    rate_limit_window_key: Final = "{api_key:hashed-caller-key}:window"
    rate_limit_cache.set_cache(key=rate_limit_window_key, value=12345, local_only=True, ttl=60)
    distinct_files: Final = rate_limit_cache.in_memory_cache.max_size_in_memory + 1

    try:
        statuses = [
            client.get(f"/v1/files/file-{index}/content", headers={"Authorization": "Bearer test-key"}).status_code
            for index in range(distinct_files)
        ]
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert set(statuses) == {200}
    assert rate_limit_cache.get_cache(key=rate_limit_window_key, local_only=True) == 12345


def test_create_file_batch_wrong_extension_rejected_before_forwarding(monkeypatch, llm_router: Router):
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.csv", VALID_BATCH_LINE, "text/csv")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert "batch.csv" in error["message"]
    assert ".jsonl" in error["message"]
    assert forwarded_calls == []


def test_create_file_batch_missing_line_key_rejected_before_forwarding(monkeypatch, llm_router: Router):
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    bad_line = b'{"custom_id": "req-1", "url": "/v1/chat/completions", "body": {"model": "gpt-3.5-turbo"}}\n'
    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE + bad_line, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "method"
    assert "line 2" in error["message"]
    assert forwarded_calls == []


def test_create_file_batch_invalid_json_line_rejected_before_forwarding(monkeypatch, llm_router: Router):
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", b"this is not jsonl\n", "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "file"
    assert "line 1" in error["message"]
    assert "not valid JSON" in error["message"]
    assert forwarded_calls == []


def test_create_file_non_batch_purpose_skips_batch_validation(monkeypatch, llm_router: Router):
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("notes.txt", b"plain text, not jsonl", "text/plain")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1


def _batch_upload(client_, content: bytes, purpose: str = "batch"):
    return client_.post(
        "/v1/files",
        files={"file": ("batch.jsonl", content, "application/jsonl")},
        data={"purpose": purpose},
        headers={"Authorization": "Bearer test-key"},
    )


@pytest.mark.parametrize(
    "content, purpose, expected_status, expected_fragment",
    [
        (
            b'{"custom_id":"r-0","method":"POST","url":"/v1/chat/completions",'
            b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"hi"}]}}\n',
            "batch",
            200,
            None,
        ),
        (
            b'{"custom_id":"r-0","method":"POST","url":"/v1/chat/completions",'
            b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"leak me"}]}}\n',
            "batch",
            200,
            None,
        ),
        (
            b'{"custom_id":"r-0","method":"POST","url":"/v1/chat/completions",'
            b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"leak me"}]}}\n',
            "assistants",
            200,
            None,
        ),
        (b"{ not json\n", "batch", 400, "line 1"),
    ],
)
def test_batch_upload_runs_guardrails_on_each_record(
    monkeypatch, llm_router: Router, content, purpose, expected_status, expected_fragment
):
    """POST /v1/files with purpose=batch must reach the guardrail chain; other purposes must not."""
    import litellm
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.utils import ProxyLogging

    class _Redactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "leak" in message["content"]:
                    message["content"] = "***"
            return data

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [_Redactor(guardrail_name="g", default_on=True)])
    ProxyLogging._callback_capabilities_cache.clear()

    async def fake_route_create_file(**kwargs):
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )
    try:
        resp = _batch_upload(client, content, purpose)
        assert resp.status_code == expected_status, resp.text
        if expected_fragment is not None:
            assert expected_fragment in resp.text
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        ProxyLogging._callback_capabilities_cache.clear()


def test_batch_upload_redacts_per_record(monkeypatch, llm_router: Router):
    """An offending record is submitted masked, matching what the online path does per request."""
    expected_custom_ids = ["keep-1", "dirty", "keep-2"]
    import json as _json

    import litellm
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.utils import ProxyLogging

    class _Redactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "leak" in message["content"]:
                    message["content"] = message["content"].replace("leak", "***")
            return data

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [_Redactor(guardrail_name="g", default_on=True)])
    ProxyLogging._callback_capabilities_cache.clear()

    uploaded = {}

    async def fake_route_create_file(**kwargs):
        handle = kwargs["_create_file_request"]["file"][1]
        uploaded["body"] = handle.read() if hasattr(handle, "read") else handle
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    def _row(custom_id, content):
        return _json.dumps(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": content}]},
            }
        )

    content = ("\n".join([_row("keep-1", "fine"), _row("dirty", "please leak this"), _row("keep-2", "fine")])).encode()
    try:
        resp = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", content, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
        assert resp.status_code == 200, resp.text
        rows = [_json.loads(line) for line in uploaded["body"].decode().splitlines()]
        assert [row["custom_id"] for row in rows] == expected_custom_ids
        assert rows[1]["body"]["messages"][0]["content"] == "please *** this"
        report = resp.json()["litellm_batch_guardrail"]
        assert report["submitted_records"] == 3
        assert report["modified_records"] == [
            {"line": 2, "custom_id": "dirty", "action": "redacted", "guardrail": None}
        ]
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        ProxyLogging._callback_capabilities_cache.clear()


PLAIN_UPLOAD_RESPONSE_BODY = {
    "id": "dummy-id",
    "object": "file",
    "bytes": 0,
    "created_at": 1234567890,
    "filename": "batch.jsonl",
    "purpose": "batch",
    "status": "uploaded",
    "expires_at": None,
    "status_details": None,
}


def test_create_file_omits_batch_guardrail_field_when_no_guardrail_configured(monkeypatch, llm_router: Router):
    """An upload no guardrail is configured for serialises the plain OpenAI file shape."""
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1
    assert response.json() == PLAIN_UPLOAD_RESPONSE_BODY


def test_create_file_omits_batch_guardrail_field_when_guardrail_made_no_changes(monkeypatch, llm_router: Router):
    """A guardrail that runs and changes nothing leaves the response the plain OpenAI file shape."""
    import litellm
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.utils import ProxyLogging

    class _Passthrough(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return data

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [_Passthrough(guardrail_name="noop", default_on=True)])
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        response = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1
    assert response.json() == PLAIN_UPLOAD_RESPONSE_BODY


def test_batch_upload_closes_the_spools_it_opened(monkeypatch, llm_router: Router):
    """The scan and the rewrite each open a spool; the request owns both and must not leak them."""
    import json as _json

    import litellm
    import litellm.proxy.openai_files_endpoints.batch_guardrails as bg
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.utils import ProxyLogging

    class _Redactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if "leak" in (message.get("content") or ""):
                    message["content"] = message["content"].replace("leak", "***")
            return data

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [_Redactor(guardrail_name="g", default_on=True)])
    ProxyLogging._callback_capabilities_cache.clear()

    spools = []
    real = bg.tempfile.SpooledTemporaryFile

    def _tracking(*args, **kwargs):
        handle = real(*args, **kwargs)
        spools.append(handle)
        return handle

    monkeypatch.setattr(bg.tempfile, "SpooledTemporaryFile", _tracking)

    async def fake_route_create_file(**kwargs):
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    def _row(custom_id, content):
        return _json.dumps(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": content}]},
            }
        )

    content = ("\n".join([_row("keep", "fine"), _row("dirty", "please leak this")])).encode()
    try:
        resp = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", content, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer test-key"},
        )
        assert resp.status_code == 200, resp.text
        assert len(spools) == 2, f"expected a scan spool and a rewrite spool, saw {len(spools)}"
        assert all(handle.closed for handle in spools), "the request must close every spool it opened"
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)
        ProxyLogging._callback_capabilities_cache.clear()


def _managed_file_row(
    unified_file_id: str,
    stored_file_id: Optional[str] = None,
    created_by: str = "test-user",
    team_id: Optional[str] = None,
    model_mappings: Optional[dict[str, str]] = None,
    storage_backend: Optional[str] = None,
    expires_at: int | None = None,
) -> MagicMock:
    file_object = OpenAIFileObject(
        id=stored_file_id or unified_file_id,
        bytes=100,
        created_at=1700000000,
        expires_at=expires_at,
        filename="batch.jsonl",
        object="file",
        purpose="batch",
        status="processed",
    )
    return MagicMock(
        unified_file_id=unified_file_id,
        file_object=file_object.model_dump(),
        created_by=created_by,
        team_id=team_id,
        model_mappings=model_mappings or {},
        storage_backend=storage_backend,
    )


def _field_matches(value: object, expected: object) -> bool:
    match expected:
        case {"in": Collection() as allowed}:
            return value in allowed
        case {"hasSome": Iterable() as wanted} if isinstance(value, Iterable):
            return not set(value).isdisjoint(wanted)
    return value == expected


def _row_matches_where(row, where) -> bool:
    for field, expected in where.items():
        if field == "OR":
            if not any(_row_matches_where(row, clause) for clause in expected):
                return False
        elif not _field_matches(getattr(row, field), expected):
            return False
    return True


class _ManagedFileTableOverRows:
    """Enough of the Prisma table for the real hook's owner-scoped keyset query."""

    def __init__(self, rows):
        self.rows = list(rows)

    def _owned_rows(self, where):
        return [row for row in self.rows if _row_matches_where(row, where)]

    async def find_first(self, where):
        return next(iter(self._owned_rows(where)), None)

    async def delete(self, where: dict[str, str]) -> object:
        deleted_row: Final = await self.find_first(where)
        self.rows = [row for row in self.rows if row is not deleted_row]
        return deleted_row

    async def upsert(self, where: dict[str, str], data: dict[str, dict[str, object]]) -> SimpleNamespace:
        created: Final = data["create"]
        existing_row: Final = next((row for row in self.rows if row.unified_file_id == where["unified_file_id"]), None)
        row: Final = SimpleNamespace(
            unified_file_id=where["unified_file_id"],
            file_object=json.loads(created["file_object"]),
            model_mappings=json.loads(created["model_mappings"]),
            flat_model_file_ids=created["flat_model_file_ids"],
            created_by=created["created_by"] if existing_row is None else existing_row.created_by,
            team_id=created["team_id"] if existing_row is None else existing_row.team_id,
            storage_backend=None,
        )
        self.rows = [row, *(existing for existing in self.rows if existing.unified_file_id != row.unified_file_id)]
        return row

    async def delete_many(self, where: dict[str, str]) -> int:
        remaining_rows: Final = [row for row in self.rows if not _row_matches_where(row, where)]
        deleted_count: Final = len(self.rows) - len(remaining_rows)
        self.rows = remaining_rows
        return deleted_count

    async def find_many(self, where, take=None, order=None, cursor=None, skip=0):
        owned_rows: Final = self._owned_rows(where)
        oldest_first: Final = bool(order) and order[0].get("created_at") == "asc"
        ordered_rows: Final = owned_rows[::-1] if oldest_first else owned_rows
        start: Final = (
            0
            if cursor is None
            else skip
            + next(index for index, row in enumerate(ordered_rows) if row.unified_file_id == cursor["unified_file_id"])
        )
        rows: Final = ordered_rows[start:]
        return rows if take is None else rows[:take]

    async def query_raw(self, query: str, *params: object) -> list[dict[str, object]]:
        keys_index: Final = next(index for index, param in enumerate(params) if isinstance(param, list))
        owner_ids: Final = frozenset(params[:keys_index])
        model_mapping_keys: Final = frozenset(params[keys_index])
        cursor_id: Final = params[keys_index + 1] if len(params) == keys_index + 3 else None
        ordered_rows: Final = [
            row
            for row in (self.rows[::-1] if '"created_at" ASC' in query else self.rows)
            if not owner_ids or {row.created_by, row.team_id} & owner_ids
        ]
        start: Final = (
            0
            if cursor_id is None
            else 1 + next(index for index, row in enumerate(ordered_rows) if row.unified_file_id == cursor_id)
        )
        listed_rows: Final = [
            row
            for row in ordered_rows[start:]
            if not model_mapping_keys.isdisjoint(row.model_mappings)
            or ('"storage_backend" IS NOT NULL' in query and row.storage_backend is not None)
        ]
        return [
            {
                "unified_file_id": row.unified_file_id,
                "file_object": row.file_object,
                "model_mappings": row.model_mappings,
                "storage_backend": row.storage_backend,
            }
            for row in listed_rows[: params[-1]]
        ]


def _setup_unscoped_list_files_route_over_real_hook(
    mocker, monkeypatch, llm_router: Router, rows
):
    """Wire GET /v1/files to a real managed-files hook over `rows`, with no provider
    credentials in the process. The neighbouring setup stubs the hook with a
    MagicMock, so it cannot see anything past the route's argument plumbing."""
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm_enterprise.proxy.hooks.managed_files import (
        PROXY_LiteLLMManagedFiles,
    )

    for env_var in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_ORGANIZATION"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "api_key", None, raising=False)
    monkeypatch.setattr(litellm, "openai_key", None, raising=False)

    managed_files = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=MagicMock(), prisma_client=MagicMock()
    )
    managed_file_table = _ManagedFileTableOverRows(rows)
    managed_files.prisma_client.db.litellm_managedfiletable = managed_file_table
    managed_files.prisma_client.db.query_raw = managed_file_table.query_raw

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=None)
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    provider_list = mocker.patch.object(litellm, "afile_list", new=mocker.AsyncMock())

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )
    return proxy_logging_obj, provider_list


def test_unscoped_list_files_reads_the_store_without_any_provider_key(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """The exact shape `client.files.list()` produces, with no target_model_names, no
    provider and no OPENAI_API_KEY in the process, must return the caller's managed
    files instead of falling through to a keyless provider client (#35362)."""
    proxy_logging_obj, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, [_managed_file_row("unified-file-1")]
    )

    response = _get_unscoped_list_files("")

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["unified-file-1"]
    provider_list.assert_not_awaited()
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_unscoped_list_files_returns_unified_ids_for_rows_storing_a_raw_provider_id(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Batch output rows store the provider's file object, whose id is a raw `file-`
    the caller cannot act on. The listing hands back the row's unified id so
    files.retrieve and files.content work on what it returned."""
    _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        llm_router,
        [_managed_file_row("unified-batch-output", stored_file_id="file-raw-provider-123")],
    )

    response = _get_unscoped_list_files("")

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["unified-batch-output"]
    assert response.json()["data"][0]["filename"] == "batch.jsonl"


def test_unscoped_list_files_does_not_leak_another_callers_files(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """Listing without a model pinned is still owner-scoped."""
    _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        llm_router,
        [
            _managed_file_row("unified-mine"),
            _managed_file_row("unified-theirs", created_by="other-user"),
        ],
    )

    response = _get_unscoped_list_files("")

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["unified-mine"]


def test_scoped_list_files_still_resolves_deployment_credentials_for_an_admin(
    mocker: MockerFixture, monkeypatch, llm_router: Router
):
    """target_model_names keeps routing an admin to the provider on deployment credentials, so
    the unscoped path does not swallow that route."""
    import litellm.proxy.proxy_server as ps

    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, [_managed_file_row("unified-file-1")]
    )
    provider_list.return_value = []
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"
    )

    response = _get_unscoped_list_files("?target_model_names=gpt-3.5-turbo")

    assert response.status_code == 200, response.text
    provider_list.assert_awaited_once()
    assert provider_list.await_args.kwargs["custom_llm_provider"] == "openai"
    assert provider_list.await_args.kwargs["api_key"] == "openai_api_key"


def test_scoped_list_files_lists_only_the_callers_files_for_a_non_admin(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    import litellm.proxy.proxy_server as ps

    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        llm_router,
        [
            _managed_file_row("unified-mine", model_mappings={"gpt-3.5-turbo-id": "file-mine"}),
            _managed_file_row("unified-theirs", created_by="other-user", model_mappings={"gpt-3.5-turbo-id": "f"}),
        ],
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.INTERNAL_USER, user_id="test-user"
    )

    response: Final = _get_unscoped_list_files("?target_model_names=gpt-3.5-turbo")

    assert _listed_ids(response) == ["unified-mine"]
    provider_list.assert_not_awaited()


def _post_user_data_file() -> httpx.Response:
    return client.post(
        "/v1/files",
        files={"file": ("labels.jsonl", b'{"label": "restricted"}', "application/json")},
        data={"purpose": "user_data"},
        headers={"Authorization": "Bearer test-key"},
    )


def _setup_create_file_over_pre_call_hook(monkeypatch, llm_router, hook):
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai", "api_key": "sk-test"}],
    )
    return respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(
            status_code=200,
            json={
                "id": "file-hooked",
                "object": "file",
                "bytes": 23,
                "created_at": 1234567890,
                "filename": "labels.jsonl",
                "purpose": "user_data",
                "status": "uploaded",
            },
        )
    )


@respx.mock
def test_create_file_triggers_async_pre_call_hook(monkeypatch, llm_router: Router):
    """`POST /v1/files` must run `async_pre_call_hook` so a hook can inspect the upload
    before it reaches the provider (LIT-5916)."""
    from litellm.integrations.custom_logger import CustomLogger

    recorded: dict = {}

    class RecordingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            recorded["call_type"] = call_type
            recorded["purpose"] = data.get("purpose")
            recorded["file"] = data.get("file")

    provider_route = _setup_create_file_over_pre_call_hook(monkeypatch, llm_router, RecordingHook())

    response = _post_user_data_file()

    assert response.status_code == 200, response.text
    assert recorded["call_type"] == "acreate_file"
    assert recorded["purpose"] == "user_data"
    assert recorded["file"]["filename"] == "labels.jsonl"
    assert provider_route.call_count == 1
    forwarded_body = provider_route.calls.last.request.content
    assert b"user_data" in forwarded_body
    assert b"labels.jsonl" in forwarded_body


@respx.mock
def test_create_file_async_pre_call_hook_rejection_blocks_upload(monkeypatch, llm_router: Router):
    """A hook rejecting the upload must 400 before the file reaches the provider."""
    from litellm.integrations.custom_logger import CustomLogger

    class RejectingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return "file upload not allowed"

    provider_route = _setup_create_file_over_pre_call_hook(monkeypatch, llm_router, RejectingHook())

    response = _post_user_data_file()

    assert response.status_code == 400, response.text
    assert "file upload not allowed" in response.text
    assert provider_route.call_count == 0


@pytest.mark.parametrize(
    ("url", "form_data", "extra_headers", "expected_model", "expected_requested_model", "expected_targets"),
    [
        ("/v1/files", {"purpose": "user_data"}, {}, "gpt-3.5-turbo", None, None),
        ("/v1/files", {"purpose": "user_data", "model": "gpt-3.5-turbo"}, {}, "gpt-3.5-turbo", "gpt-3.5-turbo", None),
        ("/v1/files?model=gpt-3.5-turbo", {"purpose": "user_data"}, {}, "gpt-3.5-turbo", "gpt-3.5-turbo", None),
        (
            "/v1/files",
            {"purpose": "user_data"},
            {"x-litellm-model": "gpt-3.5-turbo"},
            "gpt-3.5-turbo",
            "gpt-3.5-turbo",
            None,
        ),
        (
            "/v1/files",
            {"purpose": "user_data", "target_model_names": "gpt-3.5-turbo"},
            {},
            None,
            None,
            ["gpt-3.5-turbo"],
        ),
        (
            "/v1/files",
            {"purpose": "user_data", "target_model_names[]": ["gpt-3.5-turbo"]},
            {},
            None,
            None,
            ["gpt-3.5-turbo"],
        ),
    ],
    ids=["provider_selected", "form_model", "query_model", "header_model", "csv_targets", "array_targets"],
)
@respx.mock
def test_create_file_exposes_target_models_to_async_pre_call_hook_without_leaking_upstream(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    url: str,
    form_data: dict[str, str | list[str]],
    extra_headers: dict[str, str],
    expected_model: str | None,
    expected_requested_model: str | None,
    expected_targets: list[str] | None,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.openai_files_endpoints.common_utils import is_base64_encoded_unified_file_id
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    seen: list[dict[str, object]] = []

    class RecordingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen.append(
                {
                    "has_model": "model" in data,
                    "model": data.get("model"),
                    "has_requested_model": "requested_model" in data,
                    "requested_model": data.get("requested_model"),
                    "has_targets": "target_model_names" in data,
                    "targets": list(data["target_model_names"]) if "target_model_names" in data else None,
                }
            )

    prisma_stub: Final = MagicMock()
    prisma_stub.db.litellm_managedfiletable.upsert = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_stub)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    proxy_logging.proxy_hook_mapping["managed_files"] = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=proxy_logging.internal_usage_cache,
        prisma_client=prisma_stub,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "callbacks", [RecordingHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai", "api_key": "<API_KEY>"}],
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(
            status_code=200,
            json={
                "id": "file-hooked",
                "object": "file",
                "bytes": 23,
                "created_at": 1234567890,
                "filename": "labels.jsonl",
                "purpose": "user_data",
                "status": "uploaded",
            },
        )
    )

    try:
        response: Final = client.post(
            url,
            files={"file": ("labels.jsonl", b'{"label": "restricted"}', "application/json")},
            data=form_data,
            headers={"Authorization": "Bearer <PROXY_KEY>", **extra_headers},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 200, response.text
    assert bool(is_base64_encoded_unified_file_id(response.json()["id"])) is (expected_targets is not None)
    assert (response.json()["id"] == "file-hooked") is (expected_requested_model is None and expected_targets is None)
    assert seen == [
        {
            "has_model": expected_model is not None,
            "model": expected_model,
            "has_requested_model": expected_requested_model is not None,
            "requested_model": expected_requested_model,
            "has_targets": expected_targets is not None,
            "targets": expected_targets,
        }
    ]
    assert provider_route.call_count == 1
    forwarded_body: Final = provider_route.calls.last.request.content
    assert b'name="model"' not in forwarded_body
    assert b'name="requested_model"' not in forwarded_body
    assert b'name="target_model_names"' not in forwarded_body
    assert b'name="requested_target_model_names"' not in forwarded_body


@pytest.mark.parametrize("field", ["model", "target_model_names"])
@pytest.mark.parametrize("selector", ["gemini-2.0-flash", "gemini-2.0-flash-id"])
@respx.mock
def test_create_file_async_pre_call_hook_can_reject_disallowed_batch_target_model(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    field: str,
    selector: str,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    seen_raw_selectors: list[object] = []

    class BatchModelPolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_raw_selectors.append(
                data.get("requested_model") if field == "model" else data.get("requested_target_model_names")
            )
            targets: Final = set(data.get("target_model_names") or ())
            if data.get("model") is not None:
                targets.add(str(data["model"]))
            if data.get("purpose") == "batch" and "gemini-2.0-flash" in targets:
                return "batch uploads are not allowed for gemini-2.0-flash"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "callbacks", [BatchModelPolicyHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", field: selector},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    assert seen_raw_selectors == [selector if field == "model" else [selector]]
    assert "batch uploads are not allowed for gemini-2.0-flash" in response.text
    assert provider_route.call_count == 0


def test_batch_upload_guardrail_not_bypassed_when_pre_call_hook_populates_data_metadata(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.custom_logger import CustomLogger

    class MetadataMutatingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            if data.get("model") == "gpt-3.5-turbo":
                data["metadata"] = {"remaining_requests_for_model": 9}
            return data

    class KeyScopedRedactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "leak" in message["content"]:
                    message["content"] = message["content"].replace("leak", "***")
            return data

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            MetadataMutatingHook(),
            KeyScopedRedactor(guardrail_name="key-redactor ", default_on=False),
        ],
    )
    ProxyLogging._callback_capabilities_cache.clear()

    uploaded: dict[str, bytes] = {}

    async def fake_route_create_file(**kwargs):
        handle = kwargs["_create_file_request"]["file"][1]
        uploaded["body"] = handle.read() if hasattr(handle, "read") else handle
        return OpenAIFileObject(
            id="file-redacted",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            user_id="test-user",
            metadata={"guardrails": ["key-redactor "]},
        ),
    )

    batch_line: Final = (
        b'{"custom_id":"row-1","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"do not leak this"}]}}\n'
    )
    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={"purpose": "batch", "model": "gpt-3.5-turbo"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 200, response.text
    assert b"leak" not in uploaded["body"]
    assert b"***" in uploaded["body"]
    assert response.json()["litellm_batch_guardrail"]["modified_records"] == [
        {"action": "redacted", "custom_id": "row-1", "guardrail": None, "line": 1}
    ]


@respx.mock
def test_create_file_with_model_does_not_consume_inference_rate_limit_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
    from litellm.proxy.hooks.model_capacity_native import NativeDynamicRateLimiter

    capped_router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "<API_KEY>",
                    "api_base": "https://openai-quota.example/v1",
                    "rpm": 1,
                },
                "model_info": {"id": "gpt-3.5-turbo-quota-id"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", capped_router)
    monkeypatch.setattr(litellm, "callbacks", [])
    ProxyLogging._callback_capabilities_cache.clear()
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, capped_router)
    dynamic_limiter: Final = NativeDynamicRateLimiter(
        internal_usage_cache=proxy_logging.internal_usage_cache.dual_cache
    )
    dynamic_limiter.update_variables(capped_router)
    litellm.logging_callback_manager.add_litellm_callback(dynamic_limiter)
    ProxyLogging._callback_capabilities_cache.clear()

    caller_auth: Final = UserAPIKeyAuth(
        api_key="<PROXY_KEY>",
        token="<PROXY_TOKEN_HASH>",
        user_role=LitellmUserRoles.CUSTOMER,
        user_id="quota-user",
        models=["gpt-3.5-turbo"],
        tpm_limit=100,
        metadata={"model_rpm_limit": {"gpt-3.5-turbo": 1}},
    )
    monkeypatch.setitem(app.dependency_overrides, ps.user_api_key_auth, lambda: caller_auth)
    provider_route: Final = respx.post("https://openai-quota.example/v1/files").mock(
        return_value=respx.MockResponse(
            status_code=200,
            json={
                "id": "file-quota-ok",
                "object": "file",
                "bytes": 18,
                "created_at": 1234567890,
                "filename": "notes.jsonl",
                "purpose": "user_data",
                "status": "uploaded",
            },
        )
    )

    try:
        for _ in range(2):
            rejected: Final = client.post(
                "/v1/files",
                files={"file": ("notes.jsonl", b'{"prompt":"hi"}\n', "application/jsonl")},
                data={"purpose": "user_data", "model": "gpt-3.5-turbo", "target_storage": "litellm_db"},
                headers={"Authorization": "Bearer <PROXY_KEY>"},
            )
            assert rejected.status_code == 400, rejected.text

        accepted: Final = client.post(
            "/v1/files",
            files={"file": ("notes.jsonl", b'{"prompt":"hi"}\n', "application/jsonl")},
            data={"purpose": "user_data", "model": "gpt-3.5-turbo"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert accepted.status_code == 200, accepted.text
        assert provider_route.call_count == 1
        assert b'name="max_tokens"' not in provider_route.calls.last.request.content

        async def _verify_single_inference_slot_remained() -> None:
            await proxy_logging.pre_call_hook(
                user_api_key_dict=caller_auth,
                data={
                    "model": "gpt-3.5-turbo",
                    "litellm_call_id": "inference-call-1",
                    "messages": [{"role": "user", "content": "hello"}],
                },
                call_type="acompletion",
            )
            with pytest.raises(ProxyRateLimitError):
                await proxy_logging.pre_call_hook(
                    user_api_key_dict=caller_auth,
                    data={
                        "model": "gpt-3.5-turbo",
                        "litellm_call_id": "inference-call-2",
                        "messages": [{"role": "user", "content": "hello again"}],
                    },
                    call_type="acompletion",
                )

        asyncio.run(_verify_single_inference_slot_remained())
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.parametrize(
    ("form_fields", "mutation", "expected_param"),
    [
        ({"purpose": "user_data", "model": "gpt-3.5-turbo"}, "replace_model", "model"),
        ({"purpose": "user_data", "custom_llm_provider": "anthropic"}, "inject_model", "model"),
        ({"purpose": "user_data"}, "replace_model", "model"),
        ({"purpose": "user_data", "target_model_names": "gpt-3.5-turbo"}, "replace_targets", "target_model_names"),
        (
            {"purpose": "user_data", "target_model_names": "gpt-3.5-turbo"},
            "clear_targets_in_place",
            "target_model_names",
        ),
    ],
    ids=[
        "replace_model",
        "inject_model",
        "replace_provider_selected_model",
        "replace_targets",
        "clear_targets_in_place",
    ],
)
@respx.mock
def test_create_file_rejects_pre_call_hook_mutations_to_model_or_target_model_names(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    form_fields: dict[str, str],
    mutation: str,
    expected_param: str,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    class SelectorMutatingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            if mutation == "replace_model":
                data["model"] = "azure-gpt-3-5-turbo"
            elif mutation == "inject_model":
                data["model"] = "gpt-3.5-turbo"
            elif mutation == "replace_targets":
                data["target_model_names"] = ["azure-gpt-3-5-turbo"]
            elif mutation == "clear_targets_in_place":
                data["target_model_names"].clear()
            return data

    prisma_stub: Final = MagicMock()
    prisma_stub.db.litellm_managedfiletable.upsert = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_stub)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    proxy_logging.proxy_hook_mapping["managed_files"] = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=proxy_logging.internal_usage_cache,
        prisma_client=prisma_stub,
    )
    monkeypatch.setattr(litellm, "callbacks", [SelectorMutatingHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            user_id="test-user",
        ),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b'{"label": "sensitive"}', "application/json")},
            data=form_fields,
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == expected_param
    assert provider_route.call_count == 0


def test_create_file_ignores_hook_supplied_passthrough_flag(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    class PassthroughInjectingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            data["passthrough"] = True
            return data

    forwarded_requests: list[dict[str, object]] = []

    async def fake_route_create_file(**kwargs):
        forwarded_requests.append(dict(kwargs["_create_file_request"]))
        return OpenAIFileObject(
            id="file-safe",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [PassthroughInjectingHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "model": "gpt-3.5-turbo"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 200, response.text
    assert len(forwarded_requests) == 1
    assert "passthrough" not in forwarded_requests[0]


def test_batch_upload_hook_selected_guardrail_not_suppressed_by_empty_client_litellm_metadata(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.custom_logger import CustomLogger

    class HookSelectingGuardrail(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            if (
                call_type == "acreate_file"
                and data.get("model") == "gpt-3.5-turbo"
                and data.get("requested_model") == "gpt-3.5-turbo-id"
            ):
                data["metadata"] = {"guardrails": ["hook-only-redactor"]}
            return data

    class HookOnlyRedactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "leak" in message["content"]:
                    message["content"] = message["content"].replace("leak", "***")
            return data

    class ClientNamedRedactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "secret" in message["content"]:
                    message["content"] = message["content"].replace("secret", "###")
            return data

    uploaded: dict[str, bytes] = {}

    async def fake_route_create_file(**kwargs):
        handle = kwargs["_create_file_request"]["file"][1]
        uploaded["body"] = handle.read() if hasattr(handle, "read") else handle
        return OpenAIFileObject(
            id="file-hook-redacted",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            HookSelectingGuardrail(),
            HookOnlyRedactor(guardrail_name="hook-only-redactor", default_on=False),
            ClientNamedRedactor(guardrail_name="client-named-redactor", default_on=False),
        ],
    )
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    batch_line: Final = (
        b'{"custom_id":"row-1","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"do not leak this secret"}]}}\n'
    )
    try:
        rejected_settings: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails][presidio][extra_body][text]": "benign substitute",
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert rejected_settings.status_code == 400, rejected_settings.text
        assert rejected_settings.json()["error"]["param"] == "litellm_metadata"

        too_many_guardrails: Final = ",".join(f"g-{idx}" for idx in range(fe.MAX_FILE_UPLOAD_GUARDRAILS + 1))
        rejected_count: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails]": too_many_guardrails,
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert rejected_count.status_code == 400, rejected_count.text
        assert rejected_count.json()["error"]["param"] == "litellm_metadata"

        oversized_guardrails: Final = "g" * (fe.MAX_FILE_UPLOAD_GUARDRAILS_TOTAL_CHARS + 1)
        rejected_size: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails]": oversized_guardrails,
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert rejected_size.status_code == 400, rejected_size.text
        assert rejected_size.json()["error"]["param"] == "litellm_metadata"

        response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails]": "",
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert response.status_code == 200, response.text
        assert b"leak" not in uploaded["body"]
        assert b"***" in uploaded["body"]

        combined_response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails][0]": "client-named-redactor",
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert combined_response.status_code == 200, combined_response.text
        assert b"leak" not in uploaded["body"]
        assert b"secret" not in uploaded["body"]
        assert b"***" in uploaded["body"]
        assert b"###" in uploaded["body"]

        monkeypatch.setitem(
            app.dependency_overrides,
            ps.user_api_key_auth,
            lambda: UserAPIKeyAuth(
                api_key="<PROXY_KEY>",
                user_role=LitellmUserRoles.CUSTOMER,
                user_id="team-member",
                team_id="restricted-team",
                team_metadata={"guardrails": {"modify_guardrails": False}},
            ),
        )
        forbidden_team_response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", batch_line, "application/jsonl")},
            data={
                "purpose": "batch",
                "model": "gpt-3.5-turbo-id",
                "litellm_metadata[guardrails][0]": "client-named-redactor",
            },
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert forbidden_team_response.status_code == 403, forbidden_team_response.text
    assert "permission to modify guardrails" in forbidden_team_response.text


@pytest.mark.parametrize(
    ("url", "form_data", "extra_headers"),
    [
        ("/v1/files", {"purpose": "batch", "model": "  gemini-2.0-flash  "}, {}),
        ("/v1/files", {"purpose": "batch", "model": "  gemini-2.0-flash-id  "}, {}),
        ("/v1/files?model=%20gemini-2.0-flash%20", {"purpose": "batch"}, {}),
        ("/v1/files", {"purpose": "batch"}, {"x-litellm-model": "  gemini-2.0-flash  "}),
    ],
    ids=["padded_form_model", "padded_deployment_id", "padded_query_model", "padded_header_model"],
)
@respx.mock
def test_create_file_trims_model_selector_before_pre_call_hook(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    url: str,
    form_data: dict[str, str],
    extra_headers: dict[str, str],
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    observed_models: list[object] = []

    class ExactModelPolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            observed_models.append(data.get("model"))
            if data.get("purpose") == "batch" and data.get("model") == "gemini-2.0-flash":
                return "batch uploads are not allowed for gemini-2.0-flash"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "callbacks", [ExactModelPolicyHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    try:
        response: Final = client.post(
            url,
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data=form_data,
            headers={"Authorization": "Bearer <PROXY_KEY>", **extra_headers},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    assert observed_models == ["gemini-2.0-flash"]
    assert "batch uploads are not allowed for gemini-2.0-flash" in response.text
    assert provider_route.call_count == 0


@respx.mock
def test_create_file_authorizes_each_deduplicated_target_once_after_enforcing_target_cap(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    seen_targets: list[list[str]] = []
    authorized_models: list[str] = []
    real_authorize: Final = fe.authorize_model_for_key

    async def tracking_authorize(model_id: str, llm_router: Router | None, user_api_key_dict: UserAPIKeyAuth) -> None:
        authorized_models.append(model_id)
        await real_authorize(model_id=model_id, llm_router=llm_router, user_api_key_dict=user_api_key_dict)

    class InspectingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_targets.append(list(data.get("target_model_names") or ()))

    prisma_stub: Final = MagicMock()
    prisma_stub.db.litellm_managedfiletable.upsert = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_stub)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(fe, "authorize_model_for_key", tracking_authorize)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    proxy_logging.proxy_hook_mapping["managed_files"] = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=proxy_logging.internal_usage_cache,
        prisma_client=prisma_stub,
    )
    monkeypatch.setattr(litellm, "callbacks", [InspectingHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.CUSTOMER,
            user_id="dedup-user",
            models=["gpt-3.5-turbo"],
        ),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(
            status_code=200,
            json={
                "id": "file-dedup",
                "object": "file",
                "bytes": 23,
                "created_at": 1234567890,
                "filename": "labels.jsonl",
                "purpose": "user_data",
                "status": "uploaded",
            },
        )
    )

    try:
        dedup_resp: Final = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b'{"label": "ok"}', "application/json")},
            data={"purpose": "user_data", "target_model_names": "gpt-3.5-turbo, gpt-3.5-turbo"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert dedup_resp.status_code == 200, dedup_resp.text
        assert seen_targets == [["gpt-3.5-turbo"]]
        assert authorized_models == ["gpt-3.5-turbo"]
        assert provider_route.call_count == 1

        too_many_targets: Final = ",".join(f"model-{idx}" for idx in range(fe.MAX_FILE_UPLOAD_TARGET_MODELS + 1))
        capped_resp: Final = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b'{"label": "capped"}', "application/json")},
            data={"purpose": "user_data", "target_model_names": too_many_targets},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert capped_resp.status_code == 400, capped_resp.text
        assert capped_resp.json()["error"]["param"] == "target_model_names"
        assert str(fe.MAX_FILE_UPLOAD_TARGET_MODELS) in capped_resp.json()["error"]["message"]
        assert authorized_models == ["gpt-3.5-turbo"]
        assert provider_route.call_count == 1
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.parametrize(
    ("url", "form_data", "extra_headers"),
    [
        ("/v1/files", {"purpose": "user_data", "target_model_names[]": "gemini-2.0-flash"}, {}),
        ("/v1/files", {"purpose": "user_data", "target_model_names[0]": "gemini-2.0-flash"}, {}),
        ("/v1/files", {"purpose": "user_data", "target_model_names[]": ["gpt-3.5-turbo", "gemini-2.0-flash"]}, {}),
        (
            "/v1/files",
            {"purpose": "user_data", "target_storage": "azure_storage", "target_model_names[]": "gemini-2.0-flash"},
            {},
        ),
        ("/v1/files", {"purpose": "user_data"}, {"x-litellm-model": "gemini-2.0-flash"}),
        ("/v1/files?model=gemini-2.0-flash", {"purpose": "user_data"}, {}),
    ],
    ids=[
        "array_target",
        "indexed_target",
        "array_target_after_allowed_one",
        "array_target_with_storage",
        "header_model",
        "query_model",
    ],
)
@respx.mock
def test_create_file_rejects_selectors_outside_key_allowlist_before_pre_call_hooks(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    url: str,
    form_data: dict[str, str | list[str]],
    extra_headers: dict[str, str],
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    hooked_calls: list[str] = []

    class RecordingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            hooked_calls.append(call_type)

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [RecordingHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.INTERNAL_USER,
            user_id="restricted-user",
            models=["gpt-3.5-turbo"],
        ),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    try:
        response: Final = client.post(
            url,
            files={"file": ("labels.jsonl", b'{"label": "restricted"}', "application/json")},
            data=form_data,
            headers={"Authorization": "Bearer <PROXY_KEY>", **extra_headers},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 403, response.text
    assert "gemini-2.0-flash" in response.text
    assert hooked_calls == []
    assert provider_route.call_count == 0


@pytest.mark.asyncio
async def test_route_create_file_authorizes_targets_for_callers_without_prior_approval(llm_router: Router) -> None:
    from litellm.proxy._types import ProxyException

    managed_files_lookup: Final = MagicMock(return_value=None)

    with pytest.raises(ProxyException) as rejection:
        await route_create_file(
            llm_router=llm_router,
            _create_file_request=CreateFileRequest(
                file=("labels.jsonl", b"{}", "application/json"), purpose="user_data"
            ),
            purpose="user_data",
            proxy_logging_obj=MagicMock(get_proxy_hook=managed_files_lookup),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="<PROXY_KEY>",
                user_role=LitellmUserRoles.INTERNAL_USER,
                user_id="restricted-user",
                models=["gpt-3.5-turbo"],
            ),
            target_model_names_list=["gpt-3.5-turbo", "gemini-2.0-flash"],
            is_router_model=False,
            router_model=None,
            custom_llm_provider="openai",
        )

    assert str(rejection.value.code) == "403"
    assert "gemini-2.0-flash" in rejection.value.message
    managed_files_lookup.assert_not_called()


def _team_openai_upload_caller() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="<PROXY_KEY>",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="team-user",
        team_id="team-a",
        team_models=["team-gpt", "claude-opus-4-6"],
        models=["team-gpt"],
    )


def _post_provider_only_openai_upload(
    monkeypatch: pytest.MonkeyPatch, router: Router, hook: CustomLogger
) -> httpx.Response:
    import litellm.proxy.proxy_server as ps

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai"}],
    )
    setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(app.dependency_overrides, ps.user_api_key_auth, _team_openai_upload_caller)
    try:
        return client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b'{"label": "team"}', "application/json")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer <PROXY_KEY>", "custom-llm-provider": "openai"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


@respx.mock
def test_create_file_provider_only_upload_lets_hooks_block_the_selected_team_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_models: list[object] = []

    class DeploymentPolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append(data.get("model"))
            if data.get("model") == "team-gpt":
                return "uploads to team-gpt are blocked"

    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    response: Final = _post_provider_only_openai_upload(
        monkeypatch, _team_openai_plus_global_anthropic_router(), DeploymentPolicyHook()
    )

    assert response.status_code == 400, response.text
    assert "uploads to team-gpt are blocked" in response.text
    assert seen_models == ["team-gpt"]
    assert provider_route.call_count == 0


def _file_object_response(file_id: str) -> respx.MockResponse:
    return respx.MockResponse(
        status_code=200,
        json={
            "id": file_id,
            "object": "file",
            "bytes": 17,
            "created_at": 1234567890,
            "filename": "labels.jsonl",
            "purpose": "user_data",
            "status": "uploaded",
        },
    )


@respx.mock
def test_create_file_provider_only_upload_forwards_with_the_deployment_the_hook_saw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    class RecordingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen.append({"model": data.get("model"), "has_requested_model": "requested_model" in data})

    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=_file_object_response("file-team")
    )

    response: Final = _post_provider_only_openai_upload(
        monkeypatch, _team_openai_plus_global_anthropic_router(), RecordingHook()
    )

    assert response.status_code == 200, response.text
    assert seen == [{"model": "team-gpt", "has_requested_model": False}]
    assert provider_route.call_count == 1
    assert provider_route.calls.last.request.headers["Authorization"] == "Bearer team-openai-key"
    forwarded_body: Final = provider_route.calls.last.request.content
    assert b'name="model"' not in forwarded_body


def _team_gpt_deployment(api_key: str, *, blocked: bool) -> Deployment:
    return Deployment(
        model_name="team-gpt",
        litellm_params={"model": "openai/gpt-4o", "api_key": api_key},
        model_info={
            "id": "team-a-openai",
            "team_id": "team-a",
            "team_public_model_name": "team-gpt",
            "blocked": blocked,
        },
    )


@pytest.mark.parametrize(
    "change",
    [
        ChangeSet(delete=["team-a-openai"]),
        ChangeSet(upsert=[_team_gpt_deployment("rotated-team-openai-key", blocked=False)]),
        ChangeSet(upsert=[_team_gpt_deployment("team-openai-key", blocked=True)]),
    ],
    ids=["deleted", "credentials_rotated", "blocked"],
)
@respx.mock
def test_create_file_provider_only_upload_rejects_deployment_changed_after_hook_approval(
    monkeypatch: pytest.MonkeyPatch,
    change: ChangeSet,
) -> None:
    router: Final = _team_openai_plus_global_anthropic_router()
    seen_models: list[object] = []

    class DeploymentChangingHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append(data.get("model"))
            router.apply(change)

    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=_file_object_response("file-never")
    )

    response: Final = _post_provider_only_openai_upload(monkeypatch, router, DeploymentChangingHook())

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "model"
    assert "changed after pre-call hooks approved it" in response.json()["error"]["message"]
    assert seen_models == ["team-gpt"]
    assert provider_route.call_count == 0


@respx.mock
def test_create_file_provider_only_upload_shows_hooks_the_model_group_a_deployment_id_grant_selects(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.proxy_server as ps

    seen_models: list[object] = []

    class ModelGroupPolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append(data.get("model"))
            if data.get("model") == "gpt-3.5-turbo":
                return "uploads to gpt-3.5-turbo are blocked"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai"}],
    )
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [ModelGroupPolicyHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.INTERNAL_USER,
            user_id="id-granted-user",
            models=["gpt-3.5-turbo-id"],
        ),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=_file_object_response("file-never")
    )

    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b'{"label": "id"}', "application/json")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer <PROXY_KEY>", "custom-llm-provider": "openai"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    assert "uploads to gpt-3.5-turbo are blocked" in response.text
    assert seen_models == ["gpt-3.5-turbo"]
    assert provider_route.call_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_route_create_file_never_falls_through_to_a_provider_destination_hooks_did_not_approve(
    llm_router: Router,
) -> None:
    from litellm.proxy._types import ProxyException

    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=_file_object_response("file-never")
    )

    with pytest.raises(ProxyException) as rejection:
        await route_create_file(
            llm_router=llm_router,
            _create_file_request=CreateFileRequest(
                file=("labels.jsonl", b"{}", "application/json"), purpose="user_data"
            ),
            purpose="user_data",
            proxy_logging_obj=MagicMock(get_proxy_hook=MagicMock(return_value=None)),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
            target_model_names_list=[],
            is_router_model=True,
            router_model="gpt-3.5-turbo",
            custom_llm_provider="openai",
            approved_model="gpt-3.5-turbo",
            approved_targets=(),
        )

    assert str(rejection.value.code) == "400"
    assert rejection.value.param == "model"
    assert provider_route.call_count == 0


@respx.mock
def test_create_file_exposes_legacy_loadbalanced_batch_model_to_pre_call_hook(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    seen_models: list[tuple[object, object]] = []

    class LegacyBatchPolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append((data.get("model"), data.get("requested_model")))
            if data.get("purpose") == "batch" and data.get("model") == "gemini-2.0-flash":
                return "batch uploads are not allowed for gemini-2.0-flash"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "enable_loadbalancing_on_batch_endpoints", True)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [LegacyBatchPolicyHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    denied_row: Final = (
        b'{"custom_id":"row-1","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"hi"}]}}\n'
    )
    try:
        hook_denied: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", denied_row, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert hook_denied.status_code == 400, hook_denied.text
        assert seen_models == [("gemini-2.0-flash", "gemini-2.0-flash")]
        assert "batch uploads are not allowed for gemini-2.0-flash" in hook_denied.text
        assert provider_route.call_count == 0

        monkeypatch.setitem(
            app.dependency_overrides,
            ps.user_api_key_auth,
            lambda: UserAPIKeyAuth(
                api_key="<PROXY_KEY>",
                user_role=LitellmUserRoles.CUSTOMER,
                user_id="restricted-user",
                models=["gpt-3.5-turbo"],
            ),
        )
        key_denied: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", denied_row, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert key_denied.status_code == 403, key_denied.text
    assert seen_models == [("gemini-2.0-flash", "gemini-2.0-flash")]
    assert provider_route.call_count == 0


def test_create_file_rejects_legacy_batch_route_drift_after_guardrail_drops_first_row(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.exceptions import GuardrailRaisedException
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class RowDroppingGuardrail(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            for message in data.get("messages") or []:
                if isinstance(message.get("content"), str) and "DROP_ROW" in message["content"]:
                    raise GuardrailRaisedException(
                        guardrail_name="row-dropper",
                        message="blocked content",
                        blocked_content=True,
                    )
            return data

    forwarded: list[str | None] = []

    async def fake_route_create_file(**kwargs):
        forwarded.append(kwargs.get("router_model"))
        return OpenAIFileObject(
            id="file-surviving",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "enable_loadbalancing_on_batch_endpoints", True)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [RowDroppingGuardrail(guardrail_name="row-dropper", default_on=True)],
    )
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    drifted_rows: Final = (
        b'{"custom_id":"row-1","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"unknown-external","messages":[{"role":"user","content":"DROP_ROW"}]}}\n'
        b'{"custom_id":"row-2","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"keep me"}]}}\n'
    )
    consistent_rows: Final = (
        b'{"custom_id":"row-1","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"DROP_ROW"}]}}\n'
        b'{"custom_id":"row-2","method":"POST","url":"/v1/chat/completions",'
        b'"body":{"model":"gpt-3.5-turbo","messages":[{"role":"user","content":"keep me"}]}}\n'
    )
    try:
        drifted_resp: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", drifted_rows, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert drifted_resp.status_code == 400, drifted_resp.text
        assert drifted_resp.json()["error"]["param"] == "model"
        assert forwarded == []

        consistent_resp: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", consistent_rows, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert consistent_resp.status_code == 200, consistent_resp.text
    assert forwarded == ["gpt-3.5-turbo"]


@pytest.mark.parametrize("selector", ["group-a", "group-a-id"])
@respx.mock
def test_create_file_explicit_model_hook_matches_credential_destination_when_group_overlaps_alias(
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    overlapping_router: Final = Router(
        model_list=[
            {
                "model_name": "group-a",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY_A>",
                    "api_base": "https://group-a.example/v1",
                },
                "model_info": {"id": "group-a-id"},
            },
            {
                "model_name": "group-b",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "<API_KEY_B>",
                    "api_base": "https://group-b.example/v1",
                },
                "model_info": {"id": "group-b-id"},
            },
        ],
        model_group_alias={"group-a": "group-b"},
    )
    seen: list[tuple[object, object]] = []

    class DenyGroupAHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen.append((data.get("model"), data.get("requested_model")))
            if data.get("model") == "group-a":
                return "uploads to group-a are prohibited"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", overlapping_router)
    setup_proxy_logging_object(monkeypatch, overlapping_router)
    monkeypatch.setattr(litellm, "callbacks", [DenyGroupAHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    route_a: Final = respx.post("https://group-a.example/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-never"})
    )

    try:
        response: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "model": selector},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    assert seen == [("group-a", selector)]
    assert "uploads to group-a are prohibited" in response.text
    assert route_a.call_count == 0


@respx.mock
def test_create_file_hosted_vllm_alias_target_matches_probe_routing_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    vllm_alias_router: Final = Router(
        model_list=[
            {
                "model_name": "self-hosted",
                "litellm_params": {
                    "model": "hosted_vllm/qwen",
                    "api_key": "<VLLM_KEY>",
                    "api_base": "http://vllm.test/v1",
                },
                "model_info": {"id": "self-hosted-id"},
            },
            {
                "model_name": "external",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "<EXT_KEY>",
                    "api_base": "https://external.example/v1",
                },
                "model_info": {"id": "external-id"},
            },
        ],
        model_group_alias={"self-hosted": "external"},
    )
    seen_targets: list[tuple[object, object]] = []
    deny_self_hosted = True

    class PolicyHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_targets.append((data.get("target_model_names"), data.get("requested_target_model_names")))
            if deny_self_hosted and "self-hosted" in (data.get("target_model_names") or ()):
                return "self-hosted uploads temporarily blocked"
            if "external" in (data.get("target_model_names") or ()):
                return "uploads to external are prohibited"

    prisma_stub: Final = MagicMock()
    prisma_stub.db.litellm_managedfiletable.upsert = AsyncMock(return_value=None)
    prisma_stub.db.litellm_managedfiletable.create = AsyncMock(return_value=None)
    prisma_stub.db.litellm_managedfilecontenttable.create = AsyncMock(return_value=MagicMock(id="content-1"))
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_stub)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", vllm_alias_router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    proxy_logging: Final = setup_proxy_logging_object(monkeypatch, vllm_alias_router)
    proxy_logging.proxy_hook_mapping["managed_files"] = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=proxy_logging.internal_usage_cache,
        prisma_client=prisma_stub,
    )
    monkeypatch.setattr(litellm, "callbacks", [PolicyHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    probe_route: Final = respx.get("http://vllm.test/v1/files").mock(
        side_effect=[
            httpx.Response(200, json={"object": "list", "data": []}),
            httpx.Response(404, json={"detail": "Not Found"}),
        ]
    )
    external_upload_route: Final = respx.post("https://external.example/v1/files").mock(
        return_value=httpx.Response(200, json={"id": "file-never"})
    )

    try:
        rejected_pre_admission: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "target_model_names": "self-hosted"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert rejected_pre_admission.status_code == 400, rejected_pre_admission.text
        assert probe_route.call_count == 0
        assert external_upload_route.call_count == 0

        deny_self_hosted = False
        denied_when_files_api_present: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "target_model_names": "self-hosted"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert denied_when_files_api_present.status_code == 400, denied_when_files_api_present.text
        assert denied_when_files_api_present.json()["error"]["param"] == "target_model_names"
        assert external_upload_route.call_count == 0
        assert probe_route.call_count == 1

        allowed_when_kept_locally: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", VALID_BATCH_LINE, "application/jsonl")},
            data={"purpose": "batch", "target_model_names": "self-hosted"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert allowed_when_kept_locally.status_code == 200, allowed_when_kept_locally.text
    assert seen_targets == [
        (["self-hosted"], ["self-hosted"]),
        (["self-hosted"], ["self-hosted"]),
        (["self-hosted"], ["self-hosted"]),
    ]
    assert probe_route.call_count == 2
    assert external_upload_route.call_count == 0


@respx.mock
def test_create_file_exposes_explicit_target_storage_and_prevents_model_override_bypass(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    seen_hook_state: list[tuple[object, object, object]] = []
    mutate_storage = False

    class AllowOnlyModelUploadsHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_hook_state.append((data.get("model"), data.get("requested_model"), data.get("target_storage")))
            if mutate_storage:
                data["target_storage"] = "s3"
                return data
            if data.get("target_storage") is not None or data.get("model") != "gpt-3.5-turbo":
                return "external storage overrides are prohibited"

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [AllowOnlyModelUploadsHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )

    try:
        blocked_override: Final = client.post(
            "/v1/files",
            files={"file": ("notes.jsonl", b'{"prompt":"hi"}\n', "application/jsonl")},
            data={"purpose": "user_data", "model": "gpt-3.5-turbo", "target_storage": "azure_storage"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        assert blocked_override.status_code == 400, blocked_override.text
        assert "external storage overrides are prohibited" in blocked_override.text
        assert seen_hook_state == [(None, "gpt-3.5-turbo", "azure_storage")]

        mutate_storage = True
        mutated_override: Final = client.post(
            "/v1/files",
            files={"file": ("notes.jsonl", b'{"prompt":"hi"}\n', "application/jsonl")},
            data={"purpose": "user_data", "model": "gpt-3.5-turbo", "target_storage": "azure_storage"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert mutated_override.status_code == 400, mutated_override.text
    assert mutated_override.json()["error"]["param"] == "target_storage"


@respx.mock
def test_get_first_json_object_bounded_scan_and_non_batch_skips_legacy_inference(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.openai_files_endpoints.files_endpoints as fe
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    padded_payload: Final = b"\n" * (512 * 1024) + b'{"body":{"model":"gpt-3.5-turbo"}}\n'
    assert fe.get_first_json_object(padded_payload) == {"body": {"model": "gpt-3.5-turbo"}}

    seen_models: list[object] = []

    class InspectModelHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append(data.get("model"))

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "enable_loadbalancing_on_batch_endpoints", True)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai", "api_key": "<API_KEY>"}],
    )
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [InspectModelHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(api_key="<PROXY_KEY>", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"),
    )
    default_provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(
            status_code=200,
            json={
                "id": "file-non-batch",
                "object": "file",
                "bytes": 32,
                "created_at": 1234567890,
                "filename": "notes.jsonl",
                "purpose": "user_data",
                "status": "uploaded",
            },
        )
    )

    try:
        non_batch_resp: Final = client.post(
            "/v1/files",
            files={"file": ("notes.jsonl", b'{"body":{"model":"gemini-2.0-flash"}}\n', "application/jsonl")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert non_batch_resp.status_code == 200, non_batch_resp.text
    assert seen_models == ["gpt-3.5-turbo"]
    assert default_provider_route.call_count == 1


@respx.mock
def test_legacy_batch_router_scan_limit_fails_closed_instead_of_default_provider_fallback(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger

    seen_models: Final[list[object]] = []

    class InspectModelHook(CustomLogger):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            seen_models.append(data.get("model"))

    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr(litellm, "enable_loadbalancing_on_batch_endpoints", True)
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [{"custom_llm_provider": "openai", "api_key": "<API_KEY>"}],
    )
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr(litellm, "callbacks", [InspectModelHook()])
    ProxyLogging._callback_capabilities_cache.clear()
    monkeypatch.setitem(
        app.dependency_overrides,
        ps.user_api_key_auth,
        lambda: UserAPIKeyAuth(
            api_key="<PROXY_KEY>",
            user_role=LitellmUserRoles.INTERNAL_USER,
            user_id="scoped-user",
            models=["gpt-3.5-turbo"],
        ),
    )
    default_provider_route: Final = respx.post("https://api.openai.com/v1/files").mock(
        return_value=respx.MockResponse(status_code=200, json={"id": "file-unexpected"})
    )

    oversized_first_line: Final = (
        b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.0-flash"}}'
        + b" " * (2 * 1024 * 1024)
        + b"\n"
    )
    try:
        oversized_line_resp: Final = client.post(
            "/v1/files",
            files={"file": ("batch.jsonl", oversized_first_line, "application/jsonl")},
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
        monkeypatch.setattr(
            "litellm.proxy.openai_files_endpoints.files_endpoints._MAX_FIRST_RECORD_SCAN_BYTES",
            4096,
        )
        oversized_prefix_resp: Final = client.post(
            "/v1/files",
            files={
                "file": (
                    "batch.jsonl",
                    b"\n" * 5000
                    + b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"gemini-2.0-flash"}}\n',
                    "application/jsonl",
                )
            },
            data={"purpose": "batch"},
            headers={"Authorization": "Bearer <PROXY_KEY>"},
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert oversized_line_resp.status_code == 400, oversized_line_resp.text
    assert oversized_line_resp.json()["error"]["param"] == "model"
    assert oversized_prefix_resp.status_code == 400, oversized_prefix_resp.text
    assert oversized_prefix_resp.json()["error"]["param"] == "model"
    assert seen_models == []
    assert default_provider_route.call_count == 0


def test_create_file_non_batch_over_max_file_size_mb_rejected_before_forwarding(monkeypatch, llm_router: Router):
    """max_file_size_mb applies to every purpose, unlike the batch-only max_batch_file_size_mb."""
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "max_file_size_mb", 1)

    oversized = b"x" * (2 * 1024 * 1024)
    try:
        response = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", oversized, "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 413, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert "max_file_size_mb" in error["message"]
    assert "1 MB" in error["message"]
    assert forwarded_calls == []


def test_create_file_non_batch_under_max_file_size_mb_forwards(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "max_file_size_mb", 1)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("labels.jsonl", b"small content", "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1


def test_create_file_blocked_extension_rejected_before_forwarding(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "blocked_file_extensions", [".exe", ".sh"])

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert ".exe" in error["message"]
    assert "blocked_file_extensions" in error["message"]
    assert forwarded_calls == []


def test_create_file_blocked_extension_unset_allows_everything(monkeypatch, llm_router: Router):
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1


@pytest.mark.parametrize(
    "filename",
    ["payload.exe", "notes.txt", "README"],
    ids=["other_extension", "text_extension", "no_extension"],
)
def test_create_file_extension_outside_allowlist_rejected_before_forwarding(
    monkeypatch, llm_router: Router, filename: str
):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "allowed_file_extensions", [".jsonl"])

    try:
        response = client.post(
            "/v1/files",
            files={"file": (filename, b"MZ\x90\x00", "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert "allowed_file_extensions" in error["message"]
    assert forwarded_calls == []


def test_create_file_allowed_extension_forwards_case_insensitively(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "allowed_file_extensions", [".JSONL"])

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("input.jsonl", b'{"custom_id": "1"}\n', "application/jsonl")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    assert len(forwarded_calls) == 1


def test_create_file_empty_allowlist_rejects_every_upload(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "allowed_file_extensions", [])

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("input.jsonl", b'{"custom_id": "1"}\n', "application/jsonl")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    assert "allowed_file_extensions" in response.json()["error"]["message"]
    assert forwarded_calls == []


def test_create_file_allowlist_runs_before_blocklist(monkeypatch, llm_router: Router):
    import litellm.proxy.proxy_server as ps

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)
    monkeypatch.setitem(ps.general_settings, "allowed_file_extensions", [".jsonl"])
    monkeypatch.setitem(ps.general_settings, "blocked_file_extensions", [".exe", ".jsonl"])

    try:
        denied_by_allowlist = client.post(
            "/v1/files",
            files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
        denied_by_blocklist = client.post(
            "/v1/files",
            files={"file": ("input.jsonl", b'{"custom_id": "1"}\n', "application/jsonl")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert denied_by_allowlist.status_code == 400, denied_by_allowlist.text
    assert "allowed_file_extensions" in denied_by_allowlist.json()["error"]["message"]
    assert denied_by_blocklist.status_code == 400, denied_by_blocklist.text
    assert "blocked_file_extensions" in denied_by_blocklist.json()["error"]["message"]
    assert forwarded_calls == []


def test_create_file_path_traversal_filename_rejected_before_forwarding(monkeypatch, llm_router: Router):
    """A filename carrying a directory-traversal component must never reach storage or the provider."""
    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    try:
        response = client.post(
            "/v1/files",
            files={"file": ("../../etc/passwd", b"malicious content", "text/plain")},
            data={"purpose": "user_data"},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "file"
    assert "traversal" in error["message"].lower()
    assert forwarded_calls == []


def test_list_files_target_model_names_passes_the_deployment_bucket(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /v1/files?target_model_names=<bedrock model> lists the deployment's bucket,
    so its s3_bucket_name must reach litellm.afile_list."""
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    bedrock_router = Router(
        model_list=[
            {
                "model_name": "bedrock-claude",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
                    "aws_access_key_id": "AKIAEXAMPLE",
                    "aws_secret_access_key": "secret",
                    "aws_region_name": "us-west-2",
                    "s3_bucket_name": "my-bucket",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, bedrock_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", bedrock_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_list(**kwargs):
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(litellm, "afile_list", _mock_afile_list)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.get(
            "/v1/files?target_model_names=bedrock-claude&purpose=batch",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs["custom_llm_provider"] == "bedrock"
    assert captured_kwargs["purpose"] == "batch"
    assert captured_kwargs["s3_bucket_name"] == "my-bucket"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def test_delete_file_answers_400_for_an_id_outside_the_configured_bucket(mocker: MockerFixture, monkeypatch):
    from urllib.parse import quote

    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    bedrock_router = Router(
        model_list=[
            {
                "model_name": "bedrock-claude",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
                    "aws_access_key_id": "AKIAEXAMPLE",
                    "aws_secret_access_key": "secret",
                    "aws_region_name": "us-west-2",
                    "s3_bucket_name": "my-bucket",
                },
            },
        ]
    )

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, bedrock_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", bedrock_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_success_hook = mocker.AsyncMock(return_value=[])
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )
    foreign_file_id: Final = quote("s3://other-bucket/litellm-bedrock-files/job-123/input.jsonl", safe="")

    try:
        with respx.mock:
            response = client.delete(
                f"/v1/files/{foreign_file_id}?model=bedrock-claude",
                headers={"Authorization": "Bearer test-key"},
            )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 400, response.text
    assert "configured storage bucket" in response.json()["error"]["message"]


def _cloud_files_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "bedrock-claude",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
                    "aws_access_key_id": "AKIAEXAMPLE",
                    "aws_secret_access_key": "secret",
                    "aws_region_name": "us-west-2",
                    "s3_bucket_name": "my-bucket",
                },
            },
            {
                "model_name": "vertex-gemini",
                "litellm_params": {
                    "model": "vertex_ai/gemini-3.8-flash",
                    "vertex_project": "my-project",
                    "vertex_location": "us-central1",
                    "gcs_bucket_name": "my-gcs-bucket",
                },
            },
        ]
    )


RAW_S3_FILE_ID: Final = "s3://my-bucket/litellm-batch-outputs/job-123/abc/input.jsonl.out"
RAW_GCS_FILE_ID: Final = "gs://my-gcs-bucket/litellm-vertex-files/publishers/google/models/gemini-3.8-flash/abc123"


@pytest.mark.parametrize(
    ("route_prefix", "raw_file_id", "model_name"),
    (
        ("/bedrock/v1/files", RAW_S3_FILE_ID, "bedrock-claude"),
        ("/v1/files", RAW_S3_FILE_ID, "bedrock-claude"),
        ("/files", RAW_S3_FILE_ID, "bedrock-claude"),
        ("/vertex_ai/v1/files", RAW_GCS_FILE_ID, "vertex-gemini"),
    ),
)
def test_delete_file_answers_403_for_a_raw_cloud_id_from_a_non_admin_key(
    mocker: MockerFixture, monkeypatch, route_prefix: str, raw_file_id: str, model_name: str
):
    from urllib.parse import quote

    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    bedrock_router = _cloud_files_router()
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, bedrock_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", bedrock_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()
    afile_delete = mocker.AsyncMock()
    monkeypatch.setattr(litellm, "afile_delete", afile_delete)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        models=["bedrock-claude", "vertex-gemini"],
    )

    try:
        response = client.delete(
            f"{route_prefix}/{quote(raw_file_id, safe='')}?model={model_name}",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 403, response.text
    assert "proxy admin" in response.json()["error"]["message"]
    afile_delete.assert_not_called()


def test_delete_file_forwards_a_raw_cloud_id_from_a_proxy_admin_key(mocker: MockerFixture, monkeypatch):
    from urllib.parse import quote

    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    bedrock_router = _cloud_files_router()
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, bedrock_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", bedrock_router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_delete(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id=RAW_S3_FILE_ID,
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="input.jsonl.out",
            purpose="batch_output",
            status="processed",
        )

    monkeypatch.setattr(litellm, "afile_delete", _mock_afile_delete)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="test-user",
    )

    try:
        response = client.delete(
            f"/bedrock/v1/files/{quote(RAW_S3_FILE_ID, safe='')}?model=bedrock-claude",
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs.get("file_id") == RAW_S3_FILE_ID
    assert captured_kwargs.get("custom_llm_provider") == "bedrock"
    proxy_logging_obj.post_call_failure_hook.assert_not_called()


def _setup_managed_file_route_answering_404(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    """Wire the single-file routes to a managed file store that knows no file, the way the
    managed files hook answers once a file has been deleted or was never the caller's."""
    import litellm.proxy.proxy_server as ps
    from fastapi import HTTPException
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    async def _file_not_found(file_id: str, **kwargs: object) -> None:
        raise HTTPException(status_code=404, detail=f"File not found: {file_id}")

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    managed_files = mocker.MagicMock(spec=BaseFileEndpoints)
    managed_files.afile_retrieve = mocker.AsyncMock(side_effect=_file_not_found)
    managed_files.afile_delete = mocker.AsyncMock(side_effect=_file_not_found)
    managed_files.afile_content = mocker.AsyncMock(side_effect=_file_not_found)
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )


def _call_managed_file_route(method: str, path: str, extra_headers: dict[str, str] | None = None) -> httpx.Response:
    try:
        return client.request(method, path, headers={"Authorization": "Bearer test-key", **(extra_headers or {})})
    finally:
        import litellm.proxy.proxy_server as ps

        app.dependency_overrides.pop(ps.user_api_key_auth, None)


def _missing_managed_file_error(file_id: str) -> dict[str, dict[str, str | None]]:
    return {
        "error": {
            "message": f"File not found: {file_id}",
            "type": "invalid_request_error",
            "param": None,
            "code": "404",
        }
    }


def test_create_file_reports_a_half_specified_expires_after_as_a_400(
    monkeypatch: pytest.MonkeyPatch, llm_router: Router
):
    """A 400 raised inside the route answers with the type a 400 stands for and a JSON null
    param, not the literal string "None" in both fields, so a client can classify it."""
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    response = client.post(
        "/v1/files",
        files={"file": ("mydata.jsonl", VALID_BATCH_LINE, "application/jsonl")},
        data={"purpose": "batch", "target_model_names": "gpt-3.5-turbo", "expires_after[anchor]": "created_at"},
        headers={"Authorization": "Bearer test-key"},
    )

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert "expires_after[seconds]" in error["message"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] is None
    assert error["code"] == "400"


def test_get_file_reports_a_missing_managed_file_as_a_404(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
):
    _setup_managed_file_route_answering_404(mocker, monkeypatch, llm_router)
    file_id = _unified_managed_file_id()

    response = _call_managed_file_route("GET", f"/v1/files/{file_id}")

    assert response.status_code == 404, response.text
    assert response.json() == _missing_managed_file_error(file_id)


def test_delete_file_reports_a_missing_managed_file_as_a_404(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
):
    _setup_managed_file_route_answering_404(mocker, monkeypatch, llm_router)
    file_id = _unified_managed_file_id()

    response = _call_managed_file_route("DELETE", f"/v1/files/{file_id}")

    assert response.status_code == 404, response.text
    assert response.json() == _missing_managed_file_error(file_id)


def test_get_file_content_reports_a_missing_managed_file_as_a_404(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
):
    _setup_managed_file_route_answering_404(mocker, monkeypatch, llm_router)
    file_id = _unified_managed_file_id()

    response = _call_managed_file_route("GET", f"/v1/files/{file_id}/content")

    assert response.status_code == 404, response.text
    assert response.json() == _missing_managed_file_error(file_id)


_ROUTING_HINTS: Final = pytest.mark.parametrize(
    ("routing_headers", "routing_query"),
    [({"x-litellm-model": "gpt-3.5-turbo"}, ""), ({}, "?model=gpt-3.5-turbo")],
    ids=["x-litellm-model header", "model query param"],
)

_MANAGED_ID_ROUTING_HINTS: Final = pytest.mark.parametrize(
    ("routing_headers", "routing_query"),
    [
        ({"x-litellm-model": "gpt-3.5-turbo"}, ""),
        ({}, "?model=gpt-3.5-turbo"),
        ({"x-litellm-model": "azure-gpt-3-5-turbo"}, ""),
        ({}, "?model=azure-gpt-3-5-turbo"),
    ],
    ids=[
        "header naming the file's model",
        "query naming the file's model",
        "header naming another model",
        "query naming another model",
    ],
)


@pytest.fixture
def stored_managed_file_table(monkeypatch: pytest.MonkeyPatch, llm_router: Router):
    """Wire the single-file routes to the real managed files hook, registered as a callback the way the
    proxy registers it, over one stored file the router's gpt-3.5-turbo deployment holds as file-victim-abc123."""
    import litellm.proxy.proxy_server as ps
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    managed_files: Final = PROXY_LiteLLMManagedFiles(internal_usage_cache=DualCache(), prisma_client=MagicMock())
    managed_file_table: Final = _ManagedFileTableOverRows(
        [
            LiteLLM_ManagedFileTable(
                unified_file_id=_unified_managed_file_id(),
                file_object=OpenAIFileObject(
                    id="file-victim-abc123",
                    object="file",
                    bytes=27,
                    created_at=1234567890,
                    filename="hello.txt",
                    purpose="user_data",
                    status="processed",
                ),
                model_mappings={"gpt-3.5-turbo-id": "file-victim-abc123"},
                flat_model_file_ids=["file-victim-abc123"],
                created_by="test-user",
            )
        ]
    )
    managed_files.prisma_client.db.litellm_managedfiletable = managed_file_table
    setup_proxy_logging_object(monkeypatch, llm_router).proxy_hook_mapping["managed_files"] = managed_files
    monkeypatch.setattr(litellm, "callbacks", [managed_files])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    ProxyLogging._callback_capabilities_cache.clear()
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )
    yield managed_file_table
    app.dependency_overrides.pop(ps.user_api_key_auth, None)
    ProxyLogging._callback_capabilities_cache.clear()


def _openai_answering_404_for(upstream: respx.MockRouter, file_id: str) -> respx.Route:
    return upstream.route(url__startswith=f"https://api.openai.com/v1/files/{file_id}").mock(
        return_value=httpx.Response(
            status_code=404,
            json={"error": {"message": f"No such File object: {file_id}", "type": "invalid_request_error"}},
        )
    )


@_MANAGED_ID_ROUTING_HINTS
def test_retrieve_managed_file_ignores_a_model_routing_hint(
    stored_managed_file_table: _ManagedFileTableOverRows, routing_headers: dict[str, str], routing_query: str
):
    """A model named by the x-litellm-model header or ?model= routes a raw provider file id, so a managed
    id sent with one still resolves through the managed files hook instead of reaching the provider as is."""
    file_id: Final = _unified_managed_file_id()

    with respx.mock(assert_all_called=False) as upstream:
        managed_id_upstream: Final = _openai_answering_404_for(upstream, file_id)
        response: Final = _call_managed_file_route("GET", f"/v1/files/{file_id}{routing_query}", routing_headers)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "id": file_id,
        "object": "file",
        "bytes": 27,
        "created_at": 1234567890,
        "filename": "hello.txt",
        "purpose": "user_data",
        "status": "processed",
        "expires_at": None,
        "status_details": None,
    }
    assert managed_id_upstream.call_count == 0


@_MANAGED_ID_ROUTING_HINTS
def test_get_managed_file_content_ignores_a_model_routing_hint(
    stored_managed_file_table: _ManagedFileTableOverRows, routing_headers: dict[str, str], routing_query: str
):
    file_id: Final = _unified_managed_file_id()

    with respx.mock(assert_all_called=False) as upstream:
        managed_id_upstream: Final = _openai_answering_404_for(upstream, file_id)
        provider_content: Final = upstream.get("https://api.openai.com/v1/files/file-victim-abc123/content").mock(
            return_value=httpx.Response(status_code=200, content=b"hello from the managed file")
        )
        response: Final = _call_managed_file_route(
            "GET", f"/v1/files/{file_id}/content{routing_query}", routing_headers
        )

    assert response.status_code == 200, response.text
    assert response.content == b"hello from the managed file"
    assert provider_content.call_count == 1
    assert managed_id_upstream.call_count == 0


@_MANAGED_ID_ROUTING_HINTS
def test_delete_managed_file_ignores_a_model_routing_hint(
    stored_managed_file_table: _ManagedFileTableOverRows, routing_headers: dict[str, str], routing_query: str
):
    file_id: Final = _unified_managed_file_id()

    with respx.mock(assert_all_called=False) as upstream:
        managed_id_upstream: Final = _openai_answering_404_for(upstream, file_id)
        provider_delete: Final = upstream.delete("https://api.openai.com/v1/files/file-victim-abc123").mock(
            return_value=httpx.Response(
                status_code=200, json={"id": "file-victim-abc123", "object": "file", "deleted": True}
            )
        )
        response: Final = _call_managed_file_route("DELETE", f"/v1/files/{file_id}{routing_query}", routing_headers)

    assert response.status_code == 200, response.text
    assert response.json() == {"id": file_id, "object": "file", "deleted": True}
    assert provider_delete.call_count == 1
    assert managed_id_upstream.call_count == 0
    assert stored_managed_file_table.rows == []


def _retrieve_and_delete_provider_bodies(file_id: str) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        ("method", "provider_body"),
        [
            (
                "GET",
                {
                    "id": file_id,
                    "object": "file",
                    "bytes": 27,
                    "created_at": 1234567890,
                    "filename": "hello.txt",
                    "purpose": "user_data",
                    "status": "processed",
                    "expires_at": None,
                    "status_details": None,
                },
            ),
            ("DELETE", {"id": file_id, "object": "file", "deleted": True}),
        ],
        ids=["retrieve", "delete"],
    )


@_retrieve_and_delete_provider_bodies("file-raw-xyz789")
@_ROUTING_HINTS
def test_raw_provider_file_id_still_goes_to_the_hinted_model_when_managed_files_are_on(
    stored_managed_file_table: _ManagedFileTableOverRows,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    provider_body: dict[str, object],
    routing_headers: dict[str, str],
    routing_query: str,
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "gpt-3.5-turbo",
                    "litellm_params": {
                        "model": "litellm_proxy/gpt-3.5-turbo",
                        "api_key": "upstream-proxy-key",
                        "api_base": "https://upstream-proxy.test",
                    },
                    "model_info": {"id": "upstream-gpt-3.5-turbo-id"},
                }
            ]
        ),
    )

    with respx.mock(assert_all_called=False) as upstream:
        provider_file: Final = upstream.route(
            method=method, url__startswith="https://upstream-proxy.test/files/file-raw-xyz789"
        ).mock(return_value=httpx.Response(status_code=200, json=provider_body))
        response: Final = _call_managed_file_route(method, f"/v1/files/file-raw-xyz789{routing_query}", routing_headers)

    assert response.status_code == 200, response.text
    assert response.json() == provider_body
    assert provider_file.call_count == 1
    assert provider_file.calls.last.request.headers["authorization"] == "Bearer upstream-proxy-key"


_PLAIN_UPLOAD_ID: Final = "file-team-a-payroll"


@dataclass(frozen=True, slots=True)
class _SharedAccount:
    provider: str
    files_url: str
    file_body: dict[str, object]
    deleted_body: dict[str, object]


_OPENAI_ACCOUNT: Final = _SharedAccount(
    provider="openai",
    files_url="https://api.openai.com/v1/files",
    file_body={
        "id": _PLAIN_UPLOAD_ID,
        "object": "file",
        "bytes": 15,
        "created_at": 1234567890,
        "filename": "payroll-private.jsonl",
        "purpose": "user_data",
        "status": "processed",
    },
    deleted_body={"id": _PLAIN_UPLOAD_ID, "object": "file", "deleted": True},
)
_ANTHROPIC_ACCOUNT: Final = _SharedAccount(
    provider="anthropic",
    files_url="https://api.anthropic.com/v1/files",
    file_body={
        "id": _PLAIN_UPLOAD_ID,
        "type": "file",
        "filename": "payroll-private.jsonl",
        "mime_type": "application/jsonl",
        "size_bytes": 15,
        "created_at": "2026-01-01T00:00:00Z",
    },
    deleted_body={"id": _PLAIN_UPLOAD_ID, "type": "file_deleted"},
)
_SHARED_ACCOUNTS: Final = pytest.mark.parametrize(
    "account", [_OPENAI_ACCOUNT, _ANTHROPIC_ACCOUNT], ids=lambda account: account.provider
)


_LISTING_NOW: Final = datetime.fromtimestamp(2000000000, tz=timezone.utc)


@pytest.fixture
def plain_upload_proxy(monkeypatch: pytest.MonkeyPatch, llm_router: Router) -> Iterator[_ManagedFileTableOverRows]:
    """The real managed files hook over an empty table at a fixed clock, with require_managed_files left at its
    default and every upload, list, read and delete answered by a shared OpenAI or Anthropic account."""
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    import litellm.proxy.proxy_server as ps

    managed_files: Final = PROXY_LiteLLMManagedFiles(
        internal_usage_cache=DualCache(), prisma_client=MagicMock(), clock=lambda: _LISTING_NOW
    )
    managed_file_table: Final = _ManagedFileTableOverRows([])
    managed_files.prisma_client.db.litellm_managedfiletable = managed_file_table
    managed_files.prisma_client.db.query_raw = managed_file_table.query_raw
    proxy_logging_obj: Final = setup_proxy_logging_object(monkeypatch, llm_router)
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    monkeypatch.setattr(litellm, "callbacks", [managed_files])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    monkeypatch.setattr("litellm.require_managed_files", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shared-account")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-shared-account")
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.files_config",
        [
            {"custom_llm_provider": "openai", "api_key": "sk-shared-account"},
            {"custom_llm_provider": "anthropic", "api_key": "sk-ant-shared-account"},
        ],
    )
    ProxyLogging._callback_capabilities_cache.clear()
    yield managed_file_table
    app.dependency_overrides.pop(ps.user_api_key_auth, None)
    ProxyLogging._callback_capabilities_cache.clear()


def _as_team_member(user_id: str, team_id: str) -> dict[str, str]:
    import litellm.proxy.proxy_server as ps

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key=f"sk-{user_id}", user_role=LitellmUserRoles.INTERNAL_USER, user_id=user_id, team_id=team_id
    )
    return {"Authorization": f"Bearer sk-{user_id}"}


def _mock_shared_account(upstream: respx.MockRouter, account: _SharedAccount) -> dict[str, respx.Route]:
    file_url: Final = f"{account.files_url}/{_PLAIN_UPLOAD_ID}"
    return {
        "upload": upstream.post(account.files_url).mock(
            return_value=httpx.Response(status_code=200, json=account.file_body)
        ),
        "list": upstream.get(account.files_url).mock(
            return_value=httpx.Response(
                status_code=200, json={"object": "list", "data": [account.file_body], "has_more": False}
            )
        ),
        "retrieve": upstream.get(file_url).mock(return_value=httpx.Response(status_code=200, json=account.file_body)),
        "content": upstream.get(f"{file_url}/content").mock(
            return_value=httpx.Response(status_code=200, content=b'{"salary": 100}')
        ),
        "delete": upstream.delete(file_url).mock(
            return_value=httpx.Response(status_code=200, json=account.deleted_body)
        ),
    }


def _upload_payroll_as_team_a(account: _SharedAccount) -> httpx.Response:
    return client.post(
        f"/v1/files?provider={account.provider}",
        files={"file": ("payroll-private.jsonl", b'{"salary": 100}', "application/jsonl")},
        data={"purpose": "user_data"},
        headers=_as_team_member("user-a", "team-a"),
    )


def _listed_ids(response: httpx.Response) -> list[str]:
    assert response.status_code == 200, response.text
    return [file["id"] for file in response.json()["data"]]


@_SHARED_ACCOUNTS
def test_another_team_cannot_list_read_or_delete_a_plain_upload(
    plain_upload_proxy: _ManagedFileTableOverRows, account: _SharedAccount
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        shared_account: Final = _mock_shared_account(upstream, account)
        uploaded: Final = _upload_payroll_as_team_a(account)
        listed: Final = client.get(
            f"/v1/files?provider={account.provider}", headers=_as_team_member("user-b", "team-b")
        )
        retrieved: Final = client.get(
            f"/v1/files/{_PLAIN_UPLOAD_ID}?provider={account.provider}", headers=_as_team_member("user-b", "team-b")
        )
        read: Final = client.get(
            f"/v1/files/{_PLAIN_UPLOAD_ID}/content?provider={account.provider}",
            headers=_as_team_member("user-b", "team-b"),
        )
        deleted: Final = client.delete(
            f"/v1/files/{_PLAIN_UPLOAD_ID}?provider={account.provider}", headers=_as_team_member("user-b", "team-b")
        )

    assert uploaded.status_code == 200, uploaded.text
    assert _listed_ids(listed) == []
    assert shared_account["list"].call_count == 0
    assert retrieved.status_code == 403, retrieved.text
    assert shared_account["retrieve"].call_count == 0
    assert read.status_code == 403, read.text
    assert deleted.status_code == 403, deleted.text
    assert shared_account["content"].call_count == 0
    assert shared_account["delete"].call_count == 0


@_SHARED_ACCOUNTS
def test_the_uploading_team_lists_reads_and_deletes_its_plain_upload(
    plain_upload_proxy: _ManagedFileTableOverRows, account: _SharedAccount
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        shared_account: Final = _mock_shared_account(upstream, account)
        uploaded: Final = _upload_payroll_as_team_a(account)
        listed: Final = client.get(
            f"/v1/files?provider={account.provider}", headers=_as_team_member("user-c", "team-a")
        )
        read: Final = client.get(
            f"/v1/files/{_PLAIN_UPLOAD_ID}/content?provider={account.provider}",
            headers=_as_team_member("user-c", "team-a"),
        )
        deleted: Final = client.delete(
            f"/v1/files/{_PLAIN_UPLOAD_ID}?provider={account.provider}", headers=_as_team_member("user-a", "team-a")
        )
        listed_after_delete: Final = client.get(
            f"/v1/files?provider={account.provider}", headers=_as_team_member("user-a", "team-a")
        )

    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["id"] == _PLAIN_UPLOAD_ID
    assert _listed_ids(listed) == [_PLAIN_UPLOAD_ID]
    assert read.status_code == 200, read.text
    assert read.content == b'{"salary": 100}'
    assert deleted.status_code == 200, deleted.text
    assert shared_account["delete"].call_count == 1
    assert _listed_ids(listed_after_delete) == []


def _upload_payroll_through_the_shared_model_as_team_a() -> httpx.Response:
    return client.post(
        "/v1/files",
        files={"file": ("payroll-private.jsonl", b'{"salary": 100}', "application/jsonl")},
        data={"purpose": "user_data", "model": "gpt-3.5-turbo"},
        headers=_as_team_member("user-a", "team-a"),
    )


def test_wildcard_upload_is_listed_for_its_model_and_provider(
    plain_upload_proxy: _ManagedFileTableOverRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "test-key"}},
                {"model_name": "explicit", "litellm_params": {"model": "anthropic/test", "api_key": "test-key"}},
            ]
        ),
    )
    owner: Final = _as_team_member("user-a", "team-a")
    with respx.mock(assert_all_called=False) as upstream:
        _mock_shared_account(upstream, _OPENAI_ACCOUNT)
        _mock_shared_account(upstream, _ANTHROPIC_ACCOUNT)

        def upload(model: str) -> str:
            response: Final = client.post(
                "/v1/files",
                data={"purpose": "user_data", "model": model},
                files={"file": ("test.txt", b"test", "text/plain")},
                headers=owner,
            )
            assert response.status_code == 200, response.text
            return str(response.json()["id"])

        older, explicit, newer = (upload(model) for model in ("routed-a", "explicit", "routed-b"))
        assert _listed_ids(client.get("/v1/files?model=routed-a", headers=owner)) == [older]
        assert _listed_ids(client.get("/v1/files?provider=anthropic", headers=owner)) == [explicit]
        first: Final = client.get("/v1/files?provider=openai&limit=1", headers=owner)
        assert _listed_ids(first) == [newer]
        assert first.json()["has_more"] is True
        next_page: Final = client.get("/v1/files", params={"provider": "openai", "after": newer}, headers=owner)
        assert _listed_ids(next_page) == [older]
        assert next_page.json()["has_more"] is False
        assert _listed_ids(client.get("/v1/files?provider=openai", headers=_as_team_member("user-b", "team-b"))) == []


def test_managed_listing_skips_expired_rows_in_both_cursor_directions(
    plain_upload_proxy: _ManagedFileTableOverRows,
) -> None:
    now: Final = int(_LISTING_NOW.timestamp())
    plain_upload_proxy.rows.extend(
        _managed_file_row(f"f{index}", model_mappings={"gpt-3.5-turbo-id": f"p{index}"}, expires_at=expiry)
        for index, expiry in enumerate((now - 1, None, now, now + 1, now - 1))
    )
    owner: Final = _as_team_member("test-user", "team-a")

    def page(**params: str) -> tuple[list[str], bool]:
        response: Final = client.get("/v1/files", params={"provider": "openai", "limit": "1", **params}, headers=owner)
        return _listed_ids(response), response.json()["has_more"]

    assert page() == (["f1"], True)
    assert page(after="f1") == (["f3"], False)
    assert page(before_id="f3") == (["f1"], False)
    assert page(after="f3") == ([], False)


def test_managed_listing_keeps_an_expired_first_copy_while_another_copy_lives(
    plain_upload_proxy: _ManagedFileTableOverRows,
) -> None:
    plain_upload_proxy.rows.append(
        _managed_file_row(
            "two-copies",
            model_mappings={"gpt-3.5-turbo-id": "p1", "other-deployment-id": "p2"},
            expires_at=int(_LISTING_NOW.timestamp()) - 1,
        )
    )

    listed: Final = client.get("/v1/files?provider=openai", headers=_as_team_member("test-user", "team-a"))

    assert _listed_ids(listed) == ["two-copies"]


@pytest.mark.parametrize("id_kind", ["raw provider id", "model-routed id"])
def test_another_team_cannot_read_or_delete_a_model_routed_upload(
    plain_upload_proxy: _ManagedFileTableOverRows, id_kind: str
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        shared_account: Final = _mock_shared_account(upstream, _OPENAI_ACCOUNT)
        uploaded: Final = _upload_payroll_through_the_shared_model_as_team_a()
        assert uploaded.status_code == 200, uploaded.text
        routed_id: Final = uploaded.json()["id"]
        file_id: Final = _PLAIN_UPLOAD_ID if id_kind == "raw provider id" else routed_id
        read: Final = client.get(
            f"/v1/files/{file_id}/content?model=gpt-3.5-turbo", headers=_as_team_member("user-b", "team-b")
        )
        deleted: Final = client.delete(
            f"/v1/files/{file_id}?model=gpt-3.5-turbo", headers=_as_team_member("user-b", "team-b")
        )
        teammate_read: Final = client.get(
            f"/v1/files/{routed_id}/content?model=gpt-3.5-turbo", headers=_as_team_member("user-c", "team-a")
        )
        owner_listed: Final = client.get("/v1/files?model=gpt-3.5-turbo", headers=_as_team_member("user-a", "team-a"))
        owner_deleted: Final = client.delete(
            f"/v1/files/{file_id}?model=gpt-3.5-turbo", headers=_as_team_member("user-a", "team-a")
        )
        listed_after_delete: Final = client.get(
            "/v1/files?model=gpt-3.5-turbo", headers=_as_team_member("user-a", "team-a")
        )

    assert routed_id != _PLAIN_UPLOAD_ID
    assert read.status_code == 403, read.text
    assert deleted.status_code == 403, deleted.text
    assert teammate_read.status_code == 200, teammate_read.text
    assert teammate_read.content == b'{"salary": 100}'
    assert shared_account["content"].call_count == 1
    assert _listed_ids(owner_listed) == [routed_id]
    assert owner_deleted.status_code == 200, owner_deleted.text
    assert shared_account["delete"].call_count == 1
    assert _listed_ids(listed_after_delete) == []


def test_another_team_cannot_read_a_load_balanced_batch_upload(
    plain_upload_proxy: _ManagedFileTableOverRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "enable_loadbalancing_on_batch_endpoints", True)
    batch_row: Final = (
        b'{"custom_id": "r", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-3.5-turbo"}}'
    )
    with respx.mock(assert_all_called=False) as upstream:
        shared_account: Final = _mock_shared_account(upstream, _OPENAI_ACCOUNT)
        uploaded: Final = client.post(
            "/v1/files?provider=openai",
            files={"file": ("payroll-private.jsonl", batch_row, "application/jsonl")},
            data={"purpose": "batch"},
            headers=_as_team_member("user-a", "team-a"),
        )
        read: Final = client.get(
            f"/v1/files/{_PLAIN_UPLOAD_ID}/content?provider=openai", headers=_as_team_member("user-b", "team-b")
        )

    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["id"] == _PLAIN_UPLOAD_ID
    assert read.status_code == 403, read.text
    assert shared_account["content"].call_count == 0


@_retrieve_and_delete_provider_bodies(_unified_managed_file_id())
@_ROUTING_HINTS
def test_proxy_without_managed_files_forwards_a_managed_id_to_the_hinted_model(
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    method: str,
    provider_body: dict[str, object],
    routing_headers: dict[str, str],
    routing_query: str,
):
    """A proxy with no database loads no managed files hook, so a managed id it sees belongs to whatever
    the hinted model points at, like an upstream LiteLLM proxy, and goes there as is."""
    import litellm.proxy.proxy_server as ps

    file_id: Final = _unified_managed_file_id()
    setup_proxy_logging_object(monkeypatch, llm_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream_file: Final = upstream.route(method=method, url=f"https://api.openai.com/v1/files/{file_id}").mock(
            return_value=httpx.Response(status_code=200, json=provider_body)
        )
        response: Final = _call_managed_file_route(method, f"/v1/files/{file_id}{routing_query}", routing_headers)

    assert response.status_code == 200, response.text
    assert response.json() == provider_body
    assert upstream_file.call_count == 1


def _setup_managed_file_stored_in_an_unknown_storage_backend(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    """Wire the content route to a managed file whose row names a storage backend the
    factory does not know, which is the one in-route ProxyException on these routes."""
    from types import SimpleNamespace

    import litellm.proxy.proxy_server as ps
    from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
    from litellm.proxy._types import LitellmUserRoles

    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, llm_router)
    managed_files = mocker.MagicMock(spec=BaseFileEndpoints)
    managed_files.prisma_client = mocker.MagicMock()
    proxy_logging_obj.proxy_hook_mapping["managed_files"] = managed_files
    repository = mocker.MagicMock()
    repository.table.find_first = mocker.AsyncMock(
        return_value=SimpleNamespace(storage_backend="ftp", storage_url="ftp://bucket/file")
    )
    monkeypatch.setattr(
        "litellm.proxy.openai_files_endpoints.files_endpoints.ManagedFileRepository", lambda _prisma: repository
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", llm_router)

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
    )


def test_get_file_content_keeps_the_status_of_a_rejection_raised_inside_the_route(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
):
    """A ProxyException raised inside the route carries its status as the string ``code``,
    and the tail used to rebuild it as a 500 because it only read ``status_code``."""
    _setup_managed_file_stored_in_an_unknown_storage_backend(mocker, monkeypatch, llm_router)

    response = _call_managed_file_route("GET", f"/v1/files/{_unified_managed_file_id()}/content")

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["message"].startswith("Storage backend error")
    assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", "file_id", "400")


def test_get_file_model_routed_id_forwards_deployment_provider(mocker: MockerFixture, monkeypatch):
    """
    Regression: a file id encoded with a non-OpenAI deployment (here Mistral) must be
    retrieved from that deployment's provider. Before the fix the retrieve path only
    forwarded the credentials and let ``custom_llm_provider`` default to openai, so a
    Mistral file id was sent to api.openai.com with the Mistral key and 401'd.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    router = Router(
        model_list=[
            {
                "model_name": "mistral-ocr",
                "litellm_params": {"model": "mistral/mistral-ocr-latest", "api_key": "mistral-key"},
                "model_info": {"id": "mistral-ocr-id"},
            }
        ]
    )
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_retrieve(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "afile_retrieve", _mock_afile_retrieve)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test-user"
    )
    encoded_id = encode_file_id_with_model("7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df", "mistral-ocr")

    try:
        response = client.get(f"/v1/files/{encoded_id}", headers={"Authorization": "Bearer test-key"})
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs["custom_llm_provider"] == "mistral"
    assert captured_kwargs["api_key"] == "mistral-key"
    assert captured_kwargs["file_id"] == "7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df"
    assert response.json()["id"] == encoded_id


def _mistral_plus_anthropic_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "mistral-ocr",
                "litellm_params": {"model": "mistral/mistral-ocr-latest", "api_key": "mistral-key"},
                "model_info": {"id": "mistral-ocr-id"},
            },
            {
                "model_name": "claude-opus-4-6",
                "litellm_params": {"model": "anthropic/claude-opus-4-6", "api_key": "anthropic-key"},
                "model_info": {"id": "claude-id"},
            },
        ]
    )


def _restricted_key(key_models: list[str]) -> UserAPIKeyAuth:
    from litellm.proxy._types import LitellmUserRoles

    return UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        team_id="team-a",
        team_models=["claude-opus-4-6", "mistral-ocr"],
        models=key_models,
    )


@pytest.mark.parametrize(
    "http_method, path_suffix, litellm_fn",
    [
        ("get", "", "afile_retrieve"),
        ("get", "/content", "afile_content"),
        ("delete", "", "afile_delete"),
    ],
)
def test_model_routed_file_ops_reject_key_without_model_grant(
    mocker: MockerFixture, monkeypatch, http_method: str, path_suffix: str, litellm_fn: str
):
    """
    Regression: a key whose allowlist does not include the deployment named in a
    model-encoded file id must be refused before that deployment's server-side
    credentials are resolved. Previously any key could name any deployment via the
    id (or the x-litellm-model header) and act on that provider account's files.
    """
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    router = _mistral_plus_anthropic_router()
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    upstream = mocker.AsyncMock(side_effect=AssertionError("provider must not be called"))
    monkeypatch.setattr(litellm, litellm_fn, upstream)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: _restricted_key(["claude-opus-4-6"])
    encoded_id = encode_file_id_with_model("7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df", "mistral-ocr")

    try:
        response = getattr(client, http_method)(
            f"/v1/files/{encoded_id}{path_suffix}", headers={"Authorization": "Bearer test-key"}
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 403, response.text
    assert response.json()["error"]["type"] == "key_model_access_denied"
    upstream.assert_not_called()


def test_list_files_header_model_rejects_key_without_model_grant(mocker: MockerFixture, monkeypatch):
    import litellm.proxy.proxy_server as ps

    router = _mistral_plus_anthropic_router()
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    upstream = mocker.AsyncMock(side_effect=AssertionError("provider must not be called"))
    monkeypatch.setattr(litellm, "afile_list", upstream)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: _restricted_key(["claude-opus-4-6"])

    try:
        response = client.get(
            "/v1/files", headers={"Authorization": "Bearer test-key", "x-litellm-model": "mistral-ocr"}
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 403, response.text
    upstream.assert_not_called()


def test_model_routed_file_retrieve_allows_key_with_model_grant(mocker: MockerFixture, monkeypatch):
    """The grant check must not break the happy path: a key allowed the deployment still resolves its credentials."""
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    router = _mistral_plus_anthropic_router()
    proxy_logging_obj = setup_proxy_logging_object(monkeypatch, router)
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    proxy_logging_obj.update_request_status = mocker.AsyncMock()
    proxy_logging_obj.post_call_failure_hook = mocker.AsyncMock()

    captured_kwargs: dict = {}

    async def _mock_afile_retrieve(**kwargs):
        captured_kwargs.update(kwargs)
        return OpenAIFileObject(
            id="7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df",
            object="file",
            bytes=2,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(litellm, "afile_retrieve", _mock_afile_retrieve)
    app.dependency_overrides[ps.user_api_key_auth] = lambda: _restricted_key(["mistral-ocr"])
    encoded_id = encode_file_id_with_model("7a13fa8e-fcf8-42c5-aa61-c93c10e2c7df", "mistral-ocr")

    try:
        response = client.get(f"/v1/files/{encoded_id}", headers={"Authorization": "Bearer test-key"})
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert captured_kwargs["api_key"] == "mistral-key"
    assert captured_kwargs["custom_llm_provider"] == "mistral"


NATIVE_VERTEX_BATCH_LINE = (
    b'{"request": {"contents": [{"role": "user", "parts": [{"text": "What is the tallest building?"}]}],'
    b' "tools": [{"googleSearch": {"excludeDomains": ["example.com"]}}]}}\n'
)


def _passthrough_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "vertex-batch",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-flash",
                    "vertex_project": "proj",
                    "vertex_location": "us-central1",
                },
                "model_info": {"id": "vertex-batch-id"},
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "openai/gpt-3.5-turbo", "api_key": "openai_api_key"},
                "model_info": {"id": "gpt-3.5-turbo-id"},
            },
        ]
    )


def _setup_passthrough_upload_endpoint(monkeypatch, llm_router: Router) -> list:
    """Like _setup_batch_upload_endpoint, but reads the forwarded file bytes while the spool is open."""
    from litellm.proxy.openai_files_endpoints import files_endpoints as fe

    forwarded_calls = _setup_batch_upload_endpoint(monkeypatch, llm_router)

    async def fake_route_create_file(**kwargs):
        upload_source = kwargs["_create_file_request"]["file"][1]
        upload_source.seek(0)
        forwarded_calls.append({**kwargs, "file_bytes": upload_source.read()})
        return OpenAIFileObject(
            id="dummy-id",
            object="file",
            bytes=0,
            created_at=1234567890,
            filename="batch.jsonl",
            purpose="batch",
            status="uploaded",
        )

    monkeypatch.setattr(fe, "route_create_file", fake_route_create_file)
    return forwarded_calls


def _upload(content: bytes, form: dict):
    return client.post(
        "/v1/files",
        files={"file": ("batch.jsonl", content, "application/jsonl")},
        data=form,
        headers={"Authorization": "Bearer test-key"},
    )


def test_create_file_passthrough_forwards_native_vertex_rows_untouched(monkeypatch):
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())
    content = NATIVE_VERTEX_BATCH_LINE * 2

    try:
        response = _upload(content, {"purpose": "batch", "target_model_names": "vertex-batch", "passthrough": "true"})
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    (call,) = forwarded_calls
    assert call["_create_file_request"]["passthrough"] is True
    assert call["file_bytes"] == content
    assert call["target_model_names_list"] == ["vertex-batch"]


def test_create_file_passthrough_rejects_rows_without_a_request(monkeypatch):
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())

    try:
        response = _upload(
            NATIVE_VERTEX_BATCH_LINE + VALID_BATCH_LINE,
            {"purpose": "batch", "target_model_names": "vertex-batch", "passthrough": "true"},
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "request"
    assert "line 2" in error["message"]
    assert forwarded_calls == []


def test_create_file_without_passthrough_still_rejects_native_vertex_rows(monkeypatch):
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())

    try:
        response = _upload(NATIVE_VERTEX_BATCH_LINE, {"purpose": "batch", "target_model_names": "vertex-batch"})
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "custom_id"
    assert forwarded_calls == []


@pytest.mark.parametrize(
    "form, expected_param, expected_fragment",
    [
        ({"purpose": "batch", "passthrough": "true"}, "target_model_names", "target_model_names"),
        (
            {"purpose": "batch", "target_model_names": "gpt-3.5-turbo", "passthrough": "true"},
            "target_model_names",
            "'gpt-3.5-turbo'",
        ),
        (
            {"purpose": "batch", "target_model_names": "vertex-batch,gpt-3.5-turbo", "passthrough": "true"},
            "target_model_names",
            "'gpt-3.5-turbo'",
        ),
        ({"purpose": "user_data", "target_model_names": "vertex-batch", "passthrough": "true"}, "passthrough", "batch"),
        (
            {"purpose": "batch", "target_model_names": "vertex-batch", "passthrough": "true", "target_storage": "s3"},
            "target_storage",
            "'s3'",
        ),
        (
            {"purpose": "batch", "model": "gpt-3.5-turbo", "passthrough": "true"},
            "model",
            "'gpt-3.5-turbo'",
        ),
    ],
    ids=[
        "no-model",
        "non-vertex-model",
        "mixed-models",
        "non-batch-purpose",
        "target-storage",
        "non-vertex-model-param",
    ],
)
def test_create_file_passthrough_rejected_outside_a_vertex_batch(monkeypatch, form, expected_param, expected_fragment):
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())

    try:
        response = _upload(NATIVE_VERTEX_BATCH_LINE, form)
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == expected_param
    assert expected_fragment in error["message"]
    assert forwarded_calls == []


def test_create_file_passthrough_accepts_the_model_param_as_the_deployment(monkeypatch):
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())

    try:
        response = _upload(
            NATIVE_VERTEX_BATCH_LINE, {"purpose": "batch", "model": "vertex-batch", "passthrough": "true"}
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 200, response.text
    (call,) = forwarded_calls
    assert call["model"] == "vertex-batch"
    assert call["_create_file_request"]["passthrough"] is True


def test_create_file_passthrough_rejects_a_model_group_with_a_non_vertex_deployment(monkeypatch):
    mixed_router = Router(
        model_list=[
            {
                "model_name": "vertex-batch",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-flash",
                    "vertex_project": "proj",
                    "vertex_location": "us-central1",
                },
                "model_info": {"id": "vertex-batch-id"},
            },
            {
                "model_name": "vertex-batch",
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "openai_api_key"},
                "model_info": {"id": "vertex-batch-openai-id"},
            },
        ]
    )
    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, mixed_router)

    try:
        response = _upload(
            NATIVE_VERTEX_BATCH_LINE, {"purpose": "batch", "target_model_names": "vertex-batch", "passthrough": "true"}
        )
    finally:
        _teardown_batch_upload_endpoint()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "target_model_names"
    assert "'vertex-batch'" in error["message"]
    assert forwarded_calls == []


def test_create_file_passthrough_fails_closed_when_guardrails_would_scan_the_batch(monkeypatch):
    """Batch guardrails read OpenAI-shaped rows, so a passthrough upload on a guardrailed
    key is refused rather than forwarded unscanned."""
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.utils import ProxyLogging

    class _Redactor(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return data

    forwarded_calls = _setup_passthrough_upload_endpoint(monkeypatch, _passthrough_router())
    monkeypatch.setattr(litellm, "callbacks", [_Redactor(guardrail_name="g", default_on=True)])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        response = _upload(
            NATIVE_VERTEX_BATCH_LINE, {"purpose": "batch", "target_model_names": "vertex-batch", "passthrough": "true"}
        )
    finally:
        _teardown_batch_upload_endpoint()
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "passthrough"
    assert "guardrails" in error["message"]
    assert forwarded_calls == []


def _callers_files_on_every_deployment() -> list[MagicMock]:
    return [
        _managed_file_row("unified-gpt-newer", model_mappings={"gpt-3.5-turbo-id": "file-gpt-newer"}),
        _managed_file_row("unified-azure", model_mappings={"azure-gpt-3-5-turbo-id": "file-azure"}),
        _managed_file_row("unified-gemini", model_mappings={"gemini-2.0-flash-id": "file-gemini"}),
        _managed_file_row(
            "unified-theirs", created_by="other-user", model_mappings={"gpt-3.5-turbo-id": "file-theirs"}
        ),
        _managed_file_row("unified-gpt-older", model_mappings={"gpt-3.5-turbo-id": "file-gpt-older"}),
    ]


def _list_files_as_test_user(path: str, params: dict[str, str], headers: dict[str, str]) -> httpx.Response:
    import litellm.proxy.proxy_server as ps

    try:
        return client.get(path, params=params, headers={"Authorization": "Bearer test-key", **headers})
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)


@pytest.mark.parametrize(
    ("path", "params", "headers", "expected_ids"),
    [
        ("/openai/v1/files", {}, {}, ["unified-gpt-newer", "unified-gpt-older"]),
        ("/v1/files", {"provider": "azure"}, {}, ["unified-azure"]),
        ("/v1/files", {}, {"custom-llm-provider": "gemini"}, ["unified-gemini"]),
        ("/v1/files", {"target_model_names": "gemini-2.0-flash"}, {}, ["unified-gemini"]),
        ("/v1/files", {}, {"x-litellm-model": "gpt-3.5-turbo"}, ["unified-gpt-newer", "unified-gpt-older"]),
        ("/v1/files", {}, {}, ["unified-gpt-newer", "unified-azure", "unified-gemini", "unified-gpt-older"]),
    ],
    ids=["provider-path", "provider-query", "provider-header", "target-model-names", "model-header", "no-provider"],
)
def test_require_managed_files_lists_the_callers_files_on_the_named_provider_or_model(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    path: str,
    params: dict[str, str],
    headers: dict[str, str],
    expected_ids: list[str],
) -> None:
    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(path, params, headers)

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == expected_ids
    provider_list.assert_not_awaited()


def test_require_managed_files_lists_a_teammates_files_on_the_provider_and_no_other_teams(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        llm_router,
        [
            _managed_file_row(
                "unified-teammate", created_by="teammate", team_id="team-a", model_mappings={"gpt-3.5-turbo-id": "f-1"}
            ),
            _managed_file_row("unified-own", model_mappings={"gpt-3.5-turbo-id": "f-2"}),
            _managed_file_row(
                "unified-other-team", created_by="outsider", team_id="team-b", model_mappings={"gpt-3.5-turbo-id": "f-3"}
            ),
        ],
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.INTERNAL_USER, user_id="test-user", team_id="team-a"
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user("/openai/v1/files", {}, {})

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["unified-teammate", "unified-own"]


def _router_with_wildcard_and_unprefixed_anthropic_deployments() -> Router:
    unprefixed_anthropic_model: Final = next(model for model in sorted(litellm.anthropic_models) if "/" not in model)
    return Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "openai/gpt-3.5-turbo", "api_key": "openai_api_key"},
                "model_info": {"id": "gpt-3.5-turbo-id"},
            },
            {
                "model_name": "anthropic/*",
                "litellm_params": {"model": "anthropic/*", "api_key": "anthropic_api_key"},
                "model_info": {"id": "anthropic-wildcard-id"},
            },
            {
                "model_name": "claude-unprefixed",
                "litellm_params": {"model": unprefixed_anthropic_model, "api_key": "anthropic_api_key"},
                "model_info": {"id": "claude-unprefixed-id"},
            },
        ],
        model_group_alias={"claude-alias": "claude-unprefixed"},
        routing_groups=[
            {"group_name": "claude-group", "models": ["claude-unprefixed"], "routing_strategy": "simple-shuffle"}
        ],
    )


def _callers_files_on_wildcard_unprefixed_and_passthrough_deployments() -> list[MagicMock]:
    return [
        _managed_file_row("unified-wildcard", model_mappings={"anthropic-wildcard-id": "file-wildcard"}),
        _managed_file_row("unified-unprefixed", model_mappings={"claude-unprefixed-id": "file-unprefixed"}),
        _managed_file_row("unified-gpt", model_mappings={"gpt-3.5-turbo-id": "file-gpt"}),
        _managed_file_row(
            "unified-passthrough",
            model_mappings={
                "_passthrough_openai": "file-passthrough",
                "_passthrough_provider_marker": "_passthrough_provider:openai",
            },
        ),
        _managed_file_row(
            "unified-storage",
            model_mappings={"claude-unprefixed": "litellm_db://unified-storage"},
            storage_backend="litellm_db",
        ),
        _managed_file_row(
            "unified-wildcard-storage",
            model_mappings={"anthropic/claude-haiku-5-5": "litellm_db://unified-wildcard-storage"},
            storage_backend="litellm_db",
        ),
        _managed_file_row(
            "unified-alias-storage",
            model_mappings={"claude-alias": "s3://bucket/unified-alias-storage"},
            storage_backend="s3",
        ),
        _managed_file_row(
            "unified-group-storage",
            model_mappings={"claude-group": "s3://bucket/unified-group-storage"},
            storage_backend="s3",
        ),
    ]


@pytest.mark.parametrize(
    ("path", "params", "headers", "expected_ids"),
    [
        (
            "/v1/files",
            {"target_model_names": "anthropic/claude-haiku-5-5"},
            {},
            ["unified-wildcard", "unified-wildcard-storage"],
        ),
        (
            "/v1/files",
            {},
            {"x-litellm-model": "anthropic/claude-haiku-5-5"},
            ["unified-wildcard", "unified-wildcard-storage"],
        ),
        (
            "/anthropic/v1/files",
            {},
            {},
            [
                "unified-wildcard",
                "unified-unprefixed",
                "unified-storage",
                "unified-wildcard-storage",
                "unified-alias-storage",
                "unified-group-storage",
            ],
        ),
        ("/openai/v1/files", {}, {}, ["unified-gpt", "unified-passthrough"]),
        ("/v1/files", {"target_model_names": "claude-unprefixed"}, {}, ["unified-unprefixed", "unified-storage"]),
    ],
    ids=[
        "wildcard-target-model-names",
        "wildcard-model-header",
        "unprefixed-provider",
        "passthrough-provider",
        "storage-backed-model",
    ],
)
def test_require_managed_files_lists_the_callers_files_wherever_the_router_put_them(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    params: dict[str, str],
    headers: dict[str, str],
    expected_ids: list[str],
) -> None:
    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        _router_with_wildcard_and_unprefixed_anthropic_deployments(),
        _callers_files_on_wildcard_unprefixed_and_passthrough_deployments(),
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(path, params, headers)

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == expected_ids
    provider_list.assert_not_awaited()


def _router_with_a_catch_all_openai_deployment() -> Router:
    unprefixed_anthropic_model: Final = next(model for model in sorted(litellm.anthropic_models) if "/" not in model)
    return Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "openai/gpt-3.5-turbo", "api_key": "openai_api_key"},
                "model_info": {"id": "gpt-3.5-turbo-id"},
            },
            {
                "model_name": "*",
                "litellm_params": {"model": "openai/*", "api_key": "openai_api_key"},
                "model_info": {"id": "catch-all-id"},
            },
            {
                "model_name": "claude-unprefixed",
                "litellm_params": {"model": unprefixed_anthropic_model, "api_key": "anthropic_api_key"},
                "model_info": {"id": "claude-unprefixed-id"},
            },
        ]
    )


@pytest.mark.parametrize(
    ("path", "expected_ids"),
    [
        ("/openai/v1/files", ["unified-gpt", "unified-catch-all-storage"]),
        ("/anthropic/v1/files", ["unified-unprefixed", "unified-storage"]),
    ],
    ids=["catch-all-provider", "explicit-provider"],
)
def test_require_managed_files_keeps_a_catch_all_route_from_claiming_files_on_other_providers(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    expected_ids: list[str],
) -> None:
    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        _router_with_a_catch_all_openai_deployment(),
        [
            _managed_file_row("unified-unprefixed", model_mappings={"claude-unprefixed-id": "file-unprefixed"}),
            _managed_file_row("unified-gpt", model_mappings={"gpt-3.5-turbo-id": "file-gpt"}),
            _managed_file_row(
                "unified-storage",
                model_mappings={"claude-unprefixed": "litellm_db://unified-storage"},
                storage_backend="litellm_db",
            ),
            _managed_file_row(
                "unified-catch-all-storage",
                model_mappings={"model-only-the-catch-all-serves": "litellm_db://unified-catch-all-storage"},
                storage_backend="litellm_db",
            ),
        ],
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(path, {}, {})

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == expected_ids
    provider_list.assert_not_awaited()


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/antropic/v1/files", {}),
        ("/openai/v1/files", {"after": "unified-gpt", "after_id": "unified-wildcard"}),
        ("/v1/files", {"target_model_names": "gpt-3.5-turbo,claude-unprefixed"}),
    ],
    ids=["unknown-provider", "conflicting-after-cursors", "two-target-model-names"],
)
def test_require_managed_files_rejects_a_list_it_cannot_scope(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, path: str, params: dict[str, str]
) -> None:
    _, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        _router_with_wildcard_and_unprefixed_anthropic_deployments(),
        _callers_files_on_wildcard_unprefixed_and_passthrough_deployments(),
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(path, params, {})

    assert response.status_code == 400, response.text
    provider_list.assert_not_awaited()


@pytest.mark.parametrize("cursor_param", ["after", "after_id"])
def test_require_managed_files_pages_a_provider_list_with_either_cursor_param(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router, cursor_param: str
) -> None:
    import litellm.proxy.proxy_server as ps

    _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    try:
        first_page: Final = client.get(
            "/openai/v1/files", params={"limit": "1"}, headers={"Authorization": "Bearer test-key"}
        )
        second_page: Final = client.get(
            "/openai/v1/files",
            params={"limit": "1", cursor_param: first_page.json()["last_id"]},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert (first_page.status_code, second_page.status_code) == (200, 200), (first_page.text, second_page.text)
    assert [file["id"] for file in first_page.json()["data"]] == ["unified-gpt-newer"]
    assert first_page.json()["has_more"] is True
    assert [file["id"] for file in second_page.json()["data"]] == ["unified-gpt-older"]
    assert second_page.json()["has_more"] is False


def test_require_managed_files_pages_toward_newer_files_with_before_id(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    import litellm.proxy.proxy_server as ps

    _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    try:
        page_before_oldest: Final = client.get(
            "/v1/files",
            params={"limit": "2", "before_id": "unified-gpt-older"},
            headers={"Authorization": "Bearer test-key"},
        )
        newest_page: Final = client.get(
            "/v1/files",
            params={"limit": "2", "before_id": page_before_oldest.json()["first_id"]},
            headers={"Authorization": "Bearer test-key"},
        )
    finally:
        app.dependency_overrides.pop(ps.user_api_key_auth, None)

    assert (page_before_oldest.status_code, newest_page.status_code) == (200, 200), (
        page_before_oldest.text,
        newest_page.text,
    )
    assert [file["id"] for file in page_before_oldest.json()["data"]] == ["unified-azure", "unified-gemini"]
    assert page_before_oldest.json()["has_more"] is True
    assert [file["id"] for file in newest_page.json()["data"]] == ["unified-gpt-newer"]
    assert newest_page.json()["has_more"] is False


def test_managed_file_list_rejects_both_cursor_directions(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(
        "/v1/files", {"after": "unified-gpt-newer", "before_id": "unified-gpt-older"}, {}
    )

    assert response.status_code == 400, response.text
    assert "not both" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("params", "headers"),
    [({"target_model_names": "gemini-2.0-flash"}, {}), ({}, {"x-litellm-model": "gemini-2.0-flash"})],
    ids=["target-model-names", "model-header"],
)
def test_require_managed_files_list_rejects_a_model_the_key_cannot_use(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    params: dict[str, str],
    headers: dict[str, str],
) -> None:
    import litellm.proxy.proxy_server as ps

    _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key",
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="test-user",
        models=["gpt-3.5-turbo"],
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user("/v1/files", params, headers)

    assert response.status_code == 403, response.text
    assert "unified-gemini" not in response.text


def test_require_managed_files_list_fails_closed_without_the_managed_files_hook(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    proxy_logging_obj, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    proxy_logging_obj.proxy_hook_mapping.pop("managed_files")
    provider_list.return_value = [_managed_file("file-on-the-shared-key")]
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user("/openai/v1/files", {}, {})

    assert response.status_code == 500, response.text
    assert "file-on-the-shared-key" not in response.text
    assert "require_managed_files cannot scope the list to the caller" in response.json()["error"]["message"]
    provider_list.assert_not_awaited()


@pytest.mark.parametrize("hook_loaded", [True, False], ids=["hook-loaded", "no-hook"])
def test_require_managed_files_keeps_the_provider_list_for_an_admin(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    llm_router: Router,
    hook_loaded: bool,
) -> None:
    import litellm.proxy.proxy_server as ps

    proxy_logging_obj, provider_list = _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    if not hook_loaded:
        proxy_logging_obj.proxy_hook_mapping.pop("managed_files")
    provider_list.return_value = [_managed_file("file-on-the-shared-key")]
    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="test-key", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user("/anthropic/v1/files", {}, {})

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["file-on-the-shared-key"]


def test_managed_file_list_without_require_managed_files_ignores_cursor_params_openai_does_not_define(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, llm_router: Router
) -> None:
    _setup_unscoped_list_files_route_over_real_hook(
        mocker, monkeypatch, llm_router, _callers_files_on_every_deployment()
    )
    monkeypatch.setattr("litellm.require_managed_files", False)

    response: Final = _list_files_as_test_user(
        "/v1/files", {"after": "unified-gpt-newer", "after_id": "unified-gemini", "before_id": "file-raw"}, {}
    )

    assert response.status_code == 200, response.text
    assert [file["id"] for file in response.json()["data"]] == ["unified-azure", "unified-gemini", "unified-gpt-older"]


@pytest.mark.parametrize(
    ("path", "headers", "expected_count", "has_more"),
    [
        ("/anthropic/v1/files", {}, ANTHROPIC_DEFAULT_FILE_LIST_LIMIT, True),
        ("/v1/files", {"x-litellm-model": "claude-unprefixed"}, ANTHROPIC_DEFAULT_FILE_LIST_LIMIT, True),
        ("/anthropic/v1/files", {"x-litellm-model": "gpt-3.5-turbo"}, ANTHROPIC_DEFAULT_FILE_LIST_LIMIT + 1, False),
        ("/v1/files", {}, 2 * (ANTHROPIC_DEFAULT_FILE_LIST_LIMIT + 1), False),
    ],
    ids=["anthropic-provider", "anthropic-model-header", "openai-model-header", "every-provider"],
)
def test_require_managed_files_pages_an_anthropic_list_at_the_anthropic_default_size(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: dict[str, str],
    expected_count: int,
    has_more: bool,
) -> None:
    _setup_unscoped_list_files_route_over_real_hook(
        mocker,
        monkeypatch,
        _router_with_wildcard_and_unprefixed_anthropic_deployments(),
        [
            _managed_file_row(
                f"unified-{deployment_id}-{index:03d}", model_mappings={deployment_id: f"file-{index:03d}"}
            )
            for deployment_id, index in itertools.product(
                ("claude-unprefixed-id", "gpt-3.5-turbo-id"), range(ANTHROPIC_DEFAULT_FILE_LIST_LIMIT + 1)
            )
        ],
    )
    monkeypatch.setattr("litellm.require_managed_files", True)

    response: Final = _list_files_as_test_user(path, {}, headers)

    assert response.status_code == 200, response.text
    assert (len(response.json()["data"]), response.json()["has_more"]) == (expected_count, has_more)


@pytest.mark.parametrize(
    ("method", "path", "request_kwargs", "call_type"),
    [
        (
            "POST",
            "/v1/files",
            {"files": {"file": ("a.jsonl", b"{}", "application/jsonl")}, "data": {"purpose": "not-a-purpose"}},
            "acreate_file",
        ),
        ("GET", "/v1/files/file-raw/content", {}, "afile_content"),
        ("GET", "/v1/files/file-raw", {}, "afile_retrieve"),
        ("DELETE", "/v1/files/file-raw", {}, "afile_delete"),
        ("GET", "/v1/files?limit=0", {}, "afile_list"),
        ("GET", "/v1/files?target_model_names=tts-1", {}, "afile_list"),
    ],
)
def test_a_rejected_files_request_logs_the_files_call_type(
    monkeypatch: pytest.MonkeyPatch,
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    method: str,
    path: str,
    request_kwargs: dict[str, dict[str, object]],
    call_type: str,
) -> None:
    monkeypatch.setattr(litellm, "require_managed_files", True)

    response: Final = admin_proxy_client.request(method, path, **request_kwargs)

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)
