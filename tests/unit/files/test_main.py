import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import httpx
import openai
import pytest
import respx
from azure.core.credentials import AccessToken
from pydantic import ValidationError

import litellm
from litellm.constants import JITTER
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.openai import OpenAIFileObject
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

NATIVE_VERTEX_ROWS: Final = (
    b'{"request": {"contents": [{"role": "user", "parts": [{"text": "Who won the 2024 Tour de France?"}]}],'
    b' "tools": [{"googleSearch": {"excludeDomains": ["example.com"]}}]}}\n'
    b'{"request": {"contents": [{"role": "user", "parts": [{"text": "What is the tallest building in Tokyo?"}]}],'
    b' "tools": [{"googleSearch": {}}]}}\n'
)


@pytest.mark.parametrize(
    "custom_llm_provider, purpose",
    [("openai", "batch"), ("vertex_ai", "assistants")],
    ids=["non-vertex-provider", "non-batch-purpose"],
)
def test_create_file_passthrough_is_rejected_outside_a_vertex_batch(custom_llm_provider, purpose):
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.create_file(
            file=("batch.jsonl", b'{"request": {"contents": []}}\n', "application/jsonl"),
            purpose=purpose,
            custom_llm_provider=custom_llm_provider,
            passthrough=True,
            api_key="sk-test",
            api_base="http://127.0.0.1:9",
        )

    assert "vertex_ai" in str(exc_info.value)
    assert "batch" in str(exc_info.value)


@pytest.mark.parametrize(
    "call_file_endpoint",
    [
        lambda provider: litellm.create_file(
            file=("batch.jsonl", b"{}\n", "application/jsonl"), purpose="batch", custom_llm_provider=provider
        ),
        lambda provider: litellm.file_retrieve(file_id="file-1", custom_llm_provider=provider),
        lambda provider: litellm.file_delete(file_id="file-1", custom_llm_provider=provider),
        lambda provider: litellm.file_list(custom_llm_provider=provider),
        lambda provider: litellm.file_content(file_id="file-1", custom_llm_provider=provider),
    ],
    ids=["create_file", "file_retrieve", "file_delete", "file_list", "file_content"],
)
def test_file_endpoints_reject_a_provider_outside_llm_providers_with_a_bad_request(
    call_file_endpoint: Callable[[str], object],
) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        call_file_endpoint("unsupported_provider")

    assert exc_info.value.status_code == 400
    assert "unsupported_provider" in str(exc_info.value)


def _gcs_upload_transport(uploads: list[httpx.Request]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        uploads.append(request)
        object_name: Final = parse_qs(urlparse(str(request.url)).query)["name"][0]
        return httpx.Response(
            200,
            json={
                "id": f"my-bucket/{object_name}/1758585600000000",
                "name": object_name,
                "size": str(len(request.read())),
                "timeCreated": "2026-09-23T00:00:00.000Z",
            },
        )

    return httpx.MockTransport(respond)


def test_create_file_passthrough_kwarg_ships_native_rows_byte_for_byte_under_the_passthrough_prefix():
    uploads: Final[list[httpx.Request]] = []
    file_object = litellm.create_file(
        file=("batch.jsonl", NATIVE_VERTEX_ROWS, "application/jsonl"),
        purpose="batch",
        custom_llm_provider="vertex_ai",
        passthrough=True,
        model="vertex_ai/gemini-2.5-flash",
        gcs_bucket_name="my-bucket",
        api_key="test-token",
        client=HTTPHandler(client=httpx.Client(transport=_gcs_upload_transport(uploads))),
    )
    (upload,) = uploads
    object_name: Final = parse_qs(urlparse(str(upload.url)).query)["name"][0]
    assert upload.read() == NATIVE_VERTEX_ROWS
    assert object_name.startswith("litellm-vertex-files/passthrough/publishers/google/models/gemini-2.5-flash/")
    assert file_object.id == f"gs://my-bucket/{object_name}"


OPENAI_FILES_API_BASE: Final = "https://files.test/v1"
PROVIDER_FILE: Final = {
    "id": "file-abc123",
    "bytes": 120,
    "created_at": 1700000000,
    "filename": "batch.jsonl",
    "object": "file",
    "purpose": "batch",
}
UNSET_OPTIONAL_FIELDS: Final = {"status": None, "expires_at": None, "status_details": None}


@pytest.mark.parametrize(
    "provider_extras, expected",
    [
        ({}, {**PROVIDER_FILE, **UNSET_OPTIONAL_FIELDS}),
        (
            {"status": "processed", "expires_at": 1800000000, "status_details": "ok", "provider_only": {"a": [1]}},
            {**PROVIDER_FILE, "status": "processed", "expires_at": 1800000000, "status_details": "ok"},
        ),
    ],
    ids=["required-fields-only", "optional-and-unknown-fields"],
)
@respx.mock
async def test_afile_retrieve_returns_the_provider_file_as_an_openai_file_object(provider_extras, expected):
    respx.get(f"{OPENAI_FILES_API_BASE}/files/file-abc123").respond(200, json={**PROVIDER_FILE, **provider_extras})

    file_object: Final = await litellm.afile_retrieve(
        file_id="file-abc123", custom_llm_provider="openai", api_key="sk-test", api_base=OPENAI_FILES_API_BASE
    )

    assert type(file_object) is OpenAIFileObject
    assert file_object.model_dump() == expected


@respx.mock
async def test_afile_retrieve_rejects_a_provider_file_without_its_size():
    provider_file: Final = {key: value for key, value in PROVIDER_FILE.items() if key != "bytes"}
    respx.get(f"{OPENAI_FILES_API_BASE}/files/file-abc123").respond(200, json=provider_file)

    with pytest.raises(ValidationError) as exc_info:
        await litellm.afile_retrieve(
            file_id="file-abc123", custom_llm_provider="openai", api_key="sk-test", api_base=OPENAI_FILES_API_BASE
        )

    assert exc_info.value.title == "OpenAIFileObject"
    assert [error["loc"] for error in exc_info.value.errors()] == [("bytes",)]


VLLM_ROUTER_API_BASE: Final = "http://vllm-router.test/v1"
VLLM_ROUTER_FILE: Final = MappingProxyType(
    {
        "id": "file-b73f4c",
        "bytes": 156,
        "created_at": 1793238707,
        "filename": "batch_requests.jsonl",
        "purpose": "batch",
    }
)


async def _upload_to_vllm_router() -> OpenAIFileObject:
    return await litellm.acreate_file(
        file=("batch_requests.jsonl", b'{"custom_id": "request-1"}'),
        purpose="batch",
        custom_llm_provider="hosted_vllm",
        api_key="sk-test",
        api_base=VLLM_ROUTER_API_BASE,
    )


async def _retrieve_from_vllm_router() -> OpenAIFileObject:
    return await litellm.afile_retrieve(
        file_id="file-b73f4c", custom_llm_provider="hosted_vllm", api_key="sk-test", api_base=VLLM_ROUTER_API_BASE
    )


VLLM_ROUTER_FILE_CALLS: Final = (
    pytest.param("POST", "/files", _upload_to_vllm_router, id="acreate_file"),
    pytest.param("GET", "/files/file-b73f4c", _retrieve_from_vllm_router, id="afile_retrieve"),
)


@pytest.mark.parametrize("method, path, call_router", VLLM_ROUTER_FILE_CALLS)
@respx.mock
async def test_hosted_vllm_file_without_an_object_type_comes_back_as_a_file(
    method: str, path: str, call_router: Callable[[], Awaitable[OpenAIFileObject]]
):
    respx.route(method=method, url=f"{VLLM_ROUTER_API_BASE}{path}").respond(200, json=dict(VLLM_ROUTER_FILE))

    file_object: Final = await call_router()

    assert file_object.model_dump(exclude_none=True) == {**VLLM_ROUTER_FILE, "object": "file"}


@pytest.mark.parametrize("method, path, call_router", VLLM_ROUTER_FILE_CALLS)
@respx.mock
async def test_hosted_vllm_file_with_a_different_object_type_is_rejected(
    method: str, path: str, call_router: Callable[[], Awaitable[OpenAIFileObject]]
):
    respx.route(method=method, url=f"{VLLM_ROUTER_API_BASE}{path}").respond(
        200, json={**VLLM_ROUTER_FILE, "object": "batch"}
    )

    with pytest.raises(ValidationError) as exc_info:
        await call_router()

    assert [error["loc"] for error in exc_info.value.errors()] == [("object",)]


_FILE_BODY: Final = b'{"prompt": "Hello", "completion": "Hi"}'
_FINE_TUNE_FILE_JSON: Final = MappingProxyType(
    {
        "id": "file-abc123",
        "object": "file",
        "bytes": len(_FILE_BODY),
        "created_at": 1699000000,
        "filename": "mydata.jsonl",
        "purpose": "fine-tune",
    }
)


@pytest.mark.asyncio
async def test_openai_file_operations_roundtrip(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    files_route: Final = respx_mock.post("https://api.openai.com/v1/files").mock(
        return_value=httpx.Response(200, json=dict(_FINE_TUNE_FILE_JSON))
    )
    list_route: Final = respx_mock.get("https://api.openai.com/v1/files").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": [dict(_FINE_TUNE_FILE_JSON)]})
    )
    retrieve_route: Final = respx_mock.get("https://api.openai.com/v1/files/file-abc123").mock(
        return_value=httpx.Response(200, json=dict(_FINE_TUNE_FILE_JSON))
    )
    content_route: Final = respx_mock.get("https://api.openai.com/v1/files/file-abc123/content").mock(
        return_value=httpx.Response(200, content=_FILE_BODY)
    )
    delete_route: Final = respx_mock.delete("https://api.openai.com/v1/files/file-abc123").mock(
        return_value=httpx.Response(200, json={"id": "file-abc123", "object": "file", "deleted": True})
    )

    uploaded: Final = await litellm.acreate_file(
        file=("mydata.jsonl", _FILE_BODY), purpose="fine-tune", custom_llm_provider="openai", api_key="fake-key"
    )
    assert files_route.call_count == 1
    upload_body: Final = files_route.calls.last.request.content
    assert b'name="purpose"\r\n\r\nfine-tune' in upload_body
    assert b'filename="mydata.jsonl"' in upload_body
    assert _FILE_BODY in upload_body
    assert uploaded.id == "file-abc123"

    listed: Final = await litellm.afile_list(custom_llm_provider="openai", api_key="fake-key")
    assert list_route.call_count == 1
    assert [file.id for file in listed.data] == ["file-abc123"]

    retrieved: Final = await litellm.afile_retrieve(
        file_id="file-abc123", custom_llm_provider="openai", api_key="fake-key"
    )
    assert retrieve_route.call_count == 1
    assert retrieved.filename == "mydata.jsonl"
    assert retrieved.purpose == "fine-tune"

    content: Final = await litellm.afile_content(
        file_id="file-abc123", custom_llm_provider="openai", api_key="fake-key"
    )
    assert content_route.call_count == 1
    assert content.content == _FILE_BODY

    deleted: Final = await litellm.afile_delete(file_id="file-abc123", custom_llm_provider="openai", api_key="fake-key")
    assert delete_route.call_count == 1
    assert deleted.id == "file-abc123"
    assert deleted.deleted is True


async def _create_file(sync_mode: bool, upload: Mapping[str, object]) -> OpenAIFileObject:
    if sync_mode:
        return litellm.create_file(**upload)
    return await litellm.acreate_file(**upload)


def _upload(custom_llm_provider: str, api_base: str, **overrides: object) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "file": ("batch.jsonl", b'{"custom_id": "1"}\n', "application/jsonl"),
            "purpose": "batch",
            "custom_llm_provider": custom_llm_provider,
            "api_key": "sk-test",
            "api_base": api_base,
            "api_version": "2025-04-01-preview",
            **overrides,
        }
    )


def _created_file() -> httpx.Response:
    return httpx.Response(200, json={**_FINE_TUNE_FILE_JSON, "purpose": "batch"})


def _resend_at_once(**_: object) -> float:
    return 0.0


@pytest.fixture
def resend_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "calculate_retry_after", _resend_at_once)


_ANSWERS_A_RESEND_CANNOT_DUPLICATE: Final = (
    pytest.param(lambda: httpx.Response(429, json={"error": {"message": "slow down"}}), id="429"),
    pytest.param(lambda: httpx.Response(503, json={"error": {"message": "overloaded"}}), id="503"),
    pytest.param(
        lambda: httpx.Response(504, headers={"x-should-retry": "true"}, json={"error": {"message": "send it again"}}),
        id="504-should-retry",
    ),
    pytest.param(lambda: httpx.ConnectError("connection refused"), id="connect-error"),
    pytest.param(lambda: httpx.ConnectTimeout("no connection in time"), id="connect-timeout"),
    pytest.param(lambda: httpx.ProxyError("the egress proxy refused the connection"), id="proxy-error"),
    pytest.param(lambda: httpx.WriteTimeout("the body was not written in time"), id="write-timeout"),
    pytest.param(lambda: httpx.WriteError("the connection reset while the body was sent"), id="write-error"),
    pytest.param(lambda: httpx.LocalProtocolError("the request could not be sent"), id="local-protocol-error"),
    pytest.param(lambda: httpx.UnsupportedProtocol("the URL scheme is not supported"), id="unsupported-protocol"),
)

_ANSWERS_AFTER_THE_PROVIDER_MAY_HAVE_CREATED_IT: Final = (
    pytest.param(lambda: httpx.ReadTimeout("no answer in time"), openai.APITimeoutError, id="read-timeout"),
    pytest.param(
        lambda: httpx.RemoteProtocolError("connection dropped mid-answer"),
        openai.APIConnectionError,
        id="remote-protocol-error",
    ),
    pytest.param(
        lambda: httpx.Response(503, headers={"x-should-retry": "false"}, json={"error": {"message": "do not resend"}}),
        openai.APIStatusError,
        id="503-should-not-retry",
    ),
    pytest.param(
        lambda: httpx.Response(504, json={"error": {"message": "the gateway gave up waiting"}}),
        openai.APIStatusError,
        id="504",
    ),
)


@pytest.mark.usefixtures("resend_at_once")
@pytest.mark.parametrize("first_answer", _ANSWERS_A_RESEND_CANNOT_DUPLICATE)
@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_file_upload_is_resent_when_a_resend_cannot_create_a_duplicate(
    first_answer: Callable[[], httpx.Response | Exception],
    custom_llm_provider: str,
    sync_mode: bool,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
):
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(side_effect=[first_answer(), _created_file()])

    created: Final = await _create_file(sync_mode, _upload(custom_llm_provider, api_base))

    assert upload_route.call_count == 2
    assert created.id == _FINE_TUNE_FILE_JSON["id"]


@pytest.mark.usefixtures("resend_at_once")
@pytest.mark.parametrize("first_answer, expected_error", _ANSWERS_AFTER_THE_PROVIDER_MAY_HAVE_CREATED_IT)
@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_file_upload_is_sent_once_when_the_provider_may_have_created_it(
    first_answer: Callable[[], httpx.Response | Exception],
    expected_error: type[Exception],
    custom_llm_provider: str,
    sync_mode: bool,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
):
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(side_effect=[first_answer(), _created_file()])

    with pytest.raises(expected_error):
        await _create_file(sync_mode, _upload(custom_llm_provider, api_base))

    assert upload_route.call_count == 1


@pytest.mark.usefixtures("resend_at_once")
@pytest.mark.parametrize("max_retries, expected_posts", [(0, 1), (1, 2), (None, 3)])
@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_rate_limited_file_upload_is_resent_up_to_the_callers_max_retries(
    max_retries: int | None,
    expected_posts: int,
    custom_llm_provider: str,
    sync_mode: bool,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
):
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )
    explicit_max_retries: Final = {} if max_retries is None else {"max_retries": max_retries}

    with pytest.raises(openai.RateLimitError):
        await _create_file(
            sync_mode,
            _upload(custom_llm_provider, api_base, extra_headers={"x-request-tag": "kept"}, **explicit_max_retries),
        )

    assert upload_route.call_count == expected_posts
    assert [call.request.headers["x-stainless-retry-count"] for call in upload_route.calls] == [
        str(retries_taken) for retries_taken in range(expected_posts)
    ]
    assert {call.request.headers["x-request-tag"] for call in upload_route.calls} == {"kept"}


@pytest.mark.usefixtures("resend_at_once")
@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_resent_file_upload_carries_only_the_retry_count_the_caller_set(
    custom_llm_provider: str, sync_mode: bool, request: pytest.FixtureRequest, respx_mock: respx.MockRouter
):
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )

    with pytest.raises(openai.RateLimitError):
        await _create_file(
            sync_mode, _upload(custom_llm_provider, api_base, extra_headers={"X-Stainless-Retry-Count": "7"})
        )

    assert upload_route.call_count == 3
    assert {tuple(call.request.headers.get_list("x-stainless-retry-count")) for call in upload_route.calls} == {("7",)}


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_file_upload_is_never_sent_without_headers_the_caller_passed_as_a_list(
    sync_mode: bool, request: pytest.FixtureRequest, respx_mock: respx.MockRouter
):
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(return_value=_created_file())

    with pytest.raises(TypeError):
        await _create_file(sync_mode, _upload("openai", api_base, extra_headers=[["x-request-tag", "kept"]]))

    assert upload_route.call_count == 0


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_a_rate_limited_file_upload_waits_the_providers_retry_after_before_the_resend(
    sync_mode: bool, request: pytest.FixtureRequest, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://{request.node.callspec.id.lower()}.upload.test"
    upload_route: Final = respx_mock.post(url__startswith=api_base).mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "slow down"}}),
            _created_file(),
        ]
    )
    sync_sleep: Final = MagicMock()
    async_sleep: Final = AsyncMock()
    monkeypatch.setattr(time, "sleep", sync_sleep)
    monkeypatch.setattr(asyncio, "sleep", async_sleep)

    await _create_file(sync_mode, _upload("openai", api_base))

    waits: Final = tuple(call.args[0] for call in (*sync_sleep.call_args_list, *async_sleep.call_args_list))
    assert upload_route.call_count == 2
    assert any(2 <= wait <= 2 + JITTER for wait in waits), waits


@pytest.mark.parametrize(
    "litellm_call_id, expected",
    [(None, "generated-call-id"), (123, "123")],
    ids=["explicit-none-gets-a-generated-id", "non-string-is-stringified"],
)
def test_file_retrieve_gives_its_own_logging_object_a_string_call_id(
    monkeypatch: pytest.MonkeyPatch, litellm_call_id: int | None, expected: str
) -> None:
    from litellm.files import main as files_main

    retrieve_file: Final = MagicMock(return_value="SENTINEL")
    monkeypatch.setattr(files_main.base_llm_http_handler, "retrieve_file", retrieve_file)
    monkeypatch.setattr(files_main.uuid_module, "uuid4", lambda: "generated-call-id")

    files_main.file_retrieve.__wrapped__(
        file_id="file-abc123", custom_llm_provider="anthropic", api_key="sk-test", litellm_call_id=litellm_call_id
    )

    assert retrieve_file.call_args.kwargs["logging_obj"].litellm_call_id == expected


_AZURE_FILES_API_VERSION: Final = "2025-04-01-preview"
_AZURE_CREDENTIAL_ENV_VARS: Final = (
    "AZURE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_AD_TOKEN",
    "AZURE_OPENAI_AD_TOKEN",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
    "AZURE_USERNAME",
    "AZURE_PASSWORD",
    "AZURE_FEDERATED_TOKEN_FILE",
)


class _EntraClientSecretCredential:
    def __init__(self, tenant_id: str, client_id: str, client_secret: str) -> None:
        self.issued_token: Final = f"entra-token-{tenant_id}-{client_id}-{client_secret}"

    def get_token(self, *scopes: str, **options: object) -> AccessToken:
        return AccessToken(self.issued_token, 4102444800)


_STATIC_TOKEN_CREDENTIALS: Final = MappingProxyType({"azure_ad_token": "static-entra-token"})
_CLIENT_SECRET_CREDENTIALS: Final = MappingProxyType(
    {"tenant_id": "files-tenant", "client_id": "files-client", "client_secret": "files-secret"}
)
_ENV_API_KEY: Final = MappingProxyType({"AZURE_API_KEY": "env-api-key"})
_NO_ENV: Final = MappingProxyType({})

_AZURE_AUTH_CASES: Final = (
    pytest.param(_STATIC_TOKEN_CREDENTIALS, "static-entra-token", _NO_ENV, (True, None), id="azure-ad-token"),
    pytest.param(
        _CLIENT_SECRET_CREDENTIALS,
        "entra-token-files-tenant-files-client-files-secret",
        _NO_ENV,
        (True, None),
        id="client-secret",
    ),
    pytest.param(
        _STATIC_TOKEN_CREDENTIALS, "static-entra-token", _ENV_API_KEY, (True, None), id="azure-ad-token-over-env-key"
    ),
    pytest.param(
        _CLIENT_SECRET_CREDENTIALS,
        "entra-token-files-tenant-files-client-files-secret",
        _ENV_API_KEY,
        (True, None),
        id="client-secret-over-env-key",
    ),
    pytest.param(
        MappingProxyType({**_CLIENT_SECRET_CREDENTIALS, "api_key": "explicit-deployment-key"}),
        "entra-token-files-tenant-files-client-files-secret",
        _ENV_API_KEY,
        (False, "explicit-deployment-key"),
        id="explicit-api-key-over-client-secret",
    ),
)

_AZURE_FILE_READS: Final = (
    pytest.param("retrieve", "/openai/files/file-abc123", dict(_FINE_TUNE_FILE_JSON), id="retrieve"),
    pytest.param("list", "/openai/files", {"object": "list", "data": [dict(_FINE_TUNE_FILE_JSON)]}, id="list"),
)


async def _read_azure_files(operation: str, sync_mode: bool, call_kwargs: Mapping[str, object]) -> tuple[str, ...]:
    match operation, sync_mode:
        case "retrieve", True:
            return (litellm.file_retrieve(file_id="file-abc123", **call_kwargs).id,)
        case "retrieve", False:
            return ((await litellm.afile_retrieve(file_id="file-abc123", **call_kwargs)).id,)
        case "list", True:
            return tuple(file.id for file in litellm.file_list(**call_kwargs).data)
        case _:
            return tuple(file.id for file in (await litellm.afile_list(**call_kwargs)).data)


_AZURE_FILE_CALLS: Final = (
    pytest.param(
        "create", "POST", "/openai/files", lambda: httpx.Response(200, json=dict(_FINE_TUNE_FILE_JSON)), id="create"
    ),
    pytest.param(
        "retrieve",
        "GET",
        "/openai/files/file-abc123",
        lambda: httpx.Response(200, json=dict(_FINE_TUNE_FILE_JSON)),
        id="retrieve",
    ),
    pytest.param(
        "delete",
        "DELETE",
        "/openai/files/file-abc123",
        lambda: httpx.Response(200, json={"id": "file-abc123", "object": "file", "deleted": True}),
        id="delete",
    ),
    pytest.param(
        "list",
        "GET",
        "/openai/files",
        lambda: httpx.Response(200, json={"object": "list", "data": [dict(_FINE_TUNE_FILE_JSON)]}),
        id="list",
    ),
    pytest.param(
        "content",
        "GET",
        "/openai/files/file-abc123/content",
        lambda: httpx.Response(200, content=_FILE_BODY),
        id="content",
    ),
)


async def _call_azure_files(operation: str, sync_mode: bool, call_kwargs: Mapping[str, object]) -> None:
    match operation, sync_mode:
        case "create", True:
            litellm.create_file(file=("mydata.jsonl", _FILE_BODY), purpose="fine-tune", **call_kwargs)
        case "create", False:
            await litellm.acreate_file(file=("mydata.jsonl", _FILE_BODY), purpose="fine-tune", **call_kwargs)
        case "delete", True:
            litellm.file_delete(file_id="file-abc123", **call_kwargs)
        case "delete", False:
            await litellm.afile_delete(file_id="file-abc123", **call_kwargs)
        case "content", True:
            litellm.file_content(file_id="file-abc123", **call_kwargs)
        case "content", False:
            await litellm.afile_content(file_id="file-abc123", **call_kwargs)
        case _:
            await _read_azure_files(operation, sync_mode, call_kwargs)


@pytest.mark.parametrize("credentials, bearer_token, env, expected_auth", _AZURE_AUTH_CASES)
@pytest.mark.parametrize("operation, method, path, answer", _AZURE_FILE_CALLS)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_azure_file_calls_prefer_deployment_entra_credentials_over_env_key(
    sync_mode: bool,
    operation: str,
    method: str,
    path: str,
    answer: Callable[[], httpx.Response],
    credentials: Mapping[str, str],
    bearer_token: str,
    env: Mapping[str, str],
    expected_auth: tuple[bool, str | None],
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    for env_var, value in env.items():
        monkeypatch.setenv(env_var, value)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("azure.identity.ClientSecretCredential", _EntraClientSecretCredential)
    api_base: Final = f"https://{request.node.callspec.id.lower()}.openai.azure.test"
    azure_route: Final = respx_mock.route(
        method=method, url=f"{api_base}{path}", params={"api-version": _AZURE_FILES_API_VERSION}
    ).mock(side_effect=lambda _: answer())

    await _call_azure_files(
        operation,
        sync_mode,
        {"custom_llm_provider": "azure", "api_base": api_base, "api_version": _AZURE_FILES_API_VERSION, **credentials},
    )

    assert {
        (call.request.headers.get("authorization") == f"Bearer {bearer_token}", call.request.headers.get("api-key"))
        for call in azure_route.calls
    } == {expected_auth}


@pytest.mark.parametrize("operation, path, answer", _AZURE_FILE_READS)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_azure_file_reads_use_the_callers_client_for_that_call_only(
    sync_mode: bool,
    operation: str,
    path: str,
    answer: Mapping[str, object],
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://caller-client-{request.node.callspec.id.lower()}.openai.azure.test"
    azure_route: Final = respx_mock.get(f"{api_base}{path}", params={"api-version": _AZURE_FILES_API_VERSION}).respond(
        200, json=answer
    )
    client_class: Final = openai.AzureOpenAI if sync_mode else openai.AsyncAzureOpenAI
    caller_client: Final = client_class(
        api_key="caller-client-key", api_version=_AZURE_FILES_API_VERSION, azure_endpoint=api_base
    )
    call_kwargs: Final = MappingProxyType(
        {
            "custom_llm_provider": "azure",
            "api_base": api_base,
            "api_version": _AZURE_FILES_API_VERSION,
            "api_key": "litellm-built-client-key",
        }
    )

    file_ids_through_callers_client: Final = await _read_azure_files(
        operation, sync_mode, {**call_kwargs, "client": caller_client}
    )
    file_ids_without_a_client: Final = await _read_azure_files(operation, sync_mode, call_kwargs)

    assert file_ids_through_callers_client == file_ids_without_a_client == ("file-abc123",)
    assert [call.request.headers["api-key"] for call in azure_route.calls] == [
        "caller-client-key",
        "litellm-built-client-key",
    ]


# Azure's FileState values, per https://learn.microsoft.com/en-us/rest/api/azureopenai/files/upload (read 2026-12-04)
@pytest.mark.parametrize(
    "azure_file_state", ["uploaded", "pending", "running", "processed", "error", "deleting", "deleted"]
)
async def test_azure_file_retrieve_returns_a_file_in_any_state_azure_reports(
    azure_file_state: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://file-state-{azure_file_state}.openai.azure.test"
    respx_mock.get(f"{api_base}/openai/files/file-abc123", params={"api-version": _AZURE_FILES_API_VERSION}).respond(
        200, json={**_FINE_TUNE_FILE_JSON, "status": azure_file_state}
    )

    file_object: Final = await litellm.afile_retrieve(
        file_id="file-abc123",
        custom_llm_provider="azure",
        api_base=api_base,
        api_version=_AZURE_FILES_API_VERSION,
        **_STATIC_TOKEN_CREDENTIALS,
    )

    assert (file_object.id, file_object.status) == ("file-abc123", azure_file_state)


@pytest.mark.parametrize("operation, path, answer", _AZURE_FILE_READS)
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
async def test_azure_file_reads_ignore_an_http_handler_passed_as_the_client(
    sync_mode: bool,
    operation: str,
    path: str,
    answer: Mapping[str, object],
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    for env_var in _AZURE_CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://http-handler-{request.node.callspec.id.lower()}.openai.azure.test"
    azure_route: Final = respx_mock.get(f"{api_base}{path}", params={"api-version": _AZURE_FILES_API_VERSION}).respond(
        200, json=answer
    )

    file_ids: Final = await _read_azure_files(
        operation,
        sync_mode,
        {
            "custom_llm_provider": "azure",
            "api_base": api_base,
            "api_version": _AZURE_FILES_API_VERSION,
            "api_key": "litellm-built-client-key",
            "client": HTTPHandler() if sync_mode else AsyncHTTPHandler(),
        },
    )

    assert file_ids == ("file-abc123",)
    assert [call.request.headers["api-key"] for call in azure_route.calls] == ["litellm-built-client-key"]


_PROVIDERS_WITH_A_FILES_ROUTE: Final = (
    "anthropic, azure, bedrock, gemini, hosted_vllm, litellm_proxy, manus, mistral, openai, vertex_ai, xai"
)
_PROVIDERS_THAT_LIST_FILES: Final = "anthropic, azure, bedrock, hosted_vllm, litellm_proxy, manus, mistral, openai, xai"


@pytest.mark.parametrize(
    "operation, call, supported",
    [
        pytest.param(
            "create_file",
            lambda: litellm.create_file(
                file=("batch.jsonl", b"{}\n", "application/jsonl"), purpose="batch", custom_llm_provider="cohere"
            ),
            _PROVIDERS_WITH_A_FILES_ROUTE,
            id="create_file",
        ),
        pytest.param(
            "file_retrieve",
            lambda: litellm.file_retrieve(file_id="file-abc123", custom_llm_provider="cohere"),
            _PROVIDERS_WITH_A_FILES_ROUTE,
            id="file_retrieve",
        ),
        pytest.param(
            "file_delete",
            lambda: litellm.file_delete(file_id="file-abc123", custom_llm_provider="cohere"),
            _PROVIDERS_WITH_A_FILES_ROUTE,
            id="file_delete",
        ),
        pytest.param(
            "file_list",
            lambda: litellm.file_list(custom_llm_provider="cohere"),
            _PROVIDERS_THAT_LIST_FILES,
            id="file_list",
        ),
        pytest.param(
            "file_content",
            lambda: litellm.file_content(file_id="file-abc123", custom_llm_provider="cohere"),
            _PROVIDERS_WITH_A_FILES_ROUTE,
            id="file_content",
        ),
    ],
)
def test_unsupported_provider_error_names_every_provider_the_file_operation_routes(
    operation: str, call: Callable[[], object], supported: str
):
    with pytest.raises(litellm.BadRequestError) as exc_info:
        call()

    assert exc_info.value.message == (
        f"litellm.BadRequestError: LiteLLM doesn't support cohere for '{operation}'. Supported providers: {supported}."
    )


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_file_list_error_leaves_out_providers_whose_files_config_cannot_list(custom_llm_provider: str):
    with pytest.raises(NotImplementedError, match="does not support file listing"):
        litellm.file_list(custom_llm_provider=custom_llm_provider, api_key="unused", api_base="http://127.0.0.1:9")

    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.file_list(custom_llm_provider="cohere")

    assert custom_llm_provider not in exc_info.value.message


@pytest.mark.parametrize(
    ("custom_llm_provider", "expected_authorization"),
    (("hosted_vllm", "Bearer vllm-own-key"), ("openai", "Bearer openai-canary")),
)
def test_create_file_sends_the_openai_key_only_to_openai(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, expected_authorization: str
):
    for attribute in ("api_key", "openai_key"):
        monkeypatch.setattr(litellm, attribute, None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "vllm-own-key")

    with respx.mock() as upstream:
        route: Final = upstream.post("https://files.unit-test/v1/files").respond(
            200,
            json={
                "id": "file-1",
                "object": "file",
                "bytes": 2,
                "created_at": 1,
                "filename": "f.jsonl",
                "purpose": "batch",
            },
        )
        litellm.create_file(
            file=("f.jsonl", b"{}"),
            purpose="batch",
            custom_llm_provider=custom_llm_provider,
            api_base="https://files.unit-test/v1",
        )

    assert route.calls.last.request.headers["authorization"] == expected_authorization


def test_streamed_file_content_never_sends_the_openai_key_to_hosted_vllm(monkeypatch: pytest.MonkeyPatch):
    for attribute in ("api_key", "openai_key"):
        monkeypatch.setattr(litellm, attribute, None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "vllm-own-key")

    with respx.mock() as upstream:
        route: Final = upstream.get("https://files.unit-test/v1/files/file-1/content").respond(200, content=b"{}")
        litellm.file_content(
            file_id="file-1", custom_llm_provider="hosted_vllm", api_base="https://files.unit-test/v1", stream=True
        )

    assert route.calls.last.request.headers["authorization"] == "Bearer vllm-own-key"


@pytest.mark.parametrize(
    ("hosted_vllm_api_base", "expected_host", "expected_authorization"),
    (
        ("https://vllm.unit-test/v1", "api.openai.com", "Bearer openai-canary"),
        (None, "api.openai.com", "Bearer openai-canary"),
    ),
    ids=("a-chat-only-env-base-does-not-move-files", "the-openai-base-keeps-the-openai-key"),
)
def test_hosted_vllm_files_without_an_api_base_keep_the_openai_host_and_key(
    monkeypatch: pytest.MonkeyPatch,
    hosted_vllm_api_base: str | None,
    expected_host: str,
    expected_authorization: str,
):
    for attribute in ("api_key", "openai_key", "api_base"):
        monkeypatch.setattr(litellm, attribute, None)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "HOSTED_VLLM_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "vllm-own-key")
    if hosted_vllm_api_base is not None:
        monkeypatch.setenv("HOSTED_VLLM_API_BASE", hosted_vllm_api_base)

    with respx.mock() as upstream:
        route: Final = upstream.get(url__regex=r".*/files/file-1$").respond(
            200,
            json={
                "id": "file-1",
                "object": "file",
                "bytes": 2,
                "created_at": 1,
                "filename": "f.jsonl",
                "purpose": "batch",
            },
        )
        litellm.file_retrieve(file_id="file-1", custom_llm_provider="hosted_vllm")

    assert route.calls.last.request.url.host == expected_host
    assert route.calls.last.request.headers["authorization"] == expected_authorization


class _SecretManagerWithAnotherOpenAIKey(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="unit-test")

    async def async_read_secret(
        self, secret_name: str, optional_params: dict | None = None, timeout: float | httpx.Timeout | None = None
    ) -> str | None:
        return self.sync_read_secret(secret_name, optional_params, timeout)

    def sync_read_secret(
        self, secret_name: str, optional_params: dict | None = None, timeout: float | httpx.Timeout | None = None
    ) -> str | None:
        return "manager-canary"


def test_openai_files_keep_the_environment_key_when_a_secret_manager_is_configured(monkeypatch: pytest.MonkeyPatch):
    for attribute in ("api_key", "openai_key", "api_base"):
        monkeypatch.setattr(litellm, attribute, None)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "secret_manager_client", _SecretManagerWithAnotherOpenAIKey())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary")

    with respx.mock() as upstream:
        route: Final = upstream.get(url__regex=r".*/files/file-1$").respond(
            200,
            json={
                "id": "file-1",
                "object": "file",
                "bytes": 2,
                "created_at": 1,
                "filename": "f.jsonl",
                "purpose": "batch",
            },
        )
        litellm.file_retrieve(file_id="file-1", custom_llm_provider="openai")

    assert route.calls.last.request.headers["authorization"] == "Bearer openai-canary"


def test_create_file_passthrough_allows_bedrock_batch_and_rejects_non_batch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    native_jsonl = b'{"recordId": "r1", "modelInput": {"prompt": "hi"}}\n'

    with pytest.raises(litellm.exceptions.BadRequestError) as exc_info:
        litellm.create_file(
            file=("native.jsonl", native_jsonl, "application/jsonl"),
            purpose="assistants",
            custom_llm_provider="bedrock",
            passthrough=True,
        )
    assert exc_info.value.status_code == 400
    assert "bedrock" in exc_info.value.message

    with pytest.raises(litellm.exceptions.BadRequestError) as missing_model_exc:
        litellm.create_file(
            file=("native.jsonl", native_jsonl, "application/jsonl"),
            purpose="batch",
            custom_llm_provider="bedrock",
            passthrough=True,
        )
    assert missing_model_exc.value.status_code == 400
    assert "model" in missing_model_exc.value.message

    with respx.mock() as upstream:
        put_route: Final = upstream.put(
            url__regex=r"https://s3\.us-east-1\.amazonaws\.com/my-bucket/.*\.jsonl$"
        ).respond(200, headers={"ETag": '"etag-1"'})
        file_obj = litellm.create_file(
            file=("native.jsonl", native_jsonl, "application/jsonl"),
            purpose="batch",
            custom_llm_provider="bedrock",
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            aws_region_name="us-east-1",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            s3_bucket_name="my-bucket",
            passthrough=True,
        )

    assert put_route.called
    assert put_route.calls.last.request.content == native_jsonl
    assert file_obj.id.startswith("s3://my-bucket/litellm-bedrock-files-")
