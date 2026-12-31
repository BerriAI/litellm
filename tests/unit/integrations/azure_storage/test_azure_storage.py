import asyncio
import base64
import gc
import json
import re
import sys
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import accumulate, chain
from types import SimpleNamespace
from typing import ClassVar, Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import unquote

import httpx
import pytest
from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError

import litellm
from litellm.constants import _DEFAULT_TTL_FOR_HTTPX_CLIENTS, INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.integrations.azure_storage import azure_storage as azure_storage_module
from litellm.integrations.azure_storage.azure_storage import (
    _COLD_STORAGE_SIGN_IN_WAIT_SECONDS,
    _MAX_LOGS_HELD_FOR_RETRY,
    AzureBlobStorageLogger,
    AzureStorageLogQueueItem,
    _cached_credential_chain_token_provider,
    _queued_log,
    adls_safe_file_name,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    SETTLES_BACKGROUND_RESPONSE_KWARG,
    BackgroundResponseSettlement,
)
from litellm.types.secret_managers.get_azure_ad_token_provider import AzureCredentialType
from litellm.types.utils import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    StandardAuditLogPayload,
    StandardLoggingPayload,
)


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up required environment variables for Azure Storage"""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "test-account")
    monkeypatch.setenv("AZURE_STORAGE_FILE_SYSTEM", "test-container")
    monkeypatch.setenv("AZURE_STORAGE_TENANT_ID", "test-tenant-id")
    monkeypatch.setenv("AZURE_STORAGE_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("AZURE_STORAGE_CLIENT_SECRET", "test-client-secret")
    monkeypatch.delenv("AZURE_STORAGE_ENDPOINT_SUFFIX", raising=False)


@pytest.fixture
def mock_gov_env_vars(mock_env_vars, monkeypatch):
    """Point the logger at an Azure Government storage account"""
    monkeypatch.setenv("AZURE_STORAGE_ENDPOINT_SUFFIX", "core.usgovcloudapi.net")


@pytest.fixture
def workload_identity_env_vars(monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "test-account")
    monkeypatch.setenv("AZURE_STORAGE_FILE_SYSTEM", "test-container")
    for unset in (
        "AZURE_STORAGE_TENANT_ID",
        "AZURE_STORAGE_CLIENT_ID",
        "AZURE_STORAGE_CLIENT_SECRET",
        "AZURE_STORAGE_ACCOUNT_KEY",
        "AZURE_STORAGE_ENDPOINT_SUFFIX",
        "AZURE_CLIENT_SECRET",
        "AZURE_CREDENTIAL",
        "AZURE_TOKEN_CREDENTIALS",
        "AZURE_SCOPE",
    ):
        monkeypatch.delenv(unset, raising=False)
    monkeypatch.setenv("AZURE_CLIENT_ID", "workload-identity-client-id")
    monkeypatch.setenv("AZURE_TENANT_ID", "workload-identity-tenant-id")
    monkeypatch.setenv("AZURE_FEDERATED_TOKEN_FILE", "/var/run/secrets/azure/tokens/azure-identity-token")


@pytest.mark.asyncio
async def test_async_upload_payload_to_azure_blob_storage(mock_env_vars):
    """
    Test that async_upload_payload_to_azure_blob_storage correctly uploads
    a payload to Azure Blob Storage using the 3-step process (create, append, flush).
    """
    with (
        patch("litellm.integrations.azure_storage.azure_storage.get_async_httpx_client") as mock_get_client,
        patch("litellm.integrations.azure_storage.azure_storage.get_azure_ad_token_from_entra_id") as mock_get_token,
    ):
        # Create mock HTTP client
        mock_http_client = AsyncMock()
        mock_response = MagicMock()
        mock_http_client.put.return_value = mock_response
        mock_http_client.patch.return_value = mock_response
        mock_get_client.return_value = mock_http_client

        # Mock Azure AD token provider
        mock_token_provider = MagicMock()
        mock_token_provider.return_value = "mock-azure-ad-token"
        mock_get_token.return_value = mock_token_provider

        # Create logger instance
        logger = AzureBlobStorageLogger()

        # Set a valid token to avoid token refresh during test
        logger.azure_auth_token = "mock-azure-ad-token"
        logger.token_expiry = None  # Set to None so token refresh check passes

        # Create test payload
        test_payload: StandardLoggingPayload = {
            "id": "test-log-id-123",
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
        }

        # Call the method under test
        await logger.async_upload_payload_to_azure_blob_storage(test_payload)

        # Verify HTTP client was obtained
        mock_get_client.assert_called_once()

        # Verify the 3-step upload process was called correctly
        # Step 1: Create file
        expected_base_url = "https://test-account.dfs.core.windows.net/test-container/test-log-id-123.json"
        mock_http_client.put.assert_called_once()
        put_call_args = mock_http_client.put.call_args
        assert put_call_args[0][0] == f"{expected_base_url}?resource=file"
        assert put_call_args[1]["headers"]["x-ms-version"] is not None
        assert put_call_args[1]["headers"]["Authorization"] == "Bearer mock-azure-ad-token"

        # Step 2: Append data
        assert mock_http_client.patch.call_count == 2  # Called for append and flush
        append_call = mock_http_client.patch.call_args_list[0]
        assert append_call[0][0] == f"{expected_base_url}?action=append&position=0"
        assert append_call[1]["headers"]["x-ms-version"] is not None
        assert append_call[1]["headers"]["Content-Type"] == "application/json"
        assert append_call[1]["headers"]["Authorization"] == "Bearer mock-azure-ad-token"
        assert "test-log-id-123" in append_call[1]["data"]

        # Step 3: Flush data
        flush_call = mock_http_client.patch.call_args_list[1]
        assert "action=flush" in flush_call[0][0]
        assert flush_call[1]["headers"]["x-ms-version"] is not None
        assert flush_call[1]["headers"]["Authorization"] == "Bearer mock-azure-ad-token"

        # Verify raise_for_status was called on all responses
        assert mock_response.raise_for_status.call_count == 3


@pytest.mark.asyncio
async def test_async_upload_payload_uses_configured_endpoint_suffix(mock_gov_env_vars):
    """
    AZURE_STORAGE_ENDPOINT_SUFFIX must reach the Entra-ID REST upload path so a
    sovereign-cloud account is addressed instead of the commercial dfs host.
    """
    with patch("litellm.integrations.azure_storage.azure_storage.get_async_httpx_client") as mock_get_client:
        mock_http_client = AsyncMock()
        mock_response = MagicMock()
        mock_http_client.put.return_value = mock_response
        mock_http_client.patch.return_value = mock_response
        mock_get_client.return_value = mock_http_client

        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "mock-azure-ad-token"
        logger.token_expiry = None

        test_payload: StandardLoggingPayload = {"id": "gov-log-id"}

        await logger.async_upload_payload_to_azure_blob_storage(test_payload)

        expected_base_url = "https://test-account.dfs.core.usgovcloudapi.net/test-container/gov-log-id.json"
        assert mock_http_client.put.call_args[0][0] == f"{expected_base_url}?resource=file"
        assert mock_http_client.patch.call_args_list[0][0][0] == f"{expected_base_url}?action=append&position=0"
        assert mock_http_client.patch.call_args_list[1][0][0].startswith(f"{expected_base_url}?action=flush")


@pytest.mark.asyncio
async def test_service_client_uses_configured_endpoint_suffix(mock_gov_env_vars):
    """
    The account key path builds its own account_url; the Azure SDK derives the blob
    host from it, so the suffix has to be applied here too.
    """
    fake_aio_module = MagicMock()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger()
        await logger.get_service_client()

    assert (
        fake_aio_module.DataLakeServiceClient.call_args.kwargs["account_url"]
        == "https://test-account.dfs.core.usgovcloudapi.net"
    )


@pytest.mark.asyncio
async def test_upload_authenticates_through_the_credential_chain_under_workload_identity(
    workload_identity_env_vars,
):
    build_provider = MagicMock(return_value=lambda: "workload-identity-token")
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted request headers
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client"
    ) as mock_get_client:
        mock_http_client = AsyncMock()
        mock_http_client.put.return_value = MagicMock()
        mock_http_client.patch.return_value = MagicMock()
        mock_get_client.return_value = mock_http_client

        logger = AzureBlobStorageLogger(build_credential_chain_token_provider=build_provider)
        await logger.async_upload_payload_to_azure_blob_storage({"id": "wif-log-id"})

    build_provider.assert_called_once_with()
    assert logger.azure_auth_token == "workload-identity-token"
    sent_headers = [mock_http_client.put.call_args[1]["headers"]] + [
        call[1]["headers"] for call in mock_http_client.patch.call_args_list
    ]
    assert len(sent_headers) == 3
    assert all(headers["Authorization"] == "Bearer workload-identity-token" for headers in sent_headers)


def test_default_chain_provider_is_storage_scoped_and_built_once_per_process():
    _cached_credential_chain_token_provider.cache_clear()
    with (
        patch(  # test-quality-ok: assert the default factory's fixed scope and credential type without constructing Azure SDK credentials
            "litellm.integrations.azure_storage.azure_storage.get_azure_ad_token_provider",
            return_value=lambda: "chain-token",
        ) as mock_builder
    ):
        first = _cached_credential_chain_token_provider()
        second = _cached_credential_chain_token_provider()
    _cached_credential_chain_token_provider.cache_clear()

    assert first is second
    assert first() == "chain-token"
    mock_builder.assert_called_once_with(
        azure_scope="https://storage.azure.com/.default",
        azure_credential=AzureCredentialType.DeploymentIdentityCredential,
    )


def test_storage_chain_reaches_only_the_identities_a_deployment_carries(workload_identity_env_vars):
    """
    The chain runs on a server, where a developer sign-in is a person and not the deployment, so
    the storage token must come from workload identity or managed identity or from nothing
    """
    _cached_credential_chain_token_provider.cache_clear()
    with patch("azure.identity.get_bearer_token_provider", return_value=lambda: "chain-token") as bearer:
        _cached_credential_chain_token_provider()
    _cached_credential_chain_token_provider.cache_clear()

    bearer.assert_called_once()
    with bearer.call_args.args[0] as chain:
        assert {type(link).__name__ for link in chain.credentials} == {
            "WorkloadIdentityCredential",
            "ManagedIdentityCredential",
        }


@pytest.mark.asyncio
async def test_chain_tokens_are_read_from_the_provider_on_every_refresh(
    workload_identity_env_vars,
):
    provider = MagicMock(side_effect=["chain-token-1", "chain-token-2"])
    logger = AzureBlobStorageLogger(build_credential_chain_token_provider=MagicMock(return_value=provider))
    await logger.set_valid_azure_ad_token()
    first_token = logger.azure_auth_token
    await logger.set_valid_azure_ad_token()

    assert first_token == "chain-token-1"
    assert logger.azure_auth_token == "chain-token-2"
    assert provider.call_count == 2


@pytest.mark.asyncio
async def test_chain_token_read_yields_to_the_event_loop(workload_identity_env_vars):
    """
    The chain walk is blocking I/O (IMDS probe, CLI subprocess), so reading the provider
    inline would stall every request on the worker. Prove other coroutines run during the read.
    """
    loop_was_free = threading.Event()

    def provider() -> str:
        if not loop_was_free.wait(timeout=5):
            raise TimeoutError("the event loop never ran the observer while the token was being read")
        return "chain-token"

    async def observer():
        loop_was_free.set()

    logger = AzureBlobStorageLogger(build_credential_chain_token_provider=MagicMock(return_value=provider))
    observer_task = asyncio.create_task(observer())
    await logger.set_valid_azure_ad_token()
    await observer_task

    assert logger.azure_auth_token == "chain-token"


@pytest.mark.asyncio
async def test_empty_string_service_principal_vars_still_use_the_credential_chain(
    workload_identity_env_vars, monkeypatch
):
    for name in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.setenv(name, "")

    logger = AzureBlobStorageLogger(
        build_credential_chain_token_provider=MagicMock(return_value=lambda: "workload-identity-token")
    )
    await logger.set_valid_azure_ad_token()

    assert logger.azure_auth_token == "workload-identity-token"


@pytest.mark.asyncio
async def test_storage_scoped_service_principal_yields_to_the_event_loop(mock_env_vars):
    loop: Final = asyncio.get_running_loop()
    loop_was_free: Final = threading.Event()

    def provider() -> str:
        loop.call_soon_threadsafe(loop_was_free.set)
        if not loop_was_free.wait(timeout=5):
            raise TimeoutError("service principal token refresh blocked the event loop")
        return "client-secret-token"

    build_provider = MagicMock()
    with (
        patch(  # test-quality-ok: assert the storage scope passed to the shared token factory without making an external auth call
            "litellm.integrations.azure_storage.azure_storage.get_azure_ad_token_from_entra_id",
            return_value=provider,
        ) as mock_entra_id
    ):
        logger = AzureBlobStorageLogger(build_credential_chain_token_provider=build_provider)
        await logger.set_valid_azure_ad_token()

    assert logger.azure_auth_token == "client-secret-token"
    build_provider.assert_not_called()
    assert mock_entra_id.call_args.kwargs == {
        "tenant_id": "test-tenant-id",
        "client_id": "test-client-id",
        "client_secret": "test-client-secret",
        "scope": "https://storage.azure.com/.default",
    }


@pytest.mark.parametrize(
    "missing_var",
    ["AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"],
)
@pytest.mark.asyncio
async def test_partially_configured_service_principal_still_names_the_missing_variable(
    mock_env_vars, monkeypatch, missing_var
):
    monkeypatch.delenv(missing_var)

    build_provider = MagicMock()
    logger = AzureBlobStorageLogger(build_credential_chain_token_provider=build_provider)
    with pytest.raises(ValueError, match=f"Missing required environment variable: {missing_var}"):
        await logger.set_valid_azure_ad_token()

    build_provider.assert_not_called()


@pytest.mark.asyncio
async def test_account_key_auth_never_requests_a_token(workload_identity_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")

    file_client = MagicMock()
    file_client.create_file = AsyncMock()
    file_client.append_data = AsyncMock()
    file_client.flush_data = AsyncMock()
    file_system_client = MagicMock()
    file_system_client.get_file_client = MagicMock(return_value=file_client)
    service_client = MagicMock()
    service_client.get_file_system_client = MagicMock(return_value=file_system_client)
    fake_aio_module = MagicMock()
    fake_aio_module.DataLakeServiceClient = MagicMock(return_value=service_client)

    build_provider = MagicMock()
    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger(build_credential_chain_token_provider=build_provider)
        await logger.async_upload_payload_to_azure_blob_storage({"id": "account-key-log-id"})

    build_provider.assert_not_called()
    assert logger.azure_auth_token is None
    file_client.flush_data.assert_awaited_once()
    assert fake_aio_module.DataLakeServiceClient.call_args.kwargs["credential"] == "dGVzdC1rZXk="


@pytest.mark.asyncio
async def test_service_client_defaults_to_commercial_endpoint(mock_env_vars):
    """Unset AZURE_STORAGE_ENDPOINT_SUFFIX keeps the pre-existing commercial host"""
    fake_aio_module = MagicMock()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger()
        await logger.get_service_client()

    assert (
        fake_aio_module.DataLakeServiceClient.call_args.kwargs["account_url"]
        == "https://test-account.dfs.core.windows.net"
    )


def _fake_datalake_module() -> MagicMock:
    fake_aio_module = MagicMock()
    fake_aio_module.DataLakeServiceClient.side_effect = lambda **_: MagicMock(close=AsyncMock())
    return fake_aio_module


@pytest.mark.asyncio
async def test_service_client_is_reused_until_its_ttl_elapses(mock_env_vars):
    """Within the TTL every upload must share one live client; closing a client
    that is still in use by a concurrent upload fails that upload with an Azure
    AuthenticationFailed error and drops the audit record"""
    fake_aio_module = _fake_datalake_module()
    now = 1_000_000.0

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger(clock=lambda: now)
        first = await logger.get_service_client()
        second = await logger.get_service_client()

    assert second is first, "a second call inside the TTL must return the same client"
    first.close.assert_not_awaited()
    assert fake_aio_module.DataLakeServiceClient.call_count == 1


@pytest.mark.asyncio
async def test_service_client_is_replaced_once_its_ttl_elapses(mock_env_vars):
    fake_aio_module = _fake_datalake_module()
    ticks = iter((1_000_000.0, 1_000_000.0 + _DEFAULT_TTL_FOR_HTTPX_CLIENTS + 1, 2_000_000.0))

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger(clock=lambda: next(ticks))
        first = await logger.get_service_client()
        second = await logger.get_service_client()

    assert second is not first, "an expired client must be closed and rebuilt"
    first.close.assert_awaited_once()
    second.close.assert_not_awaited()
    assert fake_aio_module.DataLakeServiceClient.call_count == 2


@pytest.mark.asyncio
async def test_service_client_is_replaced_at_the_exact_ttl_boundary(mock_env_vars):
    fake_aio_module = _fake_datalake_module()
    ticks = iter((1_000_000.0, 1_000_000.0 + _DEFAULT_TTL_FOR_HTTPX_CLIENTS, 2_000_000.0))

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger(clock=lambda: next(ticks))
        first = await logger.get_service_client()
        second = await logger.get_service_client()

    assert second is not first, "a call exactly at the TTL must rebuild the client"
    first.close.assert_awaited_once()
    second.close.assert_not_awaited()
    assert fake_aio_module.DataLakeServiceClient.call_count == 2


@pytest.mark.parametrize(
    ("payload_id", "expected"),
    (
        ("resp_YWJj", "resp_YWJj.json"),
        ("resp_YWJjZA==", "resp_YWJjZA.json"),
        ("resp_YWJjZGU=", "resp_YWJjZGU.json"),
        ("resp_+/8=", "resp_+_8.json"),
        ("resp_a+b", "resp_a+b.json"),
        ("chatcmpl-abc123", "chatcmpl-abc123.json"),
    ),
)
def test_adls_safe_file_name_rewrites_base64_padding_and_reserved_characters(payload_id, expected):
    name = adls_safe_file_name(payload_id)
    assert name == expected, f"{payload_id!r} must map to {expected!r}, got {name!r}"
    assert re.fullmatch(r"[A-Za-z0-9._+-]+\.json", name), (
        f"{name!r} must contain no characters Data Lake treats as path separators or signing input"
    )


def test_adls_safe_file_name_rewrites_only_responses_ids():
    ids = ("svc/req-1", "svc_req-1", "trace=7", "trace7", "resp_YWJjZA==", "resp_+/8=")
    names = {payload_id: adls_safe_file_name(payload_id) for payload_id in ids}
    assert names == {
        "svc/req-1": "svc/req-1.json",
        "svc_req-1": "svc_req-1.json",
        "trace=7": "trace=7.json",
        "trace7": "trace7.json",
        "resp_YWJjZA==": "resp_YWJjZA.json",
        "resp_+/8=": "resp_+_8.json",
    }, "caller-chosen ids must keep their own names so none overwrites another, while resp_ ids are rewritten"


def test_adls_safe_file_name_rewrites_ids_with_dot_or_empty_path_segments():
    ids = (
        "../other-filesystem/x",
        "../2026-09-30/x",
        "svc/../../x",
        "%2e%2e/other-filesystem/x",
        ".%2E/x",
        "a..b/c",
        "../",
        "svc/./x",
        "./x",
        "svc//x",
        "/x",
        "x/",
    )
    names = {payload_id: adls_safe_file_name(payload_id) for payload_id in ids}
    assert names == {
        "../other-filesystem/x": ".._other-filesystem_x.json",
        "../2026-09-30/x": ".._2026-09-30_x.json",
        "svc/../../x": "svc_.._.._x.json",
        "%2e%2e/other-filesystem/x": "%2e%2e_other-filesystem_x.json",
        ".%2E/x": ".%2E_x.json",
        "a..b/c": "a..b/c.json",
        "../": ".._.json",
        "svc/./x": "svc_._x.json",
        "./x": "._x.json",
        "svc//x": "svc__x.json",
        "/x": "_x.json",
        "x/": "x_.json",
    }, "a dot or empty segment must never reach the Data Lake path, while ids without one keep their own names"


def test_adls_safe_file_name_is_deterministic_and_distinct_per_id():
    ids = (
        "resp_" + base64.b64encode(b"a").decode(),
        "resp_" + base64.b64encode(b"ab").decode(),
        "resp_" + base64.b64encode(b"abc").decode(),
        "resp_" + base64.b64encode(b"abcd").decode(),
        "resp_" + base64.b64encode(b"\xfb\xff").decode(),
    )
    names = tuple(adls_safe_file_name(payload_id) for payload_id in ids)
    again = tuple(adls_safe_file_name(payload_id) for payload_id in ids)
    assert names == again, "the rewrite must be deterministic for a given id"
    assert len(set(names)) == len(ids), f"distinct ids must map to distinct names, got {names}"


def test_adls_safe_file_name_without_an_id_is_a_uuid_json():
    name = adls_safe_file_name(None)
    assert re.fullmatch(r"[0-9a-f-]{36}\.json", name), (
        f"an id-less payload must fall back to a uuid-named file, got {name!r}"
    )


@pytest.mark.asyncio
async def test_account_key_upload_names_the_file_adls_safe_and_keeps_the_original_id(
    workload_identity_env_vars, monkeypatch
):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")

    file_client = MagicMock()
    file_client.create_file = AsyncMock()
    file_client.append_data = AsyncMock()
    file_client.flush_data = AsyncMock()
    file_system_client = MagicMock()
    file_system_client.get_file_client = MagicMock(return_value=file_client)
    service_client = MagicMock()
    service_client.get_file_system_client = MagicMock(return_value=file_system_client)
    fake_aio_module = MagicMock()
    fake_aio_module.DataLakeServiceClient = MagicMock(return_value=service_client)

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger()
        await logger.async_upload_payload_to_azure_blob_storage({"id": "resp_YWJjZA=="})

    file_system_client.get_file_client.assert_called_once_with(
        f"{datetime.now().strftime('%Y-%m-%d')}/resp_YWJjZA.json"
    )
    body = json.loads(file_client.append_data.call_args.kwargs["data"])
    assert body["id"] == "resp_YWJjZA==", "the stored payload must keep the original id byte for byte"


@pytest.mark.asyncio
async def test_entra_upload_names_the_file_adls_safe_and_keeps_the_original_id(mock_env_vars):
    with (
        patch("litellm.integrations.azure_storage.azure_storage.get_async_httpx_client") as mock_get_client,
        patch("litellm.integrations.azure_storage.azure_storage.get_azure_ad_token_from_entra_id") as mock_get_token,
    ):
        mock_http_client = AsyncMock()
        mock_response = MagicMock()
        mock_http_client.put.return_value = mock_response
        mock_http_client.patch.return_value = mock_response
        mock_get_client.return_value = mock_http_client
        mock_token_provider = MagicMock()
        mock_token_provider.return_value = "mock-azure-ad-token"
        mock_get_token.return_value = mock_token_provider

        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "mock-azure-ad-token"
        logger.token_expiry = None

        await logger.async_upload_payload_to_azure_blob_storage({"id": "resp_YWJjZA=="})

    put_call_args = mock_http_client.put.call_args
    assert put_call_args[0][0] == (
        "https://test-account.dfs.core.windows.net/test-container/resp_YWJjZA.json?resource=file"
    ), f"the Entra path must be the rewritten name, got {put_call_args[0][0]!r}"
    append_call = mock_http_client.patch.call_args_list[0]
    assert "resp_YWJjZA==" in append_call[1]["data"], "the stored payload must keep the original id byte for byte"


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        instant = datetime(2026, 9, 30, 3, 5, 9, tzinfo=timezone.utc)
        if tz is None:
            return instant.astimezone(timezone(timedelta(hours=-7))).replace(tzinfo=None)
        return instant.astimezone(tz)


def _key_created_audit_log(audit_log_id: str) -> StandardAuditLogPayload:
    return StandardAuditLogPayload(
        id=audit_log_id,
        updated_at="2026-09-30T03:05:09+00:00",
        changed_by="admin-user",
        changed_by_api_key="hashed-admin-key",
        action="created",
        table_name="LiteLLM_VerificationToken",
        object_id="hashed-new-key",
        before_value=None,
        updated_values=json.dumps({"key_alias": "audit-key"}),
    )


@pytest.mark.asyncio
async def test_audit_log_is_uploaded_to_a_dated_audit_logs_path_with_a_service_principal(mock_env_vars, monkeypatch):
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    audit_log = _key_created_audit_log("audit-id-sp")
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client"
    ) as mock_get_client:
        mock_http_client = AsyncMock()
        mock_http_client.put.return_value = MagicMock()
        mock_http_client.patch.return_value = MagicMock()
        mock_get_client.return_value = mock_http_client

        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime(2026, 9, 30, 9, 30)
        await logger.async_log_audit_log_event(audit_log)

    file_url = (
        "https://test-account.dfs.core.windows.net/test-container/audit_logs/2026-09-30/03-05-09_audit-id-sp.json"
    )
    assert [call.args[0] for call in mock_http_client.put.call_args_list] == [f"{file_url}?resource=file"]
    append_call, flush_call = mock_http_client.patch.call_args_list
    assert append_call.args[0] == f"{file_url}?action=append&position=0"
    assert json.loads(append_call.kwargs["data"]) == audit_log
    assert flush_call.args[0] == f"{file_url}?action=flush&position={len(append_call.kwargs['data'].encode())}"
    assert logger.log_queue == [], "audit logs must not be mixed into the request log queue"


@pytest.mark.asyncio
async def test_audit_log_is_uploaded_to_a_dated_audit_logs_path_with_an_account_key(mock_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    audit_log = _key_created_audit_log("audit-id-key")

    file_client = MagicMock()
    file_client.create_file = AsyncMock()
    file_client.append_data = AsyncMock()
    file_client.flush_data = AsyncMock()
    file_system_client = MagicMock()
    file_system_client.get_file_client = MagicMock(return_value=file_client)
    service_client = MagicMock()
    service_client.get_file_system_client = MagicMock(return_value=file_system_client)
    fake_aio_module = MagicMock()
    fake_aio_module.DataLakeServiceClient = MagicMock(return_value=service_client)

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger()
        await logger.async_log_audit_log_event(audit_log)

    service_client.get_file_system_client.assert_called_once_with(file_system="test-container")
    file_system_client.get_file_client.assert_called_once_with("audit_logs/2026-09-30/03-05-09_audit-id-key.json")
    file_client.create_file.assert_awaited_once_with()
    uploaded = file_client.append_data.await_args.kwargs["data"]
    assert json.loads(uploaded) == audit_log
    assert file_client.append_data.await_args.kwargs == {"data": uploaded, "offset": 0, "length": len(uploaded)}
    file_client.flush_data.assert_awaited_once_with(position=len(uploaded), offset=0)


BACKGROUND_RESPONSE_ID: Final = "resp_YWJjZA=="
BACKGROUND_COST_POLL_KWARGS: Final = {
    "call_type": "aget_responses",
    "litellm_params": {
        "metadata": {INTERNAL_CALL_ORIGIN_METADATA_KEY: BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN},
    },
}
PASSTHROUGH_SETTLEMENT_KWARGS: Final = {
    "call_type": "pass_through_endpoint",
    "litellm_params": {"metadata": {}},
    SETTLES_BACKGROUND_RESPONSE_KWARG: BackgroundResponseSettlement.SETTLES,
}


def _background_create_cost_and_other_events(
    cost_kwargs: dict[str, object],
) -> tuple[tuple[dict[str, object], StandardLoggingPayload], ...]:
    create: Final = StandardLoggingPayload(
        id=BACKGROUND_RESPONSE_ID,
        call_type="aresponses",
        messages=[{"role": "user", "content": "background create input"}],
    )
    cost: Final = StandardLoggingPayload(id=BACKGROUND_RESPONSE_ID, call_type="aget_responses", response_cost=0.42)
    ordinary: Final = StandardLoggingPayload(id="chatcmpl-ordinary", call_type="acompletion")
    batch_retrieve: Final = StandardLoggingPayload(id="batch_abc123", call_type="aretrieve_batch", response_cost=0.07)
    return (
        ({"call_type": "aresponses", "litellm_params": {"metadata": {}}, "standard_logging_object": create}, create),
        ({**cost_kwargs, "standard_logging_object": cost}, cost),
        (
            {"call_type": "acompletion", "litellm_params": {"metadata": {}}, "standard_logging_object": ordinary},
            ordinary,
        ),
        (
            {
                "call_type": "aretrieve_batch",
                "litellm_params": {"metadata": {}},
                "standard_logging_object": batch_retrieve,
            },
            batch_retrieve,
        ),
    )


def _expected_files(
    events: tuple[tuple[dict[str, object], StandardLoggingPayload], ...],
) -> dict[str, StandardLoggingPayload]:
    create, cost, ordinary, batch_retrieve = (payload for _, payload in events)
    return {
        "resp_YWJjZA.json": create,
        "resp_YWJjZA_background_cost.json": cost,
        "chatcmpl-ordinary.json": ordinary,
        "batch_abc123.json": batch_retrieve,
    }


async def _log_and_flush(
    logger: AzureBlobStorageLogger, events: tuple[tuple[dict[str, object], StandardLoggingPayload], ...]
) -> None:
    for kwargs, payload in events:
        await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)
    await logger.async_send_batch()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cost_kwargs",
    (
        pytest.param(BACKGROUND_COST_POLL_KWARGS, id="cost-poll"),
        pytest.param(PASSTHROUGH_SETTLEMENT_KWARGS, id="passthrough-settlement"),
    ),
)
async def test_background_cost_event_keeps_its_own_file_beside_the_create_on_the_entra_path(
    mock_env_vars, monkeypatch, cost_kwargs
):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    events: Final = _background_create_cost_and_other_events(cost_kwargs)
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client"
    ) as mock_get_client:
        mock_http_client = AsyncMock()
        mock_http_client.put.return_value = MagicMock()
        mock_http_client.patch.return_value = MagicMock()
        mock_get_client.return_value = mock_http_client

        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "mock-azure-ad-token"
        logger.token_expiry = None
        await _log_and_flush(logger, events)

    base_url: Final = "https://test-account.dfs.core.windows.net/test-container/"
    appends: Final = [call for call in mock_http_client.patch.call_args_list if "action=append" in call.args[0]]
    uploaded: Final = {
        call.args[0].removeprefix(base_url).split("?")[0]: json.loads(call.kwargs["data"]) for call in appends
    }
    assert uploaded == _expected_files(events), (
        "the create, its background cost event and every other event must each keep their own file"
    )


@pytest.mark.asyncio
async def test_failure_event_is_uploaded_to_a_file_named_after_its_id(mock_env_vars, monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    failure: Final = StandardLoggingPayload(id="chatcmpl-failed", call_type="acompletion", error_str="provider failure")
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client"
    ) as mock_get_client:
        mock_http_client = AsyncMock()
        mock_http_client.put.return_value = MagicMock()
        mock_http_client.patch.return_value = MagicMock()
        mock_get_client.return_value = mock_http_client

        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "mock-azure-ad-token"
        logger.token_expiry = None
        await logger.async_log_failure_event(
            {"call_type": "acompletion", "litellm_params": {"metadata": {}}, "standard_logging_object": failure},
            None,
            None,
            None,
        )
        await logger.async_send_batch()

    base_url: Final = "https://test-account.dfs.core.windows.net/test-container/"
    appends: Final = [call for call in mock_http_client.patch.call_args_list if "action=append" in call.args[0]]
    assert {call.args[0].removeprefix(base_url).split("?")[0]: json.loads(call.kwargs["data"]) for call in appends} == {
        "chatcmpl-failed.json": failure
    }


@pytest.mark.asyncio
async def test_background_cost_event_keeps_its_own_file_beside_the_create_with_an_account_key(
    workload_identity_env_vars, monkeypatch
):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    events: Final = _background_create_cost_and_other_events(BACKGROUND_COST_POLL_KWARGS)

    uploaded: Final[dict[str, StandardLoggingPayload]] = {}

    def file_client_for(file_path: str) -> MagicMock:
        file_client = MagicMock()
        file_client.create_file = AsyncMock()
        file_client.flush_data = AsyncMock()

        async def append_data(data: bytes, offset: int, length: int) -> None:
            uploaded[file_path] = json.loads(data)

        file_client.append_data = append_data
        return file_client

    file_system_client = MagicMock()
    file_system_client.get_file_client = MagicMock(side_effect=file_client_for)
    service_client = MagicMock()
    service_client.get_file_system_client = MagicMock(return_value=file_system_client)
    fake_aio_module = MagicMock()
    fake_aio_module.DataLakeServiceClient = MagicMock(return_value=service_client)

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": fake_aio_module}):
        logger = AzureBlobStorageLogger()
        await _log_and_flush(logger, events)

    today: Final = _FrozenDatetime.now().strftime("%Y-%m-%d")
    assert uploaded == {f"{today}/{name}": payload for name, payload in _expected_files(events).items()}, (
        "the create, its background cost event and every other event must each keep their own file"
    )


def _file_a_url_names(url: str) -> str:
    """The file path the service reads from a url: the fragment is gone and the query is not part of it"""
    return httpx.URL(url).path.removeprefix("/test-container/")


class _DataLakeOverRest:
    """The REST surface the Entra ID paths use: keeps what is appended and serves it back by file path. A file named
    in `busy_once` gets one 503 when it is created or renamed onto, and one named in `append_fails_once` when it is
    appended to. A rename with `If-None-Match: *` or `If-Match` is refused the way the service refuses it, and it needs
    the folder of its target"""

    def __init__(self) -> None:
        self.files: Final[dict[str, bytes]] = {}
        self.etags: Final[dict[str, str]] = {}
        self.asked_for: Final[list[str]] = []
        self.created: Final[list[str]] = []
        self.busy_once: Final[list[str]] = []
        self.append_fails_once: Final[list[str]] = []
        self.create_reply_lost_once: Final[list[str]] = []
        self.slow: Final[dict[str, Callable[[], Coroutine[object, object, None]]]] = {}
        self.pending: Final[dict[str, bytes]] = {}
        self.folders: Final[set[str]] = set()
        self.temporary_files_created: Final[list[str]] = []
        self.before_append_once: Final[list[Callable[[], Coroutine[object, object, None]]]] = []
        self.before_flush_once: Final[list[Callable[[], Coroutine[object, object, None]]]] = []
        self.hangs: Final = asyncio.Event()
        self.answers = True

    async def put(self, url: str, headers: dict[str, str]) -> httpx.Response:
        file_path: Final = _file_a_url_names(url)
        request: Final = httpx.Request("PUT", url)
        if url.endswith("?resource=directory"):
            if file_path in self.folders:
                return httpx.Response(409, request=request)
            self.folders.add(file_path)
            return httpx.Response(201, request=request)
        source: Final = headers.get("x-ms-rename-source", "").removeprefix("/test-container/")
        if not source and httpx.URL(url).params.get("resource") != "file":
            return httpx.Response(400, request=request)
        if not source and file_path.startswith("_litellm_retry/"):
            self.temporary_files_created.append(file_path)
            self.files[file_path] = b""
            return httpx.Response(201, headers={"ETag": '"of-a-temporary-file"'}, request=request)
        if source and "/" in file_path and file_path.rpartition("/")[0] not in self.folders:
            return httpx.Response(404, request=request)
        self.created.append(file_path)
        if file_path.rsplit("/", 1)[-1] in self.slow:
            await self.slow[file_path.rsplit("/", 1)[-1]]()
        if file_path.rsplit("/", 1)[-1] in self.busy_once:
            self.busy_once.remove(file_path.rsplit("/", 1)[-1])
            return httpx.Response(503, request=request)
        if headers.get("If-None-Match") == "*" and file_path in self.etags:
            return httpx.Response(409, request=request)
        if "If-Match" in headers and headers["If-Match"] != self.etags.get(file_path):
            return httpx.Response(412, request=request)
        self.folders.update(accumulate(file_path.split("/")[:-1], "{}/{}".format))
        self.etags[file_path] = f'"created-{len(self.created)}"'
        self.files[file_path] = self.files.pop(source) if source else b""
        _ = self.pending.pop(file_path, None)
        if file_path.rsplit("/", 1)[-1] in self.create_reply_lost_once:
            self.create_reply_lost_once.remove(file_path.rsplit("/", 1)[-1])
            raise httpx.ReadTimeout("the reply to the create was lost", request=request)
        return httpx.Response(201, headers={"ETag": self.etags[file_path]}, request=request)

    async def delete(self, url: str, headers: dict[str, str]) -> httpx.Response:
        _ = self.files.pop(_file_a_url_names(url), None)
        return httpx.Response(200, request=httpx.Request("DELETE", url))

    async def patch(self, url: str, headers: dict[str, str], data: str | None = None) -> httpx.Response:
        file_path: Final = _file_a_url_names(url)
        if data is None:
            if self.before_flush_once:
                await self.before_flush_once.pop()()
            if len(self.pending.get(file_path, b"")) != int(httpx.URL(url).params["position"]):
                return httpx.Response(400, request=httpx.Request("PATCH", url))
            self.files[file_path] = self.pending.pop(file_path)
            self.etags[file_path] = f'"flushed-{len(self.created)}-{len(self.files[file_path])}"'
            return httpx.Response(200, headers={"ETag": self.etags[file_path]}, request=httpx.Request("PATCH", url))
        elif file_path.rsplit("/", 1)[-1] in self.append_fails_once:
            self.append_fails_once.remove(file_path.rsplit("/", 1)[-1])
            return httpx.Response(503, request=httpx.Request("PATCH", url))
        else:
            if self.before_append_once:
                await asyncio.create_task(self.before_append_once.pop()())
            self.pending[file_path] = data.encode()
        return httpx.Response(202, request=httpx.Request("PATCH", url))

    async def get(self, url: str, headers: dict[str, str]) -> httpx.Response:
        self.asked_for.append(_file_a_url_names(url))
        if not self.answers:
            await self.hangs.wait()
        stored: Final = self.files.get(_file_a_url_names(url))
        request: Final = httpx.Request("GET", url)
        return (
            httpx.Response(404, request=request)
            if stored is None
            else httpx.Response(200, content=stored, request=request)
        )


class _DataLakeOverSdk:
    """The SDK surface the account key paths use: one file system that keeps what is appended. A file named in
    `busy_once` fails once when it is created or renamed onto, and one named in `append_fails_once` when it is
    appended to. A rename with a match condition is refused with the error the SDK raises, and it needs the folder of
    its target"""

    def __init__(self) -> None:
        self.files: Final[dict[str, bytes]] = {}
        self.etags: Final[dict[str, str]] = {}
        self.created: Final[list[str]] = []
        self.busy_once: Final[list[str]] = []
        self.append_fails_once: Final[list[str]] = []
        self.create_reply_lost_once: Final[list[str]] = []
        self.slow: Final[dict[str, Callable[[], Coroutine[object, object, None]]]] = {}
        self.pending: Final[dict[str, bytes]] = {}
        self.folders: Final[set[str]] = set()
        self.temporary_files_created: Final[list[str]] = []
        self.before_append_once: Final[list[Callable[[], Coroutine[object, object, None]]]] = []
        self.hangs: Final = asyncio.Event()
        self.answers = True

    def get_file_system_client(self, *, file_system: str) -> "_DataLakeOverSdk":
        return self

    def get_file_client(self, file_path: str) -> "_SdkFile":
        return _SdkFile(self, file_path)

    def get_directory_client(self, folder: str) -> "_SdkFile":
        return _SdkFile(self, folder)

    async def close(self) -> None:
        return None


class _SdkFile:
    def __init__(self, store: _DataLakeOverSdk, file_path: str) -> None:
        self.store: Final = store
        self.files: Final = store.files
        self.file_path: Final = file_path

    async def create_directory(self, *, match_condition: MatchConditions) -> None:
        assert match_condition is MatchConditions.IfMissing
        if self.file_path in self.store.folders:
            raise ResourceExistsError(self.file_path)
        self.store.folders.add(self.file_path)

    async def delete_file(self) -> None:
        _ = self.files.pop(self.file_path, None)

    async def rename_file(
        self, new_name: str, *, etag: str | None = None, match_condition: MatchConditions
    ) -> dict[str, str]:
        target: Final = new_name.removeprefix("test-container/")
        if "/" in target and target.rpartition("/")[0] not in self.store.folders:
            raise ResourceNotFoundError(target)
        return await _SdkFile(self.store, target).create_file(etag=etag, match_condition=match_condition, source=self)

    async def create_file(
        self,
        *,
        etag: str | None = None,
        match_condition: MatchConditions | None = None,
        source: "_SdkFile | None" = None,
    ) -> dict[str, str]:
        if source is None and self.file_path.startswith("_litellm_retry/"):
            self.store.temporary_files_created.append(self.file_path)
            self.files[self.file_path] = b""
            return {"etag": '"of-a-temporary-file"'}
        self.store.created.append(self.file_path)
        if self.file_path.rsplit("/", 1)[-1] in self.store.slow:
            await self.store.slow[self.file_path.rsplit("/", 1)[-1]]()
        if self.file_path.rsplit("/", 1)[-1] in self.store.busy_once:
            self.store.busy_once.remove(self.file_path.rsplit("/", 1)[-1])
            raise RuntimeError("503 ServerBusy")
        if match_condition is MatchConditions.IfMissing and self.file_path in self.store.etags:
            raise ResourceExistsError(self.file_path)
        if match_condition is MatchConditions.IfNotModified and etag != self.store.etags.get(self.file_path):
            raise ResourceModifiedError(self.file_path)
        self.store.folders.update(accumulate(self.file_path.split("/")[:-1], "{}/{}".format))
        self.files[self.file_path] = b"" if source is None else self.files.pop(source.file_path)
        _ = self.store.pending.pop(self.file_path, None)
        self.store.etags[self.file_path] = f'"created-{len(self.store.created)}"'
        if self.file_path.rsplit("/", 1)[-1] in self.store.create_reply_lost_once:
            self.store.create_reply_lost_once.remove(self.file_path.rsplit("/", 1)[-1])
            raise TimeoutError("the reply to the create was lost")
        return {"etag": self.store.etags[self.file_path]}

    async def append_data(self, *, data: bytes, offset: int, length: int) -> None:
        if self.file_path.rsplit("/", 1)[-1] in self.store.append_fails_once:
            self.store.append_fails_once.remove(self.file_path.rsplit("/", 1)[-1])
            raise RuntimeError("503 ServerBusy")
        if self.store.before_append_once:
            await asyncio.create_task(self.store.before_append_once.pop()())
        self.store.pending[self.file_path] = data

    async def flush_data(self, *, position: int, offset: int) -> dict[str, str]:
        self.files[self.file_path] = self.store.pending.pop(self.file_path)
        self.store.etags[self.file_path] = f'"flushed-{len(self.store.created)}-{len(self.files[self.file_path])}"'
        return {"etag": self.store.etags[self.file_path]}

    async def download_file(self) -> "_SdkFile":
        if self.file_path not in self.files:
            raise FileNotFoundError(self.file_path)
        return self

    async def readall(self) -> bytes:
        return self.files[self.file_path]


@pytest.fixture(params=["entra", "account-key"])
def data_lake(request, mock_env_vars, monkeypatch):
    """The store behind the logger, once per auth mode"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.delenv("AZURE_STORAGE_USE_TEAM_PREFIX", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_USE_KEY_PREFIX", raising=False)
    if request.param == "entra":
        rest: Final = _DataLakeOverRest()
        monkeypatch.setattr(azure_storage_module, "get_async_httpx_client", lambda **_: rest)
        yield rest
        return
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    sdk: Final = _DataLakeOverSdk()
    with patch.dict(
        sys.modules, {"azure.storage.filedatalake.aio": SimpleNamespace(DataLakeServiceClient=lambda **_: sdk)}
    ):
        yield sdk


@pytest.fixture
def cold_storage(data_lake, monkeypatch):
    """The store behind a logger named as the cold storage logger, once per auth mode"""
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "azure_storage")
    return data_lake


async def _flush(logger: AzureBlobStorageLogger) -> None:
    """What one flush interval brings: the retries that are due, then the flush of the new logs"""
    await logger.retry_held_logs()
    await logger.flush_queue()


def _logs_in(store: "_DataLakeOverRest | _DataLakeOverSdk") -> dict[str, bytes]:
    """The files of the log folders, without the temporary file a retry that is still running has written"""
    return {path: content for path, content in store.files.items() if not path.startswith("_litellm_retry/")}


def _waiting(logger: AzureBlobStorageLogger) -> list[AzureStorageLogQueueItem]:
    return [*logger._held, *logger.log_queue]


def _logger_holding_a_token() -> AzureBlobStorageLogger:
    logger: Final = AzureBlobStorageLogger()
    logger.azure_auth_token = "held-token"
    logger.token_expiry = datetime.now() + timedelta(hours=1)
    return logger


_OBJECT_KEY: Final = "2026-12-01/time-12-00-00-000123_resp_YWJjZA==.json"


def _logged_request(object_key: str | None = _OBJECT_KEY, payload_id: str = "resp_YWJjZA==") -> StandardLoggingPayload:
    return StandardLoggingPayload(
        id=payload_id,
        call_type="aresponses",
        messages=[{"role": "user", "content": "prompt-kept-out-of-postgres"}],
        metadata={"cold_storage_object_key": object_key},
    )


def _success_event(payload: StandardLoggingPayload) -> tuple[dict[str, object], StandardLoggingPayload]:
    return (
        {"call_type": "aresponses", "litellm_params": {"metadata": {}}, "standard_logging_object": payload},
        payload,
    )


@pytest.mark.asyncio
async def test_cold_storage_log_is_written_to_the_file_its_spend_log_row_names_and_read_back_by_that_key(cold_storage):
    """The spend log row records `cold_storage_object_key`. The log goes to that path, without the `=` the Data
    Lake service rejects, in both auth modes, and the same key reads it back for the Logs page."""
    logger, store = _logger_holding_a_token(), cold_storage
    logged: Final = _logged_request()

    await _log_and_flush(logger, (_success_event(logged),))

    assert sorted(store.files) == ["2026-12-01/time-12-00-00-000123_resp_YWJjZA.json"]
    assert await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY) == logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cold_storage_logger", "payload"),
    [
        pytest.param(None, _logged_request(), id="no-cold-storage-logger"),
        pytest.param("s3_v2", _logged_request(), id="another-cold-storage-logger"),
        pytest.param("azure_storage", _logged_request(object_key=None), id="row-without-an-object-key"),
        pytest.param(
            "azure_storage",
            StandardLoggingPayload(id="resp_YWJjZA==", call_type="aresponses"),
            id="metadata-excluded-from-the-log",
        ),
    ],
)
async def test_log_keeps_its_file_name_unless_this_logger_is_the_cold_storage_and_the_row_names_a_file(
    cold_storage, monkeypatch, cold_storage_logger, payload
):
    logger, store = _logger_holding_a_token(), cold_storage
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", cold_storage_logger)

    await _log_and_flush(logger, (_success_event(payload),))

    assert [path.rpartition("/")[2] for path in store.files] == ["resp_YWJjZA.json"]


@pytest.mark.asyncio
async def test_background_cost_event_does_not_overwrite_the_cold_storage_file_of_the_response_it_settles(cold_storage):
    logger, store = _logger_holding_a_token(), cold_storage
    create: Final = _logged_request()
    cost: Final = StandardLoggingPayload(
        id="resp_YWJjZA==",
        call_type="aget_responses",
        response_cost=0.42,
        metadata={"cold_storage_object_key": _OBJECT_KEY},
    )

    await _log_and_flush(
        logger, (_success_event(create), ({**BACKGROUND_COST_POLL_KWARGS, "standard_logging_object": cost}, cost))
    )

    assert sorted(path.rpartition("/")[2] for path in store.files) == [
        "resp_YWJjZA_background_cost.json",
        "time-12-00-00-000123_resp_YWJjZA.json",
    ]
    assert await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY) == create


def _request_from_a_key(team_alias: object, key_alias: object) -> StandardLoggingPayload:
    return StandardLoggingPayload(
        id="chatcmpl-folders",
        call_type="acompletion",
        metadata={"user_api_key_team_alias": team_alias, "user_api_key_alias": key_alias},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "team_alias", "key_alias", "folders"),
    [
        pytest.param(("TEAM", "KEY"), "analytics", "svc", "analytics/svc/", id="team-and-key"),
        pytest.param(("TEAM",), "analytics", "svc", "analytics/", id="team-only"),
        pytest.param(("KEY",), "analytics", "svc", "svc/", id="key-only"),
        pytest.param(("TEAM", "KEY"), None, None, "", id="no-team-or-alias"),
        pytest.param(
            ("TEAM", "KEY"), "Data Science=EU/West", "svc/prod", "Data ScienceEU_West/svc_prod/", id="cleaned"
        ),
        pytest.param(("TEAM", "KEY"), "R&D #1?", "svc", "R&D #1?/svc/", id="url-separators-stay-in-the-name"),
        pytest.param(("TEAM", "KEY"), "ops\\eu", "svc\tprod\n", "ops_eu/svc_prod_/", id="backslash-and-control-chars"),
        pytest.param(
            ("TEAM", "KEY"), "Ops\x81EU\x9f", "svc\x7fprod", "Ops_EU_/svc_prod/", id="c1-controls-azure-rejects"
        ),
        pytest.param(("TEAM", "KEY"), "ops\ud800eu", "svc", "ops?eu/svc/", id="lone-surrogate"),
        pytest.param(("TEAM", "KEY"), "é" * 200, "svc", f"{'é' * 127}/svc/", id="cut-to-255-bytes-on-a-character"),
        pytest.param(("TEAM", "KEY"), "..", "=", "", id="dot-or-empty-once-cleaned"),
        pytest.param(("TEAM", "KEY"), "Eng.", "svc. ..", "Eng/svc. /", id="trailing-dots-the-service-drops"),
        pytest.param(("TEAM", "KEY"), "...", "svc", "svc/", id="only-dots"),
        pytest.param(("TEAM", "KEY"), "  ", "\u3000", "", id="only-whitespace-the-service-rejects"),
        pytest.param(("TEAM", "KEY"), " ops ", "svc", " ops /svc/", id="inner-and-edge-spaces-kept"),
        pytest.param(("TEAM", "KEY"), 42, ["svc"], "", id="not-text"),
    ],
)
async def test_log_goes_in_its_team_and_key_folders_then_a_date_folder_in_both_auth_modes(
    data_lake, monkeypatch, settings, team_alias, key_alias, folders
):
    """With either setting on, both auth modes write `<team>/<key>/<YYYY-MM-DD>/<file>` as S3 logging does. A folder
    whose alias is unset, or names no folder once `=` is dropped and `/` becomes `_`, is left out"""
    for setting in settings:
        monkeypatch.setenv(f"AZURE_STORAGE_USE_{setting}_PREFIX", "true")
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    logger, store = _logger_holding_a_token(), data_lake

    await _log_and_flush(logger, (_success_event(_request_from_a_key(team_alias, key_alias)),))

    assert sorted(store.files) == [f"{folders}2026-09-29/chatcmpl-folders.json"]


def _file_names(file_paths: list[str]) -> list[str]:
    return [file_path.rsplit("/", 1)[-1] for file_path in file_paths]


def _chat_events(*payload_ids: str) -> tuple[tuple[dict[str, object], StandardLoggingPayload], ...]:
    return tuple(_success_event(_logged_request(object_key=None, payload_id=payload_id)) for payload_id in payload_ids)


@pytest.mark.asyncio
async def test_log_whose_upload_fails_stays_queued_and_is_uploaded_by_the_next_flush_without_the_rest(data_lake):
    logger, store = _logger_holding_a_token(), data_lake
    store.busy_once.append("chatcmpl-2.json")
    for kwargs, payload in _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"):
        await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)

    await _flush(logger)
    after_the_failure: Final = (_file_names(sorted(store.files)), [item.payload["id"] for item in _waiting(logger)])
    await _flush(logger)

    assert after_the_failure == (
        (["chatcmpl-1.json", "chatcmpl-3.json"], ["chatcmpl-2"])
        if logger.azure_storage_account_key
        else (["chatcmpl-1.json"], ["chatcmpl-2", "chatcmpl-3"])
    )
    assert sorted(_file_names(store.created)) == ["chatcmpl-1.json", *["chatcmpl-2.json"] * 2, "chatcmpl-3.json"]
    assert [json.loads(content)["id"] for _, content in sorted(store.files.items())] == [
        "chatcmpl-1",
        "chatcmpl-2",
        "chatcmpl-3",
    ]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_failed_entra_sign_in_ends_the_flush_at_its_first_upload_and_keeps_the_newest_queued_logs(
    mock_env_vars, monkeypatch, caplog
):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    for setting in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.delenv(setting)
    sign_in: Final = MagicMock(side_effect=RuntimeError("Entra ID refused the sign-in"))
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: sign_in)
    payload_ids: Final = tuple(f"chatcmpl-{number}" for number in range(_MAX_LOGS_HELD_FOR_RETRY + 5))
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events(*payload_ids))

    with caplog.at_level("ERROR", logger="LiteLLM"):
        await _flush(logger)

    assert sign_in.call_count == 1
    assert [item.payload["id"] for item in _waiting(logger)] == list(payload_ids[5:])
    assert f"{len(payload_ids)} logs were not uploaded" in caplog.text
    assert "the 5 oldest are dropped" in caplog.text


def _two_logs_of_the_file(call_id: str) -> tuple[AzureStorageLogQueueItem, ...]:
    return tuple(
        _queued_log(*_success_event({**_logged_request(object_key=None, payload_id=call_id), "status": status}))
        for status in ("failure", "success")
    )


@pytest.mark.asyncio
async def test_outage_flush_holds_a_log_that_fits_under_the_limit_once_older_logs_of_the_same_files_are_dropped(
    mock_env_vars, monkeypatch
):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    for setting in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.delenv(setting)
    sign_in: Final = MagicMock(side_effect=RuntimeError("Entra ID refused the sign-in"))
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: sign_in)
    alone: Final = tuple(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3", "x"))
    pairs: Final = tuple(_two_logs_of_the_file(f"call-{number}") for number in range(_MAX_LOGS_HELD_FOR_RETRY // 2))
    logger.log_queue.extend((*alone, *chain.from_iterable(pairs)))

    await logger.flush_queue()

    assert [(item.payload["id"], item.payload.get("status")) for item in logger._held] == [
        *((item.payload["id"], None) for item in alone),
        *((newer.payload["id"], "success") for _, newer in pairs),
    ]


class _LoggerWithItsOwnCredential(AzureBlobStorageLogger):
    def __init__(self, stored: list[str], **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.stored: Final = stored

    async def async_upload_payload_to_azure_blob_storage(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        self.stored.append(payload["id"])


@pytest.mark.asyncio
async def test_subclass_that_uploads_with_its_own_credential_is_never_signed_in_to_entra(mock_env_vars, monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    for setting in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.delenv(setting)
    sign_in: Final = MagicMock(side_effect=RuntimeError("this deployment has no Entra ID identity"))
    stored: Final[list[str]] = []
    logger: Final = _LoggerWithItsOwnCredential(stored, build_credential_chain_token_provider=lambda: sign_in)

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert stored == ["chatcmpl-1", "chatcmpl-2", "chatcmpl-3"]
    assert sign_in.call_count == 0


class _LoggerWhoseOwnUploadRefusesOneLog(_LoggerWithItsOwnCredential):
    async def async_upload_payload_to_azure_blob_storage(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        if payload["id"] == "chatcmpl-2":
            raise RuntimeError("the subclass's storage refused this log")
        await super().async_upload_payload_to_azure_blob_storage(payload, file_name, cold_storage_path)


@pytest.mark.asyncio
async def test_subclass_with_its_own_upload_method_ends_its_flush_at_a_failed_upload_as_before(
    mock_env_vars, monkeypatch
):
    """Its upload cannot be told to write only if the file is unchanged, so a retry could replace a newer log, and
    an upload after a failed one could empty a file that is already stored"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    stored: Final[list[str]] = []
    logger: Final = _LoggerWhoseOwnUploadRefusesOneLog(stored)

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert stored == ["chatcmpl-1"]
    assert logger._held == []
    assert logger._retries is None


class _LoggerWhoseOwnAppendRefusesOneLog(AzureBlobStorageLogger):
    async def _append_data(self, client, base_url: str, json_payload: str) -> None:
        if "chatcmpl-2" in base_url:
            raise RuntimeError("the subclass's append refused this log")
        await super()._append_data(client, base_url, json_payload)


class _LoggerWhoseOwnSignInFailsOnce(AzureBlobStorageLogger):
    sign_ins: int = 0

    async def set_valid_azure_ad_token(self) -> None:
        self.sign_ins += 1
        if self.sign_ins == 2:
            raise RuntimeError("the subclass's identity refused the sign-in")


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
@pytest.mark.parametrize("subclass", [_LoggerWhoseOwnAppendRefusesOneLog, _LoggerWhoseOwnSignInFailsOnce])
async def test_subclass_with_its_own_append_or_sign_in_ends_its_flush_at_a_failed_upload_as_before(
    data_lake, subclass: type[AzureBlobStorageLogger]
):
    logger: Final = subclass()
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert [json.loads(content)["id"] for content in data_lake.files.values() if content] == ["chatcmpl-1"]
    assert logger._held == []
    assert logger._retries is None


class _LoggerWithItsOwnBatchLoop(AzureBlobStorageLogger):
    async def async_send_batch(self) -> None:
        for item in tuple(self.log_queue):
            await self.async_upload_payload_to_azure_blob_storage(payload=item.payload, file_name=item.file_name)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_account_key_upload_that_fails_does_not_raise_into_a_subclass_with_its_own_batch_loop(data_lake):
    """As before, the account key upload logs its failure, so the loop goes on to the logs behind the failed one"""
    logger: Final = _LoggerWithItsOwnBatchLoop()
    data_lake.busy_once.append("chatcmpl-2.json")

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-3.json"]


class _LoggerWithItsOwnAccountKeyUpload(AzureBlobStorageLogger):
    async def upload_to_azure_data_lake_with_azure_account_key(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        await super().upload_to_azure_data_lake_with_azure_account_key(payload, file_name, cold_storage_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_subclass_with_its_own_account_key_upload_drops_a_failed_log_as_before_and_uploads_the_rest(data_lake):
    logger: Final = _LoggerWithItsOwnAccountKeyUpload()
    data_lake.busy_once.append("chatcmpl-2.json")

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-3.json"]
    assert logger._held == []


class _LoggerWithItsOwnAccountKeyWrite(AzureBlobStorageLogger):
    async def _upload_bytes_with_account_key(self, file_path: str, content: bytes) -> None:
        await super()._upload_bytes_with_account_key(file_path=file_path, content=content)


def _logger_whose_upload_method_was_replaced_on_the_instance() -> AzureBlobStorageLogger:
    logger: Final = AzureBlobStorageLogger()
    stock: Final = logger.upload_to_azure_data_lake_with_azure_account_key

    async def upload(
        payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        await stock(payload, file_name, cold_storage_path)

    vars(logger)["upload_to_azure_data_lake_with_azure_account_key"] = upload
    return logger


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
@pytest.mark.parametrize(
    "make_logger", [_LoggerWithItsOwnAccountKeyWrite, _logger_whose_upload_method_was_replaced_on_the_instance]
)
async def test_logger_with_any_upload_step_of_its_own_drops_a_failed_log_as_before_and_uploads_the_rest(
    data_lake, make_logger
):
    logger: Final = make_logger()
    data_lake.busy_once.append("chatcmpl-2.json")

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-3.json"]
    assert logger._held == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_log_queued_while_entra_signs_in_is_uploaded_once_by_the_flush_after(data_lake, monkeypatch):
    for setting in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.delenv(setting)
    arriving: Final = [_queued_log(kwargs, payload) for kwargs, payload in _chat_events("chatcmpl-late")]

    def sign_in() -> str:
        logger.log_queue.extend(arriving)
        arriving.clear()
        return "entra-token"

    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: sign_in)
    for kwargs, payload in _chat_events("chatcmpl-1"):
        await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)

    await _flush(logger)
    await _flush(logger)

    assert _file_names(data_lake.created) == ["chatcmpl-1.json", "chatcmpl-late.json"]


@pytest.mark.asyncio
async def test_log_that_still_fails_an_hour_after_its_first_failure_is_given_up_on(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json"] * 3)
    for kwargs, payload in _chat_events("chatcmpl-1"):
        await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)

    await _flush(logger)
    now[0] += 3_600
    await _flush(logger)
    held_for_an_hour: Final = [item.payload["id"] for item in _waiting(logger)]
    now[0] += 1
    await _flush(logger)

    assert held_for_an_hour == ["chatcmpl-1"]
    assert _waiting(logger) == []
    assert _file_names(data_lake.created) == ["chatcmpl-1.json"] * 3


@pytest.mark.asyncio
async def test_storage_outage_ends_the_entra_flush_at_its_first_failed_upload_and_holds_only_the_newest_logs(data_lake):
    logger, store = _logger_holding_a_token(), data_lake
    payload_ids: Final = tuple(f"chatcmpl-{number}" for number in range(_MAX_LOGS_HELD_FOR_RETRY + 2))
    store.busy_once.extend(f"{payload_id}.json" for payload_id in payload_ids)
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events(*payload_ids))

    await _flush(logger)

    tried: Final = len(payload_ids) if logger.azure_storage_account_key else 1
    assert _file_names(store.created) == [f"{payload_id}.json" for payload_id in payload_ids[:tried]]
    assert [item.payload["id"] for item in _waiting(logger)] == list(payload_ids[2:])


@pytest.mark.asyncio
async def test_long_outage_drops_the_oldest_retried_logs_before_any_newer_log(data_lake):
    logger, store = _logger_holding_a_token(), data_lake
    old_ids: Final = tuple(f"chatcmpl-old-{number}" for number in range(_MAX_LOGS_HELD_FOR_RETRY))
    new_ids: Final = tuple(f"chatcmpl-new-{number}" for number in range(5))
    store.busy_once.extend(f"{payload_id}.json" for payload_id in (*old_ids, *new_ids))
    first_failed_at: Final = time.time() - 60
    logger._held.extend(
        replace(_queued_log(*event), first_failed_at=first_failed_at) for event in _chat_events(*old_ids)
    )
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events(*new_ids))

    await _flush(logger)

    assert [item.payload["id"] for item in _waiting(logger)] == [*old_ids[len(new_ids) :], *new_ids]


def _two_logs_of_one_file() -> tuple[AzureStorageLogQueueItem, AzureStorageLogQueueItem]:
    """A failed call and the fallback that answered it share a call id, so both logs name the same file"""
    older, newer = (
        _queued_log(*_success_event({**_logged_request(object_key=None, payload_id="call-1"), "status": status}))
        for status in ("failure", "success")
    )
    return older, newer


@pytest.mark.asyncio
async def test_older_log_whose_upload_failed_is_not_written_over_the_newer_log_of_the_same_file(data_lake):
    logger, store = _logger_holding_a_token(), data_lake
    store.busy_once.append("call-1.json")
    logger.log_queue.extend(_two_logs_of_one_file())

    await _flush(logger)
    await _flush(logger)

    assert [json.loads(content)["status"] for content in store.files.values()] == ["success"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_tries", [1, 2])
async def test_log_held_for_a_retry_is_dropped_by_that_retry_once_a_newer_log_of_the_same_file_is_written(
    data_lake, failed_tries: int
):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["call-1.json"] * failed_tries)
    older, newer = _two_logs_of_one_file()
    logger.log_queue.append(older)
    for seconds_later in range(0, 10 * failed_tries, 10):
        now[0] = 1_000.0 + seconds_later
        await _flush(logger)

    now[0] += 1.0
    logger.log_queue.append(newer)
    await logger.flush_queue()
    held_once_the_newer_log_landed: Final = list(_waiting(logger))
    now[0] += 600.0
    await _flush(logger)

    assert held_once_the_newer_log_landed == []
    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert len(data_lake.created) == failed_tries + 1


@pytest.mark.asyncio
async def test_log_held_untried_in_an_outage_is_not_written_over_the_newer_log_a_later_flush_stored(data_lake):
    """With Entra ID a flush stops after a few failed uploads and holds the rest untried. Such a log is uploaded
    with no condition, so it must not be sent once a newer log of its file is stored"""
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    logger._hold(older, tried=False)
    logger.log_queue.append(newer)

    await logger.flush_queue()
    await logger.retry_held_logs()

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_log_held_untried_in_an_outage_never_replaces_the_newer_log_another_worker_stored(data_lake):
    """The main branch dropped the untried log, so the file kept the newer one"""
    worker: Final = _logger_holding_a_token()
    other_worker: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    worker._hold(older, tried=False)
    other_worker.log_queue.append(newer)

    await other_worker.flush_queue()
    await worker.retry_held_logs()

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert _waiting(worker) == []


@pytest.mark.asyncio
async def test_log_held_untried_in_an_outage_is_given_up_on_after_an_hour(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json"] * 2)
    logger._hold(_queued_log(*_chat_events("chatcmpl-1")[0]), tried=False)

    now[0] += 3_700
    await logger.retry_held_logs()

    assert _waiting(logger) == []
    assert data_lake.files == {}


@pytest.mark.asyncio
async def test_held_log_survives_a_failed_send_after_the_clock_was_set_back(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.append("chatcmpl-1.json")
    logger._hold(_queued_log(*_chat_events("chatcmpl-1")[0]), tried=False)

    now[0] -= 500
    await logger.retry_held_logs()
    await logger.retry_held_logs()

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_retry_pass_skips_a_held_log_whose_newer_log_a_flush_stored_while_the_pass_was_running(data_lake):
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    for held in (*(_queued_log(*event) for event in _chat_events("chatcmpl-1")), older):
        logger._hold(held, tried=False)

    async def a_flush_stores_the_newer_log() -> None:
        logger.log_queue.append(newer)
        await logger.flush_queue()

    data_lake.slow["chatcmpl-1.json"] = a_flush_stores_the_newer_log
    await logger.retry_held_logs()

    assert _file_names(data_lake.created) == ["chatcmpl-1.json", "call-1.json"]
    assert json.loads(next(content for path, content in data_lake.files.items() if "call-1" in path))["status"] == (
        "success"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("older_log", ["held untried", "failed in the same flush"])
async def test_worker_goes_on_trying_only_the_newest_log_it_has_of_a_file(data_lake, older_log: str):
    """A failed first try may have reached storage, so an older log sent after it could write over the newer one"""
    logger: Final = AzureBlobStorageLogger(clock=lambda: 1_000.0)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    older, newer = _two_logs_of_one_file()
    if older_log == "held untried":
        logger._hold(older, tried=False)
        data_lake.busy_once.append("call-1.json")
        logger.log_queue.append(newer)
    else:
        data_lake.busy_once.extend(["call-1.json"] * (2 if logger.azure_storage_account_key else 1))
        logger.log_queue.extend([older, newer])

    await logger.flush_queue()
    held_after_the_newer_log_failed: Final = [item.payload["status"] for item in logger._held]
    await logger.retry_held_logs()

    assert held_after_the_newer_log_failed == ["success"]
    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]


@pytest.mark.asyncio
async def test_failed_log_stays_held_when_the_clock_is_set_back_during_its_retry(data_lake):
    now: Final = [1_000.0]

    async def set_the_clock_back() -> None:
        now[0] = 900.0

    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json"] * 2)
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1"))
    await _flush(logger)

    data_lake.slow["chatcmpl-1.json"] = set_the_clock_back
    await _flush(logger)
    held_after_the_clock_went_back: Final = [item.payload["id"] for item in _waiting(logger)]
    now[0] = 2_000.0
    await _flush(logger)

    assert held_after_the_clock_went_back == ["chatcmpl-1"]
    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("another_worker_stores_a_newer_log", [False, True])
async def test_new_log_is_uploaded_by_its_flush_while_a_retry_of_an_older_log_of_its_file_is_in_flight(
    data_lake, another_worker_stores_a_newer_log: bool
):
    """A retry and a flush run side by side. The flush uploads its log at once, as it did before there were
    retries, and storage refuses the rename the retry ends with, since the file is no longer what the first try left"""
    logger: Final = _logger_holding_a_token()
    other_worker: Final = _logger_holding_a_token()
    oldest, middle, newest = (
        _queued_log(*_success_event({**_logged_request(object_key=None, payload_id="call-1"), "status": status}))
        for status in ("failure", "success", "newest")
    )
    retry_goes_on: Final = asyncio.Event()

    async def only_the_retry_is_slow() -> None:
        del data_lake.slow["call-1.json"]
        _ = await retry_goes_on.wait()

    data_lake.busy_once.append("call-1.json")
    logger.log_queue.append(oldest)
    await logger.flush_queue()
    data_lake.slow["call-1.json"] = only_the_retry_is_slow
    retry: Final = asyncio.create_task(logger.retry_held_logs())
    while "call-1.json" in data_lake.slow:
        await asyncio.sleep(0)
    logger.log_queue.append(middle)

    await asyncio.wait_for(logger.flush_queue(), timeout=5)
    stored_by_the_flush: Final = [json.loads(content)["status"] for content in _logs_in(data_lake).values()]
    if another_worker_stores_a_newer_log:
        other_worker.log_queue.append(newest)
        await other_worker.flush_queue()
    retry_goes_on.set()
    await retry
    await logger.retry_held_logs()

    assert stored_by_the_flush == ["success"]
    assert [json.loads(content)["status"] for content in data_lake.files.values()] == [
        "newest" if another_worker_stores_a_newer_log else "success"
    ]
    assert _waiting(logger) == []


def _log_of_the_call(call_id: str, status: str) -> AzureStorageLogQueueItem:
    return _queued_log(*_success_event({**_logged_request(object_key=None, payload_id=call_id), "status": status}))


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
@pytest.mark.parametrize("newer_status", ["success", "answered by the fallback"])
async def test_retry_whose_append_lands_during_another_workers_upload_of_the_file_leaves_that_flush_whole(
    data_lake, newer_status: str
):
    """Two workers share file names. One retries its older logs while the flush of the other uploads newer logs of
    the same files, and the retry's append arrives between that flush's append and its flush request. No request of
    a retry reaches a file another upload is writing, so the flush stores every one of its logs"""
    retrying, healthy = _logger_holding_a_token(), _logger_holding_a_token()
    data_lake.append_fails_once.append("call-1.json")
    retrying.log_queue.extend([_log_of_the_call("call-1", "failure"), _log_of_the_call("call-2", "failure")])
    await retrying.flush_queue()
    healthy.log_queue.extend(
        [
            _log_of_the_call("call-1", newer_status),
            _log_of_the_call("call-2", newer_status),
            *(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3")),
        ]
    )
    flush_request_reached, retry_pass_over = asyncio.Event(), asyncio.Event()
    flushes: Final[list[asyncio.Task[None]]] = []

    async def the_healthy_flush_runs_up_to_its_first_flush_request() -> None:
        flushes.append(asyncio.create_task(healthy.flush_queue()))
        _ = await flush_request_reached.wait()

    async def the_flush_request_arrives_after_the_retry() -> None:
        flush_request_reached.set()
        _ = await retry_pass_over.wait()

    data_lake.before_append_once.append(the_healthy_flush_runs_up_to_its_first_flush_request)
    data_lake.before_flush_once.append(the_flush_request_arrives_after_the_retry)

    await asyncio.wait_for(retrying.retry_held_logs(), timeout=5)
    retry_pass_over.set()
    await asyncio.wait_for(flushes[0], timeout=5)
    await retrying.retry_held_logs()

    stored: Final = {path: json.loads(content).get("status") for path, content in data_lake.files.items()}
    assert sorted(stored) == ["call-1.json", "call-2.json", "chatcmpl-1.json", "chatcmpl-2.json", "chatcmpl-3.json"]
    assert (stored["call-1.json"], stored["call-2.json"]) == (newer_status, newer_status)
    assert _waiting(healthy) == _waiting(retrying) == []


@pytest.mark.asyncio
async def test_each_held_log_keeps_one_temporary_file_of_its_own_for_all_its_retries(data_lake):
    """A request of an earlier retry can still arrive after the next retry has started. It only reaches the
    temporary file of its own log, which holds the same bytes, never the one another log is renamed from"""
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json", "chatcmpl-1.json", "chatcmpl-2.json"])
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2"))
    await logger.flush_queue()

    for _ in range(3):
        now[0] += 400
        await logger.retry_held_logs()

    written: Final = data_lake.temporary_files_created
    assert len(written) > len(set(written)) == 2
    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-2.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_retried_log_whose_rename_reply_was_lost_is_stored_whole_and_dropped_by_its_next_retry(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.append("chatcmpl-1.json")
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1"))
    await logger.flush_queue()
    data_lake.create_reply_lost_once.append("chatcmpl-1.json")

    await logger.retry_held_logs()
    held_after_the_lost_reply: Final = [item.payload["id"] for item in logger._held]
    now[0] += 400
    await logger.retry_held_logs()

    assert held_after_the_lost_reply == ["chatcmpl-1"]
    assert [json.loads(content)["id"] for content in data_lake.files.values()] == ["chatcmpl-1"]
    assert _file_names(data_lake.created) == ["chatcmpl-1.json"] * 3
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
@pytest.mark.parametrize("call_id", ["audit_logs#1", "audit_logs?1", "jobs#1/2", "a%23b", "a b", "ä"])
async def test_retried_log_keeps_its_exact_file_name(data_lake, call_id: str):
    logger: Final = _logger_holding_a_token()
    if not {"#", "?"} & set(call_id):
        data_lake.busy_once.append(f"{unquote(call_id)}.json")
    logger.log_queue.append(_log_of_the_call(call_id, "success"))

    await logger.flush_queue()
    await logger.retry_held_logs()

    assert list(_logs_in(data_lake)) == [f"{unquote(call_id)}.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_worker_stopped_during_a_retry_leaves_no_file_in_the_log_folders(data_lake):
    logger, other_worker = _logger_holding_a_token(), _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    rename_reached, never_answered = asyncio.Event(), asyncio.Event()

    async def the_rename_is_never_answered() -> None:
        rename_reached.set()
        _ = await never_answered.wait()

    data_lake.busy_once.append("call-1.json")
    logger.log_queue.append(older)
    await logger.flush_queue()
    data_lake.slow["call-1.json"] = the_rename_is_never_answered
    retry: Final = asyncio.create_task(logger.retry_held_logs())
    await asyncio.wait_for(rename_reached.wait(), timeout=5)
    _ = retry.cancel()
    _ = await asyncio.gather(retry, return_exceptions=True)
    left_by_the_stopped_worker: Final = dict(data_lake.files)
    del data_lake.slow["call-1.json"]
    other_worker.log_queue.append(newer)
    await other_worker.flush_queue()

    assert [path.startswith("_litellm_retry/") for path in left_by_the_stopped_worker] == [True]
    assert [json.loads(content)["status"] for content in _logs_in(data_lake).values()] == ["success"]


@pytest.mark.asyncio
async def test_log_that_storage_never_lets_a_retry_rename_is_given_up_on_and_leaves_no_file(data_lake):
    """An account without hierarchical namespace, or without rights on the temporary folder, refuses every retry.
    The log ends like a lost log did before there were retries"""
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json"] * 100)
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1"))
    await logger.flush_queue()

    for _ in range(14):
        now[0] += 300
        await logger.retry_held_logs()

    assert data_lake.files == {}
    assert len(data_lake.temporary_files_created) > 1
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_step", ["create", "append"])
@pytest.mark.parametrize("written_by_the_other_worker", ["the newer log", "the same log"])
async def test_retry_does_not_replace_what_another_worker_wrote_to_the_file_since_the_failed_try(
    data_lake, failed_step: str, written_by_the_other_worker: str
):
    """Each proxy worker has its own queue, so storage is asked to refuse the retry's create when the file is no
    longer what the failed try left: no file after a failed create, its own empty file after a failed append"""
    worker, other_worker = _logger_holding_a_token(), _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    (data_lake.busy_once if failed_step == "create" else data_lake.append_fails_once).append("call-1.json")
    worker.log_queue.append(older)
    await _flush(worker)

    other_worker.log_queue.append(newer if written_by_the_other_worker == "the newer log" else older)
    await _flush(other_worker)
    stored: Final = dict(data_lake.files)
    await _flush(worker)

    assert data_lake.files == stored
    assert json.loads(next(iter(stored.values())))["id"] == "call-1"
    assert _waiting(worker) == []


@pytest.mark.asyncio
async def test_retry_does_not_flush_over_a_log_another_worker_wrote_after_the_retry_created_the_file(data_lake):
    """The newer log's first upload replaces the file between the retry's create and its flush"""
    worker, other_worker = _logger_holding_a_token(), _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    data_lake.busy_once.append("call-1.json")
    worker.log_queue.append(older)
    await _flush(worker)
    other_worker.log_queue.append(newer)
    data_lake.before_append_once.append(lambda: _flush(other_worker))

    await _flush(worker)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert _waiting(worker) == []


@pytest.mark.asyncio
async def test_first_upload_is_flushed_without_a_condition_as_before(data_lake):
    worker, other_worker = _logger_holding_a_token(), _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    worker.log_queue.append(older)
    other_worker.log_queue.append(newer)
    data_lake.before_append_once.append(lambda: _flush(other_worker))

    await _flush(worker)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["failure"]
    assert _waiting(worker) == []


@pytest.mark.asyncio
async def test_log_whose_append_failed_is_retried_into_the_empty_file_its_own_try_left(data_lake):
    logger: Final = _logger_holding_a_token()
    data_lake.append_fails_once.append("chatcmpl-1.json")
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("chatcmpl-1"))

    await _flush(logger)
    await _flush(logger)

    assert [json.loads(content)["id"] for content in data_lake.files.values()] == ["chatcmpl-1"]
    assert len(data_lake.created) == 2
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_retry_leaves_a_file_that_already_held_a_log_before_the_failed_try_as_it_is(data_lake):
    """As before the retry, the file keeps the older log when the upload of the newer one fails"""
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    logger.log_queue.append(older)
    await _flush(logger)
    data_lake.busy_once.append("call-1.json")
    logger.log_queue.append(newer)

    await _flush(logger)
    await _flush(logger)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["failure"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("file_held_a_log_before", [False, True])
async def test_log_whose_create_reply_was_lost_is_dropped_by_its_retry_as_the_first_try_dropped_it_before(
    data_lake, file_held_a_log_before: bool
):
    """Storage made the file empty but the worker never saw the reply, so the retry cannot tell that file from
    one another worker is writing. It never writes over a file it did not see itself create"""
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    if file_held_a_log_before:
        logger.log_queue.append(older)
        await _flush(logger)
    data_lake.create_reply_lost_once.append("call-1.json")
    logger.log_queue.append(newer)

    await _flush(logger)
    await _flush(logger)

    assert list(data_lake.files.values()) == [b""]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_retry_never_replaces_the_empty_file_of_another_workers_upload_that_is_still_in_progress(data_lake):
    worker: Final = _logger_holding_a_token()
    other_worker: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    data_lake.busy_once.append("call-1.json")
    worker.log_queue.append(older)
    await _flush(worker)
    other_worker.log_queue.append(newer)
    data_lake.before_append_once.append(lambda: _flush(worker))

    await _flush(other_worker)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert _waiting(worker) == []


@pytest.mark.asyncio
async def test_newer_log_replaces_the_empty_file_that_the_failed_try_of_the_older_log_in_its_flush_left(data_lake):
    logger: Final = _logger_holding_a_token()
    data_lake.append_fails_once.append("call-1.json")
    logger.log_queue.extend(_two_logs_of_one_file())

    await _flush(logger)
    await _flush(logger)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["success"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
@pytest.mark.parametrize("retry_stores_the_older_log", [True, False])
async def test_newer_log_held_untried_replaces_an_empty_file_but_never_the_log_a_retry_stored(
    data_lake, retry_stores_the_older_log: bool
):
    logger: Final = AzureBlobStorageLogger(clock=lambda: 1_000.0)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    older, newer = _two_logs_of_one_file()
    retry_goes_on: Final = asyncio.Event()

    async def only_the_retry_is_slow() -> None:
        del data_lake.slow["call-1.json"]
        _ = await retry_goes_on.wait()

    data_lake.append_fails_once.append("call-1.json")
    logger.log_queue.append(older)
    await logger.flush_queue()
    data_lake.busy_once.extend(["call-1.json"] * (0 if retry_stores_the_older_log else 1))
    data_lake.slow["call-1.json"] = only_the_retry_is_slow
    retry: Final = asyncio.create_task(logger.retry_held_logs())
    while "call-1.json" in data_lake.slow:
        await asyncio.sleep(0)
    data_lake.busy_once.append("chatcmpl-1.json")
    logger.log_queue.extend([_queued_log(*_chat_events("chatcmpl-1")[0]), newer])

    await asyncio.wait_for(logger.flush_queue(), timeout=5)
    retry_goes_on.set()
    await retry
    await logger.retry_held_logs()

    assert json.loads(next(content for path, content in data_lake.files.items() if "call-1" in path))["status"] == (
        "failure" if retry_stores_the_older_log else "success"
    )
    assert logger._held == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_newer_log_held_untried_replaces_the_empty_file_the_older_log_of_its_flush_left(data_lake):
    logger: Final = _logger_holding_a_token()
    data_lake.append_fails_once.append("call-1.json")
    logger.log_queue.extend(_two_logs_of_one_file())

    await logger.flush_queue()
    held_untried: Final = [item.payload["status"] for item in logger._held if "call-1" in item.file_name]
    await logger.retry_held_logs()

    assert held_untried == ["success"]
    assert json.loads(next(content for path, content in data_lake.files.items() if "call-1" in path))["status"] == (
        "success"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_newer_log_held_while_the_older_logs_retry_fails_replaces_the_empty_file_the_first_try_left(data_lake):
    logger: Final = AzureBlobStorageLogger(clock=lambda: 1_000.0)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    older, newer = _two_logs_of_one_file()
    data_lake.append_fails_once.append("call-1.json")
    logger.log_queue.append(older)
    await logger.flush_queue()

    async def a_failing_flush_holds_the_newer_log_untried() -> None:
        del data_lake.slow["call-1.json"]
        data_lake.busy_once.extend(["call-1.json", "chatcmpl-1.json", "chatcmpl-2.json", "chatcmpl-3.json"])
        logger.log_queue.extend(
            [*(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3")), newer]
        )
        await logger.flush_queue()

    data_lake.slow["call-1.json"] = a_failing_flush_holds_the_newer_log_untried
    await logger.retry_held_logs()
    await logger.retry_held_logs()

    assert json.loads(next(content for path, content in data_lake.files.items() if "call-1" in path))["status"] == (
        "success"
    )


class _LoggerWhoseFilePathFailsForOneLog(AzureBlobStorageLogger):
    def _log_file_path(self, payload: StandardLoggingPayload, file_name: str) -> str:
        if payload["id"] == "chatcmpl-2":
            raise RuntimeError("no path for this log")
        return super()._log_file_path(payload, file_name)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_subclass_whose_file_path_fails_for_one_log_still_uploads_the_logs_after_it_as_before(data_lake):
    logger: Final = _LoggerWhoseFilePathFailsForOneLog()

    await _log_and_flush(logger, _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-3.json"]


class _LoggerWithATeamFolderMap(AzureBlobStorageLogger):
    def log_folder_prefix(self, team_alias: object, key_alias: object) -> str:
        return {"analytics": "bi/"}[str(team_alias)]


def _request_from_team(payload_id: str, team_alias: str) -> StandardLoggingPayload:
    return StandardLoggingPayload(
        id=payload_id, call_type="acompletion", metadata={"user_api_key_team_alias": team_alias}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_subclass_whose_folder_prefix_fails_for_one_team_loses_only_that_log_as_before(data_lake, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    logger: Final = _LoggerWithATeamFolderMap()
    teams: Final = (("chatcmpl-1", "analytics"), ("chatcmpl-2", "unmapped"), ("chatcmpl-3", "analytics"))
    for kwargs, payload in (_success_event(_request_from_team(*request)) for request in teams):
        await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)

    await logger.flush_queue()
    await logger.flush_queue()

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-3.json"]
    assert _file_names(data_lake.created) == ["chatcmpl-1.json", "chatcmpl-3.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_flush_that_hits_an_error_outside_an_upload_does_not_upload_its_stored_logs_again(data_lake):
    data_lake.busy_once.append("chatcmpl-2.json")

    def clock_that_fails_once_an_upload_has_failed() -> float:
        if not data_lake.busy_once:
            raise RuntimeError("no clock")
        return time.time()

    logger: Final = AzureBlobStorageLogger(clock=clock_that_fails_once_an_upload_has_failed)
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2", "chatcmpl-3"))

    await logger.flush_queue()
    await logger.flush_queue()

    assert _file_names(data_lake.created).count("chatcmpl-1.json") == 1
    assert logger.log_queue == []


class _PayloadCountingItsReads(dict):  # noqa: FURB189  # a StandardLoggingPayload is a plain dict at run time
    reads: ClassVar[list[str]] = []

    def get(self, key, default=None):
        self.reads.append(key)
        return super().get(key, default)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_upload_does_not_build_the_path_of_every_held_log_for_each_log(data_lake, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    logger: Final = _logger_holding_a_token()
    for number in range(200):
        logger._hold(
            _queued_log(*_success_event(_request_from_team(f"chatcmpl-held-{number}", "analytics"))), tried=False
        )
    data_lake.busy_once.append("chatcmpl-0.json")
    queued: Final = [
        _queued_log(*_success_event(_PayloadCountingItsReads(_request_from_team(f"chatcmpl-{number}", "analytics"))))
        for number in range(10)
    ]
    logger.log_queue.extend(queued)
    held: Final = [_PayloadCountingItsReads(item.payload) for item in logger._held]
    logger._held[:] = (replace(item, payload=payload) for item, payload in zip(logger._held, held, strict=True))
    _PayloadCountingItsReads.reads.clear()

    await logger.flush_queue()

    read_by_the_flush: Final = len(_PayloadCountingItsReads.reads)
    await logger.retry_held_logs()

    assert len(data_lake.files) == len(held) + len(queued)
    assert read_by_the_flush < 20 * len(queued)
    assert len(_PayloadCountingItsReads.reads) - read_by_the_flush < 20 * len(held)


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_flush_in_an_outage_holds_only_the_newest_of_many_logs_of_each_file(data_lake, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    logger: Final = _logger_holding_a_token()
    data_lake.busy_once.append("chatcmpl-first.json")
    logger.log_queue.append(_queued_log(*_success_event(_request_from_team("chatcmpl-first", "analytics"))))
    logger.log_queue.extend(
        _queued_log(*_success_event({**_request_from_team("chatcmpl-shared", team), "status": f"try {number}"}))
        for number in range(50)
        for team in ("analytics", "billing")  # comprehension-ok: fifty logs for each of two files of one name
    )

    await logger.flush_queue()
    held: Final = [(item.payload["id"], item.payload.get("status")) for item in logger._held]
    await logger.retry_held_logs()

    assert held == [("chatcmpl-first", None), ("chatcmpl-shared", "try 49"), ("chatcmpl-shared", "try 49")]
    assert sorted(json.loads(content).get("status", "") for content in data_lake.files.values()) == [
        "",
        *["try 49"] * 2,
    ]
    assert len(data_lake.created) == 4


@pytest.mark.asyncio
async def test_flush_in_an_outage_holds_the_rest_of_its_logs_without_building_a_path_for_each(
    mock_env_vars, monkeypatch
):
    """Before, the flush ended at its first failed upload. Work per held log kept the proxy from its requests"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    for setting in ("AZURE_STORAGE_TENANT_ID", "AZURE_STORAGE_CLIENT_ID", "AZURE_STORAGE_CLIENT_SECRET"):
        monkeypatch.delenv(setting)
    sign_in: Final = MagicMock(side_effect=RuntimeError("Entra ID refused the sign-in"))
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: sign_in)
    payload_ids: Final = [f"chatcmpl-{number}" for number in range(200)]
    logger.log_queue.extend(
        _queued_log(*_success_event(_PayloadCountingItsReads(_request_from_team(payload_id, "analytics"))))
        for payload_id in payload_ids
    )
    logger.log_queue.extend(_two_logs_of_one_file())
    _PayloadCountingItsReads.reads.clear()

    await logger.flush_queue()
    read_by_the_flush: Final = len(_PayloadCountingItsReads.reads)

    assert [(item.payload["id"], item.payload.get("status")) for item in logger._held] == [
        *((payload_id, None) for payload_id in payload_ids),
        ("call-1", "success"),
    ]
    assert read_by_the_flush < 20 * sign_in.call_count


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra"], indirect=True)
async def test_entra_flush_never_writes_over_a_stored_log_after_another_upload_of_the_flush_failed(data_lake):
    """Before, a flush sent nothing after its first failed upload. A create whose reply is lost empties the file,
    so the logs after a failure only create files that are missing, and the stored log is kept"""
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    logger.log_queue.append(older)
    await _flush(logger)
    data_lake.busy_once.append("chatcmpl-1.json")
    data_lake.create_reply_lost_once.append("call-1.json")
    logger.log_queue.extend(
        [*(_queued_log(*event) for event in _chat_events("chatcmpl-1")), newer]
        + [_queued_log(*event) for event in _chat_events("chatcmpl-2")]
    )

    await _flush(logger)
    await _flush(logger)

    stored: Final = {path.rsplit("/", 1)[-1]: content for path, content in data_lake.files.items()}
    assert json.loads(stored["call-1.json"])["status"] == "failure"
    assert sorted(stored) == ["call-1.json", "chatcmpl-1.json", "chatcmpl-2.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_retry_that_storage_does_not_answer_does_not_hold_back_the_flush_of_new_logs(data_lake):
    logger: Final = _logger_holding_a_token()
    never_answered: Final = asyncio.Event()
    data_lake.busy_once.append("hangs.json")
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("hangs"))
    await logger.flush_queue()
    data_lake.slow["hangs.json"] = never_answered.wait
    retry: Final = asyncio.create_task(logger.retry_held_logs())
    await asyncio.sleep(0)
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("chatcmpl-1"))

    await asyncio.wait_for(logger.flush_queue(), timeout=5)
    retry.cancel()

    assert _file_names(sorted(_logs_in(data_lake))) == ["chatcmpl-1.json"]
    assert [item.payload["id"] for item in _waiting(logger)] == ["hangs"]


@pytest.mark.asyncio
async def test_failed_log_is_retried_in_the_background_with_no_further_flush(data_lake):
    logger: Final = AzureBlobStorageLogger(flush_interval=0.01)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.append("chatcmpl-1.json")
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1"))

    await logger.flush_queue()
    await asyncio.wait_for(logger._retries, timeout=5)

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_two_retry_passes_started_together_upload_a_held_log_once(data_lake):
    logger: Final = _logger_holding_a_token()
    data_lake.busy_once.append("chatcmpl-1.json")
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1"))
    await logger.flush_queue()

    _ = await asyncio.gather(logger.retry_held_logs(), logger.retry_held_logs())

    assert _file_names(data_lake.created) == ["chatcmpl-1.json"] * 2
    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]
    assert _waiting(logger) == []


@pytest.mark.asyncio
async def test_logs_queued_during_a_flush_with_a_failed_upload_all_stay_queued(data_lake):
    """A batch that raises makes the parent cut its queue down to `max_queue_size`, oldest first, which would drop
    logs that were never tried"""
    logger: Final = AzureBlobStorageLogger(max_queue_size=1)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.append("chatcmpl-2.json")
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2"))

    async def two_more_logs_arrive() -> None:
        logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-3", "chatcmpl-4"))

    data_lake.before_append_once.append(two_more_logs_arrive)

    await logger.flush_queue()

    assert [item.payload["id"] for item in logger.log_queue] == ["chatcmpl-3", "chatcmpl-4"]
    assert [item.payload["id"] for item in logger._held] == ["chatcmpl-2"]


@pytest.mark.asyncio
async def test_first_upload_of_a_log_replaces_the_file_as_before(data_lake):
    logger: Final = _logger_holding_a_token()
    older, newer = _two_logs_of_one_file()
    logger.log_queue.extend([newer, older])

    await _flush(logger)

    assert [json.loads(content)["status"] for content in data_lake.files.values()] == ["failure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["account-key"], indirect=True)
async def test_log_that_failed_before_midnight_is_kept_when_a_log_of_the_same_name_lands_after_midnight(
    data_lake, monkeypatch
):
    """The two logs go to different date folders, so they are two files and the older one is still owed"""

    class _TheNextDayOnceAnUploadWasTried(_FrozenDatetime):
        @classmethod
        def now(cls, tz=None):
            return _FrozenDatetime.now(tz) + timedelta(days=int(bool(data_lake.created)))

    monkeypatch.setattr(azure_storage_module, "datetime", _TheNextDayOnceAnUploadWasTried)
    logger: Final = _logger_holding_a_token()
    data_lake.busy_once.append("call-1.json")
    logger.log_queue.extend(_two_logs_of_one_file())

    await _flush(logger)
    await _flush(logger)

    assert {path: json.loads(content)["status"] for path, content in data_lake.files.items()} == {
        "2026-09-29/call-1.json": "failure",
        "2026-09-30/call-1.json": "success",
    }
    assert _waiting(logger) == []


class _LoggerWithUploadsOverriddenAsBefore(AzureBlobStorageLogger):
    async def async_upload_payload_to_azure_blob_storage(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        await super().async_upload_payload_to_azure_blob_storage(payload, file_name, cold_storage_path)

    async def upload_to_azure_data_lake_with_azure_account_key(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ) -> None:
        await super().upload_to_azure_data_lake_with_azure_account_key(payload, file_name, cold_storage_path)


@pytest.mark.asyncio
async def test_subclass_that_overrides_the_upload_methods_with_their_earlier_arguments_still_uploads(data_lake):
    logger: Final = _LoggerWithUploadsOverriddenAsBefore()
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)

    await _log_and_flush(logger, _chat_events("chatcmpl-1"))

    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]


@pytest.mark.asyncio
async def test_logs_given_up_on_after_an_hour_still_stop_the_flush_after_three_failed_uploads(data_lake):
    logger: Final = AzureBlobStorageLogger(clock=lambda: 4_000.0)
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    payload_ids: Final = tuple(f"chatcmpl-{number}" for number in range(5))
    data_lake.busy_once.extend(f"{payload_id}.json" for payload_id in payload_ids)
    logger._held.extend(replace(_queued_log(*event), first_failed_at=0.0) for event in _chat_events(*payload_ids))

    await _flush(logger)

    assert _file_names(data_lake.created) == ["chatcmpl-0.json", "chatcmpl-1.json", "chatcmpl-2.json"]
    assert [item.payload["id"] for item in _waiting(logger)] == ["chatcmpl-3", "chatcmpl-4"]


@pytest.mark.asyncio
async def test_log_whose_hour_ends_during_a_flush_is_given_up_on_by_the_next_flush(data_lake):
    logger: Final = AzureBlobStorageLogger(clock=lambda: 3_599.0 + 2 * len(data_lake.created))
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["chatcmpl-1.json"] * 2)
    logger._held.extend(replace(_queued_log(*event), first_failed_at=0.0) for event in _chat_events("chatcmpl-1"))

    await _flush(logger)
    held_after_the_hour_ended: Final = [item.payload["id"] for item in _waiting(logger)]
    await _flush(logger)

    assert held_after_the_hour_ended == ["chatcmpl-1"]
    assert _waiting(logger) == []
    assert _file_names(data_lake.created) == ["chatcmpl-1.json"] * 2


@pytest.mark.asyncio
async def test_failed_log_never_waits_more_than_five_minutes_for_its_next_retry(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.append("chatcmpl-1.json")
    logger._held.extend(replace(_queued_log(*event), first_failed_at=0.0) for event in _chat_events("chatcmpl-1"))

    await _flush(logger)
    now[0] += 299
    await _flush(logger)
    tries_before_five_minutes: Final = len(data_lake.created)
    now[0] += 1
    await _flush(logger)

    assert tries_before_five_minutes == 1
    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json"]


@pytest.mark.asyncio
async def test_logs_that_storage_keeps_refusing_do_not_hold_back_newer_logs(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    refused: Final = ["refused-1.json", "refused-2.json", "refused-3.json"]
    data_lake.busy_once.extend(refused * 2)
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("refused-1", "refused-2", "refused-3"))

    await _flush(logger)
    now[0] += 5
    logger.log_queue.extend(_queued_log(*event) for event in _chat_events("chatcmpl-1", "chatcmpl-2"))
    await _flush(logger)

    tries: Final = refused * 2 if logger.azure_storage_account_key else ["refused-1.json", *refused]
    assert sorted(_file_names(data_lake.created)) == ["chatcmpl-1.json", "chatcmpl-2.json", *sorted(tries)]
    assert _file_names(sorted(data_lake.files)) == ["chatcmpl-1.json", "chatcmpl-2.json"]
    assert [item.payload["id"] for item in _waiting(logger)] == ["refused-1", "refused-2", "refused-3"]


@pytest.mark.asyncio
async def test_log_that_keeps_failing_waits_twice_as_long_before_each_retry_while_new_logs_upload(data_lake):
    now: Final = [1_000.0]
    logger: Final = AzureBlobStorageLogger(clock=lambda: now[0])
    logger.azure_auth_token, logger.token_expiry = "held-token", datetime.now() + timedelta(hours=1)
    data_lake.busy_once.extend(["refused.json"] * 2)
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("refused"))

    await _flush(logger)
    now[0] += 5
    await _flush(logger)
    now[0] += 4
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("chatcmpl-1"))
    await _flush(logger)
    created_while_waiting: Final = _file_names(data_lake.created)
    held_while_waiting: Final = [item.payload["id"] for item in _waiting(logger)]
    now[0] += 1
    await _flush(logger)

    assert created_while_waiting == ["refused.json", "refused.json", "chatcmpl-1.json"]
    assert held_while_waiting == ["refused"]
    assert _file_names(data_lake.created) == [*created_while_waiting, "refused.json"]
    assert _waiting(logger) == []


class _TheNextDay(_FrozenDatetime):
    @classmethod
    def now(cls, tz=None):
        return _FrozenDatetime.now(tz) + timedelta(days=1)


@pytest.mark.asyncio
async def test_log_retried_on_a_later_day_is_written_to_the_file_its_first_attempt_named(data_lake, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    logger, store = _logger_holding_a_token(), data_lake
    store.busy_once.append("chatcmpl-folders.json")
    kwargs, payload = _success_event(_request_from_a_key("analytics", "svc"))
    await logger.async_log_success_event(kwargs, {"id": payload["id"]}, None, None)

    await _flush(logger)
    monkeypatch.setattr(azure_storage_module, "datetime", _TheNextDay)
    await _flush(logger)

    assert store.created == ["analytics/2026-09-29/chatcmpl-folders.json"] * 2
    assert sorted(store.files) == ["analytics/2026-09-29/chatcmpl-folders.json"]


@pytest.mark.asyncio
async def test_log_held_untried_is_written_on_a_later_day_to_the_date_folder_of_the_day_it_was_held(
    data_lake, monkeypatch
):
    monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", "true")
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    logger: Final = _logger_holding_a_token()
    logger._hold(_queued_log(*_success_event(_request_from_a_key("analytics", "svc"))), tried=False)

    monkeypatch.setattr(azure_storage_module, "datetime", _TheNextDay)
    await logger.retry_held_logs()

    assert sorted(data_lake.files) == ["analytics/2026-09-29/chatcmpl-folders.json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, "false", "yes"])
async def test_without_a_folder_setting_on_each_auth_mode_keeps_its_path(data_lake, monkeypatch, setting):
    if setting is not None:
        monkeypatch.setenv("AZURE_STORAGE_USE_TEAM_PREFIX", setting)
        monkeypatch.setenv("AZURE_STORAGE_USE_KEY_PREFIX", setting)
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    logger, store = _logger_holding_a_token(), data_lake

    await _log_and_flush(logger, (_success_event(_request_from_a_key("analytics", "svc")),))

    assert sorted(store.files) == [
        "chatcmpl-folders.json" if isinstance(store, _DataLakeOverRest) else "2026-09-29/chatcmpl-folders.json"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["#", "?"])
async def test_request_id_with_a_url_separator_keeps_its_own_cold_storage_file(cold_storage, separator):
    """A caller's `x-litellm-call-id` can carry `#` or `?`. Its file is never the file of the id in front of it."""
    logger, store = _logger_holding_a_token(), cold_storage
    in_front: Final = "2026-12-01/time-12-00-00-000123_call.json"
    object_key: Final = f"{in_front}{separator}x.json"
    victim: Final = _logged_request(object_key=in_front, payload_id="call")
    own: Final = _logged_request(object_key=object_key, payload_id=f"call.json{separator}x")

    await _log_and_flush(logger, (_success_event(victim), _success_event(own)))

    assert len(store.files) == 2
    assert await logger.get_proxy_server_request_from_cold_storage_with_object_key(object_key) == own
    assert await logger.get_proxy_server_request_from_cold_storage_with_object_key(in_front) == victim


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        pytest.param(None, id="no-file"),
        pytest.param(b'{"messages": "prompt-kept-out-of-postgres"', id="cut-short"),
        pytest.param(b'"prompt-kept-out-of-postgres"', id="not-an-object"),
    ],
)
async def test_cold_storage_read_of_a_missing_or_unreadable_file_is_empty_and_never_logs_the_file(cold_storage, stored):
    logger, store = _logger_holding_a_token(), cold_storage
    if stored is not None:
        store.files["2026-12-01/time-12-00-00-000123_resp_YWJjZA.json"] = stored

    with patch.object(azure_storage_module.verbose_logger, "warning") as warning:
        assert await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY) is None

    assert "prompt-kept-out-of-postgres" not in repr(warning.call_args_list)


_STORED_LOG: Final = {"response": {"id": "resp_YWJjZA=="}}


def _store_holding_the_log(monkeypatch) -> _DataLakeOverRest:
    store: Final = _DataLakeOverRest()
    store.files["2026-12-01/time-12-00-00-000123_resp_YWJjZA.json"] = json.dumps(_STORED_LOG).encode()
    monkeypatch.setattr(azure_storage_module, "get_async_httpx_client", lambda **_: store)
    return store


def _read_as_its_own_request(logger: AzureBlobStorageLogger) -> asyncio.Task[dict[str, object] | None]:
    return asyncio.create_task(logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY))


_DEADLOCK_GUARD_SECONDS: Final = 10.0


class _SkippableClockLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self.skipped_seconds = 0.0
        super().__init__()

    def time(self) -> float:
        return super().time() + self.skipped_seconds

    def skip(self, seconds: float) -> None:
        self.skipped_seconds += seconds


class _ScriptedEntra:
    def __init__(self) -> None:
        self._asked: Final = threading.Semaphore(0)
        self._answered: Final = threading.Condition()
        self._answer: Literal["token", "refusal"] | None = None
        self._hung_up = False

    def __call__(self) -> str:
        self._asked.release()
        with self._answered:
            _ = self._answered.wait_for(lambda: self._answer is not None or self._hung_up, _DEADLOCK_GUARD_SECONDS)
            answer: Final = self._answer
            self._answer = None
        if answer != "token":
            raise RuntimeError("Entra ID refused the sign-in")
        return "token"

    async def next_ask(self) -> None:
        assert await asyncio.to_thread(self._asked.acquire, True, _DEADLOCK_GUARD_SECONDS), "no sign-in asked Entra ID"

    def answer(self, answer: Literal["token", "refusal"]) -> None:
        with self._answered:
            self._answer = answer
            self._answered.notify_all()

    def hang_up(self) -> None:
        with self._answered:
            self._hung_up = True
            self._answered.notify_all()


async def _cancel(tasks: set[asyncio.Task[object]]) -> None:
    for task in tasks:
        _ = task.cancel()
    _ = await asyncio.gather(*tasks, return_exceptions=True)


def _run_on_a_skippable_clock(
    entra: _ScriptedEntra, scenario: Callable[[_SkippableClockLoop], Coroutine[object, object, object]]
) -> object:
    loop: Final = _SkippableClockLoop()
    try:
        return loop.run_until_complete(scenario(loop))
    finally:
        entra.hang_up()
        loop.run_until_complete(_cancel(asyncio.all_tasks(loop)))
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


async def _read_one_after_another(logger: AzureBlobStorageLogger, reads: int) -> list[dict[str, object] | None]:
    return [await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY) for _ in range(reads)]


_TURN_FRAME: Final = json.dumps({"type": "response.create", "input": "Go on"})


class _ResponsesWebsocketClient:
    def __init__(self) -> None:
        self._frames: Final = asyncio.Queue[str | None]()
        self._replies: Final = asyncio.Queue[dict[str, object]]()

    async def receive_text(self) -> str:
        frame: Final = await self._frames.get()
        if frame is None:
            raise RuntimeError("WebSocket is not connected")
        return frame

    async def send_text(self, data: str) -> None:
        self._replies.put_nowait(json.loads(data))

    async def reply(self) -> dict[str, object]:
        return await self._replies.get()

    async def take_turn(self) -> dict[str, object]:
        self._frames.put_nowait(_TURN_FRAME)
        return await self.reply()

    def leave(self) -> None:
        self._frames.put_nowait(None)


async def _turn_completed(recalls_earlier_turn: bool) -> AsyncIterator[dict[str, object]]:
    yield {
        "type": "response.completed",
        "response": {"id": "resp_turn", "output": []},
        "recalls_earlier_turn": recalls_earlier_turn,
    }


def _responses_rebuilding_each_turn_from(
    logger: AzureBlobStorageLogger,
) -> Callable[..., Coroutine[object, object, AsyncIterator[dict[str, object]]]]:
    async def aresponses(**_: object) -> AsyncIterator[dict[str, object]]:
        earlier_turn: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)
        return _turn_completed(earlier_turn is not None)

    return aresponses


def _managed_responses_websocket(
    client: _ResponsesWebsocketClient, first_message: str | None
) -> ManagedResponsesWebSocketHandler:
    model: Final = "anthropic/claude-haiku-5-5"
    return ManagedResponsesWebSocketHandler(
        websocket=client,
        model=model,
        first_message=first_message,
        logging_obj=Logging(
            model=model,
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=0,
            litellm_call_id="test-id",
            function_id="test-func",
        ),
    )


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
@pytest.mark.asyncio
async def test_cold_storage_reads_give_up_on_a_silent_identity_after_the_sign_in_wait_and_share_one_token_request(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    monkeypatch.setattr(azure_storage_module, "_COLD_STORAGE_SIGN_IN_WAIT_SECONDS", 0.1)
    first_asked: Final = threading.Event()
    identity_answers: Final = threading.Event()
    counting: Final = threading.Lock()
    asked_while_silent: Final[list[int]] = []

    def silent_identity() -> str:
        with counting:
            if not identity_answers.is_set():
                asked_while_silent.append(1)
        first_asked.set()
        identity_answers.wait(timeout=30)
        return "late-token"

    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: silent_identity)
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: silent_identity)

    async def open_while_silent() -> object:
        try:
            return await asyncio.wait_for(_read_as_its_own_request(logger), timeout=5)
        except TimeoutError:
            return "still waiting after 5 s"

    first_open: Final = await open_while_silent()
    await asyncio.to_thread(first_asked.wait, 30)
    later_opens: Final = [await open_while_silent() for _ in range(4)]
    with counting:
        identity_answers.set()
    reopened: Final = await asyncio.wait_for(_read_as_its_own_request(logger), timeout=5)

    assert (first_open, later_opens, len(asked_while_silent), reopened) == (None, [None] * 4, 1, _STORED_LOG)


@pytest.mark.parametrize(
    ("auth_env_vars", "sign_ins_by_later_reads"), [("mock_env_vars", 0), ("workload_identity_env_vars", 2)]
)
def test_reads_one_after_another_during_a_sign_in_slower_than_the_wait_lose_only_the_turn_read_before_it_answered(
    auth_env_vars, sign_ins_by_later_reads, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()
    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: entra)
    sign_in_answers_after: Final = _COLD_STORAGE_SIGN_IN_WAIT_SECONDS + 10

    async def follow_up_reading_four_earlier_turns(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        first_read_done: Final = asyncio.Event()

        async def follow_up() -> list[dict[str, object] | None]:
            first: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)
            first_read_done.set()
            return [first, *await _read_one_after_another(logger, 3)]

        earlier_turns: Final = asyncio.create_task(follow_up())
        await entra.next_ask()
        loop.skip(_COLD_STORAGE_SIGN_IN_WAIT_SECONDS)
        await asyncio.wait_for(first_read_done.wait(), _DEADLOCK_GUARD_SECONDS)
        loop.skip(sign_in_answers_after - _COLD_STORAGE_SIGN_IN_WAIT_SECONDS)
        entra.answer("token")
        for _ in range(sign_ins_by_later_reads):
            await entra.next_ask()
            entra.answer("token")
        return await asyncio.wait_for(earlier_turns, _DEADLOCK_GUARD_SECONDS)

    assert _run_on_a_skippable_clock(entra, follow_up_reading_four_earlier_turns) == [None, *[_STORED_LOG] * 3]


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
def test_reads_one_after_another_during_sign_ins_that_keep_failing_wait_once_in_total_not_once_each(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()
    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: entra)
    each_sign_in_fails_after: Final = 12.0

    async def follow_up_reading_five_earlier_turns(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        earlier_turns: Final = asyncio.create_task(_read_one_after_another(logger, 5))
        for _ in range(2):
            await entra.next_ask()
            loop.skip(each_sign_in_fails_after)
            entra.answer("refusal")
        await entra.next_ask()
        loop.skip(_COLD_STORAGE_SIGN_IN_WAIT_SECONDS - 2 * each_sign_in_fails_after)
        return await asyncio.wait_for(earlier_turns, _DEADLOCK_GUARD_SECONDS)

    assert _run_on_a_skippable_clock(entra, follow_up_reading_five_earlier_turns) == [None] * 5


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
def test_request_arriving_after_a_sign_in_ran_past_the_wait_still_waits_for_it_and_reads_the_log(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()
    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: entra)

    async def follow_up_arriving_late_in_a_slow_sign_in(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        upload_sign_in: Final = asyncio.create_task(logger.set_valid_azure_ad_token())
        await entra.next_ask()
        loop.skip(_COLD_STORAGE_SIGN_IN_WAIT_SECONDS + 6)
        late_read: Final = _read_as_its_own_request(logger)
        entra.answer("token")
        await asyncio.wait_for(upload_sign_in, _DEADLOCK_GUARD_SECONDS)
        return await asyncio.wait_for(late_read, _DEADLOCK_GUARD_SECONDS)

    assert _run_on_a_skippable_clock(entra, follow_up_arriving_late_in_a_slow_sign_in) == _STORED_LOG


def test_a_read_after_another_requests_sign_in_succeeds_gets_the_whole_wait_again(
    workload_identity_env_vars, monkeypatch
):
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()

    async def follow_up_that_used_up_its_wait_before_entra_came_back(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        first_read_done: Final = asyncio.Event()
        entra_is_back: Final = asyncio.Event()

        async def follow_up() -> tuple[dict[str, object] | None, dict[str, object] | None]:
            first: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)
            first_read_done.set()
            await entra_is_back.wait()
            return first, await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)

        earlier_turns: Final = asyncio.create_task(follow_up())
        await entra.next_ask()
        loop.skip(_COLD_STORAGE_SIGN_IN_WAIT_SECONDS)
        await asyncio.wait_for(first_read_done.wait(), _DEADLOCK_GUARD_SECONDS)
        entra.answer("token")
        await asyncio.wait_for(logger.set_valid_azure_ad_token(), _DEADLOCK_GUARD_SECONDS)
        entra_is_back.set()
        await entra.next_ask()
        entra.answer("token")
        return await asyncio.wait_for(earlier_turns, _DEADLOCK_GUARD_SECONDS)

    assert _run_on_a_skippable_clock(entra, follow_up_that_used_up_its_wait_before_entra_came_back) == (
        None,
        _STORED_LOG,
    )


def test_a_read_after_a_sign_in_succeeds_gets_the_whole_wait_while_an_upload_signs_in_again(
    workload_identity_env_vars, monkeypatch
):
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()
    first_sign_in_fails_after: Final = _COLD_STORAGE_SIGN_IN_WAIT_SECONDS - 10
    upload_sign_in_answers_after: Final = _COLD_STORAGE_SIGN_IN_WAIT_SECONDS - 5

    async def follow_up_reading_past_an_upload_sign_in(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        second_read_done: Final = asyncio.Event()
        upload_is_signing_in: Final = asyncio.Event()

        async def follow_up() -> tuple[dict[str, object] | None, ...]:
            first: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)
            second: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)
            second_read_done.set()
            await upload_is_signing_in.wait()
            return first, second, await logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY)

        earlier_turns: Final = asyncio.create_task(follow_up())
        await entra.next_ask()
        loop.skip(first_sign_in_fails_after)
        entra.answer("refusal")
        await entra.next_ask()
        entra.answer("token")
        await asyncio.wait_for(second_read_done.wait(), _DEADLOCK_GUARD_SECONDS)
        upload_sign_in: Final = asyncio.create_task(logger.set_valid_azure_ad_token())
        await entra.next_ask()
        upload_is_signing_in.set()
        _ = await asyncio.wait({earlier_turns}, timeout=0.1)
        loop.skip(upload_sign_in_answers_after)
        _ = await asyncio.wait({earlier_turns}, timeout=0.1)
        entra.answer("token")
        await asyncio.wait_for(upload_sign_in, _DEADLOCK_GUARD_SECONDS)
        return await asyncio.wait_for(earlier_turns, _DEADLOCK_GUARD_SECONDS)

    assert _run_on_a_skippable_clock(entra, follow_up_reading_past_an_upload_sign_in) == (
        None,
        _STORED_LOG,
        _STORED_LOG,
    )


@pytest.mark.parametrize("first_turn_opens_the_socket", [True, False])
def test_a_responses_websocket_turn_after_one_that_used_up_the_sign_in_wait_gets_its_own_wait(
    first_turn_opens_the_socket, workload_identity_env_vars, monkeypatch
):
    _store_holding_the_log(monkeypatch)
    entra: Final = _ScriptedEntra()

    async def turns_around_an_outage(loop: _SkippableClockLoop) -> object:
        logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: entra)
        monkeypatch.setattr(litellm, "aresponses", _responses_rebuilding_each_turn_from(logger))
        client: Final = _ResponsesWebsocketClient()
        connection: Final = asyncio.create_task(
            _managed_responses_websocket(client, _TURN_FRAME if first_turn_opens_the_socket else None).run()
        )

        turn_in_the_outage: Final = asyncio.create_task(
            client.reply() if first_turn_opens_the_socket else client.take_turn()
        )
        await entra.next_ask()
        loop.skip(_COLD_STORAGE_SIGN_IN_WAIT_SECONDS)
        in_the_outage: Final = await asyncio.wait_for(turn_in_the_outage, _DEADLOCK_GUARD_SECONDS)
        entra.answer("refusal")
        with pytest.raises(RuntimeError):
            await logger.set_valid_azure_ad_token()

        turn_once_entra_is_back: Final = asyncio.create_task(client.take_turn())
        await entra.next_ask()
        entra.answer("token")
        once_entra_is_back: Final = await asyncio.wait_for(turn_once_entra_is_back, _DEADLOCK_GUARD_SECONDS)

        client.leave()
        await asyncio.wait_for(connection, _DEADLOCK_GUARD_SECONDS)
        return in_the_outage["recalls_earlier_turn"], once_entra_is_back["recalls_earlier_turn"]

    assert _run_on_a_skippable_clock(entra, turns_around_an_outage) == (False, True)


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
@pytest.mark.asyncio
async def test_cold_storage_reads_during_a_sign_in_slower_than_the_read_limit_return_the_log(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    monkeypatch.setattr(azure_storage_module, "_COLD_STORAGE_READ_TIMEOUT_SECONDS", 0.1)

    def slow_identity() -> str:
        time.sleep(0.3)
        return "slow-token"

    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: slow_identity)
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: slow_identity)

    opens: Final = await asyncio.wait_for(
        asyncio.gather(
            *(logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY) for _ in range(5))
        ),
        timeout=10,
    )

    assert opens == [_STORED_LOG] * 5


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
@pytest.mark.asyncio
async def test_log_queued_while_an_upload_waits_on_a_failing_sign_in_is_uploaded_by_the_next_flush(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    store: Final = _DataLakeOverRest()
    monkeypatch.setattr(azure_storage_module, "get_async_httpx_client", lambda **_: store)
    first_asked: Final = threading.Event()
    refuse_now: Final = threading.Event()
    attempts: Final[list[int]] = []

    def identity_that_refuses_once() -> str:
        attempts.append(1)
        if len(attempts) > 1:
            return "token"
        first_asked.set()
        refuse_now.wait(timeout=30)
        raise RuntimeError("Entra ID refused the sign-in")

    monkeypatch.setattr(
        azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: identity_that_refuses_once
    )
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: identity_that_refuses_once)
    before_kwargs, before = _success_event(_logged_request(payload_id="chatcmpl-before-the-flush"))
    during_kwargs, during = _success_event(_logged_request(payload_id="chatcmpl-during-the-sign-in"))

    await logger.async_log_success_event(before_kwargs, {"id": before["id"]}, None, None)
    flushing: Final = asyncio.create_task(logger.flush_queue())
    await asyncio.to_thread(first_asked.wait, 30)
    await logger.async_log_success_event(during_kwargs, {"id": during["id"]}, None, None)
    refuse_now.set()
    await asyncio.wait_for(flushing, timeout=5)
    await asyncio.wait_for(logger.flush_queue(), timeout=5)

    assert json.loads(store.files["chatcmpl-during-the-sign-in.json"])["id"] == "chatcmpl-during-the-sign-in"


@pytest.mark.asyncio
async def test_cold_storage_read_gives_up_when_storage_does_not_answer_in_time(mock_env_vars, monkeypatch):
    store: Final = _DataLakeOverRest()
    store.answers = False
    monkeypatch.setattr(azure_storage_module, "get_async_httpx_client", lambda **_: store)
    monkeypatch.setattr(azure_storage_module, "_COLD_STORAGE_READ_TIMEOUT_SECONDS", 0.05)
    logger: Final = _logger_holding_a_token()

    found: Final = await asyncio.wait_for(
        logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY), timeout=5
    )

    assert (found, store.asked_for) == (None, ["2026-12-01/time-12-00-00-000123_resp_YWJjZA.json"])


class _MovableClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class _AgingDataLake:
    """The SDK surface the account key paths use, one client per `DataLakeServiceClient(...)`. A closed client fails
    every later call the way the SDK's closed transport does, and an append waits until `append_released` is set"""

    def __init__(self) -> None:
        self.files: Final[dict[str, bytes]] = {}
        self.clients: Final[list[_AgingClient]] = []
        self.append_started: Final = asyncio.Event()
        self.append_released: Final = asyncio.Event()
        self.close_started: Final = asyncio.Event()
        self.close_held: Final = asyncio.Lock()

    def __call__(self, **_: object) -> "_AgingClient":
        client: Final = _AgingClient(self)
        self.clients.append(client)
        return client


class _AgingClient:
    def __init__(self, lake: _AgingDataLake) -> None:
        self.lake: Final = lake
        self.closed = False
        self.appended = b""

    def get_file_system_client(self, *, file_system: str) -> "_AgingClient":
        return self

    def get_file_client(self, file_path: str) -> "_AgingFile":
        return _AgingFile(self, file_path)

    def get_directory_client(self, folder: str) -> "_AgingFile":
        return _AgingFile(self, folder)

    async def close(self) -> None:
        self.closed = True
        self.lake.close_started.set()
        async with self.lake.close_held:
            return


class _AgingFile:
    def __init__(self, client: _AgingClient, file_path: str) -> None:
        self.client: Final = client
        self.file_path: Final = file_path

    def _open_transport(self) -> None:
        if self.client.closed:
            raise ValueError("HTTP transport has already been closed")

    async def create_file(self, **_: object) -> None:
        self._open_transport()

    async def create_directory(self, **_: object) -> None:
        self._open_transport()

    async def rename_file(self, new_name: str, **_: object) -> None:
        self._open_transport()
        files: Final = self.client.lake.files
        files[new_name.removeprefix("test-container/")] = files.pop(self.file_path)

    async def append_data(self, *, data: bytes, offset: int, length: int) -> None:
        self._open_transport()
        self.client.lake.append_started.set()
        await self.client.lake.append_released.wait()
        self._open_transport()
        self.client.appended = data

    async def flush_data(self, *, position: int, offset: int) -> None:
        self._open_transport()
        self.client.lake.files[self.file_path] = self.client.appended

    async def download_file(self) -> "_AgingFile":
        self._open_transport()
        return self

    async def readall(self) -> bytes:
        self._open_transport()
        return self.client.lake.files[self.file_path]


@pytest.mark.asyncio
async def test_a_read_once_the_client_is_an_hour_old_leaves_the_upload_in_flight_to_land(mock_env_vars, monkeypatch):
    """The uploader replaces its client once the client is an hour old. A Logs page read at that moment, while an
    upload is still using the old client, gets its log, the upload still lands, and later reads reuse one client"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.delenv("AZURE_STORAGE_USE_TEAM_PREFIX", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_USE_KEY_PREFIX", raising=False)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    monkeypatch.setattr(litellm, "cold_storage_custom_logger", "azure_storage")
    lake: Final = _AgingDataLake()
    earlier: Final = _logged_request(payload_id="resp_earlier")
    lake.files["2026-12-01/earlier.json"] = json.dumps(earlier).encode()
    clock: Final = _MovableClock()
    uploading: Final = _logged_request()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": SimpleNamespace(DataLakeServiceClient=lake)}):
        logger: Final = AzureBlobStorageLogger(clock=clock)
        upload: Final = asyncio.create_task(_log_and_flush(logger, (_success_event(uploading),)))
        await asyncio.wait_for(lake.append_started.wait(), timeout=5)
        clock.now += _DEFAULT_TTL_FOR_HTTPX_CLIENTS + 1
        read: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key("2026-12-01/earlier.json")
        lake.append_released.set()
        await asyncio.wait_for(upload, timeout=5)
        read_again: Final = await logger.get_proxy_server_request_from_cold_storage_with_object_key(
            "2026-12-01/earlier.json"
        )

    assert read == read_again == earlier
    assert json.loads(lake.files["2026-12-01/time-12-00-00-000123_resp_YWJjZA.json"]) == uploading
    assert len(lake.clients) == 2, "reads reuse one client of their own rather than opening one per read"
    assert not any(client.closed for client in lake.clients), "a read closed a client still in use"


@pytest.mark.asyncio
async def test_a_retry_once_the_client_is_an_hour_old_leaves_the_flush_upload_in_flight_to_land(
    mock_env_vars, monkeypatch
):
    """Before there were retries the flush was the only regular user of the client it replaces every hour. The
    next upload that runs alone still replaces it"""
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _AgingDataLake()
    clock: Final = _MovableClock()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": SimpleNamespace(DataLakeServiceClient=lake)}):
        logger: Final = AzureBlobStorageLogger(clock=clock)
        logger._hold(_queued_log(*_chat_events("chatcmpl-held")[0]), tried=False)
        upload: Final = asyncio.create_task(_log_and_flush(logger, _chat_events("chatcmpl-flushed")))
        await asyncio.wait_for(lake.append_started.wait(), timeout=5)
        clock.now += _DEFAULT_TTL_FOR_HTTPX_CLIENTS + 1
        retry: Final = asyncio.create_task(logger.retry_held_logs())
        await asyncio.sleep(0.05)
        lake.append_released.set()
        _ = await asyncio.wait_for(asyncio.gather(upload, retry), timeout=5)
        clients_while_two_uploads_ran: Final = len(lake.clients)
        logger.log_queue.clear()
        await _log_and_flush(logger, _chat_events("chatcmpl-later"))

    assert _file_names(sorted(lake.files)) == ["chatcmpl-flushed.json", "chatcmpl-held.json", "chatcmpl-later.json"]
    assert logger._held == []
    assert (clients_while_two_uploads_ran, [client.closed for client in lake.clients]) == (1, [True, False])


@pytest.mark.asyncio
async def test_a_retry_that_starts_while_the_hour_old_client_is_closing_uploads_through_the_new_one(
    mock_env_vars, monkeypatch
):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _AgingDataLake()
    lake.append_released.set()
    clock: Final = _MovableClock()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": SimpleNamespace(DataLakeServiceClient=lake)}):
        logger: Final = AzureBlobStorageLogger(clock=clock)
        await _log_and_flush(logger, _chat_events("chatcmpl-first"))
        logger.log_queue.clear()
        logger._hold(_queued_log(*_chat_events("chatcmpl-held")[0]), tried=False)
        clock.now += _DEFAULT_TTL_FOR_HTTPX_CLIENTS + 1
        async with lake.close_held:
            upload: Final = asyncio.create_task(_log_and_flush(logger, _chat_events("chatcmpl-flushed")))
            await asyncio.wait_for(lake.close_started.wait(), timeout=5)
            await asyncio.wait_for(logger.retry_held_logs(), timeout=5)
        await asyncio.wait_for(upload, timeout=5)

    assert _file_names(sorted(lake.files)) == ["chatcmpl-first.json", "chatcmpl-flushed.json", "chatcmpl-held.json"]
    assert logger._held == []


@pytest.mark.asyncio
async def test_concurrent_cold_storage_reads_ask_the_identity_for_one_token(workload_identity_env_vars, monkeypatch):
    monkeypatch.setattr(azure_storage_module, "get_async_httpx_client", lambda **_: _DataLakeOverRest())
    first_asked: Final = threading.Event()
    identity_answers: Final = threading.Event()
    counting: Final = threading.Lock()
    asking: Final[list[int]] = []
    most_at_once: Final[list[int]] = []

    def identity_that_waits() -> str:
        with counting:
            asking.append(1)
            most_at_once.append(len(asking))
        first_asked.set()
        identity_answers.wait(timeout=30)
        with counting:
            asking.pop()
        return "chain-token"

    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: identity_that_waits)
    reads: Final = [
        asyncio.create_task(logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY))
        for _ in range(3)
    ]
    await asyncio.to_thread(first_asked.wait, 30)
    identity_answers.set()
    await asyncio.wait_for(asyncio.gather(*reads), timeout=10)

    assert (max(most_at_once), len(most_at_once)) == (1, 1)


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
@pytest.mark.asyncio
async def test_cold_storage_reads_waiting_on_a_sign_in_that_fails_share_that_one_attempt(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    first_asked: Final = threading.Event()
    refuse_now: Final = threading.Event()
    counting: Final = threading.Lock()
    attempts: Final[list[int]] = []

    def refusing_identity() -> str:
        with counting:
            attempts.append(1)
        first_asked.set()
        refuse_now.wait(timeout=30)
        raise RuntimeError("Entra ID refused the sign-in")

    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: refusing_identity)
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: refusing_identity)
    reads: Final = [
        asyncio.create_task(logger.get_proxy_server_request_from_cold_storage_with_object_key(_OBJECT_KEY))
        for _ in range(5)
    ]
    await asyncio.to_thread(first_asked.wait, 30)
    refuse_now.set()
    opens: Final = await asyncio.wait_for(asyncio.gather(*reads), timeout=10)

    assert (opens, len(attempts)) == ([None] * 5, 1)


@pytest.mark.parametrize("auth_env_vars", ["mock_env_vars", "workload_identity_env_vars"])
@pytest.mark.asyncio
async def test_sign_in_that_fails_after_every_read_gave_up_is_not_reported_as_an_unretrieved_task_error(
    auth_env_vars, request, monkeypatch
):
    request.getfixturevalue(auth_env_vars)
    _store_holding_the_log(monkeypatch)
    monkeypatch.setattr(azure_storage_module, "_COLD_STORAGE_SIGN_IN_WAIT_SECONDS", 0.1)
    refuse_now: Final = threading.Event()
    counting: Final = threading.Lock()
    attempts: Final[list[int]] = []

    def refusing_identity() -> str:
        with counting:
            attempts.append(1)
        refuse_now.wait(timeout=30)
        raise RuntimeError("Entra ID refused the sign-in")

    monkeypatch.setattr(azure_storage_module, "get_azure_ad_token_from_entra_id", lambda **_: refusing_identity)
    reported: Final[list[object]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: reported.append(context.get("message")))
    logger: Final = AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: refusing_identity)

    gave_up: Final = await _read_as_its_own_request(logger)
    refuse_now.set()
    after_the_failure: Final[list[object]] = []
    while len(attempts) < 2 and len(after_the_failure) < 500:
        await asyncio.sleep(0.01)
        after_the_failure.append(await _read_as_its_own_request(logger))
    gc.collect()

    assert (gave_up, set(after_the_failure), len(attempts), reported) == (None, {None}, 2, [])


class _StorageRefused(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("data_lake", ["entra", "account-key"], indirect=True)
async def test_failed_upload_is_freed_without_waiting_for_the_garbage_collector(data_lake, monkeypatch):
    """An error kept with its traceback holds the frames of its upload, and with them the log's bytes, until the
    garbage collector runs, which grows a worker by hundreds of MB when thousands of uploads fail"""
    logger: Final = _logger_holding_a_token()
    raised: Final[list[weakref.ref[_StorageRefused]]] = []

    def refusal() -> _StorageRefused:
        error: Final = _StorageRefused()
        raised.append(weakref.ref(error))
        return error

    async def refuse() -> None:
        raise refusal()

    data_lake.slow["chatcmpl-1.json"] = refuse
    monkeypatch.setattr(azure_storage_module.verbose_logger, "disabled", True)
    logger.log_queue.extend(_queued_log(kwargs, payload) for kwargs, payload in _chat_events("chatcmpl-1"))
    gc.disable()
    try:
        await logger.flush_queue()
        still_alive: Final = [error() for error in raised]
    finally:
        gc.enable()

    assert still_alive == [None]
