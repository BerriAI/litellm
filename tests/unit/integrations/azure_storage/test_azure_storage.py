import asyncio
import base64
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import time_machine

from litellm.constants import _DEFAULT_TTL_FOR_HTTPX_CLIENTS, INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.integrations.azure_storage import azure_storage as azure_storage_module
from litellm.integrations.azure_storage.azure_storage import (
    AzureBlobStorageLogger,
    _cached_credential_chain_token_provider,
    adls_safe_file_name,
)
from litellm.secret_managers.get_azure_ad_token_provider import single_flight_bearer_token_provider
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


if TYPE_CHECKING:
    from azure.core.credentials import AccessTokenInfo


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
async def test_client_secret_auth_still_uses_the_storage_scoped_service_principal(mock_env_vars):
    build_provider = MagicMock()
    with (
        patch(  # test-quality-ok: assert the storage scope passed to the shared token factory without making an external auth call
            "litellm.integrations.azure_storage.azure_storage.get_azure_ad_token_from_entra_id",
            return_value=lambda: "client-secret-token",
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


class _MissingFile(Exception):
    status_code: Final = 404


class _StorageUnavailable(Exception):
    status_code: Final = 503


class _FakeDataLake:
    """An account-key file system kept in memory: every upload and every download attempt is recorded by path."""

    def __init__(self, download_error: type[Exception] = _MissingFile) -> None:
        self.files: Final[dict[str, bytes]] = {}
        self.download_attempts: Final[list[str]] = []
        self.download_error: Final = download_error
        self.clients: Final[list[MagicMock]] = []

    def file_client_for(self, file_path: str) -> MagicMock:
        file_client: Final = MagicMock()
        file_client.create_file = AsyncMock()
        file_client.flush_data = AsyncMock()

        async def append_data(data: bytes, offset: int, length: int) -> None:
            self.files[file_path] = data

        async def download_file() -> MagicMock:
            self.download_attempts.append(file_path)
            if file_path not in self.files:
                raise self.download_error(file_path)
            return MagicMock(readall=AsyncMock(return_value=self.files[file_path]))

        file_client.append_data = append_data
        file_client.download_file = download_file
        return file_client

    def _new_client(self, **_account: str) -> MagicMock:
        file_system_client: Final = MagicMock()
        file_system_client.get_file_client = MagicMock(side_effect=self.file_client_for)
        closed: Final = asyncio.Event()

        async def close() -> None:
            closed.set()

        service_client: Final = MagicMock(close=AsyncMock(side_effect=close), closed=closed)
        service_client.get_file_system_client = MagicMock(return_value=file_system_client)
        self.clients.append(service_client)
        return service_client

    def aio_module(self) -> MagicMock:
        return MagicMock(DataLakeServiceClient=MagicMock(side_effect=self._new_client))


@pytest.fixture
def proxy_in_utc_minus_7(monkeypatch):
    monkeypatch.setenv("TZ", "Etc/GMT+7")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


_STARTED_AT: Final = datetime(2026, 9, 30, 3, 5, 9, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_id",
    ["chatcmpl-plain", "resp_YWJj/ZA==", "svc/req-1", "../other-day/req-1", "resp_abc_background_cost"],
)
async def test_account_key_reader_finds_the_file_the_writer_made_for_the_same_id(
    mock_env_vars, monkeypatch, proxy_in_utc_minus_7, request_id
):
    """The writer files a log under the proxy's local date, here the evening before the request's UTC date, and
    under an id made safe for the Data Lake. The reader has only the row's request id and UTC start time."""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    monkeypatch.setattr(azure_storage_module, "datetime", _FrozenDatetime)
    lake: Final = _FakeDataLake()
    payload: Final = {"id": request_id, "messages": [{"role": "user", "content": "hi"}], "response": {"ok": True}}

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        await logger.async_upload_payload_to_azure_blob_storage(payload)
        found = await logger.get_request_response_payload(request_id, _STARTED_AT, None)

    assert found == payload
    assert lake.download_attempts == [f"2026-09-29/{adls_safe_file_name(request_id)}"], "found on the first try"


@pytest.mark.asyncio
async def test_account_key_reader_tries_the_start_day_then_the_day_after_then_the_day_before(
    mock_env_vars, monkeypatch, proxy_in_utc_minus_7
):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()
    lake.files["2026-09-28/req-1.json"] = b'{"id": "req-1"}'

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        found = await logger.get_request_response_payload("req-1", _STARTED_AT, None)
        missing = await logger.get_request_response_payload("req-2", _STARTED_AT, None)

    assert found == {"id": "req-1"}
    assert missing is None
    assert lake.download_attempts == [
        "2026-09-29/req-1.json",
        "2026-09-30/req-1.json",
        "2026-09-28/req-1.json",
        "2026-09-29/req-2.json",
        "2026-09-30/req-2.json",
        "2026-09-28/req-2.json",
    ]


@pytest.mark.asyncio
async def test_account_key_reader_stops_at_the_first_storage_error(mock_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake(download_error=_StorageUnavailable)

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        found = await logger.get_request_response_payload("req-1", _STARTED_AT, None)

    assert found is None
    assert len(lake.download_attempts) == 1


@pytest.mark.asyncio
async def test_account_key_reader_without_a_start_time_reads_nothing(mock_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        found = await logger.get_request_response_payload("req-1", None, None)

    assert found is None
    assert lake.download_attempts == []


@pytest.mark.asyncio
async def test_reader_gives_up_when_storage_does_not_answer_in_time(mock_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    monkeypatch.setattr(azure_storage_module, "AZURE_STORAGE_LOG_READ_TIMEOUT_SECONDS", 0.05)
    never_answers: Final = asyncio.Event()
    lake: Final = _FakeDataLake()

    async def hang() -> None:
        lake.download_attempts.append("hung")
        await never_answers.wait()

    monkeypatch.setattr(lake, "file_client_for", lambda _file_path: MagicMock(download_file=hang))

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        found = await AzureBlobStorageLogger().get_request_response_payload("req-1", _STARTED_AT, None)

    assert (found, lake.download_attempts) == (None, ["hung"])


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [b"[1, 2]", b'"text"', b"not json"])
async def test_reader_returns_nothing_for_a_file_that_is_not_a_json_object(mock_env_vars, monkeypatch, stored):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()
    lake.files[f"{_STARTED_AT.astimezone().strftime('%Y-%m-%d')}/req-1.json"] = stored

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        assert await logger.get_request_response_payload("req-1", _STARTED_AT, None) is None


class _FakeEntraStore:
    """The REST calls the Entra ID path makes, kept by URL: PUT create, PATCH append and flush, GET download."""

    def __init__(self, get_status: int = 404) -> None:
        self.files: Final[dict[str, str]] = {}
        self.gets: Final[list[tuple[str, dict[str, str]]]] = []
        self.get_status: Final = get_status

    def client(self) -> AsyncMock:
        http_client: Final = AsyncMock()
        http_client.put.return_value = MagicMock()

        async def patch_file(url: str, headers: dict[str, str], data: str | None = None) -> MagicMock:
            if data is not None:
                self.files[url.split("?", 1)[0]] = data
            return MagicMock()

        async def get_file(url: str, headers: dict[str, str]) -> MagicMock:
            self.gets.append((url, headers))
            if url in self.files:
                return MagicMock(status_code=200, content=self.files[url].encode())
            response: Final = MagicMock(status_code=self.get_status)
            response.raise_for_status.side_effect = _StorageUnavailable(url)
            return response

        http_client.patch = patch_file
        http_client.get = get_file
        return http_client


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", ["chatcmpl-plain", "resp_YWJj/ZA==", "svc/req-1"])
async def test_entra_reader_finds_the_undated_file_the_writer_made_for_the_same_id(mock_env_vars, request_id):
    """With Entra ID the writer files a log at the root of the file system, so the reader needs no start time."""
    store: Final = _FakeEntraStore()
    payload: Final = {"id": request_id, "messages": [{"role": "user", "content": "hi"}]}
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client", return_value=store.client()
    ):
        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime.now() + timedelta(hours=1)
        await logger.async_upload_payload_to_azure_blob_storage(payload)
        found = await logger.get_request_response_payload(request_id, None, None)

    assert found == payload
    url, headers = store.gets[0]
    assert url == f"https://test-account.dfs.core.windows.net/test-container/{adls_safe_file_name(request_id)}"
    assert headers["Authorization"] == "Bearer sp-token" and headers["x-ms-version"]
    assert len(store.gets) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("lookalike_id", ["resp_YWJj/ZA===", "resp_YWJj_ZA", "resp_YWJj/ZA"])
async def test_entra_reader_never_returns_a_file_that_records_another_id(mock_env_vars, lookalike_id):
    """The file name drops `=` and maps `/` to `_` for a `resp_` id, so these ids all name the file of
    `resp_YWJj/ZA==`. Only the id the file records may read it."""
    store: Final = _FakeEntraStore()
    with (
        patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
            "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client", return_value=store.client()
        ),
        patch.object(azure_storage_module.verbose_logger, "warning") as warning,
    ):
        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime.now() + timedelta(hours=1)
        await logger.async_upload_payload_to_azure_blob_storage({"id": "resp_YWJj/ZA==", "messages": "another's"})
        found = await logger.get_request_response_payload(lookalike_id, None, None)

    assert adls_safe_file_name(lookalike_id) == adls_safe_file_name("resp_YWJj/ZA==")
    assert found is None
    assert "another's" not in str(warning.call_args_list) and warning.call_count == 1


@pytest.mark.asyncio
async def test_entra_reader_returns_the_file_of_a_background_cost_row(mock_env_vars):
    """A background response's cost row carries a suffix that the file's own id does not."""
    store: Final = _FakeEntraStore()
    payload: Final = {"id": "resp_YWJjZA", "messages": "settled in the background"}
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client", return_value=store.client()
    ):
        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime.now() + timedelta(hours=1)
        await logger.async_upload_payload_to_azure_blob_storage(
            payload, file_name=adls_safe_file_name("resp_YWJjZA_background_cost")
        )
        found = await logger.get_request_response_payload("resp_YWJjZA_background_cost", None, None)

    assert found == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["#", "?"])
async def test_entra_reader_never_reads_the_file_of_the_id_in_front_of_a_url_separator(mock_env_vars, separator):
    """An id like `other-id.json#x` must not open `other-id.json`, which is another request's file."""
    store: Final = _FakeEntraStore()
    with patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
        "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client", return_value=store.client()
    ):
        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime.now() + timedelta(hours=1)
        await logger.async_upload_payload_to_azure_blob_storage({"id": "other-id", "messages": "another tenant's"})
        found = await logger.get_request_response_payload(f"other-id.json{separator}suffix", None, None)

    assert found is None
    requested: Final = httpx.URL(store.gets[0][0])
    assert requested.path == f"/test-container/other-id.json{separator}suffix.json"
    assert requested.query == b"" and requested.fragment == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(("get_status", "warnings"), [(404, 0), (403, 1), (503, 1)])
async def test_entra_reader_returns_nothing_when_the_file_cannot_be_read(mock_env_vars, get_status, warnings):
    """A row with no file is an ordinary answer. Only a refused or failed read is worth a warning."""
    store: Final = _FakeEntraStore(get_status=get_status)
    with (
        patch(  # test-quality-ok: REST client is created inside the method; assert emitted requests
            "litellm.integrations.azure_storage.azure_storage.get_async_httpx_client", return_value=store.client()
        ),
        patch.object(azure_storage_module.verbose_logger, "warning") as warning,
    ):
        logger = AzureBlobStorageLogger()
        logger.azure_auth_token = "sp-token"
        logger.token_expiry = datetime.now() + timedelta(hours=1)
        assert await logger.get_request_response_payload("req-1", _STARTED_AT, None) is None
    assert len(store.gets) == 1
    assert warning.call_count == warnings


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [b'{"messages": "prompt-text-kept-out-of-logs"', b'"prompt-text-kept-out-of-logs"'])
async def test_reader_warning_for_an_unreadable_file_never_quotes_the_file(mock_env_vars, monkeypatch, stored):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()
    lake.files[f"{_STARTED_AT.astimezone().strftime('%Y-%m-%d')}/req-1.json"] = stored

    with (
        patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}),
        patch.object(azure_storage_module.verbose_logger, "warning") as warning,
    ):
        logger = AzureBlobStorageLogger()
        assert await logger.get_request_response_payload("req-1", _STARTED_AT, None) is None

    logged: Final = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert len(logged) == 1 and "req-1" in logged[0]
    assert "prompt-text-kept-out-of-logs" not in logged[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
async def test_account_key_reader_uses_and_closes_its_own_client_and_leaves_the_uploaders_open(
    mock_env_vars, monkeypatch, stored
):
    """The uploader closes and replaces its Data Lake client once it is old. A read that shared that client could
    have it closed mid-download, or close it under an upload, so each read opens one client and closes it."""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()

    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": lake.aio_module()}):
        logger = AzureBlobStorageLogger()
        await logger.async_upload_payload_to_azure_blob_storage({"id": "req-1"})
        found = await logger.get_request_response_payload(
            "req-1" if stored else "req-missing", datetime.now(timezone.utc), None
        )

        uploader_client, reader_client = lake.clients
        await asyncio.wait_for(reader_client.closed.wait(), timeout=5)

    assert found == ({"id": "req-1"} if stored else None)
    uploader_client.close.assert_not_awaited()
    reader_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_service_principal_token_request_does_not_hold_the_event_loop(mock_env_vars, monkeypatch):
    """Opening a log can be the call that finds the token expired, so a slow token endpoint must not stall every
    other request the proxy is serving."""
    token_requested: Final = threading.Event()
    release: Final = threading.Event()

    def slow_token_request(**_credentials: str | None) -> str:
        token_requested.set()
        assert release.wait(timeout=5), "the event loop never ran while the token was being requested"
        return "fresh-token"

    logger = AzureBlobStorageLogger()
    monkeypatch.setattr(logger, "get_azure_ad_token_from_azure_storage", slow_token_request)
    refresh: Final = asyncio.create_task(logger.set_valid_azure_ad_token())
    await asyncio.to_thread(token_requested.wait, 5)
    release.set()
    await refresh

    assert logger.azure_auth_token == "fresh-token"


@pytest.mark.asyncio
async def test_account_key_reader_returns_the_log_without_waiting_for_its_client_to_close(mock_env_vars, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "dGVzdC1rZXk=")
    lake: Final = _FakeDataLake()
    today: Final = _STARTED_AT
    lake.files[f"{today.astimezone().strftime('%Y-%m-%d')}/req-1.json"] = b'{"id": "req-1"}'
    aio_module: Final = lake.aio_module()
    make_client: Final = aio_module.DataLakeServiceClient.side_effect

    close_started: Final = asyncio.Event()
    let_close_finish: Final = asyncio.Event()

    async def slow_failing_close() -> None:
        close_started.set()
        await let_close_finish.wait()
        raise RuntimeError("session already closed")

    def client_that_fails_to_close(**account: str) -> MagicMock:
        client: Final = make_client(**account)
        client.close = AsyncMock(side_effect=slow_failing_close)
        return client

    aio_module.DataLakeServiceClient.side_effect = client_that_fails_to_close
    with patch.dict(sys.modules, {"azure.storage.filedatalake.aio": aio_module}):
        found = await AzureBlobStorageLogger().get_request_response_payload("req-1", today, None)
        await asyncio.wait_for(close_started.wait(), timeout=5)
        let_close_finish.set()

    assert found == {"id": "req-1"}, "the read returns before the close finishes, whatever the close does"


async def _threads_held_while_tokens_are_requested(logger: AzureBlobStorageLogger, release: threading.Event) -> None:
    """Runs 8 token requests on a 3 thread default executor, then proves a thread is still free for other work"""
    loop: Final = asyncio.get_running_loop()
    executor: Final = ThreadPoolExecutor(max_workers=3)
    loop.set_default_executor(executor)
    try:
        waiting: Final = [asyncio.create_task(logger.set_valid_azure_ad_token()) for _ in range(8)]
        gave_up: Final = asyncio.create_task(asyncio.wait_for(logger.set_valid_azure_ad_token(), timeout=0.05))
        with pytest.raises(asyncio.TimeoutError):
            await gave_up
        assert (
            await asyncio.wait_for(asyncio.to_thread(lambda: "unrelated work ran"), timeout=2) == "unrelated work ran"
        )
        release.set()
        await asyncio.gather(*waiting)
    finally:
        release.set()
        executor.shutdown(wait=True)


_TOKEN_CLOCK: Final = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
_TOKEN_CLOCK_EPOCH: Final = int(_TOKEN_CLOCK.timestamp())


class _SlowChainCredential:
    """Hands out a token that azure-core wants refreshed and is still valid, then holds every later request"""

    def __init__(self, first_token_lifetime_seconds: int | None) -> None:
        self.first_token_lifetime_seconds: Final = first_token_lifetime_seconds
        self.tokens_requested = 0
        self.slow_request_started: Final = threading.Event()
        self.release: Final = threading.Event()

    def get_token_info(self, *scopes: str, options: object = None) -> "AccessTokenInfo":
        from azure.core.credentials import AccessTokenInfo

        self.tokens_requested += 1
        if self.tokens_requested == 1 and self.first_token_lifetime_seconds is not None:
            return AccessTokenInfo("held-token", _TOKEN_CLOCK_EPOCH + self.first_token_lifetime_seconds)
        self.slow_request_started.set()
        self.release.wait(timeout=30)
        return AccessTokenInfo("chain-token", _TOKEN_CLOCK_EPOCH + 3600)


def _logger_on_the_real_chain_provider(credential: _SlowChainCredential) -> AzureBlobStorageLogger:
    provider: Final = single_flight_bearer_token_provider(credential, "https://storage.azure.com/.default")
    return AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: provider)


@pytest.mark.asyncio
@time_machine.travel(_TOKEN_CLOCK, tick=True)
async def test_waiting_chain_token_readers_hold_two_worker_threads_at_most(workload_identity_env_vars):
    credential: Final = _SlowChainCredential(first_token_lifetime_seconds=None)
    logger: Final = _logger_on_the_real_chain_provider(credential)

    await _threads_held_while_tokens_are_requested(logger, credential.release)

    assert credential.tokens_requested == 1
    assert logger.azure_auth_token == "chain-token"


@pytest.mark.asyncio
@time_machine.travel(_TOKEN_CLOCK, tick=True)
async def test_storage_callers_keep_the_held_token_while_one_of_them_refreshes(workload_identity_env_vars):
    credential: Final = _SlowChainCredential(first_token_lifetime_seconds=120)
    logger: Final = _logger_on_the_real_chain_provider(credential)
    await logger.set_valid_azure_ad_token()
    assert logger.azure_auth_token == "held-token"

    refresher: Final = asyncio.create_task(logger.set_valid_azure_ad_token())
    assert await asyncio.to_thread(credential.slow_request_started.wait, 5)
    others: Final = [asyncio.create_task(logger.set_valid_azure_ad_token()) for _ in range(5)]
    try:
        _, still_waiting = await asyncio.wait(others, timeout=2)
        assert logger.azure_auth_token == "held-token"
    finally:
        credential.release.set()
    await asyncio.gather(refresher, *others)

    assert len(still_waiting) == 0, "callers that arrive during a refresh get the valid token the provider holds"
    assert logger.azure_auth_token == "chain-token"


class _ChainCredentialThatRecovers:
    """Fails its first two token requests once released, and answers every request after them"""

    def __init__(self) -> None:
        self.tokens_requested = 0
        self.first_request_started: Final = threading.Event()
        self.release: Final = threading.Event()

    def get_token_info(self, *scopes: str, options: object = None) -> "AccessTokenInfo":
        from azure.core.credentials import AccessTokenInfo

        self.tokens_requested += 1
        asked: Final = self.tokens_requested
        self.first_request_started.set()
        self.release.wait(timeout=30)
        if asked <= 2:
            raise RuntimeError(f"identity failed request {asked}")
        return AccessTokenInfo("chain-token", _TOKEN_CLOCK_EPOCH + 3600)


@pytest.mark.asyncio
@time_machine.travel(_TOKEN_CLOCK, tick=True)
async def test_chain_callers_past_the_thread_limit_ask_again_after_the_request_they_waited_for_fails(
    workload_identity_env_vars,
):
    """With no token held, the callers past the two threads wait for a request made before the identity
    recovered. Each of them still gets a token from a request of its own, as when every caller had a thread."""
    credential: Final = _ChainCredentialThatRecovers()
    provider: Final = single_flight_bearer_token_provider(credential, "https://storage.azure.com/.default")
    loggers: Final = [AzureBlobStorageLogger(build_credential_chain_token_provider=lambda: provider) for _ in range(6)]

    callers: Final = [asyncio.create_task(logger.set_valid_azure_ad_token()) for logger in loggers]
    assert await asyncio.to_thread(credential.first_request_started.wait, 5)
    credential.release.set()
    outcomes: Final = await asyncio.gather(*callers, return_exceptions=True)

    assert [str(outcome) for outcome in outcomes if outcome is not None] == [
        "identity failed request 1",
        "identity failed request 2",
    ]
    assert [logger.azure_auth_token for logger in loggers] == [None, None, *["chain-token"] * 4]
    assert credential.tokens_requested == 3


@pytest.mark.asyncio
@time_machine.travel(_TOKEN_CLOCK, tick=True)
async def test_waiting_service_principal_token_requests_share_one_worker_thread(mock_env_vars, monkeypatch):
    from azure.core.credentials import AccessToken

    release: Final = threading.Event()
    calls: Final[list[tuple[str, ...]]] = []

    class SlowClientSecretCredential:
        def __init__(self, *service_principal: str) -> None:
            pass

        def get_token(self, *scopes: str, **_options: object) -> AccessToken:
            calls.append(scopes)
            release.wait(timeout=30)
            return AccessToken("service-principal-token", _TOKEN_CLOCK_EPOCH + 3600)

    monkeypatch.setenv("AZURE_STORAGE_TENANT_ID", "tenant-with-a-slow-token-endpoint")
    with patch("azure.identity.ClientSecretCredential", SlowClientSecretCredential):
        logger: Final = AzureBlobStorageLogger()
        await _threads_held_while_tokens_are_requested(logger, release)

    assert calls == [("https://storage.azure.com/.default",)]
    assert logger.azure_auth_token == "service-principal-token"


@pytest.mark.asyncio
@time_machine.travel(_TOKEN_CLOCK, tick=True)
async def test_failed_service_principal_token_request_fails_every_waiter_and_the_next_caller_asks_again(
    mock_env_vars, monkeypatch
):
    from azure.core.credentials import AccessToken

    answers: Final = iter(
        [RuntimeError("no identity"), AccessToken("service-principal-token", _TOKEN_CLOCK_EPOCH + 3600)]
    )

    class FailsOnceClientSecretCredential:
        def __init__(self, *service_principal: str) -> None:
            pass

        def get_token(self, *scopes: str, **_options: object) -> AccessToken:
            answer: Final = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setenv("AZURE_STORAGE_TENANT_ID", "tenant-whose-first-token-request-fails")
    with patch("azure.identity.ClientSecretCredential", FailsOnceClientSecretCredential):
        logger: Final = AzureBlobStorageLogger()
        failed: Final = await asyncio.gather(
            *(logger.set_valid_azure_ad_token() for _ in range(3)), return_exceptions=True
        )
        await logger.set_valid_azure_ad_token()

    assert [str(error) for error in failed] == ["no identity"] * 3
    assert logger.azure_auth_token == "service-principal-token"
