"""
Unit tests for cold storage object key integration.

Tests for the changes to integrate cold storage handling across different components:
1. Add cold_storage_object_key field to StandardLoggingMetadata and SpendLogsMetadata
2. S3Logger generates object key when cold storage is enabled
3. Store object key in SpendLogsMetadata via spend_tracking_utils
4. Session handler uses object key from spend logs metadata
5. S3Logger supports retrieval using provided object key
"""

import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm

from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.s3_v2 import S3Logger
from litellm.litellm_core_utils import litellm_logging
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_OrganizationTable, SpendLogsMetadata
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.proxy.spend_tracking.cold_storage_handler import ColdStorageHandler
from litellm.proxy.spend_tracking.spend_tracking_utils import _get_spend_logs_metadata
from litellm.responses.litellm_completion_transformation.session_handler import (
    ResponsesSessionHandler,
)
from litellm.types.utils import StandardLoggingMetadata
from tests.unit.integrations.s3_v2_rust_support import scripted_bucket
from tests.unit.proxy.rust_auth_stores import install_rust_auth_stores


class TestColdStorageObjectKeyIntegration:
    """Test suite for cold storage object key integration."""

    def test_standard_logging_metadata_has_cold_storage_object_key_field(self):
        """
        Test: Add cold_storage_object_key field to StandardLoggingMetadata.

        This test verifies that the StandardLoggingMetadata TypedDict has the
        cold_storage_object_key field for storing S3/GCS object keys.
        """

        # Create a StandardLoggingMetadata instance with cold_storage_object_key
        metadata = StandardLoggingMetadata(
            user_api_key_hash="test_hash",
            cold_storage_object_key="test/path/to/object.json",
        )

        # Verify the field can be set and accessed
        assert metadata.get("cold_storage_object_key") == "test/path/to/object.json"

        assert "cold_storage_object_key" in StandardLoggingMetadata.__annotations__

    def test_spend_logs_metadata_has_cold_storage_object_key_field(self):
        """
        Test: Add cold_storage_object_key field to SpendLogsMetadata.

        This test verifies that the SpendLogsMetadata TypedDict has the
        cold_storage_object_key field for storing S3/GCS object keys.
        """
        # Create a SpendLogsMetadata instance with cold_storage_object_key
        metadata = SpendLogsMetadata(
            user_api_key="test_key",
            user_api_key_user_email=None,
            cold_storage_object_key="test/path/to/object.json",
        )

        # Verify the field can be set and accessed
        assert metadata.get("cold_storage_object_key") == "test/path/to/object.json"

        # Verify it's part of the SpendLogsMetadata annotations
        assert "cold_storage_object_key" in SpendLogsMetadata.__annotations__

    def test_spend_tracking_utils_stores_object_key_in_metadata(self):
        """
        Test: Store object key in SpendLogsMetadata via spend_tracking_utils.

        This test verifies that the _get_spend_logs_metadata function extracts
        the cold_storage_object_key from StandardLoggingPayload and stores it
        in SpendLogsMetadata.
        """
        # Create test data
        metadata = {"user_api_key": "test_key", "user_api_key_team_id": "test_team"}

        # Call the function
        result = _get_spend_logs_metadata(
            metadata=metadata, cold_storage_object_key="test/path/to/object.json"
        )

        # Verify the object key is stored in the result
        assert result.get("cold_storage_object_key") == "test/path/to/object.json"

    def test_session_handler_extracts_object_key_from_spend_log(self):
        """
        Test: Session handler extracts object key from spend logs metadata.

        This test verifies that the ResponsesSessionHandler can extract the
        cold_storage_object_key from spend log metadata.
        """
        # Create test spend log
        spend_log = {
            "request_id": "test_request_id",
            "metadata": json.dumps(
                {
                    "cold_storage_object_key": "test/path/to/object.json",
                    "user_api_key": "test_key",
                }
            ),
        }

        # Test the extraction method
        object_key = (
            ResponsesSessionHandler._get_cold_storage_object_key_from_spend_log(
                spend_log
            )
        )

        assert object_key == "test/path/to/object.json"

    def test_session_handler_handles_dict_metadata_in_spend_log(self):
        """
        Test: Session handler handles dict metadata in spend log.

        This test verifies that the method works when metadata is already a dict.
        """
        # Create test spend log with dict metadata
        spend_log = {
            "request_id": "test_request_id",
            "metadata": {
                "cold_storage_object_key": "test/path/to/object.json",
                "user_api_key": "test_key",
            },
        }

        # Test the extraction method
        object_key = (
            ResponsesSessionHandler._get_cold_storage_object_key_from_spend_log(
                spend_log
            )
        )

        assert object_key == "test/path/to/object.json"

    @pytest.mark.asyncio
    async def test_cold_storage_handler_supports_object_key_retrieval(self):
        """
        Test: ColdStorageHandler supports object key retrieval.

        This test verifies that the ColdStorageHandler has the new method
        for retrieving objects using object keys directly.
        """
        handler = ColdStorageHandler()

        # Mock the custom logger
        mock_logger = AsyncMock()
        mock_logger.get_proxy_server_request_from_cold_storage_with_object_key = (
            AsyncMock(return_value={"test": "data"})
        )

        with (
            patch.object(
                handler, "_select_custom_logger_for_cold_storage", return_value="s3_v2"
            ),
            patch(
                "litellm.logging_callback_manager.get_active_custom_logger_for_callback_name",
                return_value=mock_logger,
            ),
        ):

            result = await handler.get_proxy_server_request_from_cold_storage_with_object_key(
                object_key="test/path/to/object.json"
            )

            assert result == {"test": "data"}
            mock_logger.get_proxy_server_request_from_cold_storage_with_object_key.assert_called_once_with(
                object_key="test/path/to/object.json"
            )

    @pytest.mark.asyncio
    async def test_s3_logger_supports_object_key_retrieval(self, monkeypatch: pytest.MonkeyPatch):
        """
        Test: S3Logger supports retrieval using provided object key.

        This test verifies that the S3Logger can retrieve objects using
        the object key directly without generating it from request_id and start_time.
        """
        monkeypatch.setattr(litellm, "s3_callback_params", None)
        with scripted_bucket() as bucket:
            bucket.objects["/test-bucket/test/path/to/object.json"] = b'{"test": "data"}'
            s3_logger = S3Logger(
                s3_bucket_name="test-bucket",
                s3_region_name="us-east-1",
                s3_endpoint_url=bucket.url,
                s3_aws_access_key_id="test-key",
                s3_aws_secret_access_key="test-secret",
            )

            result = await s3_logger.get_proxy_server_request_from_cold_storage_with_object_key(
                object_key="test/path/to/object.json"
            )

            assert result == {"test": "data"}
            assert [(request.method, request.path) for request in bucket.received] == [
                ("GET", "/test-bucket/test/path/to/object.json")
            ]


class _AzureColdStorage(CustomLogger):
    async def get_proxy_server_request_from_cold_storage_with_object_key(self, object_key: str) -> dict[str, object]:
        return {"read_from": "azure", "object_key": object_key}


@pytest.mark.asyncio
@pytest.mark.parametrize("cold_storage", ["s3_v2", "azure_storage"])
async def test_a_cached_organizations_destination_is_used_for_s3_cold_storage_only(
    monkeypatch: pytest.MonkeyPatch, cold_storage: str
) -> None:
    entry: Final = {"callback_name": "s3_v2", "callback_vars": {"s3_bucket_name": "org-bucket"}}
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.org_with_budget("org-1"),
        value=LiteLLM_OrganizationTable(
            organization_id="org-1",
            budget_id="budget-1",
            models=[],
            created_by="admin",
            updated_by="admin",
            metadata={"logging": [entry]},
        ),
        model_type=LiteLLM_OrganizationTable,
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock(name="a database no test may read"))
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    with scripted_bucket() as bucket:
        monkeypatch.setattr(
            litellm,
            "s3_callback_params",
            {
                "s3_bucket_name": "proxy-bucket",
                "s3_region_name": "us-east-1",
                "s3_endpoint_url": bucket.url,
                "s3_aws_access_key_id": "test-key",
                "s3_aws_secret_access_key": "test-secret",
            },
        )
        bucket.objects["/org-bucket/logs/first.json"] = b'{"read_from": "org-bucket"}'
        handler: Final = ColdStorageHandler(
            cold_storage_logger=S3Logger() if cold_storage == "s3_v2" else _AzureColdStorage()
        )
        found: Final = await handler.get_proxy_server_request_from_cold_storage_with_object_key(
            object_key="logs/first.json", organization_id="org-1"
        )
        assert found == (
            {"read_from": "org-bucket"}
            if cold_storage == "s3_v2"
            else {"read_from": "azure", "object_key": "logs/first.json"}
        )
        assert len(bucket.received) == (1 if cold_storage == "s3_v2" else 0)


@pytest.mark.asyncio
async def test_a_log_of_a_deleted_organization_is_read_from_the_proxy_wide_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores: Final = install_rust_auth_stores(monkeypatch)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock(name="a connected database"))
    with scripted_bucket() as bucket:
        monkeypatch.setattr(
            litellm,
            "s3_callback_params",
            {
                "s3_bucket_name": "proxy-bucket",
                "s3_region_name": "us-east-1",
                "s3_endpoint_url": bucket.url,
                "s3_aws_access_key_id": "test-key",
                "s3_aws_secret_access_key": "test-secret",
            },
        )
        bucket.objects["/proxy-bucket/logs/first.json"] = b'{"read_from": "proxy-bucket"}'
        found: Final = await ColdStorageHandler(
            cold_storage_logger=S3Logger()
        ).get_proxy_server_request_from_cold_storage_with_object_key(
            object_key="logs/first.json", organization_id="org-deleted"
        )
    assert found == {"read_from": "proxy-bucket"}
    assert [organization_id for organization_id, _ in stores.organization.lookups] == ["org-deleted"]
