"""
Azure Blob Storage backend implementation for file storage.

This module implements the Azure Blob Storage backend for storing files
in Azure Data Lake Storage Gen2. It inherits from AzureBlobStorageLogger
to reuse all authentication and Azure Storage operations.
"""

import time
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import quote, urlparse

import httpx2 as httpx

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.integrations.azure_storage.azure_storage import AzureBlobStorageLogger
from litellm.litellm_core_utils.path_utils import safe_filename

from .storage_backend import BaseFileStorageBackend

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler


def _safe_basename(original_filename: str) -> str:
    try:
        return safe_filename(original_filename)
    except ValueError:
        return "file"


def _safe_extension(original_filename: str) -> str:
    """The extension off a basename, with no path separators or traversal sequences.

    original_filename.split(".")[-1] does not parse path structure, so a filename
    like "a.jsonl/../../etc/cron.d/x" would put "../../etc/cron.d/x" straight into
    the blob path built below. Path.suffix only ever looks at the last path
    component, so routing through safe_filename() first closes that off.
    """
    return Path(_safe_basename(original_filename)).suffix.lstrip(".")


def _path_inside_container(storage_url: str) -> str:
    """The file path from a blob URL of the form https://{account}.blob.{endpoint_suffix}/{container}/{path}."""
    parsed_url: Final = urlparse(storage_url)
    if ".blob." not in (parsed_url.hostname or ""):
        raise ValueError(f"Invalid Azure Blob Storage URL: {storage_url}")
    _, _, file_path = parsed_url.path.lstrip("/").partition("/")
    if not file_path:
        raise ValueError(f"Invalid Azure Blob Storage URL format: {storage_url}")
    return file_path


class AzureBlobStorageBackend(BaseFileStorageBackend, AzureBlobStorageLogger):
    """
    Azure Blob Storage backend implementation.

    Inherits from AzureBlobStorageLogger to reuse:
    - Authentication (account key and Azure AD)
    - Service client management
    - Token management
    - All Azure Storage helper methods

    Reads configuration from the same environment variables as AzureBlobStorageLogger.
    """

    def __init__(self, **kwargs):
        """
        Initialize Azure Blob Storage backend.

        Inherits all functionality from AzureBlobStorageLogger which handles:
        - Reading environment variables
        - Authentication (account key and Azure AD)
        - Service client management
        - Token management

        Environment variables (same as AzureBlobStorageLogger):
        - AZURE_STORAGE_ACCOUNT_NAME (required)
        - AZURE_STORAGE_FILE_SYSTEM (required)
        - AZURE_STORAGE_ACCOUNT_KEY (optional, if using account key auth)
        - AZURE_STORAGE_TENANT_ID (optional, if using Azure AD)
        - AZURE_STORAGE_CLIENT_ID (optional, if using Azure AD)
        - AZURE_STORAGE_CLIENT_SECRET (optional, if using Azure AD)
        - AZURE_STORAGE_ENDPOINT_SUFFIX (optional, defaults to core.windows.net; set to
          core.usgovcloudapi.net or another sovereign-cloud suffix as needed)

        Note: We skip periodic_flush since we're not using this as a logger.
        """
        # Initialize AzureBlobStorageLogger (handles all auth and config)
        AzureBlobStorageLogger.__init__(self, **kwargs)

        # Disable logging functionality - we're only using this for file storage
        # The periodic_flush task will be created but will do nothing since we override it

    async def periodic_flush(self):
        """
        Override to do nothing - we're not using this as a logger.
        This prevents the periodic flush task from doing any work.
        """
        # Do nothing - this class is used for file storage, not logging
        return

    async def async_log_success_event(self, *args: object, **kwargs: object):
        """
        Override to do nothing - we're not using this as a logger.
        """
        # Do nothing - this class is used for file storage, not logging

    async def async_log_failure_event(self, *args: object, **kwargs: object):
        """
        Override to do nothing - we're not using this as a logger.
        """
        # Do nothing - this class is used for file storage, not logging

    def _generate_file_name(self, original_filename: str, file_naming_strategy: str) -> str:
        """Generate file name based on naming strategy."""
        if file_naming_strategy == "original_filename":
            return quote(_safe_basename(original_filename), safe="")
        elif file_naming_strategy == "timestamp":
            # Use timestamp
            extension = _safe_extension(original_filename)
            timestamp: Final = int(time.time() * 1000)  # milliseconds
            return f"{timestamp}.{extension}" if extension else str(timestamp)
        else:  # default to "uuid"
            # Use UUID
            extension = _safe_extension(original_filename)
            file_uuid: Final = str(uuid.uuid4())
            return f"{file_uuid}.{extension}" if extension else file_uuid

    async def upload_file(
        self,
        file_content: bytes,
        filename: str,
        content_type: str,
        path_prefix: str | None = None,
        file_naming_strategy: str = "uuid",
    ) -> str:
        """
        Upload a file to Azure Blob Storage.

        Returns the blob URL in format: https://{account}.blob.{endpoint_suffix}/{container}/{path}
        """
        try:
            # Generate file name
            file_name: Final = self._generate_file_name(filename, file_naming_strategy)

            # Build full path
            if path_prefix:
                # Remove leading/trailing slashes and normalize
                prefix: Final = path_prefix.strip("/")
                full_path = f"{prefix}/{file_name}"
            else:
                full_path = file_name

            if self.azure_storage_account_key:
                # Use Azure SDK with account key (reuse logger's method)
                storage_url = await self._upload_file_with_account_key(
                    file_content=file_content,
                    full_path=full_path,
                )
            else:
                # Use REST API with Azure AD token (reuse logger's methods)
                storage_url = await self._upload_file_with_azure_ad(
                    file_content=file_content,
                    full_path=full_path,
                )

            verbose_logger.debug("Successfully uploaded file to Azure Blob Storage: %s", storage_url)
            return storage_url

        except Exception as e:
            verbose_logger.exception("Error uploading file to Azure Blob Storage: %s", e)
            raise

    async def _upload_file_with_account_key(self, file_content: bytes, full_path: str) -> str:
        """Upload file using Azure SDK with account key authentication."""
        # Reuse the logger's service client method
        service_client: Final = await self.get_service_client()
        file_system_client: Final = service_client.get_file_system_client(file_system=self.azure_storage_file_system)

        # Create filesystem (container) if it doesn't exist
        if not await file_system_client.exists():
            await file_system_client.create_file_system()
            verbose_logger.debug("Created filesystem: %s", self.azure_storage_file_system)

        # Extract directory and filename (similar to logger's pattern)
        path_parts: Final = full_path.split("/")
        if len(path_parts) > 1:
            directory_path: Final = "/".join(path_parts[:-1])
            file_name: Final = path_parts[-1]

            # Create directory if needed (like logger does)
            directory_client: Final = file_system_client.get_directory_client(directory_path)
            if not await directory_client.exists():
                await directory_client.create_directory()
                verbose_logger.debug("Created directory: %s", directory_path)

            # Get file client from directory (same pattern as logger)
            file_client = directory_client.get_file_client(file_name)
        else:
            # No directory, create file directly in root
            file_client = file_system_client.get_file_client(full_path)

        # Create, append, and flush (same pattern as logger's upload_to_azure_data_lake_with_azure_account_key)
        await file_client.create_file()
        await file_client.append_data(data=file_content, offset=0, length=len(file_content))
        await file_client.flush_data(position=len(file_content), offset=0)

        # Return blob URL (not DFS URL)
        blob_url = f"{self.azure_storage_blob_endpoint}/{self.azure_storage_file_system}/{full_path}"
        return blob_url

    async def _upload_file_with_azure_ad(self, file_content: bytes, full_path: str) -> str:
        """Upload file using REST API with Azure AD authentication."""
        # Reuse the logger's token management
        await self.set_valid_azure_ad_token()

        from litellm.llms.custom_httpx.http_handler import (
            get_async_httpx_client,
            httpxSpecialProvider,
        )

        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)

        # Use DFS endpoint for upload
        base_url = f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{full_path}"

        # Execute 3-step upload process: create, append, flush
        # Reuse the logger's helper methods
        await self._create_file(async_client, base_url)
        # Append data - logger's _append_data expects string, so we create our own for bytes
        await self._append_data_bytes(async_client, base_url, file_content)
        await self._flush_data(async_client, base_url, len(file_content))

        # Return blob URL (not DFS URL)
        blob_url = f"{self.azure_storage_blob_endpoint}/{self.azure_storage_file_system}/{full_path}"
        return blob_url

    async def _append_data_bytes(self, client: "AsyncHTTPHandler", base_url: str, file_content: bytes):
        """Append binary data to file using REST API."""
        from litellm.constants import AZURE_STORAGE_MSFT_VERSION

        headers: Final = {
            "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
            "Content-Type": "application/octet-stream",
            "Authorization": f"Bearer {self.azure_auth_token}",
        }
        response: Final = await client.patch(
            f"{base_url}?action=append&position=0",
            headers=headers,
            content=file_content,
        )
        response.raise_for_status()

    async def download_file(self, storage_url: str) -> bytes:
        """
        Download a file from Azure Blob Storage.

        Args:
            storage_url: Blob URL in format: https://{account}.blob.{endpoint_suffix}/{container}/{path}

        Returns:
            bytes: File content
        """
        try:
            file_path: Final = _path_inside_container(storage_url)

            if self.azure_storage_account_key:
                # Use Azure SDK (reuse logger's service client)
                return await self._download_file_with_account_key(file_path)
            else:
                # Use REST API (reuse logger's token management)
                return await self._download_file_with_azure_ad(file_path)

        except Exception as e:
            verbose_logger.exception("Error downloading file from Azure Blob Storage: %s", e)
            raise

    async def _download_file_with_account_key(self, file_path: str) -> bytes:
        """Download file using Azure SDK with account key."""
        # Reuse the logger's service client method
        service_client: Final = await self.get_service_client()
        file_system_client: Final = service_client.get_file_system_client(file_system=self.azure_storage_file_system)
        # Ensure filesystem exists (should already exist, but check for safety)
        if not await file_system_client.exists():
            raise ValueError(f"Filesystem {self.azure_storage_file_system} does not exist")
        file_client: Final = file_system_client.get_file_client(file_path)
        # Download file
        download_response: Final = await file_client.download_file()
        file_content: Final = await download_response.readall()
        return file_content

    async def _download_file_with_azure_ad(self, file_path: str) -> bytes:
        """Download file using REST API with Azure AD token."""
        # Reuse the logger's token management
        await self.set_valid_azure_ad_token()

        from litellm.constants import AZURE_STORAGE_MSFT_VERSION
        from litellm.llms.custom_httpx.http_handler import (
            get_async_httpx_client,
            httpxSpecialProvider,
        )

        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)

        # Use blob endpoint for download (simpler than DFS)
        blob_url = f"{self.azure_storage_blob_endpoint}/{self.azure_storage_file_system}/{file_path}"

        headers: Final = {
            "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
            "Authorization": f"Bearer {self.azure_auth_token}",
        }

        response: Final = await async_client.get(blob_url, headers=headers)
        response.raise_for_status()
        return response.content

    async def delete_file(self, storage_url: str) -> None:
        """Delete the file a blob URL from ``upload_file`` names. A file that is already gone is not an error."""
        file_path: Final = _path_inside_container(storage_url)
        if self.azure_storage_account_key:
            service_client: Final = await self.get_service_client()
            file_system_client: Final = service_client.get_file_system_client(
                file_system=self.azure_storage_file_system
            )
            from azure.core.exceptions import ResourceNotFoundError

            try:
                _ = await file_system_client.get_file_client(file_path).delete_file()
            except ResourceNotFoundError:
                pass
            return
        await self.set_valid_azure_ad_token()

        from litellm.constants import AZURE_STORAGE_MSFT_VERSION
        from litellm.llms.custom_httpx.http_handler import get_async_httpx_client, httpxSpecialProvider

        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        try:
            _ = await async_client.delete(
                f"{self.azure_storage_blob_endpoint}/{self.azure_storage_file_system}/{file_path}",
                headers={
                    "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                    "Authorization": f"Bearer {self.azure_auth_token}",
                },
            )
        except httpx.HTTPStatusError as error:
            if error.response.status_code != HTTPStatus.NOT_FOUND:
                raise
