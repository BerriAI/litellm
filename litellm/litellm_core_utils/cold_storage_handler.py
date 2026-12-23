"""
This module is responsible for handling Getting/Setting the proxy server request from cold storage.

It allows fetching a dict of the proxy server request from s3 or GCS bucket.
"""

from typing import Final

import litellm
from litellm import _custom_logger_compatible_callbacks_literal
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import attribute_or_none


class ColdStorageHandler:
    """
    This class is responsible for handling Getting/Setting the proxy server request from cold storage.

    It allows fetching a dict of the proxy server request from s3 or GCS bucket.

    The cold storage logger can be injected for testing; when omitted it is
    resolved from the configured ``litellm.cold_storage_custom_logger``.
    """

    def __init__(self, cold_storage_logger: CustomLogger | None = None):
        self._injected_cold_storage_logger = cold_storage_logger

    async def get_proxy_server_request_from_cold_storage_with_object_key(
        self,
        object_key: str,
        organization_id: object = None,
    ) -> dict[str, object] | None:
        """
        Get the proxy server request from cold storage using the object key directly.

        Args:
            object_key: The S3/GCS object key to retrieve
            organization_id: The organization on the stored spend log, whose own S3 bucket is read first

        Returns:
            Optional[dict]: The proxy server request dict or None if not found
        """
        custom_logger: Final = self._injected_cold_storage_logger or self._resolve_cold_storage_logger()
        if custom_logger is None:
            return None

        org_logger: Final = await self._organization_s3_logger(custom_logger, organization_id)
        own_log: Final = (
            await org_logger.get_proxy_server_request_from_cold_storage_with_object_key(object_key=object_key)
            if org_logger is not None
            else None
        )
        if own_log is not None:
            return own_log
        return await custom_logger.get_proxy_server_request_from_cold_storage_with_object_key(
            object_key=object_key,
        )

    @staticmethod
    async def _organization_s3_logger(
        cold_storage_logger: CustomLogger, organization_id: object
    ) -> CustomLogger | None:
        """The ``s3_v2`` logger of the organization's current destination, or None when its logs are proxy-wide."""
        from litellm.integrations.s3_v2 import S3Logger

        if not organization_id or not isinstance(cold_storage_logger, S3Logger):
            return None
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,  # pyright: ignore[reportPrivateUsage]  # the one loggers cache
        )
        from litellm.proxy.auth.auth_checks import get_org_object_for_request
        from litellm.proxy.common_utils.callback_config_validation import org_s3_logging_entry, string_keyed
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache
        from litellm.types.integrations.s3_v2 import OrgS3LoggingEntry

        if prisma_client is None:
            return None
        org: Final = await get_org_object_for_request(
            str(organization_id), prisma_client, user_api_key_cache, None, None
        )
        entry: Final = org_s3_logging_entry(string_keyed(attribute_or_none(org, "metadata")).get("logging"))
        if not isinstance(entry, OrgS3LoggingEntry):
            return None
        return _init_custom_logger_compatible_class(
            "s3_v2",
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args=dict(entry.callback_vars.params()),
        )

    def _resolve_cold_storage_logger(self) -> CustomLogger | None:
        custom_logger_name: Final = self._select_custom_logger_for_cold_storage()
        if custom_logger_name is None:
            return None
        return litellm.logging_callback_manager.get_active_custom_logger_for_callback_name(custom_logger_name)

    def _select_custom_logger_for_cold_storage(
        self,
    ) -> _custom_logger_compatible_callbacks_literal | None:
        cold_storage_custom_logger: Final[_custom_logger_compatible_callbacks_literal | None] = (
            litellm.cold_storage_custom_logger
        )

        return cold_storage_custom_logger
