"""SQS Logging Integration

This logger sends ``StandardLoggingPayload`` entries to an AWS SQS queue.

"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import re
import traceback
from collections.abc import AsyncIterator
from itertools import pairwise
from typing import ClassVar, Final

import httpx2 as httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import print_verbose, verbose_logger
from litellm.constants import (
    DEFAULT_SQS_BATCH_SIZE,
    DEFAULT_SQS_FLUSH_INTERVAL_SECONDS,
    SQS_API_VERSION,
    SQS_SEND_MESSAGE_ACTION,
    SQS_SEND_TIMEOUT_SECONDS,
)
from litellm.integrations.batch_utils import is_retryable_status
from litellm.integrations.custom_logger_v2.derivations import mapping
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing
from litellm.llms.bedrock.web_identity_session_policy import SQS_LOGGING_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.utils import StandardLoggingPayload

from .custom_batch_logger import CustomBatchLogger

_DECODED_JSON: Final = TypeAdapter(object)
_BASE64_INLINE_PATTERN: Final = re.compile(
    r"data:(?:application|image|audio|video)/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+",
    re.MULTILINE,
)


class _SQSLoggingKwargs(TypedDict, total=False, extra_items=object):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


def _messages_detached(payload: StandardLoggingPayload) -> StandardLoggingPayload:
    detached: Final = copy.copy(payload)
    messages: Final = as_object_list(payload.get("messages"))
    if messages is not None:
        detached["messages"] = [_shallow_copy(message) for message in messages]
    return detached


def _shallow_copy(message: object) -> object:
    entries: Final = mapping(message)
    return copy.copy(entries) if entries is not None and isinstance(message, dict) else message


def _is_retryable(error: BaseException) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return is_retryable_status(error.response.status_code) or "Throttl" in error.response.text
    return not isinstance(error, ValueError)


class SQSSendError(Exception):
    """Makes ``CustomBatchLogger.flush_queue`` keep the queue, which then holds only the events to send again."""


class SQSLogger(CustomBatchLogger, BaseAWSLLM):
    """Batching logger that writes logs to an AWS SQS queue, optionally encrypting the payload."""

    preserve_events_added_during_flush = True
    _sqs_took_none_of_last_batch = False
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = SQS_LOGGING_SESSION_POLICY

    def __init__(
        self,
        # --- Standard SQS params ---
        sqs_queue_url: str | None = None,
        sqs_region_name: str | None = None,
        sqs_api_version: str | None = None,
        sqs_use_ssl: bool = True,
        sqs_verify: bool | None = None,
        sqs_endpoint_url: str | None = None,
        sqs_aws_access_key_id: str | None = None,
        sqs_aws_secret_access_key: str | None = None,
        sqs_aws_session_token: str | None = None,
        sqs_aws_session_name: str | None = None,
        sqs_aws_profile_name: str | None = None,
        sqs_aws_role_name: str | None = None,
        sqs_aws_web_identity_token: str | None = None,
        sqs_aws_sts_endpoint: str | None = None,
        sqs_flush_interval: int | None = DEFAULT_SQS_FLUSH_INTERVAL_SECONDS,
        sqs_batch_size: int | None = DEFAULT_SQS_BATCH_SIZE,
        sqs_config: object = None,
        sqs_strip_base64_files: bool = False,
        # --- 🔐 Application-level encryption params ---
        sqs_aws_use_application_level_encryption: bool = False,
        sqs_app_encryption_key_b64: str | None = None,
        sqs_app_encryption_aad: str | None = None,
        **kwargs: object,
    ) -> None:
        try:
            verbose_logger.debug("in init sqs logger - sqs_callback_params %s", litellm.aws_sqs_callback_params)

            self.async_httpx_client = get_async_httpx_client(
                llm_provider=httpxSpecialProvider.LoggingCallback,
            )

            self._init_sqs_params(
                sqs_queue_url=sqs_queue_url,
                sqs_region_name=sqs_region_name,
                sqs_api_version=sqs_api_version,
                sqs_use_ssl=sqs_use_ssl,
                sqs_verify=sqs_verify,
                sqs_endpoint_url=sqs_endpoint_url,
                sqs_aws_access_key_id=sqs_aws_access_key_id,
                sqs_aws_secret_access_key=sqs_aws_secret_access_key,
                sqs_aws_session_token=sqs_aws_session_token,
                sqs_aws_session_name=sqs_aws_session_name,
                sqs_aws_profile_name=sqs_aws_profile_name,
                sqs_aws_role_name=sqs_aws_role_name,
                sqs_aws_web_identity_token=sqs_aws_web_identity_token,
                sqs_aws_sts_endpoint=sqs_aws_sts_endpoint,
                sqs_strip_base64_files=sqs_strip_base64_files,
                sqs_aws_use_application_level_encryption=sqs_aws_use_application_level_encryption,
                sqs_app_encryption_key_b64=sqs_app_encryption_key_b64,
                sqs_app_encryption_aad=sqs_app_encryption_aad,
                sqs_config=sqs_config,
                **kwargs,
            )

            asyncio.create_task(self.periodic_flush())
            self.flush_lock = asyncio.Lock()

            verbose_logger.debug("sqs flush interval: %s, sqs batch size: %s", sqs_flush_interval, sqs_batch_size)

            CustomBatchLogger.__init__(
                self,
                flush_lock=self.flush_lock,
                flush_interval=sqs_flush_interval,
                batch_size=sqs_batch_size,
            )

            self.log_queue: list[StandardLoggingPayload] = []
            BaseAWSLLM.__init__(self)

        except Exception as e:
            print_verbose(f"Got exception on init sqs client {e}")
            raise e

    def _init_sqs_params(
        self,
        sqs_queue_url: str | None = None,
        sqs_region_name: str | None = None,
        sqs_api_version: str | None = None,
        sqs_use_ssl: bool = True,
        sqs_verify: bool | None = None,
        sqs_endpoint_url: str | None = None,
        sqs_aws_access_key_id: str | None = None,
        sqs_aws_secret_access_key: str | None = None,
        sqs_aws_session_token: str | None = None,
        sqs_aws_session_name: str | None = None,
        sqs_aws_profile_name: str | None = None,
        sqs_aws_role_name: str | None = None,
        sqs_aws_web_identity_token: str | None = None,
        sqs_aws_sts_endpoint: str | None = None,
        sqs_strip_base64_files: bool = False,
        sqs_aws_use_application_level_encryption: bool = False,
        sqs_app_encryption_key_b64: str | None = None,
        sqs_app_encryption_aad: str | None = None,
        sqs_config: object = None,
    ) -> None:
        litellm.aws_sqs_callback_params = litellm.aws_sqs_callback_params or {}

        # read in .env variables - example os.environ/AWS_BUCKET_NAME
        for key, value in litellm.aws_sqs_callback_params.items():
            if isinstance(value, str) and value.startswith("os.environ/"):
                litellm.aws_sqs_callback_params[key] = litellm.get_secret(value)

        self.sqs_queue_url = litellm.aws_sqs_callback_params.get("sqs_queue_url") or sqs_queue_url
        self.sqs_region_name = litellm.aws_sqs_callback_params.get("sqs_region_name") or sqs_region_name
        self.sqs_api_version = litellm.aws_sqs_callback_params.get("sqs_api_version") or sqs_api_version
        self.sqs_use_ssl = litellm.aws_sqs_callback_params.get("sqs_use_ssl", True) or sqs_use_ssl
        self.sqs_verify = litellm.aws_sqs_callback_params.get("sqs_verify") or sqs_verify
        self.sqs_endpoint_url = litellm.aws_sqs_callback_params.get("sqs_endpoint_url") or sqs_endpoint_url
        self.sqs_aws_access_key_id = (
            litellm.aws_sqs_callback_params.get("sqs_aws_access_key_id") or sqs_aws_access_key_id
        )

        self.sqs_aws_secret_access_key = (
            litellm.aws_sqs_callback_params.get("sqs_aws_secret_access_key") or sqs_aws_secret_access_key
        )

        self.sqs_aws_session_token = (
            litellm.aws_sqs_callback_params.get("sqs_aws_session_token") or sqs_aws_session_token
        )

        self.sqs_aws_session_name = litellm.aws_sqs_callback_params.get("sqs_aws_session_name") or sqs_aws_session_name

        self.sqs_aws_profile_name = litellm.aws_sqs_callback_params.get("sqs_aws_profile_name") or sqs_aws_profile_name

        self.sqs_aws_role_name = litellm.aws_sqs_callback_params.get("sqs_aws_role_name") or sqs_aws_role_name

        self.sqs_aws_web_identity_token = (
            litellm.aws_sqs_callback_params.get("sqs_aws_web_identity_token") or sqs_aws_web_identity_token
        )

        self.sqs_aws_sts_endpoint = litellm.aws_sqs_callback_params.get("sqs_aws_sts_endpoint") or sqs_aws_sts_endpoint
        self.sqs_strip_base64_files = (
            litellm.aws_sqs_callback_params.get("sqs_strip_base64_files", False) or sqs_strip_base64_files
        )

        self.sqs_aws_use_application_level_encryption = (
            litellm.aws_sqs_callback_params.get("sqs_aws_use_application_level_encryption", False)
            or sqs_aws_use_application_level_encryption
        )
        self.sqs_app_encryption_key_b64 = (
            litellm.aws_sqs_callback_params.get("sqs_app_encryption_key_b64") or sqs_app_encryption_key_b64
        )
        self.sqs_app_encryption_aad = (
            litellm.aws_sqs_callback_params.get("sqs_app_encryption_aad") or sqs_app_encryption_aad
        )
        self.app_crypto: AppCrypto | None = None
        if self.sqs_aws_use_application_level_encryption:
            from litellm.litellm_core_utils.app_crypto import AppCrypto

            if not self.sqs_app_encryption_key_b64:
                raise ValueError("sqs_app_encryption_key_b64 is required when encryption is enabled.")
            key = base64.b64decode(self.sqs_app_encryption_key_b64)
            self.app_crypto = AppCrypto(key)
            verbose_logger.debug("SQSLogger: Application-level encryption enabled.")
        self.sqs_config = litellm.aws_sqs_callback_params.get("sqs_config") or sqs_config

    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        try:
            verbose_logger.debug("SQS Logging - Enters logging function for model %s", kwargs)
            standard_logging_payload = kwargs.get("standard_logging_object")
            if self.sqs_strip_base64_files:
                standard_logging_payload = await self._strip_base64_from_messages(
                    _messages_detached(standard_logging_payload)
                )
            if standard_logging_payload is None:
                raise ValueError("standard_logging_payload is None")

            self.log_queue.append(standard_logging_payload)
            verbose_logger.debug(
                "sqs logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
        except Exception as e:
            verbose_logger.exception("sqs Layer Error - %s", e)

    async def async_log_failure_event(
        self, kwargs: _SQSLoggingKwargs, response_obj: object, start_time: object, end_time: object
    ) -> None:
        try:
            standard_logging_payload = kwargs.get("standard_logging_object")
            if standard_logging_payload is None:
                raise ValueError("standard_logging_payload is None")
            if self.sqs_strip_base64_files:
                standard_logging_payload = await self._strip_base64_from_messages(
                    _messages_detached(standard_logging_payload)
                )

            self.log_queue.append(standard_logging_payload)
            verbose_logger.debug(
                "sqs logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )

        except Exception as e:
            verbose_logger.exception("Datadog Layer Error - %s\n%s", e, traceback.format_exc())

    async def async_send_batch(self) -> None:
        verbose_logger.debug("sqs logger - sending batch of %s", len(self.log_queue))
        if not self.log_queue:
            return

        batch: Final = tuple(self.log_queue)
        undelivered: Final = [payload async for payload in self._send_and_yield_undelivered(batch)]
        if undelivered:
            self.log_queue[: len(batch)] = undelivered
            raise SQSSendError(f"{len(undelivered)} of {len(batch)} events were not delivered to SQS")

    async def _send_and_yield_undelivered(
        self, batch: tuple[StandardLoggingPayload, ...]
    ) -> AsyncIterator[StandardLoggingPayload]:
        probe: Final = 1 if self._sqs_took_none_of_last_batch else 0
        edges: Final = [*range(0, probe), *range(probe, len(batch), self.batch_size), len(batch)]
        for start, end in pairwise(edges):
            group = batch[start:end]
            outcomes = await asyncio.gather(*map(self._send_message_or_raise, group), return_exceptions=True)
            failures = [(payload, error) for payload, error in zip(group, outcomes, strict=True) if error]
            for _, error in failures:
                verbose_logger.error("Error sending to SQS: %s", error, exc_info=error)
            to_send_again = [payload for payload, error in failures if _is_retryable(error)]
            for payload in to_send_again:
                yield payload
            self._sqs_took_none_of_last_batch = len(to_send_again) == len(group)
            if self._sqs_took_none_of_last_batch:
                for payload in batch[end:]:
                    yield payload
                return

    async def _send_message_or_raise(self, payload: StandardLoggingPayload) -> None:
        from urllib.parse import quote

        import requests
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        from litellm.litellm_core_utils.asyncify import asyncify

        asyncified_get_credentials: Final = asyncify(self.get_credentials)
        credentials: Final = await asyncified_get_credentials(
            aws_access_key_id=self.sqs_aws_access_key_id,
            aws_secret_access_key=self.sqs_aws_secret_access_key,
            aws_session_token=self.sqs_aws_session_token,
            aws_region_name=self.sqs_region_name,
            aws_session_name=self.sqs_aws_session_name,
            aws_profile_name=self.sqs_aws_profile_name,
            aws_role_name=self.sqs_aws_role_name,
            aws_web_identity_token=self.sqs_aws_web_identity_token,
            aws_sts_endpoint=self.sqs_aws_sts_endpoint,
        )

        if self.sqs_queue_url is None:
            raise ValueError("sqs_queue_url not set")

        json_data: Final = _DECODED_JSON.validate_python(json.loads(safe_dumps(payload)))
        if self.app_crypto:
            aad_bytes: Final = self.sqs_app_encryption_aad.encode("utf-8") if self.sqs_app_encryption_aad else None
            encrypted: Final = self.app_crypto.encrypt_json(json_data, aad=aad_bytes)
            json_string = json.dumps({"__encrypted__": True, "payload": encrypted})
        else:
            json_string = safe_dumps(payload)

        body: Final = f"Action={SQS_SEND_MESSAGE_ACTION}&Version={SQS_API_VERSION}&MessageBody=" + quote(
            json_string, safe=""
        )

        headers: Final = {
            "Content-Type": "application/x-www-form-urlencoded",
        }

        req: Final = requests.Request("POST", self.sqs_queue_url, data=body, headers=headers)
        prepped: Final = req.prepare()

        aws_request: Final = AWSRequest(
            method=prepped.method,
            url=prepped.url,
            data=prepped.body,
            headers=prepped.headers,
        )
        await run_aws_signing(SigV4Auth(credentials, "sqs", self.sqs_region_name).add_auth, aws_request)

        signed_headers: Final = dict(aws_request.headers.items())

        response: Final = await asyncio.wait_for(
            self.async_httpx_client.post(self.sqs_queue_url, data=body, headers=signed_headers),
            SQS_SEND_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

    async def async_health_check(self) -> IntegrationHealthCheckStatus:
        """
        Health check for SQS by sending a small test message to the configured queue.
        """
        try:
            from litellm.litellm_core_utils.litellm_logging import (
                create_dummy_standard_logging_payload,
            )

            # Create a minimal standard logging payload
            standard_logging_object: Final[StandardLoggingPayload] = create_dummy_standard_logging_payload()
            # Attempt to send a single message
            await self._send_message_or_raise(standard_logging_object)
            return IntegrationHealthCheckStatus(status="healthy", error_message=None)
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("SQS health check failed: %s", e)
            return IntegrationHealthCheckStatus(
                status="unhealthy", error_message=f"SQS answered the test message with status {e.response.status_code}"
            )
        except Exception as e:
            verbose_logger.exception("SQS health check failed: %s", e)
            return IntegrationHealthCheckStatus(
                status="unhealthy",
                error_message=f"The test message was not sent ({type(e).__name__}). See the proxy logs for details",
            )
