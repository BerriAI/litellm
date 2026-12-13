"""
Callback to log events to a Generic API Endpoint

- Creates a StandardLoggingPayload
- Adds to batch queue
- Flushes based on CustomBatchLogger settings
"""

import asyncio
import json
import os
import re
import time
import traceback
from collections.abc import Coroutine, Mapping
from types import MappingProxyType
from typing import Final, Literal, get_args
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.litellm_core_utils.core_helpers import require_get
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.url_utils import SSRFError, extract_redirect_url, validate_url
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.utils import StandardLoggingPayload

API_EVENT_TYPES = Literal["llm_api_success", "llm_api_failure"]
LOG_FORMAT_TYPES = Literal["json_array", "ndjson", "single"]

_COMPATIBLE_CALLBACKS: Final = TypeAdapter(dict[str, object])


_SENSITIVE_REDIRECT_HEADERS: Final[frozenset[str]] = frozenset(
    {"authorization", "proxy-authorization", "cookie"}
)
_BODY_RELATED_HEADERS: Final[frozenset[str]] = frozenset(
    {"content-length", "transfer-encoding", "content-type"}
)


def _is_same_origin(source_url: str, target_url: str) -> bool:
    source: Final = urlsplit(source_url)
    target: Final = urlsplit(target_url)
    source_scheme: Final = source.scheme.lower()
    target_scheme: Final = target.scheme.lower()
    source_host: Final = source.hostname.lower() if source.hostname else None
    target_host: Final = target.hostname.lower() if target.hostname else None
    if source_host is None or target_host is None:
        return False
    source_port: Final = source.port or (443 if source_scheme == "https" else 80 if source_scheme == "http" else None)
    target_port: Final = target.port or (443 if target_scheme == "https" else 80 if target_scheme == "http" else None)
    return (
        source_scheme == target_scheme
        and source_host == target_host
        and source_port == target_port
    )


def _redirect_method_and_body(
    status_code: int,
    current_method: str,
    current_data: str | None,
) -> tuple[str, str | None]:
    if status_code == 303 or (status_code in (301, 302) and current_method == "POST"):
        return ("GET", None)
    return (current_method, current_data)


def _redirect_headers(
    headers: Mapping[str, str],
    source_url: str,
    target_url: str,
    method: str,
) -> Mapping[str, str]:
    same_origin: Final = _is_same_origin(source_url, target_url)
    return MappingProxyType(
        {
            k: v
            for k, v in headers.items()
            if (same_origin or k.lower() not in _SENSITIVE_REDIRECT_HEADERS)
            and (method != "GET" or k.lower() not in _BODY_RELATED_HEADERS)
        }
    )


def load_compatible_callbacks() -> dict:
    """
    Load the generic_api_compatible_callbacks.json file

    Returns:
        Dict: Dictionary of compatible callbacks configuration
    """
    try:
        json_path: Final = os.path.join(os.path.dirname(__file__), "generic_api_compatible_callbacks.json")
        with open(json_path, "r") as f:
            return _COMPATIBLE_CALLBACKS.validate_python(json.load(f))
    except Exception as e:
        verbose_logger.warning("Error loading generic_api_compatible_callbacks.json: %s", e)
        return {}


def is_callback_compatible(callback_name: str) -> bool:
    """
    Check if a callback_name exists in the compatible callbacks list

    Args:
        callback_name: Name of the callback to check

    Returns:
        bool: True if callback_name exists in the compatible callbacks, False otherwise
    """
    compatible_callbacks: Final = load_compatible_callbacks()
    return callback_name in compatible_callbacks


def get_callback_config(callback_name: str) -> dict | None:
    """
    Get the configuration for a specific callback

    Args:
        callback_name: Name of the callback to get config for

    Returns:
        Optional[Dict]: Configuration dict for the callback, or None if not found
    """
    compatible_callbacks: Final = load_compatible_callbacks()
    return compatible_callbacks.get(callback_name)


def substitute_env_variables(value: str) -> str:
    """
    Replace {{environment_variables.VAR_NAME}} patterns with actual environment variable values

    Args:
        value: String that may contain {{environment_variables.VAR_NAME}} patterns

    Returns:
        str: String with environment variables substituted
    """
    pattern: Final = r"\{\{environment_variables\.([A-Z_]+)\}\}"

    def replace_env_var(match: re.Match[str]) -> str:
        env_var_name: Final = match.group(1)
        return os.getenv(env_var_name, "")

    return re.sub(pattern, replace_env_var, value)


class _GenericAPILoggingKwargs(TypedDict, total=False, extra_items=object):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


class GenericAPILogger(CustomBatchLogger):
    def __init__(
        self,
        endpoint: str | None = None,
        headers: dict[str, str] | None = None,
        event_types: list[API_EVENT_TYPES] | None = None,
        callback_name: str | None = None,
        log_format: LOG_FORMAT_TYPES | None = None,
        max_retries: int = 0,
        retry_delay: float = 1.0,
        timeout: float | httpx.Timeout | None = None,
        async_httpx_client: AsyncHTTPHandler | None = None,
        **kwargs,
    ):
        """
        Initialize the GenericAPILogger

        Args:
            endpoint: Optional[str] = None,
            headers: Optional[dict] = None,
            event_types: Optional[List[API_EVENT_TYPES]] = None,
            callback_name: Optional[str] = None - If provided, loads config from generic_api_compatible_callbacks.json
            log_format: Optional[LOG_FORMAT_TYPES] = None - Format for log output: "json_array" (default), "ndjson", or "single"
            max_retries: Number of retry attempts after the initial request fails. Defaults to 0.
            retry_delay: Initial retry delay in seconds. Retries use exponential backoff.
            timeout: Optional timeout to use for Generic API callback requests.
        """
        #########################################################
        # Check if callback_name is provided and load config
        #########################################################
        if callback_name:
            if is_callback_compatible(callback_name):
                verbose_logger.debug("Loading configuration for callback: %s", callback_name)
                callback_config: Final = get_callback_config(callback_name)

                # Use config from JSON if not explicitly provided
                if callback_config:
                    if endpoint is None and "endpoint" in callback_config:
                        endpoint = substitute_env_variables(callback_config["endpoint"])

                    if "headers" in callback_config:
                        headers = headers or {}
                        for key, value in callback_config["headers"].items():
                            if key not in headers:
                                headers[key] = substitute_env_variables(value)

                    if event_types is None and "event_types" in callback_config:
                        event_types = callback_config["event_types"]

                    if log_format is None and "log_format" in callback_config:
                        log_format = callback_config["log_format"]
            else:
                verbose_logger.warning(
                    "callback_name '%s' not found in generic_api_compatible_callbacks.json", callback_name
                )

        #########################################################
        # Init httpx client
        #########################################################
        self.async_httpx_client = (
            async_httpx_client
            if async_httpx_client is not None
            else get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        )
        endpoint = self.resolve_endpoint(endpoint)
        if endpoint is None:
            raise ValueError(
                "endpoint not set for GenericAPILogger, GENERIC_LOGGER_ENDPOINT not found in environment variables"
            )

        self.headers: dict[str, str] = self.resolve_headers(headers)
        self.endpoint: str = endpoint
        self.event_types: list[API_EVENT_TYPES] | None = event_types
        self.callback_name: str | None = callback_name
        self.max_retries = max(0, int(max_retries or 0))
        retry_delay_value: Final = 0.0 if retry_delay is None else retry_delay
        self.retry_delay = max(0.0, float(retry_delay_value))
        self.timeout = timeout

        # Validate and store log_format
        if log_format is not None and log_format not in [
            "json_array",
            "ndjson",
            "single",
        ]:
            raise ValueError(f"Invalid log_format: {log_format}. Must be one of: 'json_array', 'ndjson', 'single'")
        self.log_format: LOG_FORMAT_TYPES = log_format or "json_array"

        verbose_logger.debug(
            "in init GenericAPILogger, callback_name: %s, endpoint %s, headers %s, event_types: %s, log_format: %s",
            self.callback_name,
            self.endpoint,
            self.headers,
            self.event_types,
            self.log_format,
        )

        #########################################################
        # Init variables for batch flushing logs
        #########################################################
        self.flush_lock = asyncio.Lock()
        super().__init__(**kwargs, flush_lock=self.flush_lock)
        self.log_queue: list[Mapping[str, object] | StandardLoggingPayload | None] = []
        self._stop_flush = asyncio.Event()
        self._replacement: GenericAPILogger | None = None
        self._flush_task = asyncio.create_task(self._run_periodic_flush())

    async def _run_periodic_flush(self) -> None:
        while not self._stop_flush.is_set():
            try:
                await asyncio.wait_for(self._stop_flush.wait(), timeout=self.flush_interval)
            except asyncio.TimeoutError:
                verbose_logger.debug("CustomLogger periodic flush after %s seconds", self.flush_interval)
                await self.flush_queue()
        await self.flush_queue()

    def _accepted_event_types(self) -> frozenset[API_EVENT_TYPES]:
        return frozenset(get_args(API_EVENT_TYPES) if self.event_types is None else self.event_types)

    def _hand_off_unsent_logs(self) -> None:
        if self._replacement is None:
            return
        target: Final = self.active_logger()
        if not self._accepted_event_types() <= target._accepted_event_types():
            return
        unsent: Final = tuple(self.log_queue)
        del self.log_queue[: len(unsent)]
        target.log_queue.extend(unsent)

    def shutdown(self, replacement: "GenericAPILogger | None" = None) -> None:
        if self._stop_flush.is_set():
            return
        self._replacement = replacement
        self._stop_flush.set()

    def active_logger(self) -> "GenericAPILogger":
        if self._replacement is None:
            return self
        return self._replacement.active_logger()

    @staticmethod
    def resolve_endpoint(endpoint: str | None) -> str | None:
        resolved_endpoint: Final = endpoint or os.getenv("GENERIC_LOGGER_ENDPOINT")
        if resolved_endpoint is not None and getattr(litellm, "user_url_validation", True):
            try:
                validate_url(resolved_endpoint)
            except SSRFError as e:
                raise ValueError(f"GenericAPILogger endpoint blocked by SSRF guard: {e}") from e
        return resolved_endpoint

    @staticmethod
    def resolve_headers(
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:  # mutable-ok: caller owns the returned headers
        """
        Get headers for the Generic API Logger

        Returns:
            Dict: Headers for the Generic API Logger

        Args:
            headers: Optional[dict] = None
        """
        # Process headers from different sources
        headers_dict: Final = {
            "Content-Type": "application/json",
        }

        # 1. First check for headers from env var
        env_headers: Final = os.getenv("GENERIC_LOGGER_HEADERS")
        if env_headers:
            try:
                # Parse headers in format "key1=value1,key2=value2" or "key1=value1"
                header_items: Final = env_headers.split(",")
                for item in header_items:
                    if "=" in item:
                        key, value = item.split("=", 1)
                        headers_dict[key.strip()] = value.strip()
            except Exception as e:
                verbose_logger.warning("Error parsing headers from environment variables: %s", e)

        # 2. Update with litellm generic headers if available
        if litellm.generic_logger_headers:
            headers_dict.update(litellm.generic_logger_headers)

        # 3. Override with directly provided headers if any
        if headers:
            headers_dict.update(headers)

        return headers_dict

    def _should_retry_exception(self, exception: Exception) -> bool:
        if isinstance(exception, (litellm.Timeout, httpx.TransportError)):
            return True

        if isinstance(exception, httpx.HTTPStatusError):
            return exception.response.status_code >= 500

        return False

    async def _sleep_before_retry(self, attempt: int) -> None:
        if self.retry_delay <= 0:
            return

        delay: Final = self.retry_delay * (2.0**attempt)
        await asyncio.sleep(delay)

    async def _dispatch_hop(
        self,
        target_url: str,
        method: str,
        data: str | None,
        hop_headers: Mapping[str, str],
    ) -> httpx.Response:
        validated_url, host_header = await asyncio.to_thread(validate_url, target_url)
        headers_dict: dict[str, str] = {**hop_headers, "Host": host_header}  # mutable-ok: headers for httpx request
        raw_client: Final = getattr(self.async_httpx_client, "client", None)
        if isinstance(raw_client, httpx.AsyncClient) and not isinstance(
            getattr(self.async_httpx_client, "post", None), AsyncMock
        ):
            content: Final = data.encode("utf-8") if data is not None else None
            req: Final = raw_client.build_request(
                method,
                validated_url,
                headers=headers_dict,
                content=content,
                timeout=self.timeout,
            )
            return await raw_client.send(req, follow_redirects=False)
        if method == "GET":
            return await self.async_httpx_client.get(  # pyright: ignore[reportUnknownMemberType]  # handler.get return type
                url=validated_url,
                headers=headers_dict,
                timeout=self.timeout,
            )
        return await self.async_httpx_client.post(  # pyright: ignore[reportUnknownMemberType]  # handler.post return type
            url=validated_url,
            headers=headers_dict,
            data=data,
            timeout=self.timeout,
        )

    async def _send_single_post(self, current_url: str, data: str) -> httpx.Response:
        if not getattr(litellm, "user_url_validation", True):
            return await self.async_httpx_client.post(
                url=current_url,
                headers=self.headers,
                data=data,
                timeout=self.timeout,
            )

        destination_url = current_url  # rebind-ok: updated across redirect hops
        hop_headers: Mapping[str, str] = MappingProxyType(dict(self.headers))  # rebind-ok: stripped on redirects
        current_method = "POST"  # rebind-ok: updated on 301/302/303 redirects
        current_data: str | None = data  # rebind-ok: cleared on 301/302/303 redirects
        for _ in range(5):
            response = await self._dispatch_hop(destination_url, current_method, current_data, hop_headers)
            if not response.is_redirect:
                return response
            (next_url,) = (extract_redirect_url(response, destination_url),)
            (next_method, next_data) = _redirect_method_and_body(
                response.status_code, current_method, current_data
            )
            hop_headers = _redirect_headers(hop_headers, destination_url, next_url, next_method)
            current_method = next_method
            current_data = next_data
            destination_url = next_url
        raise SSRFError("Too many redirects")

    async def _post_with_retries(self, data: str) -> httpx.Response:
        total_attempts: Final = self.max_retries + 1
        for attempt in range(total_attempts):
            try:
                return await self._send_single_post(self.endpoint, data)
            except Exception as e:
                is_last_attempt = attempt == self.max_retries
                should_retry = self._should_retry_exception(e)
                if is_last_attempt or not should_retry:
                    raise

                verbose_logger.warning(
                    "Generic API Logger - retrying request to %s after error: %s (attempt %s/%s)",
                    self.endpoint,
                    str(e),
                    attempt + 1,
                    total_attempts,
                )
                await self._sleep_before_retry(attempt)

        raise RuntimeError("Generic API Logger retry loop exited unexpectedly")

    async def async_log_success_event(
        self, kwargs: _GenericAPILoggingKwargs, response_obj, start_time: object, end_time: object
    ):
        """
        Async Log success events to Generic API Endpoint

        - Creates a StandardLoggingPayload
        - Adds to batch queue
        - Flushes based on CustomBatchLogger settings

        Raises:
            Raises a NON Blocking verbose_logger.exception if an error occurs
        """

        logger: Final = self.active_logger()

        if logger.event_types is not None and "llm_api_success" not in logger.event_types:
            return

        try:
            verbose_logger.debug("Generic API Logger - Enters logging function for model %s", kwargs)
            standard_logging_payload: Final = kwargs.get("standard_logging_object", None)

            # Backwards compatibility with old logging payload
            if litellm.generic_api_use_v1 is True:
                payload: Final = logger._get_v1_logging_payload(
                    kwargs=kwargs,
                    response_obj=response_obj,
                    start_time=start_time,
                    end_time=end_time,
                )
                logger.log_queue.append(payload)
            else:
                # New logging payload, StandardLoggingPayload
                logger.log_queue.append(standard_logging_payload)

            if logger._stop_flush.is_set() or len(logger.log_queue) >= logger.batch_size:
                await logger.async_send_batch()

        except Exception as e:
            verbose_logger.exception("Generic API Logger Error - %s\n%s", e, traceback.format_exc())

    async def async_log_failure_event(
        self, kwargs: _GenericAPILoggingKwargs, response_obj, start_time: object, end_time: object
    ):
        """
        Async Log failure events to Generic API Endpoint

        - Creates a StandardLoggingPayload
        - Adds to batch queue
        """
        logger: Final = self.active_logger()

        if logger.event_types is not None and "llm_api_failure" not in logger.event_types:
            return

        try:
            verbose_logger.debug("Generic API Logger - Enters logging function for model %s", kwargs)
            standard_logging_payload: Final = kwargs.get("standard_logging_object", None)

            if litellm.generic_api_use_v1 is True:
                payload: Final = logger._get_v1_logging_payload(
                    kwargs=kwargs,
                    response_obj=response_obj,
                    start_time=start_time,
                    end_time=end_time,
                )
                logger.log_queue.append(payload)
            else:
                logger.log_queue.append(standard_logging_payload)

            if logger._stop_flush.is_set() or len(logger.log_queue) >= logger.batch_size:
                await logger.async_send_batch()

        except Exception as e:
            verbose_logger.exception("Generic API Logger Error - %s\n%s", e, traceback.format_exc())

    async def flush_queue(self) -> None:
        await self.async_send_batch()

    async def async_send_batch(self) -> None:
        async with self.flush_lock:
            self._hand_off_unsent_logs()
            await self._send_batch()

    async def _send_batch(self) -> None:
        """
        Sends the batch of messages to Generic API Endpoint

        Supports three formats:
        - json_array: Sends all logs as a JSON array (default)
        - ndjson: Sends logs as newline-delimited JSON
        - single: Sends each log as individual HTTP request in parallel
        """
        batch: Final = tuple(self.log_queue)
        if not batch:
            return
        try:
            verbose_logger.debug(
                "Generic API Logger - about to flush %s events in '%s' format", len(batch), self.log_format
            )

            if self.log_format == "single":
                # Send each log as individual HTTP request in parallel
                tasks: Final[list[Coroutine[object, object, httpx.Response]]] = []
                for log_entry in batch:
                    task = self._post_with_retries(data=safe_dumps(log_entry))
                    tasks.append(task)

                # Execute all requests in parallel
                responses: Final = await asyncio.gather(*tasks, return_exceptions=True)

                # Log results
                for idx, result in enumerate(responses):
                    if isinstance(result, Exception):
                        verbose_logger.exception("Generic API Logger - Error sending log %s: %s", idx, result)
                    else:
                        # result is a Response object
                        verbose_logger.debug(
                            "Generic API Logger - sent log %s, status: %s",
                            idx,
                            result.status_code,
                        )
            else:
                # Format the payload based on log_format
                if self.log_format == "json_array":
                    data = safe_dumps(batch)
                elif self.log_format == "ndjson":
                    data = "\n".join(safe_dumps(log) for log in batch)
                else:
                    raise ValueError(f"Unknown log_format: {self.log_format}")

                # Make POST request
                response: Final = await self._post_with_retries(data=data)

                verbose_logger.debug(
                    "Generic API Logger - sent batch to %s, status: %s, format: %s",
                    self.endpoint,
                    response.status_code,
                    self.log_format,
                )

        except Exception as e:
            verbose_logger.exception("Generic API Logger Error sending batch - %s\n%s", e, traceback.format_exc())
        finally:
            del self.log_queue[: len(batch)]
            self.last_flush_time = time.time()

    def _get_v1_logging_payload(
        self, kwargs: _GenericAPILoggingKwargs, response_obj, start_time: object, end_time: object
    ) -> Mapping[str, object]:
        """
        Maintained for backwards compatibility with old logging payload

        Returns a dict of the payload to send to the Generic API Endpoint
        """
        verbose_logger.debug("GenericAPILogger Logging - Enters logging function for model %s", kwargs)

        # construct payload to send custom logger
        # follows the same params as langfuse.py
        litellm_params: Final = require_get(kwargs.get("litellm_params", {}))
        metadata: Final = litellm_params.get("metadata", {}) or {}  # if litellm_params['metadata'] == None
        messages: Final = kwargs.get("messages")
        cost: Final = kwargs.get("response_cost", 0.0)
        optional_params: Final = kwargs.get("optional_params", {})
        call_type: Final = kwargs.get("call_type", "litellm.completion")
        cache_hit: Final = kwargs.get("cache_hit", False)
        usage: Final = response_obj["usage"]
        id: Final = response_obj.get("id", str(uuid.uuid4()))

        # Build the initial payload
        payload: Final[dict[str, object]] = {
            "id": id,
            "call_type": call_type,
            "cache_hit": cache_hit,
            "startTime": start_time,
            "endTime": end_time,
            "model": kwargs.get("model", ""),
            "user": kwargs.get("user", ""),
            "modelParameters": optional_params,
            "messages": messages,
            "response": response_obj,
            "usage": usage,
            "metadata": metadata,
            "cost": cost,
        }

        # Ensure everything in the payload is converted to str
        for key, value in payload.items():
            try:
                payload[key] = str(value)
            except Exception:
                # non blocking if it can't cast to a str
                pass

        return payload
