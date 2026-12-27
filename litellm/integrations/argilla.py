"""
Send logs to Argilla for annotation
"""

import asyncio
import json
import os
import random
import threading
import time
import types
from collections.abc import Mapping, Sequence
from typing import Final, Protocol

import httpx2 as httpx
from pydantic import BaseModel
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.integrations.argilla import (
    SUPPORTED_PAYLOAD_FIELDS,
    ArgillaCredentialsObject,
    ArgillaItem,
)
from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedEmbeddingResponse,
    LoggedImageResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedRerankResponse,
    LoggedTextResponse,
    parse_logged_response,
)
from litellm.types.utils import StandardLoggingPayload


class _ArgillaDataset(TypedDict):
    id: ReadOnly[str]


class _ArgillaDatasetsBody(TypedDict, total=False):
    items: ReadOnly[Sequence[_ArgillaDataset]]


class _ArgillaDatasetsResponse(Protocol):
    def json(self) -> _ArgillaDatasetsBody: ...


class _ArgillaLoggingKwargs(TypedDict, total=False, extra_items=object):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


def _datasets_body(response: _ArgillaDatasetsResponse) -> _ArgillaDatasetsBody:
    return response.json()


def is_serializable(value: object):
    non_serializable_types: Final = (
        types.CoroutineType,
        types.FunctionType,
        types.GeneratorType,
        BaseModel,
    )
    return not isinstance(value, non_serializable_types)


def _resolve_sampling_rate(env_value: str | None) -> float:
    if env_value is None or not env_value.strip():
        return 1.0
    try:
        rate: Final = float(env_value)
        if 0.0 <= rate <= 1.0:
            return rate
    except ValueError:
        pass
    verbose_logger.warning(
        "Ignoring invalid ARGILLA_SAMPLING_RATE=%r, it must be a number from 0 to 1. Logging every request", env_value
    )
    return 1.0


def _resolve_batch_size(argument: int | None) -> int | None:
    setting: Final = os.getenv("ARGILLA_BATCH_SIZE") or litellm.argilla_batch_size
    configured: Final = setting if argument is None else argument
    if configured is None:
        return None
    batch_size: Final = int(configured)
    if batch_size > 0:
        return batch_size
    verbose_logger.warning(
        "Ignoring invalid Argilla batch size %r, it must be 1 or more. Using the default", configured
    )
    return None


class ArgillaLogger(CustomBatchLogger):
    def __init__(
        self,
        argilla_api_key: str | None = None,
        argilla_dataset_name: str | None = None,
        argilla_base_url: str | None = None,
        batch_size: int | None = None,
        **kwargs,
    ):
        if litellm.argilla_transformation_object is None:
            raise Exception("'litellm.argilla_transformation_object' is required, to log your payload to Argilla.")
        self.validate_argilla_transformation_object(litellm.argilla_transformation_object)
        self.argilla_transformation_object: Mapping[str, str] = litellm.argilla_transformation_object
        self.default_credentials = self.get_credentials_from_env(
            argilla_api_key=argilla_api_key,
            argilla_dataset_name=argilla_dataset_name,
            argilla_base_url=argilla_base_url,
        )
        self.sampling_rate: float = _resolve_sampling_rate(os.getenv("ARGILLA_SAMPLING_RATE"))

        self.async_httpx_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        asyncio.create_task(self.periodic_flush())
        self.flush_lock = asyncio.Lock()
        self._queue_lock = threading.Lock()
        self.log_queue: list[object]  # mutable-ok: the batch logger appends to this queue
        super().__init__(
            **kwargs,
            flush_lock=self.flush_lock,
            batch_size=_resolve_batch_size(batch_size),
        )

    def validate_argilla_transformation_object(self, argilla_transformation_object: Mapping[str, object]):
        if not isinstance(argilla_transformation_object, dict):
            raise Exception("'argilla_transformation_object' must be a dictionary, to log your payload to Argilla.")

        for v in argilla_transformation_object.values():
            if v not in SUPPORTED_PAYLOAD_FIELDS:
                raise Exception(
                    f"All values in argilla_transformation_object must be a key in SUPPORTED_PAYLOAD_FIELDS, {v} is not a valid key."
                )

    def get_credentials_from_env(
        self,
        argilla_api_key: str | None,
        argilla_dataset_name: str | None,
        argilla_base_url: str | None,
    ) -> ArgillaCredentialsObject:
        _credentials_api_key: Final = argilla_api_key or os.getenv("ARGILLA_API_KEY")
        if _credentials_api_key is None:
            raise Exception("Invalid Argilla API Key given. _credentials_api_key=None.")

        _credentials_base_url: Final = argilla_base_url or os.getenv("ARGILLA_BASE_URL") or "http://localhost:6900/"
        if _credentials_base_url is None:
            raise Exception("Invalid Argilla Base URL given. _credentials_base_url=None.")

        _credentials_dataset_name = argilla_dataset_name or os.getenv("ARGILLA_DATASET_NAME") or "litellm-completion"
        if _credentials_dataset_name is None:
            raise Exception("Invalid Argilla Dataset give. Value=None.")
        else:
            dataset_response: Final = litellm.module_level_client.get(
                url=f"{_credentials_base_url}/api/v1/me/datasets?name={_credentials_dataset_name}",
                headers={"X-Argilla-Api-Key": _credentials_api_key},
            )
            json_response: Final = _datasets_body(dataset_response)
            if (
                "items" in json_response
                and isinstance(json_response["items"], list)
                and len(json_response["items"]) > 0
            ):
                _credentials_dataset_name = json_response["items"][0]["id"]

        return ArgillaCredentialsObject(
            ARGILLA_API_KEY=_credentials_api_key,
            ARGILLA_BASE_URL=_credentials_base_url,
            ARGILLA_DATASET_NAME=_credentials_dataset_name,
        )

    def get_chat_messages(self, payload: StandardLoggingPayload) -> list[object]:
        payload_messages: Final = payload.get("messages", None)

        if payload_messages is None:
            raise Exception("No chat messages found in payload.")

        if isinstance(payload_messages, list) and len(payload_messages) > 0 and isinstance(payload_messages[0], dict):
            return payload_messages
        elif isinstance(payload_messages, dict):
            return [payload_messages]
        else:
            raise Exception(f"Invalid chat messages format: {payload_messages}")

    def get_str_response(self, payload: StandardLoggingPayload) -> object:
        response: Final = payload["response"]

        if response is None:
            raise Exception("No response found in payload.")

        match parse_logged_response(response):
            case LoggedTextResponse(text=text):
                return text
            case LoggedOtherResponse(extra=extra) if "choices" not in extra:
                return ""
            case LoggedEmbeddingResponse() | LoggedImageResponse() | LoggedRerankResponse():
                return ""
            case LoggedChatResponse(choices=(first_choice, *_)) if "message" not in first_choice.extra:
                return first_choice.message.get("content", "") if first_choice.message is not None else ""
            case LoggedChatResponse() | LoggedOtherResponse() | LoggedItemsResponse() | None:
                raise Exception(f"Invalid response format: {response}")

    def _prepare_log_data(
        self, kwargs: _ArgillaLoggingKwargs, response_obj: object, start_time: object, end_time: object
    ) -> ArgillaItem | None:
        try:
            # Ensure everything in the payload is converted to str
            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)

            if payload is None:
                raise Exception("Error logging request payload. Payload=none.")

            argilla_message: Final = self.get_chat_messages(payload)
            argilla_response: Final = self.get_str_response(payload)
            argilla_item: Final[ArgillaItem] = {"fields": {}}
            for k, v in self.argilla_transformation_object.items():
                if v == "messages":
                    argilla_item["fields"][k] = argilla_message
                elif v == "response":
                    argilla_item["fields"][k] = argilla_response
                else:
                    argilla_item["fields"][k] = payload.get(v, None)

            return argilla_item
        except Exception:
            raise

    def _take_records(self) -> tuple[object, ...]:
        with self._queue_lock:
            taken: Final = tuple(self.log_queue)
            del self.log_queue[: len(taken)]
            return taken

    def _put_back(self, records: Sequence[object]) -> None:
        with self._queue_lock:
            self.log_queue[:0] = records

    async def flush_queue(self) -> None:
        async with self.flush_lock:
            if self.log_queue:
                await self.async_send_batch()
            self.last_flush_time = time.time()

    def _send_batch(self):
        records: Final = self._take_records()
        if not records:
            return

        argilla_api_base: Final = self.default_credentials["ARGILLA_BASE_URL"]
        argilla_dataset_name: Final = self.default_credentials["ARGILLA_DATASET_NAME"]

        url: Final = f"{argilla_api_base}/api/v1/datasets/{argilla_dataset_name}/records/bulk"

        argilla_api_key: Final = self.default_credentials["ARGILLA_API_KEY"]

        headers: Final = {"X-Argilla-Api-Key": argilla_api_key}

        try:
            response: Final = litellm.module_level_client.post(
                url=url,
                json={"items": records},
                headers=headers,
            )

            if response.status_code >= 300:
                verbose_logger.error("Argilla Error: %s - %s", response.status_code, response.text)
            else:
                verbose_logger.debug("Batch of %s runs successfully created", len(records))
        except Exception:
            self._put_back(records)
            verbose_logger.exception("Argilla Layer Error - Error sending batch.")

    def log_success_event(
        self, kwargs: _ArgillaLoggingKwargs, response_obj: object, start_time: object, end_time: object
    ):
        try:
            sampling_rate: Final = self.sampling_rate
            random_sample: Final = random.random()
            if random_sample > sampling_rate:
                verbose_logger.info(
                    "Skipping Langsmith logging. Sampling rate=%s, random_sample=%s", sampling_rate, random_sample
                )
                return  # Skip logging
            verbose_logger.debug(
                "Langsmith Sync Layer Logging - kwargs: %s, response_obj: %s",
                kwargs,
                response_obj,
            )
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            if data is None:
                return

            self.log_queue.append(data)
            verbose_logger.debug("Langsmith, event added to queue. Will flush in %s seconds...", self.flush_interval)

            if len(self.log_queue) >= self.batch_size:
                self._send_batch()

        except Exception:
            verbose_logger.exception("Langsmith Layer Error - log_success_event error")

    async def async_log_success_event(
        self, kwargs: _ArgillaLoggingKwargs, response_obj: object, start_time: object, end_time: object
    ):
        try:
            sampling_rate: Final = self.sampling_rate
            random_sample: Final = random.random()
            if random_sample > sampling_rate:
                verbose_logger.info(
                    "Skipping Langsmith logging. Sampling rate=%s, random_sample=%s", sampling_rate, random_sample
                )
                return  # Skip logging
            verbose_logger.debug(
                "Langsmith Async Layer Logging - kwargs: %s, response_obj: %s",
                kwargs,
                response_obj,
            )
            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)

            data = self._prepare_log_data(kwargs, response_obj, start_time, end_time)

            ## ALLOW CUSTOM LOGGERS TO MODIFY / FILTER DATA BEFORE LOGGING
            for callback in litellm.callbacks:
                if isinstance(callback, CustomLogger):
                    try:
                        if data is None:
                            break
                        data = await callback.async_dataset_hook(data, payload)
                    except NotImplementedError:
                        pass

            if data is None:
                return

            self.log_queue.append(data)
            verbose_logger.debug(
                "Langsmith logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            if len(self.log_queue) >= self.batch_size:
                await self.flush_queue()
        except Exception:
            verbose_logger.exception("Argilla Layer Error - error logging async success event.")

    async def async_log_failure_event(
        self, kwargs: _ArgillaLoggingKwargs, response_obj: object, start_time: object, end_time: object
    ):
        sampling_rate: Final = self.sampling_rate
        random_sample: Final = random.random()
        if random_sample > sampling_rate:
            verbose_logger.info(
                "Skipping Langsmith logging. Sampling rate=%s, random_sample=%s", sampling_rate, random_sample
            )
            return  # Skip logging
        verbose_logger.info("Langsmith Failure Event Logging!")
        try:
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            self.log_queue.append(data)
            verbose_logger.debug(
                "Langsmith logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            if len(self.log_queue) >= self.batch_size:
                await self.flush_queue()
        except Exception:
            verbose_logger.exception("Langsmith Layer Error - error logging async failure event.")

    async def async_send_batch(self):
        """
        sends records to the /records/bulk endpoint

        Takes the records out of self.log_queue, so records queued during the upload wait for the next one

        Returns: None

        Raises: Does not raise an exception, will only verbose_logger.exception()
        """
        records: Final = self._take_records()
        if not records:
            return

        argilla_api_base: Final = self.default_credentials["ARGILLA_BASE_URL"]
        argilla_dataset_name: Final = self.default_credentials["ARGILLA_DATASET_NAME"]

        url: Final = f"{argilla_api_base}/api/v1/datasets/{argilla_dataset_name}/records/bulk"

        argilla_api_key: Final = self.default_credentials["ARGILLA_API_KEY"]

        headers: Final = {"X-Argilla-Api-Key": argilla_api_key, "Content-Type": "application/json"}

        try:
            response: Final = await self.async_httpx_client.put(
                url=url,
                data=json.dumps(
                    {
                        "items": records,
                    }
                ),
                headers=headers,
                timeout=60000,
            )
            response.raise_for_status()

            if response.status_code >= 300:
                verbose_logger.error("Argilla Error: %s - %s", response.status_code, response.text)
            else:
                verbose_logger.debug("Batch of %s runs successfully created", len(records))
        except asyncio.CancelledError:
            self._put_back(records)
            raise
        except httpx.HTTPStatusError:
            verbose_logger.exception("Argilla HTTP Error")
        except Exception:
            verbose_logger.exception("Argilla Layer Error")
