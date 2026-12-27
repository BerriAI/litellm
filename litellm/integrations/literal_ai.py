#### What this does ####
# This file contains the LiteralAILogger class which is used to log steps to the LiteralAI observability platform.
import asyncio
import atexit
import os
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final

import httpx2 as httpx
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.litellm_core_utils.core_helpers import require_get
from litellm.llms.custom_httpx.http_handler import (
    HTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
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


class _LiteralAILoggingKwargs(TypedDict, total=False, extra_items=object):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


def _first_message(response: object) -> object:
    """The first choice's message of a logged chat response, else None."""
    match parse_logged_response(response):
        case LoggedChatResponse(choices=(first_choice, *_)):
            return first_choice.message if first_choice.message is not None else first_choice.extra["message"]
        case (
            LoggedChatResponse()
            | LoggedEmbeddingResponse()
            | LoggedImageResponse()
            | LoggedRerankResponse()
            | LoggedTextResponse()
            | LoggedItemsResponse()
            | LoggedOtherResponse()
            | None
        ):
            return None


class LiteralAILogger(CustomBatchLogger):
    def __init__(
        self,
        literalai_api_key: str | None = None,
        literalai_api_url: str = "https://cloud.getliteral.ai",
        env: str | None = None,
        **kwargs,
    ):
        self.literalai_api_url = os.getenv("LITERAL_API_URL") or literalai_api_url
        self.headers = {
            "Content-Type": "application/json",
            "x-api-key": literalai_api_key or os.getenv("LITERAL_API_KEY"),
            "x-client-name": "litellm",
        }
        if env:
            self.headers["x-env"] = env
        self.async_httpx_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        self.sync_http_handler = HTTPHandler()
        batch_size: Final = os.getenv("LITERAL_BATCH_SIZE", None)
        self.flush_lock = asyncio.Lock()
        self._queue_lock = threading.Lock()
        self.log_queue: list[Mapping[str, object]]  # mutable-ok: the batch logger appends to this queue
        super().__init__(
            **kwargs,
            flush_lock=self.flush_lock,
            batch_size=int(batch_size) if batch_size else None,
        )
        self._flush_timer: threading.Timer | None = None
        self._retry_waits_for_timer = False
        atexit.register(LiteralAILogger._send_remaining_steps, weakref.ref(self))

    def log_success_event(
        self, kwargs: _LiteralAILoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        try:
            verbose_logger.debug(
                "Literal AI Layer Logging - kwargs: %s, response_obj: %s",
                kwargs,
                response_obj,
            )
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            self.log_queue.append(data)
            verbose_logger.debug(
                "Literal AI logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            self._send_full_batch()
            if self.log_queue:
                self._schedule_flush()
        except Exception:
            verbose_logger.exception("Literal AI Layer Error - error logging success event.")

    def log_failure_event(
        self, kwargs: _LiteralAILoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        verbose_logger.info("Literal AI Failure Event Logging!")
        try:
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            self.log_queue.append(data)
            verbose_logger.debug(
                "Literal AI logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            self._send_full_batch()
            if self.log_queue:
                self._schedule_flush()
        except Exception:
            verbose_logger.exception("Literal AI Layer Error - error logging failure event.")

    @staticmethod
    def _send_remaining_steps(logger_ref: "weakref.ref[LiteralAILogger]") -> None:
        logger: Final = logger_ref()
        if logger is not None:
            logger._send_batch()

    def _send_full_batch(self) -> None:
        """Upload at most one full batch on the caller's thread, the flush timer sends leftovers and retries."""
        if self._retry_waits_for_timer:
            self._requeue_steps(())
            return
        if len(self.log_queue) < self.batch_size:
            return
        steps: Final = self._take_steps(self.batch_size)
        if steps and not self._upload_steps(steps):
            self._retry_waits_for_timer = True
            self._requeue_steps(steps)

    @staticmethod
    def _send_steps_left_waiting(logger_ref: "weakref.ref[LiteralAILogger]") -> None:
        logger: Final = logger_ref()
        if logger is not None:
            logger._send_batch()
            with logger._queue_lock:
                logger._flush_timer = None
            if logger.log_queue:
                logger._schedule_flush()

    def _schedule_flush(self) -> None:
        """Send a partial batch after flush_interval even when no further sync event arrives."""
        with self._queue_lock:
            # A timer copied into a forked worker has no thread there, so it counts as absent.
            if self._flush_timer is not None and self._flush_timer.is_alive():
                return
            self._flush_timer = threading.Timer(
                self.flush_interval, LiteralAILogger._send_steps_left_waiting, args=(weakref.ref(self),)
            )
            self._flush_timer.daemon = True
            self._flush_timer.start()

    def _requeue_steps(self, steps: Sequence[Mapping[str, object]]) -> None:
        with self._queue_lock:
            self.log_queue[:0] = steps
            overflow: Final = len(self.log_queue) - self.max_queue_size
            if overflow > 0:
                del self.log_queue[:overflow]

    def _take_steps(self, limit: int | None = None) -> tuple[Mapping[str, object], ...]:
        with self._queue_lock:
            taken: Final = tuple(self.log_queue[:limit])
            del self.log_queue[: len(taken)]
            return taken

    async def flush_queue(self) -> None:
        async with self.flush_lock:
            if self.log_queue:
                await self.async_send_batch()
            self.last_flush_time = time.time()

    def _send_batch(self) -> None:
        """Upload the queue in batch_size uploads, stopping at the first one that fails."""
        self.last_flush_time = time.time()
        while steps := self._take_steps(self.batch_size):
            if not self._upload_steps(steps):
                self._retry_waits_for_timer = True
                self._requeue_steps(steps)
                return
            # Uploads work again, so callers resume sending full batches while this thread drains the backlog.
            self._retry_waits_for_timer = False
        self._retry_waits_for_timer = False

    def _upload_steps(self, steps: Sequence[Mapping[str, object]]) -> bool:
        """False when the steps should be uploaded again."""
        url: Final = f"{self.literalai_api_url}/api/graphql"
        query: Final = self._steps_query_builder(steps)
        variables: Final = self._steps_variables_builder(steps)
        try:
            response: Final = self.sync_http_handler.post(
                url=url,
                json={
                    "query": query,
                    "variables": variables,
                },
                headers=self.headers,
            )
        except (TypeError, ValueError):
            verbose_logger.exception(
                "Literal AI Layer Error - dropping %s steps that cannot be sent as JSON", len(steps)
            )
            return True
        except Exception:
            verbose_logger.exception("Literal AI Layer Error")
            return False
        if response.status_code >= 300:
            verbose_logger.error("Literal AI Error: %s - %s", response.status_code, response.text)
            return False
        verbose_logger.debug("Batch of %s runs successfully created", len(steps))
        return True

    async def async_log_success_event(
        self, kwargs: _LiteralAILoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        try:
            verbose_logger.debug(
                "Literal AI Async Layer Logging - kwargs: %s, response_obj: %s",
                kwargs,
                response_obj,
            )
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            self.log_queue.append(data)
            verbose_logger.debug(
                "Literal AI logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            if len(self.log_queue) >= self.batch_size:
                await self.flush_queue()
        except Exception:
            verbose_logger.exception("Literal AI Layer Error - error logging async success event.")

    async def async_log_failure_event(
        self, kwargs: _LiteralAILoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        verbose_logger.info("Literal AI Failure Event Logging!")
        try:
            data: Final = self._prepare_log_data(kwargs, response_obj, start_time, end_time)
            self.log_queue.append(data)
            verbose_logger.debug(
                "Literal AI logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            if len(self.log_queue) >= self.batch_size:
                await self.flush_queue()
        except Exception:
            verbose_logger.exception("Literal AI Layer Error - error logging async failure event.")

    async def async_send_batch(self):
        steps: Final = self._take_steps()
        if not steps:
            return

        url: Final = f"{self.literalai_api_url}/api/graphql"
        query: Final = self._steps_query_builder(steps)
        variables: Final = self._steps_variables_builder(steps)

        try:
            response: Final = await self.async_httpx_client.post(
                url=url,
                json={
                    "query": query,
                    "variables": variables,
                },
                headers=self.headers,
            )
            if response.status_code >= 300:
                verbose_logger.error("Literal AI Error: %s - %s", response.status_code, response.text)
            else:
                verbose_logger.debug("Batch of %s runs successfully created", len(steps))
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("Literal AI HTTP Error: %s - %s", e.response.status_code, e.response.text)
        except Exception:
            verbose_logger.exception("Literal AI Layer Error")

    def _prepare_log_data(
        self, kwargs: _LiteralAILoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ) -> Mapping[str, object]:
        logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)

        if logging_payload is None:
            raise ValueError("standard_logging_object not found in kwargs")
        clean_metadata: Final = logging_payload["metadata"]
        raw_metadata: Final = require_get(kwargs.get("litellm_params", {})).get("metadata", {})

        model_parameters: Final = logging_payload["model_parameters"]
        tools: Final = model_parameters.get("tools")
        settings: Final = {name: value for name, value in model_parameters.items() if name != "tools"}
        messages: Final = logging_payload["messages"]
        response: Final = logging_payload["response"]
        message_completion: Final = _first_message(response)
        prompt_id = None
        variables = None

        if messages and isinstance(messages, list) and isinstance(messages[0], dict):
            for message in messages:
                literal_prompt: Mapping[str, object] | None = getattr(message, "__literal_prompt__", None)
                if literal_prompt and isinstance(message, dict):
                    prompt_id = literal_prompt.get("prompt_id")
                    variables = literal_prompt.get("variables")
                    message["uuid"] = literal_prompt.get("uuid")
                    message["templated"] = True

        metadata: Final = require_get(raw_metadata)

        step: Final[dict[str, object]] = {
            "id": metadata.get("step_id", str(uuid.uuid4())),
            "error": logging_payload["error_str"],
            "name": kwargs.get("model", ""),
            "threadId": metadata.get("literalai_thread_id", None),
            "parentId": metadata.get("literalai_parent_id", None),
            "rootRunId": metadata.get("literalai_root_run_id", None),
            "input": None,
            "output": None,
            "type": "llm",
            "tags": metadata.get("tags", metadata.get("literalai_tags", None)),
            "startTime": str(start_time),
            "endTime": str(end_time),
            "metadata": clean_metadata,
            "generation": {
                "inputTokenCount": logging_payload["prompt_tokens"],
                "outputTokenCount": logging_payload["completion_tokens"],
                "tokenCount": logging_payload["total_tokens"],
                "promptId": prompt_id,
                "variables": variables,
                "provider": kwargs.get("custom_llm_provider", "litellm"),
                "model": kwargs.get("model", ""),
                "duration": (end_time - start_time).total_seconds(),
                "settings": settings,
                "messages": messages,
                "messageCompletion": message_completion,
                "tools": tools,
            },
        }
        return step

    def _steps_query_variables_builder(self, steps: Sequence[Mapping[str, object]]) -> str:
        generated = ""
        for id in range(len(steps)):
            generated += f"""$id_{id}: String!
            $threadId_{id}: String
            $rootRunId_{id}: String
            $type_{id}: StepType
            $startTime_{id}: DateTime
            $endTime_{id}: DateTime
            $error_{id}: String
            $input_{id}: Json
            $output_{id}: Json
            $metadata_{id}: Json
            $parentId_{id}: String
            $name_{id}: String
            $tags_{id}: [String!]
            $generation_{id}: GenerationPayloadInput
            $scores_{id}: [ScorePayloadInput!]
            $attachments_{id}: [AttachmentPayloadInput!]
            """
        return generated

    def _steps_ingest_steps_builder(self, steps: Sequence[Mapping[str, object]]) -> str:
        generated = ""
        for id in range(len(steps)):
            generated += f"""
        step{id}: ingestStep(
            id: $id_{id}
            threadId: $threadId_{id}
            rootRunId: $rootRunId_{id}
            startTime: $startTime_{id}
            endTime: $endTime_{id}
            type: $type_{id}
            error: $error_{id}
            input: $input_{id}
            output: $output_{id}
            metadata: $metadata_{id}
            parentId: $parentId_{id}
            name: $name_{id}
            tags: $tags_{id}
            generation: $generation_{id}
            scores: $scores_{id}
            attachments: $attachments_{id}
        ) {{
            ok
            message
        }}
    """
        return generated

    def _steps_query_builder(self, steps: Sequence[Mapping[str, object]]) -> str:
        return f"""
        mutation AddStep({self._steps_query_variables_builder(steps)}) {{
        {self._steps_ingest_steps_builder(steps)}
        }}
        """

    def _steps_variables_builder(self, steps: Sequence[Mapping[str, object]]) -> dict[str, object]:
        def serialize_step(event: Mapping[str, object], id: int) -> Mapping[str, object]:
            result: Final[dict[str, object]] = {}

            for key, value in event.items():
                # Only keep the keys that are not None to avoid overriding existing values
                if value is not None:
                    result[f"{key}_{id}"] = value

            return result

        variables: Final[dict[str, object]] = {}
        for i in range(len(steps)):
            step = steps[i]
            variables.update(serialize_step(step, i))
        return variables
