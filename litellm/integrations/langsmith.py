#### What this does ####
#    On success, logs events to Langsmith
import asyncio
import atexit
import json
import os
import random
import re
import threading
import time
import traceback
import types
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import chain
from typing import Final
from uuid import UUID

import httpx2 as httpx
from pydantic import BaseModel, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.langsmith_mock_client import (
    create_mock_langsmith_client,
    should_use_langsmith_mock,
)
from litellm.litellm_core_utils.core_helpers import SupportsGet, require_get
from litellm.litellm_core_utils.redact_messages import redact_user_api_key_info
from litellm.llms.custom_httpx.http_handler import (
    default_cached_client_timeout,
    get_async_httpx_client,
    get_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params argument is a bare dict
    httpxSpecialProvider,
)
from litellm.types.integrations.langsmith import *
from litellm.types.utils import StandardCallbackDynamicParams, StandardLoggingPayload

_RUN_RESPONSE: Final = TypeAdapter(object)
# A finished script should not stay open for the full request timeout when LangSmith does not answer
EXIT_FLUSH_TIMEOUT_SECONDS: Final = 10.0
_LANGSMITH_ID: Final = re.compile(r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NO_ID: Final = object()
_UUID_SPELLING: Final = re.compile(rf"(?:urn:uuid:)?(\{{)?({_LANGSMITH_ID.pattern})(?(1)\}})")


class _DynamicParamsKwargs(TypedDict, total=False, extra_items=object):
    standard_callback_dynamic_params: ReadOnly[StandardCallbackDynamicParams | None]
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


def is_serializable(value: object):
    non_serializable_types: Final = (
        types.CoroutineType,
        types.FunctionType,
        types.GeneratorType,
        BaseModel,
    )
    return not isinstance(value, non_serializable_types)


def _id_text(value: object) -> str:
    """A string as is, a UUID object from any library (each exposes `hex`) as its text, anything else as no id."""
    if isinstance(value, str):
        return value
    hex_digits: Final[object] = getattr(value, "hex", None)
    return str(value) if isinstance(hex_digits, str) else ""


def _canonical_uuid(text: str) -> str | None:
    spelled: Final = _UUID_SPELLING.fullmatch(text.lower())
    return str(UUID(spelled.group(2))) if spelled else None


def _langsmith_id(value: object) -> str | None:
    """The caller's run id in the form LangSmith takes, since it refuses the whole batch over one run whose id is not a
    lowercase UUID. A UUID in another spelling (uppercase, braces, `urn:uuid:`) keeps its value in canonical form."""
    if value is None:
        return None
    text: Final = _id_text(value)
    if _LANGSMITH_ID.fullmatch(text):
        return text
    canonical: Final = _canonical_uuid(text)
    if canonical is None:
        verbose_logger.debug("Langsmith: ignoring a metadata run id that is not a UUID")
    return canonical


def _caller_run_id(metadata: SupportsGet) -> str | None:
    """A malformed `id` counts as not sent, so `run_id` names the run, while an empty one still gets a fresh id."""
    explicit_id: Final = metadata.get("id", _NO_ID)
    if explicit_id is _NO_ID:
        return _langsmith_id(metadata.get("run_id"))
    if not explicit_id:
        return None
    return _langsmith_id(explicit_id) or _langsmith_id(metadata.get("run_id"))


def _langsmith_text(metadata: SupportsGet, key: str, default: str | None, *, null_ok: bool) -> str | None:
    value: Final = metadata.get(key, default)
    if isinstance(value, str) or (value is None and null_ok):
        return value
    verbose_logger.debug("Langsmith: ignoring metadata %s, which LangSmith refuses unless it is a string", key)
    return default


def _resolve_sampling_rate(constructor_value: float | None, env_value: str | None) -> float:
    if constructor_value is not None:
        return constructor_value
    if env_value is None or not env_value.strip():
        return 1.0
    try:
        rate: Final = float(env_value)
        if 0.0 <= rate <= 1.0:
            return rate
    except ValueError:
        pass
    verbose_logger.warning(
        "Ignoring invalid LANGSMITH_SAMPLING_RATE=%r, it must be a number from 0 to 1. Tracing every request", env_value
    )
    return 1.0


class LangsmithLogger(CustomBatchLogger):
    preserve_events_added_during_flush = True

    def __init__(
        self,
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
        langsmith_base_url: str | None = None,
        langsmith_sampling_rate: float | None = None,
        langsmith_tenant_id: str | None = None,
        **kwargs,
    ):
        self.flush_lock = asyncio.Lock()
        self._queue_lock = threading.Lock()
        super().__init__(**kwargs, flush_lock=self.flush_lock)
        self.is_mock_mode = should_use_langsmith_mock()

        if self.is_mock_mode:
            create_mock_langsmith_client()
            verbose_logger.debug("[LANGSMITH MOCK] LangSmith logger initialized in mock mode")

        self._configured_api_key = langsmith_api_key
        self._configured_project = langsmith_project
        self._configured_base_url = langsmith_base_url
        self._configured_tenant_id = langsmith_tenant_id
        self.default_credentials = self.get_credentials_from_env(
            langsmith_api_key=langsmith_api_key,
            langsmith_project=langsmith_project,
            langsmith_base_url=langsmith_base_url,
            langsmith_tenant_id=langsmith_tenant_id,
        )
        self.sampling_rate: float = _resolve_sampling_rate(
            langsmith_sampling_rate, os.getenv("LANGSMITH_SAMPLING_RATE")
        )
        self.langsmith_default_run_name = os.getenv("LANGSMITH_DEFAULT_RUN_NAME", "LLMRun")
        self.async_httpx_client = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        _batch_size: Final = os.getenv("LANGSMITH_BATCH_SIZE", None) or litellm.langsmith_batch_size

        if _batch_size:
            self.batch_size = int(_batch_size)
        self.log_queue: list[LangsmithQueueObject] = []
        self._sync_pid: int | None = None
        self._sync_flusher: threading.Thread | None = None
        self._exiting = threading.Event()
        self._exit_deadline: float | None = None
        self._flush_task: asyncio.Task[None] | None = self._start_periodic_flush_task()
        self._follow_up_flush: asyncio.Task[None] | None = None
        self._batch_completing_flush: asyncio.Task[None] | None = None
        self._runs_in_upload = 0
        self._runs_sent_early = 0

    def _start_periodic_flush_task(self) -> asyncio.Task[None] | None:
        """Start the periodic flush task only when an event loop is already running."""
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            verbose_logger.debug("Langsmith logger init: no running event loop, skipping periodic flush task startup")
            return None

        return loop.create_task(self.periodic_flush())

    def _ensure_periodic_flush_task(self) -> None:
        # This helper is intentionally synchronous. In asyncio's cooperative
        # execution model, there is no await between the check and assignment,
        # so one caller cannot interleave here and create a duplicate task.
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = self._start_periodic_flush_task()

    def get_credentials_from_env(
        self,
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
        langsmith_base_url: str | None = None,
        langsmith_tenant_id: str | None = None,
        allow_env_credentials: bool = True,
    ) -> LangsmithCredentialsObject:
        if allow_env_credentials is False and langsmith_base_url is not None:
            _credentials_api_key = langsmith_api_key
            _credentials_project = langsmith_project or "litellm-completion"
            _credentials_base_url = langsmith_base_url
            _credentials_tenant_id = langsmith_tenant_id
        else:
            _credentials_api_key = langsmith_api_key or os.getenv("LANGSMITH_API_KEY")
            _credentials_project = langsmith_project or os.getenv("LANGSMITH_PROJECT") or "litellm-completion"
            _credentials_base_url = (
                langsmith_base_url or os.getenv("LANGSMITH_BASE_URL") or "https://api.smith.langchain.com"
            )
            _credentials_tenant_id = langsmith_tenant_id or os.getenv("LANGSMITH_TENANT_ID")

        return LangsmithCredentialsObject(
            LANGSMITH_API_KEY=_credentials_api_key,
            LANGSMITH_BASE_URL=_credentials_base_url,
            LANGSMITH_PROJECT=_credentials_project,
            LANGSMITH_TENANT_ID=_credentials_tenant_id,
        )

    def _extract_metadata_fields(self, metadata: SupportsGet, credentials: LangsmithCredentialsObject):
        return {
            "project_name": _langsmith_text(metadata, "project_name", credentials["LANGSMITH_PROJECT"], null_ok=True),
            "run_name": _langsmith_text(metadata, "run_name", self.langsmith_default_run_name, null_ok=False),
            "run_id": _caller_run_id(metadata),
            "parent_run_id": metadata.get("parent_run_id", None),
            "trace_id": metadata.get("trace_id", None),
            "session_id": metadata.get("session_id", None),
            "dotted_order": metadata.get("dotted_order", None),
        }

    def _redact_metadata(self, metadata: Mapping[str, object]) -> dict[str, object]:
        # helper is shallow; also scrub nested requester_metadata since
        # LangSmith forwards the whole dict into the run
        redacted: Final = redact_user_api_key_info(metadata=dict(metadata))
        nested: Final = redacted.get("requester_metadata")
        if isinstance(nested, dict):
            redacted["requester_metadata"] = redact_user_api_key_info(metadata=nested)
        return redacted

    def _build_extra_metadata(self, metadata: Mapping[str, object]):
        extra_metadata: Final = dict(metadata)
        requester_metadata: Final = extra_metadata.get("requester_metadata")
        if requester_metadata and isinstance(requester_metadata, dict):
            for key in ("session_id", "thread_id", "conversation_id"):
                if key in requester_metadata and key not in extra_metadata:
                    extra_metadata[key] = requester_metadata[key]

        return self._redact_metadata(extra_metadata)

    def _build_outputs_with_usage(self, payload: StandardLoggingPayload) -> dict[str, object]:
        response: Final = payload["response"]
        outputs: dict[str, object]
        if isinstance(response, dict):
            outputs = {**response}
        else:
            outputs = {"output": response}
        outputs["usage_metadata"] = {
            "input_tokens": payload.get("prompt_tokens", 0),
            "output_tokens": payload.get("completion_tokens", 0),
            "total_tokens": payload.get("total_tokens", 0),
            "total_cost": payload.get("response_cost", 0),
        }
        return outputs

    def _ensure_required_ids(self, data: dict[str, object], run_id: object):
        resolved_id: Final = run_id or str(uuid.uuid4())
        if "id" not in data or data["id"] is None:
            data["id"] = resolved_id

        # LangSmith rejects the whole ingest batch unless a root run's trace_id
        # equals the run id embedded in the first segment of dotted_order
        posts_as_root: Final = ("parent_run_id" not in data or data["parent_run_id"] is None) and (
            "dotted_order" not in data or data["dotted_order"] is None
        )
        if posts_as_root or "trace_id" not in data or data["trace_id"] is None:
            data["trace_id"] = resolved_id

        if "dotted_order" not in data or data["dotted_order"] is None:
            data["dotted_order"] = self.make_dot_order(run_id=resolved_id)

    def _prepare_log_data(
        self,
        kwargs: _DynamicParamsKwargs,
        response_obj: object,
        start_time: object,
        end_time: object,
        credentials: LangsmithCredentialsObject,
    ):
        try:
            _litellm_params: Final = require_get(kwargs.get("litellm_params", {}) or {})
            fields: Final = self._extract_metadata_fields(
                require_get(_litellm_params.get("metadata", {}) or {}), credentials
            )
            # the proxy header fan-out mirrors one value into both keys, and LangSmith
            # rejects the whole ingest batch when run-body session_id is not an
            # existing tracer-session uuid
            if fields["session_id"] == fields["trace_id"]:
                fields["session_id"] = None
            verbose_logger.debug(
                "Langsmith Logging - project_name: %s, run_name %s", fields["project_name"], fields["run_name"]
            )

            payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)
            if payload is None:
                raise Exception("Error logging request payload. Payload=none.")

            metadata = payload["metadata"]
            extra_metadata: Final = self._build_extra_metadata(dict(metadata))
            inputs: Final = {**payload, "metadata": self._redact_metadata(dict(metadata))}
            outputs: Final = self._build_outputs_with_usage(payload)

            data: Final = {
                "name": fields["run_name"],
                "run_type": "llm",
                "inputs": inputs,
                "outputs": outputs,
                "session_name": fields["project_name"],
                "start_time": payload["startTime"],
                "end_time": payload["endTime"],
                "tags": payload["request_tags"],
                "extra": extra_metadata,
            }

            if payload["error_str"] is not None and payload["status"] == "failure":
                data["error"] = payload["error_str"]

            run_id: Final = fields["run_id"] or str(uuid.uuid4())
            lineage: Final = {
                **fields,
                "run_id": run_id,
                "dotted_order": fields["dotted_order"]
                or self._child_dotted_order(fields["trace_id"], fields["parent_run_id"], run_id),
            }
            parent_key: Final = ("parent_run_id",) if lineage["dotted_order"] else ()
            for key in ("id", *parent_key, "trace_id", "session_id", "dotted_order"):
                field_key = "run_id" if key == "id" else key
                if lineage[field_key]:
                    data[key] = lineage[field_key]

            self._ensure_required_ids(data, run_id)
            verbose_logger.debug("Langsmith Logging data on langsmith: %s", data)
            return data
        except Exception:
            raise

    def log_success_event(
        self, kwargs: _DynamicParamsKwargs, response_obj: object, start_time: object, end_time: object
    ):
        try:
            sampling_rate: Final = self._get_sampling_rate_to_use_for_request(kwargs=kwargs)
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

            credentials: Final = self._get_credentials_to_use_for_request(kwargs=kwargs)
            data: Final = self._prepare_log_data(
                kwargs=kwargs,
                response_obj=response_obj,
                start_time=start_time,
                end_time=end_time,
                credentials=credentials,
            )
            self._prepare_sync_flushes()
            self.log_queue.append(
                LangsmithQueueObject(
                    data=data,
                    credentials=credentials,
                )
            )
            verbose_logger.debug("Langsmith, event added to queue. Will flush in %s seconds...", self.flush_interval)

            if self._exit_deadline is not None:
                # Another exit hook logged this after ours ran, so nothing else would send it
                self._send_queue_sync(self._exit_deadline)
            elif len(self.log_queue) >= self.batch_size:
                self._send_batch()
            else:
                self._start_sync_flusher()

        except Exception:
            verbose_logger.exception("Langsmith Layer Error - log_success_event error")

    async def async_log_success_event(
        self, kwargs: _DynamicParamsKwargs, response_obj: object, start_time: object, end_time: object
    ):
        try:
            self._ensure_periodic_flush_task()
            sampling_rate: Final = self._get_sampling_rate_to_use_for_request(kwargs=kwargs)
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
            credentials: Final = self._get_credentials_to_use_for_request(kwargs=kwargs)
            data: Final = self._prepare_log_data(
                kwargs=kwargs,
                response_obj=response_obj,
                start_time=start_time,
                end_time=end_time,
                credentials=credentials,
            )
            self.log_queue.append(
                LangsmithQueueObject(
                    data=data,
                    credentials=credentials,
                )
            )
            verbose_logger.debug(
                "Langsmith logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            await self._flush_when_due()
        except Exception:
            verbose_logger.exception("Langsmith Layer Error - error logging async success event.")

    async def async_log_failure_event(
        self, kwargs: _DynamicParamsKwargs, response_obj: object, start_time: object, end_time: object
    ):
        try:
            self._ensure_periodic_flush_task()
            sampling_rate: Final = self._get_sampling_rate_to_use_for_request(kwargs=kwargs)
            random_sample: Final = random.random()
            if random_sample > sampling_rate:
                verbose_logger.info(
                    "Skipping Langsmith logging. Sampling rate=%s, random_sample=%s", sampling_rate, random_sample
                )
                return  # Skip logging
            verbose_logger.info("Langsmith Failure Event Logging!")
            credentials: Final = self._get_credentials_to_use_for_request(kwargs=kwargs)
            data: Final = self._prepare_log_data(
                kwargs=kwargs,
                response_obj=response_obj,
                start_time=start_time,
                end_time=end_time,
                credentials=credentials,
            )
            self.log_queue.append(
                LangsmithQueueObject(
                    data=data,
                    credentials=credentials,
                )
            )
            verbose_logger.debug(
                "Langsmith logging: queue length %s, batch size %s",
                len(self.log_queue),
                self.batch_size,
            )
            await self._flush_when_due()
        except Exception:
            verbose_logger.exception("Langsmith Layer Error - error logging async failure event.")

    async def async_send_batch(self):
        """
        Handles sending batches of runs to Langsmith

        self.log_queue contains LangsmithQueueObjects
            Each LangsmithQueueObject has the following:
                - "credentials" - credentials to use for the request (langsmith_api_key, langsmith_project, langsmith_base_url)
                - "data" - data to log on to langsmith for the request


        This function
         - groups the queue objects by credentials
         - loops through each unique credentials and sends batches to Langsmith


        This was added to support key/team based logging on langsmith
        """
        unsent: Final = deque(self._group_batches_by_credentials(self._take_queue_objects()).values())
        try:
            while unsent:
                await self._log_batch_on_langsmith(
                    credentials=unsent[0].credentials,
                    queue_objects=unsent[0].queue_objects,
                )
                unsent.popleft()
        finally:
            # asyncio.run cancels an upload when its loop closes, and a later call can still send those runs
            self._put_back(tuple(chain.from_iterable(batch_group.queue_objects for batch_group in unsent)))

    def _add_endpoint_to_url(self, url: str, endpoint: str, api_version: str = "/api/v1") -> str:
        if api_version not in url:
            url = f"{url.rstrip('/')}{api_version}"

        if url.endswith("/"):
            return f"{url}{endpoint}"
        return f"{url}/{endpoint}"

    def _batch_request(
        self, credentials: LangsmithCredentialsObject, queue_objects: Sequence[LangsmithQueueObject]
    ) -> tuple[str, str, dict[str, str]]:
        """The url, body and headers that log these runs"""
        langsmith_tenant_id: Final = credentials.get("LANGSMITH_TENANT_ID")
        url: Final = self._add_endpoint_to_url(credentials["LANGSMITH_BASE_URL"], "runs/batch")
        headers: Final = {
            "x-api-key": credentials["LANGSMITH_API_KEY"] or "",
            "Content-Type": "application/json",
            **({"x-tenant-id": langsmith_tenant_id} if langsmith_tenant_id else {}),
        }
        runs: Final = [queue_object["data"] for queue_object in queue_objects]
        verbose_logger.debug("Sending batch of %s runs to Langsmith", len(runs))
        if self.is_mock_mode:
            verbose_logger.debug("[LANGSMITH MOCK] Mock mode enabled - API calls will be intercepted")
        return url, json.dumps({"post": runs}, default=str, allow_nan=False), headers

    def _log_batch_response(self, response: httpx.Response, runs: int) -> None:
        response.raise_for_status()

        if response.status_code >= 300:
            verbose_logger.error("Langsmith Error: %s - %s", response.status_code, response.text)
        elif self.is_mock_mode:
            verbose_logger.debug("[LANGSMITH MOCK] Batch of %s runs successfully mocked", runs)
        else:
            verbose_logger.debug("Batch of %s runs successfully created", runs)

    async def _log_batch_on_langsmith(
        self,
        credentials: LangsmithCredentialsObject,
        queue_objects: Sequence[LangsmithQueueObject],
    ):
        """
        Logs a batch of runs to Langsmith
        sends runs to /batch endpoint for the given credentials

        Args:
            credentials: LangsmithCredentialsObject
            queue_objects: List[LangsmithQueueObject]

        Returns: None

        Raises: Does not raise an exception, will only verbose_logger.exception()
        """
        try:
            url, content, headers = self._batch_request(credentials, queue_objects)
            response: Final = await self.async_httpx_client.post(url=url, content=content, headers=headers)
            self._log_batch_response(response, len(queue_objects))
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("Langsmith HTTP Error: %s - %s", e.response.status_code, e.response.text)
        except Exception:
            verbose_logger.exception("Langsmith Layer Error - %s", traceback.format_exc())

    def _log_batch_sync(self, batch_group: BatchGroup, timeout: httpx.Timeout | None) -> bool:
        """Sends one batch without an event loop, and says whether sending it again could help"""
        try:
            url, content, headers = self._batch_request(batch_group.credentials, batch_group.queue_objects)
            response: Final = get_httpx_client().post(  # pyright: ignore[reportUnknownMemberType]  # its headers argument is a bare dict
                url=url, content=content, headers=headers, timeout=timeout
            )
            self._log_batch_response(response, len(batch_group.queue_objects))
        except httpx.HTTPStatusError as e:
            verbose_logger.exception("Langsmith HTTP Error: %s - %s", e.response.status_code, e.response.text)
            return e.response.status_code == 429 or e.response.status_code >= 500
        except httpx.UnsupportedProtocol:
            verbose_logger.exception("Langsmith Layer Error, the base URL needs http:// or https://")
        except (httpx.TransportError, litellm.Timeout):
            verbose_logger.exception("Langsmith Layer Error - %s", traceback.format_exc())
            return True
        except Exception:  # noqa: BLE001  # a tracing failure must not reach the caller or end the flush thread
            verbose_logger.exception("Langsmith Layer Error - %s", traceback.format_exc())
        return False

    def _group_batches_by_credentials(
        self, queue_objects: Sequence[LangsmithQueueObject] | None = None
    ) -> dict[CredentialsKey, BatchGroup]:
        """Groups queue objects by credentials using a proper key structure"""
        log_queue_by_credentials: Final[dict[CredentialsKey, BatchGroup]] = {}

        pending: Final[Sequence[LangsmithQueueObject]] = self.log_queue if queue_objects is None else queue_objects
        for queue_object in pending:
            credentials = queue_object["credentials"]
            # if credential missing, skip - log warning
            if credentials["LANGSMITH_API_KEY"] is None or credentials["LANGSMITH_PROJECT"] is None:
                verbose_logger.warning(
                    "Langsmith Logging - credentials missing - api_key: %s, project: %s",
                    credentials["LANGSMITH_API_KEY"],
                    credentials["LANGSMITH_PROJECT"],
                )
                continue
            key = CredentialsKey(
                api_key=credentials["LANGSMITH_API_KEY"],
                project=credentials["LANGSMITH_PROJECT"],
                base_url=credentials["LANGSMITH_BASE_URL"],
                tenant_id=credentials.get("LANGSMITH_TENANT_ID"),
            )

            if key not in log_queue_by_credentials:
                log_queue_by_credentials[key] = BatchGroup(credentials=credentials, queue_objects=[])

            log_queue_by_credentials[key].queue_objects.append(queue_object)

        return log_queue_by_credentials

    def _get_sampling_rate_to_use_for_request(self, kwargs: _DynamicParamsKwargs) -> float:
        standard_callback_dynamic_params: Final[StandardCallbackDynamicParams | None] = kwargs.get(
            "standard_callback_dynamic_params", None
        )
        sampling_rate: float = self.sampling_rate
        if standard_callback_dynamic_params is not None:
            _sampling_rate: Final = standard_callback_dynamic_params.get("langsmith_sampling_rate")
            if _sampling_rate is not None:
                sampling_rate = float(_sampling_rate)
        return sampling_rate

    def _get_credentials_to_use_for_request(self, kwargs: _DynamicParamsKwargs) -> LangsmithCredentialsObject:
        """
        Handles key/team based logging

        If standard_callback_dynamic_params are provided, use those credentials.

        Otherwise, use the default credentials.
        """
        standard_callback_dynamic_params: Final[StandardCallbackDynamicParams | None] = kwargs.get(
            "standard_callback_dynamic_params", None
        )
        if standard_callback_dynamic_params is None:
            return self.default_credentials
        api_key: Final = standard_callback_dynamic_params.get("langsmith_api_key", None)
        project: Final = standard_callback_dynamic_params.get("langsmith_project", None)
        base_url: Final = standard_callback_dynamic_params.get("langsmith_base_url", None)
        tenant_id: Final = standard_callback_dynamic_params.get("langsmith_tenant_id", None)
        if base_url is not None:
            return self.get_credentials_from_env(
                langsmith_api_key=api_key,
                langsmith_project=project,
                langsmith_base_url=base_url,
                langsmith_tenant_id=tenant_id,
                allow_env_credentials=False,
            )
        if api_key:
            # A key of its own belongs to its own workspace, so it never pairs with the constructor's host or tenant
            return self.get_credentials_from_env(
                langsmith_api_key=api_key, langsmith_project=project, langsmith_tenant_id=tenant_id
            )
        return self.get_credentials_from_env(
            langsmith_api_key=self._configured_api_key,
            langsmith_project=project or self._configured_project,
            langsmith_base_url=self._configured_base_url,
            langsmith_tenant_id=tenant_id or self._configured_tenant_id,
        )

    def _prepare_sync_flushes(self) -> None:
        """Synchronous logging has no periodic flush task, so what is left in the queue goes out at exit

        A forked child starts with a copy of the parent's queue, which the parent sends itself"""
        pid: Final = os.getpid()
        with self._queue_lock:
            if self._sync_pid == pid:
                return
            if self._sync_pid is not None:
                self.log_queue.clear()
                self._sync_flusher = None
            self._sync_pid = pid
        atexit.register(self._flush_at_exit)

    def _start_sync_flusher(self) -> None:
        """Starts the thread that sends partial batches, unless it is already running"""
        with self._queue_lock:
            if self._sync_flusher is not None:
                return
            flusher: Final = threading.Thread(target=self._flush_until_empty, name="langsmith-flush", daemon=True)
            try:
                flusher.start()
            except RuntimeError:
                verbose_logger.debug("Langsmith, the interpreter is exiting, so the exit flush sends the queue")
                return
            self._sync_flusher = flusher

    def _flush_until_empty(self) -> None:
        """Sends what is queued every flush_interval, for services that go quiet or never exit cleanly

        One thread per logger, however long LangSmith takes to answer"""
        while not self._exiting.wait(self.flush_interval):
            self._send_queue_sync()
            with self._queue_lock:
                # A run is queued before its caller asks for a flusher, so it is either seen here or starts a new one
                if not self.log_queue:
                    self._sync_flusher = None
                    return

    def _flush_at_exit(self) -> None:
        if self._sync_pid != os.getpid():
            return
        deadline: Final = time.monotonic() + EXIT_FLUSH_TIMEOUT_SECONDS
        self._exit_deadline = deadline
        flusher: Final = self._sync_flusher
        self._exiting.set()
        self._send_queue_sync(deadline)
        if flusher is not None:
            flusher.join(timeout=max(0.0, deadline - time.monotonic()))
        self._send_queue_sync(deadline)

    def _send_batch(self):
        """Sends the queued events and removes them from the queue"""
        try:
            asyncio.get_running_loop().create_task(self.flush_queue())
        except RuntimeError:
            self._send_queue_sync()

    def _send_queue_sync(self, deadline: float | None = None) -> None:
        """Sends the queue without an event loop, and keeps the runs that LangSmith could not take right now"""
        configured: Final = default_cached_client_timeout()
        for batch_group in self._group_batches_by_credentials(self._take_queue_objects()).values():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                verbose_logger.warning("Langsmith did not answer in time, %s runs lost", len(batch_group.queue_objects))
                continue
            timeout = (
                None
                if remaining is None
                else httpx.Timeout(
                    min(configured.read or remaining, remaining),
                    connect=min(configured.connect or remaining, remaining),
                )
            )
            if self._log_batch_sync(batch_group, timeout) and deadline is None:
                self._requeue(batch_group.queue_objects)

    def _requeue(self, queue_objects: Sequence[LangsmithQueueObject]) -> None:
        self._put_back(queue_objects)
        self._start_sync_flusher()

    def _put_back(self, queue_objects: Sequence[LangsmithQueueObject]) -> None:
        if not queue_objects:
            return
        with self._queue_lock:
            self.log_queue[:0] = queue_objects
            del self.log_queue[: max(0, len(self.log_queue) - self.max_queue_size)]

    async def _flush_when_due(self) -> None:
        if len(self.log_queue) >= self.batch_size:
            await self.flush_queue()
        elif len(self.log_queue) + self._runs_sent_early >= self.batch_size:
            # A slow upload already holds the flush lock, so this logging call returns while the rest of the batch uploads
            if self._batch_completing_flush is None or self._batch_completing_flush.done():
                self._batch_completing_flush = asyncio.create_task(self.flush_queue())
        elif (self._follow_up_flush is None or self._follow_up_flush.done()) and len(
            self.log_queue
        ) + self._runs_in_upload >= self.batch_size:
            # An upload takes its runs out of the queue first, so the runs logged during a full one are sent right after it
            self._follow_up_flush = asyncio.create_task(self._upload_queue(early=True))

    async def flush_queue(self) -> None:
        await self._upload_queue(early=False)

    async def _upload_queue(self, *, early: bool) -> None:
        async with self.flush_lock:
            # Runs a follow-up upload sent early still count toward the batch they were logged in
            sent_early: Final = self._runs_sent_early
            self._runs_sent_early = sent_early + len(self.log_queue) if early else 0
            if self.log_queue:
                self._runs_in_upload = len(self.log_queue) + (0 if early else sent_early)
                try:
                    await self.async_send_batch()
                finally:
                    self._runs_in_upload = 0
            self.last_flush_time = time.time()

    def _take_queue_objects(self) -> tuple[LangsmithQueueObject, ...]:
        with self._queue_lock:
            taken: Final = tuple(self.log_queue)
            del self.log_queue[: len(taken)]
            return taken

    def get_run_by_id(self, run_id: object) -> object:
        langsmith_api_key: Final = self.default_credentials["LANGSMITH_API_KEY"]
        langsmith_api_base: Final = self.default_credentials["LANGSMITH_BASE_URL"]
        langsmith_tenant_id: Final = self.default_credentials.get("LANGSMITH_TENANT_ID")

        url: Final = f"{langsmith_api_base}/runs/{run_id}"
        headers: Final = {"x-api-key": langsmith_api_key}
        if langsmith_tenant_id:
            headers["x-tenant-id"] = langsmith_tenant_id
        response: Final = litellm.module_level_client.get(
            url=url,
            headers=headers,
        )

        return _RUN_RESPONSE.validate_python(response.json())

    def _child_dotted_order(self, trace_id: object, parent_run_id: object, run_id: object) -> str | None:
        """LangSmith rejects a child run whose dotted_order does not run from its trace through its parent,
        and accepts one minted from the ids alone, so a caller that names only its parent and trace still nests."""
        if not trace_id or not parent_run_id:
            return None
        ancestors: Final = (trace_id,) if str(parent_run_id) == str(trace_id) else (trace_id, parent_run_id)
        return ".".join(self.make_dot_order(run_id=ancestor) for ancestor in (*ancestors, run_id))

    def make_dot_order(self, run_id: object):
        st: Final = datetime.now(timezone.utc)
        id_: Final = run_id
        return st.strftime("%Y%m%dT%H%M%S%fZ") + str(id_)
