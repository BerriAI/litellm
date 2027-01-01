from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import time
import traceback
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterable, Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NoReturn,
    Protocol,
    TypeAlias,
    cast,
    overload,
    runtime_checkable,
)

import anyio
import httpx
from openai._streaming import ServerSentEvent, SSEDecoder
from openai.types.responses import ResponseFunctionWebSearch
from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import TypeIs

import litellm
from litellm.constants import (
    EMPTY_MAPPING,
    LITELLM_MAX_STREAMING_DURATION_SECONDS,
    RESPONSES_API_DISCONNECT_DRAIN_TIMEOUT_SECONDS,
    RESPONSES_API_UNCLAIMED_STREAM_CLOSE_GRACE_SECONDS,
    RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY,
    STREAM_SSE_DONE_STRING,
)
from litellm.cost.shared.response_usage import served_service_tier
from litellm.exceptions import (
    MidStreamFallbackError,
    MissingResponsesMessageRoleError,
    RateLimitError,
)
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.core_helpers import (
    UPSTREAM_USAGE_COST,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    callable_of,
    error_status_code,
    get_provider_response_headers_from_hidden_params,
    int_of,
    process_response_headers,
    provider_reported_usage_cost,
    require_attributes,
    set_item,
    set_response_cost_in_hidden_params,
    stamp_litellm_bill_on_usage,
)
from litellm.litellm_core_utils.exception_mapping_utils import mapped_stream_exception, with_deployment_debug_info
from litellm.litellm_core_utils.hidden_params import PricedAtStreamEnd, served_from_cache
from litellm.litellm_core_utils.internal_call_metadata import (
    is_background_response,
    requests_background,
    without_budget_reservation,
)
from litellm.litellm_core_utils.litellm_logging import BilledRoundsDispatch, BilledRoundsSpend, UncachedPrice
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_response_utils.get_api_base import get_api_base
from litellm.litellm_core_utils.llm_response_utils.get_headers import provider_request_id_headers
from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
    update_response_metadata,
)
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import instruction_text
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_deadline_items
from litellm.litellm_core_utils.service_tier_utils import usage_with_service_tier
from litellm.litellm_core_utils.socket_logging import (
    forget_turn_give_backs,
    give_back_turn_reservations,
    keep_turn_reservations,
    track_socket_logging,
)
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.litellm_core_utils.token_counter import offload_token_count, usage_tokenizer_model
from litellm.llms.azure_ai.common_utils import AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY
from litellm.llms.base_llm.responses.codex_compat import is_codex_responses_lite_metadata_key
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.custom_httpx.stream_close import AsyncStreamCleanup, SyncStreamCleanup, close_async_stream
from litellm.llms.vertex_ai.gemini.web_search_calls import is_gemini_web_search_call
from litellm.responses.litellm_completion_transformation.missing_role import missing_message_role
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.utils import (
    ResponseAPILoggingUtils,
    ResponsesAPIRequestUtils,
    responses_api_response_keeping_valid_fields,
)
from litellm.types.integrations.custom_logger import converted_stream_requested
from litellm.types.llms.openai import (
    PART_UNION_TYPES,
    ErrorEventError,
    OutputTokensDetails,
    ResponseAPIUsage,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
    ResponsesToolUsage,
    WebSearchToolUsage,
    replayable_responses_input,
)
from litellm.types.responses.main import GenericResponseOutputItem, OutputText
from litellm.types.responses.streaming_websocket import (
    ResponsesWebSocketRequestDefaults,
    ResponsesWsTurnHistory,
    ResponsesWsTurnTokenReserver,
)
from litellm.types.utils import CallTypes, LlmProviders, ModelResponse
from litellm.utils import (
    async_post_call_success_deployment_hook,
    get_base_model_from_metadata,
    responses_input_without_foreign_thought_signatures,
)

if TYPE_CHECKING:
    from litellm.caching.caching_handler import LLMCachingHandler
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.responses.streaming_websocket import (
        PresidioGuardrailCallback,
        ResponsesBackendWebSocket,
        ResponsesClientWebSocket,
        ResponsesWsFrameQuotaSettlement,
        ResponsesWsQuotaRefund,
    )
    from litellm.types.router import LiteLLM_Params


class ProjectQuotaCallback(Protocol):
    async def enforce_project_io_token_quota_for_frame(
        self,
        user_api_key_dict: UserAPIKeyAuth | None,
        requested_model: str | None,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
    ) -> ResponsesWsFrameQuotaSettlement | None: ...


class TokenLimitCallback(Protocol):
    async def enforce_token_limits_for_frame(
        self, user_api_key_dict: UserAPIKeyAuth, requested_model: str | None
    ) -> None: ...


@lru_cache(maxsize=1)
def get_openai_response_types():
    from litellm.types.llms import openai as openai_types

    return openai_types


_get_openai_response_types = get_openai_response_types


def _is_json_object(value: object) -> TypeIs[dict[str, object]]:  # guard-ok: trivial isinstance; JSON keys are str
    return isinstance(value, dict)


def _is_json_array(value: object) -> TypeIs[list[object]]:  # guard-ok: trivial isinstance narrowing
    return isinstance(value, list)


def _optional_str(value: object) -> str | None:
    """Keep a JSON payload entry only when it is a string, since the wire format is caller-controlled."""
    return value if isinstance(value, str) else None


def _json_array_or_empty(value: object) -> Sequence[object]:
    """Narrow a JSON payload entry that the caller iterates, tolerating a missing or malformed value."""
    return value if _is_json_array(value) else ()


def _is_str_mapping(value: object) -> TypeIs[dict[str, str]]:  # guard-ok: verifies every value is str
    return _is_json_object(value) and all(isinstance(item, str) for item in value.values())


class _MutableJsonObject(Protocol):
    @overload
    def get(self, key: str, /) -> object | None: ...
    @overload
    def get(self, key: str, default: object, /) -> object: ...
    def __getitem__(self, key: str, /) -> object: ...
    def __setitem__(self, key: str, value: object, /) -> None: ...
    def __contains__(self, key: object, /) -> bool: ...
    def items(self) -> Iterable[tuple[str, object]]: ...


class _GetsLitellmParams(Protocol):
    def __call__(self, key: str, default: Mapping[str, object], /) -> LiteLLM_Params: ...


class _GetsByKey(Protocol):
    def get(self, key: str, /) -> object: ...


class _TerminalEvent(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class _PostStreamingDeploymentHook(Protocol):
    def __call__(
        self,
        *,
        request_data: Mapping[str, object],
        response_chunk: ResponsesAPIStreamingResponse,
        call_type: CallTypes | None,
    ) -> Awaitable[ResponsesAPIStreamingResponse | None]: ...


@runtime_checkable
class _HasPostStreamingDeploymentHook(Protocol):
    async_post_call_streaming_deployment_hook: _PostStreamingDeploymentHook


def _typed_gets_litellm_params(fn: _GetsLitellmParams) -> _GetsLitellmParams:
    return fn


_SHOULD_STORE_RESULT_IN_CACHE_ATTR: Final = "_should_store_result_in_cache"
_UNMASK_PII_TEXT_ATTR: Final = "_unmask_pii_text"
_DECODED_JSON: Final = TypeAdapter(object)
_HIDDEN_PARAMS: Final = TypeAdapter(dict[str, object])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


def _required_attribute(source: object, name: str) -> object:
    return attribute_or_none(require_attributes(source, object, name), name)


def _load_json_object(payload: str | bytes) -> dict[str, object]:
    """Parse a JSON payload that the caller consumes as an object."""
    decoded: Final = _load_json_value(payload)
    if _is_json_object(decoded):
        return decoded
    return _JSON_OBJECT.validate_python(require_attributes(decoded, _GetsByKey, "get"))


def _load_json_value(payload: str | bytes) -> object:
    """Parse a JSON payload whose top-level shape the caller narrows itself."""
    return _DECODED_JSON.validate_python(json.loads(payload))


def _model_id_from_metadata(litellm_metadata: Mapping[str, object] | None) -> str | None:
    model_info: Final = litellm_metadata.get("model_info") if litellm_metadata else None
    model_id: Final = model_info.get("id") if _is_json_object(model_info) else None
    return model_id if isinstance(model_id, str) else None


def _log_background_task_failure(task: asyncio.Task[object], *, task_name: str) -> None:
    if task.cancelled():
        return
    exception: Final = task.exception()
    if exception is not None:
        verbose_logger.error("%s failed: %s", task_name, exception)


_PENDING_LOGGING_TASKS: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: strong refs to pending logging tasks


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


async def _finish_even_if_cancelled(work: Awaitable[None]) -> None:
    task: Final = asyncio.ensure_future(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        _ = await asyncio.wait((task,))
        raise


def spawn_logging_task(
    running_loop: asyncio.AbstractEventLoop, coroutine: Coroutine[object, object, object], *, task_name: str
) -> asyncio.Task[object]:
    task: Final = running_loop.create_task(track_socket_logging(coroutine))
    _PENDING_LOGGING_TASKS.add(task)
    task.add_done_callback(_PENDING_LOGGING_TASKS.discard)
    task.add_done_callback(lambda done: _log_background_task_failure(done, task_name=task_name))
    return task


_UNCLAIMED_STREAM_CLOSES: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: stdlib strong-ref set for rooted tasks


def _spawn_rooted(coroutine: Coroutine[object, object, None]) -> asyncio.Task[None]:
    task: Final = asyncio.get_running_loop().create_task(coroutine)
    _UNCLAIMED_STREAM_CLOSES.add(task)
    task.add_done_callback(_UNCLAIMED_STREAM_CLOSES.discard)
    return task


async def drain_logging_tasks(timeout: float = 5.0) -> None:
    # A task that finished as its loop closed never ran its discard callback, and a
    # task from another loop cannot be awaited here: forget both, wait on the rest.
    running_loop: Final = asyncio.get_running_loop()
    stale: Final = {task for task in _PENDING_LOGGING_TASKS if task.done() or task.get_loop() is not running_loop}
    _PENDING_LOGGING_TASKS.difference_update(stale)
    if not _PENDING_LOGGING_TASKS:
        return
    _, pending = await asyncio.wait(tuple(_PENDING_LOGGING_TASKS), timeout=timeout)
    if pending:
        verbose_logger.warning("Timed out draining logging tasks on shutdown: %d tasks still alive", len(pending))


_ERROR_CODE_HTTP_STATUS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "server_error": 500,
        "rate_limit_exceeded": 429,
        "insufficient_quota": 429,
        "resource_unavailable": 429,
        "flex_unavailable": 429,
        "vector_store_timeout": 504,
        "invalid_prompt": 400,
        "invalid_image": 400,
        "invalid_image_format": 400,
        "invalid_base64_image": 400,
        "invalid_image_url": 400,
        "image_too_large": 400,
        "image_too_small": 400,
        "image_parse_error": 400,
        "image_content_policy_violation": 400,
        "invalid_image_mode": 400,
        "image_file_too_large": 400,
        "unsupported_image_media_type": 400,
        "empty_image_file": 400,
        "failed_to_download_image": 400,
        "image_file_not_found": 400,
        "invalid_request_error": 400,
        "InvalidParameter": 400,
        "invalid_api_key": 401,
        "context_length_exceeded": 400,
        "content_policy_violation": 400,
        "cyber_policy": 400,
        "model_not_found": 400,
    }
)


def _error_event_fields(error_obj: object) -> tuple[str, str | None, str | None]:
    if _is_json_object(error_obj):
        raw_message = error_obj.get("message")
        raw_type = error_obj.get("type")
        raw_code = error_obj.get("code")
    elif error_obj is not None:
        raw_message = getattr(error_obj, "message", None)
        raw_type = getattr(error_obj, "type", None)
        raw_code = getattr(error_obj, "code", None)
    else:
        raw_message = None
        raw_type = None
        raw_code = None
    message: Final = str(raw_message) if raw_message is not None else "Response API in-stream error"
    error_type: Final = raw_type if isinstance(raw_type, str) else None
    code: Final = str(raw_code) if isinstance(raw_code, (str, int)) and not isinstance(raw_code, bool) else None
    return message, error_type, code


def _status_code_for_error_field(field: str) -> int | None:
    if field.isdecimal() and 400 <= int(field) <= 599:
        return int(field)
    return _ERROR_CODE_HTTP_STATUS.get(field)


def _status_code_for_error_fields(error_type: str | None, error_code: str | None) -> int:
    fields: Final = tuple(field for field in (error_code, error_type) if field is not None)
    if any(field.startswith("rate_limit") or field == "insufficient_quota" for field in fields):
        return 429
    return next((status for status in map(_status_code_for_error_field, fields) if status is not None), 500)


def stream_error_status_and_message(error_obj: object) -> tuple[int, str]:
    message, error_type, error_code = _error_event_fields(error_obj)
    return _status_code_for_error_fields(error_type, error_code), message


def _provider_error_fields(error_obj: object) -> Mapping[str, object]:
    if isinstance(error_obj, ErrorEventError):
        return error_obj.model_dump(exclude_none=True)
    return error_obj if _is_json_object(error_obj) else {}


def map_stream_error_to_exception(
    error_obj: object,
    model: str,
    custom_llm_provider: str,
    headers: httpx.Headers | None = None,
    logging_obj: LiteLLMLoggingObj | None = None,
) -> Exception:
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    error_message, error_type, error_code = _error_event_fields(error_obj)
    status_code: Final = _status_code_for_error_fields(error_type, error_code)
    error_fields: Final = {"message": error_message, "type": error_type, "code": error_code}
    provider_exception: Final = BaseLLMException(
        status_code=status_code,
        message=f"Error code: {status_code} - {json.dumps({'error': error_fields})}",
        body={**_provider_error_fields(error_obj), **error_fields},
        headers=headers,
    )
    return _mapped_exception(provider_exception, model, custom_llm_provider, logging_obj)


def _logged_litellm_params(logging_obj: LiteLLMLoggingObj | None) -> object:
    return (
        None
        if logging_obj is None
        else _typed_gets_litellm_params(logging_obj.model_call_details.get)("litellm_params", {})
    )


def _mapped_exception(
    original_exception: Exception,
    model: str,
    custom_llm_provider: str,
    logging_obj: LiteLLMLoggingObj | None,
) -> Exception:
    return mapped_stream_exception(original_exception, model, custom_llm_provider, _logged_litellm_params(logging_obj))


def _event_field(event: object, name: str) -> object:
    return event.get(name) if _is_json_object(event) else getattr(event, name, None)


def _is_error_field_value(value: object) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _error_event_error_object(event: object) -> object:
    nested_error: Final = _event_field(event, "error")
    if nested_error is not None:
        return nested_error
    return {
        field: value
        for field in ("message", "code", "param")
        if _is_error_field_value(value := _event_field(event, field))
    }


def _mid_stream_fallback_eligible(mapped_exception: Exception) -> bool:
    if isinstance(mapped_exception, litellm.ContentPolicyViolationError):
        return True
    status_code: Final = getattr(mapped_exception, "status_code", None)
    return not isinstance(status_code, int) or status_code >= 500 or status_code == 429


PRE_OUTPUT_LIFECYCLE_EVENT_TYPES: Final = frozenset({"response.created", "response.in_progress", "response.queued"})
SEQUENCE_NUMBER_STAMPED_ON_EMISSION: Final = -1
_BILLED_TERMINAL_EVENT_TYPES: Final = (
    ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
    ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
    ResponsesAPIStreamEvents.RESPONSE_FAILED,
)


@dataclass(frozen=True, slots=True)
class _UsageEstimate:
    usage: ResponseAPIUsage | None


class UsageEstimator(Protocol):
    def __call__(
        self,
        model: str,
        request_input: object,
        responses_api_request: Mapping[str, object],
        generated_text: str,
        *,
        generated_reasoning: str,
        use_default_image_token_count: bool,
    ) -> ResponseAPIUsage | None: ...


_RESPONSES_CALL_TYPES: Final = frozenset((CallTypes.responses.value, CallTypes.aresponses.value))


class BaseResponsesAPIStreamingIterator:
    """
    Base class for streaming iterators that process responses from the Responses API.

    This class contains shared logic for both synchronous and asynchronous iterators.
    """

    _pending_logging_tasks: tuple[asyncio.Task[object], ...] = ()
    _started_tool_call: bool = False
    _earlier_rounds_spend: BilledRoundsSpend | None = None
    _replays_stored_stream: bool = False
    _caches_incomplete_response: bool = False
    _relayed_web_search_calls: tuple[ResponseFunctionWebSearch, ...] = ()

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        responses_api_provider_config: BaseResponsesAPIConfig | None,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: dict[str, object] | None = None,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,
        call_type: str | None = None,
        *,
        estimate_usage: UsageEstimator | None = None,
    ):
        self.response = response
        self.model = model
        self._estimate_usage: Final = estimate_usage or _estimate_usage_safely
        self._usage_estimate: _UsageEstimate | None = None
        self.logging_obj = logging_obj
        self.finished = False
        self.responses_api_provider_config = responses_api_provider_config
        self.completed_response: ResponsesAPIStreamingResponse | None = None
        self.start_time = getattr(logging_obj, "start_time", datetime.now())
        self._failure_handled = False  # Track if failure handler has been called
        self._yielded_first_chunk = False
        self._output_started = False
        self._generated_content = ""
        self._generated_tool_arguments = ""
        self._generated_reasoning_parts: Final[list[str]] = []  # mutable-ok: append-only reasoning buffer
        self._generated_reasoning_chars = 0
        self._created_response: ResponsesAPIResponse | None = None
        self._completed_response_cached = False
        self._completed_response_logged = False
        self._reading_on_after_consumer_left = False
        self._ended_in_a_failed_response = False
        self._success_handed_to_logging = False
        self._completed_response_cache_hit: bool | None = None
        self._persist_completed_response_before_logging = True
        self._stream_created_time: float = time.time()

        # track request context for hooks
        self.litellm_metadata = litellm_metadata
        self.custom_llm_provider = custom_llm_provider
        self.request_data: dict[str, object] = request_data or {}
        self.call_type: str | None = call_type

        # set hidden params for response headers (e.g., x-litellm-model-id)
        # This matches the stream wrapper in litellm/litellm_core_utils/streaming_handler.py
        _api_base: Final = get_api_base(
            model=model or "",
            optional_params=_typed_gets_litellm_params(self.logging_obj.model_call_details.get)("litellm_params", {}),
        )
        self._hidden_params: dict[str, object] = {
            "model_id": _model_id_from_metadata(litellm_metadata),
            "api_base": _api_base,
            "custom_llm_provider": custom_llm_provider,
        }
        self._hidden_params["additional_headers"] = process_response_headers(
            self.response.headers or {}
        )  # GUARANTEE OPENAI HEADERS IN RESPONSE
        self._raw_response_headers: Mapping[str, str] = MappingProxyType(dict(self.response.headers or {}))

    def _check_max_streaming_duration(self) -> None:
        """Raise litellm.Timeout if the stream has exceeded LITELLM_MAX_STREAMING_DURATION_SECONDS."""
        if LITELLM_MAX_STREAMING_DURATION_SECONDS is None:
            return
        elapsed: Final = time.time() - self._stream_created_time
        if elapsed > LITELLM_MAX_STREAMING_DURATION_SECONDS:
            raise litellm.Timeout(
                message=f"Stream exceeded max streaming duration of {LITELLM_MAX_STREAMING_DURATION_SECONDS}s (elapsed {elapsed:.1f}s)",
                model=self.model or "",
                llm_provider=self.custom_llm_provider or "",
            )

    def _process_chunk(self, chunk: str) -> ResponsesAPIStreamingResponse | None:
        """Process a single chunk of data from the stream"""
        event: Final = self._read_chunk(chunk)
        return None if event is None else self._settled(event)

    def _read_chunk(self, chunk: str) -> ResponsesAPIStreamingResponse | None:
        if not chunk:
            return None

        # NOTE: ``SSEDecoder`` already strips the SSE ``data:`` field prefix, so
        # the value passed in here is the raw field content. Do not re-run
        # ``_strip_sse_data_from_chunk`` on it — doing so would incorrectly mangle
        # payloads whose actual JSON value happens to start with ``data:``.

        # Handle "[DONE]" marker
        if chunk == STREAM_SSE_DONE_STRING:
            self.finished = True
            return None

        if self.logging_obj.completion_start_time is None:
            self.logging_obj.update_completion_start_time(completion_start_time=datetime.now())

        try:
            # Parse the JSON chunk
            parsed_chunk: Final = _load_json_value(chunk)

            # Format as ResponsesAPIStreamingResponse
            if _is_json_object(parsed_chunk):
                if self.responses_api_provider_config is None:
                    raise ValueError("responses_api_provider_config is required to process live streaming chunks")
                typed_chunk: Final = (
                    parsed_chunk
                    if parsed_chunk.get("type") is not None or "error" not in parsed_chunk
                    else {
                        "sequence_number": SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
                        **parsed_chunk,
                        "type": ResponsesAPIStreamEvents.ERROR.value,
                    }
                )
                tool_input_fix: Final = _string_tool_input_fix(typed_chunk)
                transformed_chunk: Final = self.responses_api_provider_config.transform_streaming_response(
                    model=self.model,
                    parsed_chunk={**typed_chunk, **tool_input_fix} if tool_input_fix else typed_chunk,
                    logging_obj=self.logging_obj,
                )
                affinity_model_id: Final = ResponsesAPIRequestUtils.affinity_model_id(self.litellm_metadata)
                openai_responses_api_chunk: Final = (
                    transformed_chunk
                    if affinity_model_id is None
                    else ResponsesAPIRequestUtils.encode_stream_event_for_affinity(transformed_chunk, affinity_model_id)
                )

                # Only when the SSE JSON carries a response body (delta events do not).
                # Using getattr(..., "response") alone is unsafe with Mocks: they synthesize a
                # truthy child Mock for any attribute, which breaks tests and is wrong on stream.
                if "response" in parsed_chunk:
                    response_object: Final[ResponsesAPIResponse | None] = getattr(
                        openai_responses_api_chunk, "response", None
                    )
                    if response_object is not None:
                        response: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                            responses_api_response=response_object,
                            litellm_metadata=self.litellm_metadata,
                            custom_llm_provider=self.custom_llm_provider,
                        )
                        setattr(openai_responses_api_chunk, "response", response)

                # Encode container_id on streaming events so proxy/UI follow-ups route correctly
                _event_type: Final = getattr(openai_responses_api_chunk, "type", None)
                self._record_generated_output(openai_responses_api_chunk)
                if _event_type in _CLIENT_RUN_TOOL_ARGUMENTS_DELTA_EVENTS:
                    self._started_tool_call = True
                _stream_model_id: Final = _model_id_from_metadata(self.litellm_metadata)
                if _event_type in (
                    ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                ):
                    _item: Final[object] = getattr(openai_responses_api_chunk, "item", None)
                    if getattr(_item, "type", None) in _CLIENT_RUN_TOOL_CALL_ITEM_TYPES:
                        self._started_tool_call = True
                    if _item is not None:
                        ResponsesAPIRequestUtils.encode_container_id_on_output_item(
                            item=_item,
                            custom_llm_provider=self.custom_llm_provider,
                            model_id=_stream_model_id,
                        )
                elif _event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED:
                    _annotation: Final[object] = getattr(openai_responses_api_chunk, "annotation", None)
                    if _annotation is not None:
                        ResponsesAPIRequestUtils.encode_container_id_on_output_item(
                            item=_annotation,
                            custom_llm_provider=self.custom_llm_provider,
                            model_id=_stream_model_id,
                        )
                elif _event_type == ResponsesAPIStreamEvents.CONTENT_PART_DONE:
                    _part: Final[PART_UNION_TYPES | Mapping[str, object] | None] = getattr(
                        openai_responses_api_chunk, "part", None
                    )
                    if _part is not None:
                        if isinstance(_part, dict):
                            ResponsesAPIRequestUtils.encode_container_ids_in_annotations(
                                _part.get("annotations"),
                                self.custom_llm_provider,
                                _stream_model_id,
                            )
                        else:
                            ResponsesAPIRequestUtils.encode_container_ids_in_annotations(
                                getattr(_part, "annotations", None),
                                self.custom_llm_provider,
                                _stream_model_id,
                            )

                _chunk_type: Final = getattr(openai_responses_api_chunk, "type", None)
                openai_types = get_openai_response_types()
                if _chunk_type == openai_types.ResponsesAPIStreamEvents.RESPONSE_CREATED:
                    _created: Final[object] = getattr(openai_responses_api_chunk, "response", None)
                    if isinstance(_created, ResponsesAPIResponse):
                        self._created_response = _created

                return openai_responses_api_chunk

            return None
        except json.JSONDecodeError:
            # If we can't parse the chunk, continue
            return None
        except Exception as e:
            # Trigger failure hooks before re-raising
            # This ensures failures are logged even when _process_chunk is called directly
            self._handle_failure(e)
            raise

    def _settled(self, event: ResponsesAPIStreamingResponse) -> ResponsesAPIStreamingResponse:
        chunk_type: Final[object] = getattr(event, "type", None)
        if chunk_type not in _BILLED_TERMINAL_EVENT_TYPES:
            return event
        try:
            return self._settle_terminal_event(event, chunk_type)
        except Exception as e:
            self._handle_failure(e)
            raise

    def _settle_terminal_event(
        self, event: ResponsesAPIStreamingResponse, chunk_type: object
    ) -> ResponsesAPIStreamingResponse:
        response_obj: Final[object] = getattr(event, "response", None)
        estimate_wanted: Final = not self._replays_stored_stream and chunk_type in (
            ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        )
        billed_response: Final[ResponsesAPIResponse | None] = _billed_terminal_response(
            response_obj, lambda: self._terminal_usage_estimate() if estimate_wanted else None
        )
        terminal_chunk: Final = (
            event
            if billed_response is None or billed_response is response_obj
            else event.model_copy(update={"response": billed_response})
        )
        self.completed_response = terminal_chunk
        stamp_responses_usage_cost(billed_response, self.logging_obj, self._raw_response_headers)

        if chunk_type == ResponsesAPIStreamEvents.RESPONSE_FAILED:
            self._handle_logging_failed_response()
        else:
            self._handle_logging_completed_response()

        return _served_as_the_provider_sent_it(terminal_chunk, response_obj)

    def _terminal_needs_usage_estimate(self, event: ResponsesAPIStreamingResponse) -> bool:
        chunk_type: Final[object] = getattr(event, "type", None)
        response: Final = _event_field(event, "response")
        if chunk_type not in _BILLED_TERMINAL_EVENT_TYPES or response is None:
            return False
        usage: Final = _event_field(response, "usage")
        if usage is None:
            return chunk_type != ResponsesAPIStreamEvents.RESPONSE_FAILED
        return ResponseAPILoggingUtils.usage_counts_need_estimate(usage)

    async def _estimate_terminal_usage_off_loop(self, event: ResponsesAPIStreamingResponse) -> None:
        if not self._terminal_needs_usage_estimate(event):
            return
        chunk_type: Final[object] = getattr(event, "type", None)
        self._usage_estimate = _UsageEstimate(
            await offload_token_count(self._estimate_terminal_usage)(
                failed=chunk_type == ResponsesAPIStreamEvents.RESPONSE_FAILED
            )
        )

    def _terminal_usage_estimate(self) -> ResponseAPIUsage | None:
        stored: Final = self._usage_estimate
        if stored is not None:
            return stored.usage
        estimate: Final = _UsageEstimate(self._estimate_terminal_usage(failed=self._ended_in_a_failed_response))
        if self.completed_response is not None:
            self._usage_estimate = estimate
        return estimate.usage

    def _usage_estimate_for_missing_counts(self) -> ResponseAPIUsage:
        return self._terminal_usage_estimate() or ResponseAPIUsage(input_tokens=0, output_tokens=0, total_tokens=0)

    def _estimate_terminal_usage(self, *, failed: bool) -> ResponseAPIUsage | None:
        if self._replays_stored_stream:
            return None
        return self._estimate_usage(
            self.model or "",
            self.request_data.get("input"),
            self.request_data,
            self._generated_content + self._generated_tool_arguments,
            generated_reasoning=self._generated_reasoning,
            use_default_image_token_count=failed,
        )

    def _deferred_price(self, response: ResponsesAPIResponse) -> UncachedPrice:
        if self._completed_response_cache_hit:
            return UncachedPrice(0.0, None)
        return self.logging_obj.uncached_price(response)

    def _deferred_logging_dispatch(
        self, logging_coroutine: Coroutine[object, object, None], logging_response: object
    ) -> BilledRoundsDispatch | Coroutine[object, object, None]:
        response: Final[object] = getattr(logging_response, "response", None)
        if not isinstance(response, ResponsesAPIResponse):
            return logging_coroutine
        price: Final = self._deferred_price(response)
        usage: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response.usage)
        spend: Final = BilledRoundsSpend(
            usage_with_service_tier(usage, served_service_tier(response, usage)),
            price.cost or 0.0,
            price.cost_breakdown,
        )
        return BilledRoundsDispatch(logging_coroutine, spend)

    def _log_completed_response(self, *, is_async: bool) -> None:
        if self._completed_response_logged:
            return
        self._completed_response_logged = True

        if self._persist_completed_response_before_logging:
            self._persist_completed_response_to_cache(is_async=is_async)

        logging_response: Final[object] = self._with_missing_usage_counts_filled(_logging_copy(self.completed_response))
        self._restore_provider_response_headers(logging_response)

        end_time: Final = datetime.now()
        if is_async:
            logging_coroutine: Final = self.logging_obj.dispatch_success_handlers(
                logging_response,
                start_time=self.start_time,
                end_time=end_time,
                cache_hit=self._completed_response_cache_hit,
                prefer_async_handlers=True,
            )
            deferred_dispatch_armed: Final = getattr(self.logging_obj, "_on_deferred_stream_complete", None) is not None
            if deferred_dispatch_armed:
                # End-of-stream guardrail scans write guardrail_information after
                # the terminal event; dispatching now would snapshot metadata early.
                self.logging_obj._deferred_stream_complete_args = (
                    self._deferred_logging_dispatch(logging_coroutine, logging_response),
                )
            else:
                spawn_logging_task(
                    asyncio.get_running_loop(), logging_coroutine, task_name="Responses stream success logging"
                )
        else:
            run_async_function(
                async_function=self.logging_obj.async_success_handler,
                result=logging_response,
                start_time=self.start_time,
                end_time=end_time,
                cache_hit=self._completed_response_cache_hit,
            )
            executor.submit(
                self.logging_obj.success_handler,
                result=logging_response,
                cache_hit=self._completed_response_cache_hit,
                start_time=self.start_time,
                end_time=end_time,
            )
        self._success_handed_to_logging = True
        self._run_post_success_hooks(end_time=end_time)

    def _with_missing_usage_counts_filled(self, event: object) -> object:
        response: Final[object] = getattr(event, "response", None)
        if not isinstance(event, BaseModel) or not isinstance(response, ResponsesAPIResponse):
            return event
        filled: Final = self.usage_with_missing_counts_filled(response.usage)
        if filled is None:
            return event
        return event.model_copy(update={"response": response.model_copy(update={"usage": filled})})

    def usage_with_missing_counts_filled(self, usage: object) -> ResponseAPIUsage | None:
        fields: Final = as_str_mapping(usage)
        if fields is None or _converts_to_chat_usage(fields):
            return None
        return self._filled_usage(fields)

    def _filled_usage(self, usage: object) -> ResponseAPIUsage | None:
        return ResponseAPILoggingUtils.usage_with_missing_counts_filled(usage, self._usage_estimate_for_missing_counts)

    def _restore_provider_response_headers(self, logging_response: object) -> None:
        """Re-apply the provider's response headers to the copy handed to logging callbacks.

        ``model_validate(model_dump())`` in ``_logging_copy`` drops pydantic private attributes, so the
        ``_hidden_params`` the provider transform set on the nested response are lost. Returns early
        when the event was not a pydantic model and logging got the original, so logging-only state
        never lands on the object the caller is iterating.
        """
        if logging_response is self.completed_response:
            return
        target: Final[object] = getattr(logging_response, "response", None)
        if not isinstance(target, ResponsesAPIResponse):
            return
        existing: Final[Mapping[str, object]] = target.hidden_params
        source_hidden: Final[object] = getattr(
            getattr(self.completed_response, "response", None), "_hidden_params", None
        )
        source: Final[Mapping[str, object]] = (
            _HIDDEN_PARAMS.validate_python(source_hidden) if isinstance(source_hidden, Mapping) else {}
        )
        processed: Final[object] = source.get("additional_headers") or self._hidden_params.get("additional_headers")
        raw: Final[object] = source.get("headers") or self._raw_response_headers
        headers: Final[Mapping[str, object]] = processed if isinstance(processed, Mapping) else EMPTY_MAPPING
        raw_headers: Final[Mapping[str, object]] = raw if isinstance(raw, Mapping) else EMPTY_MAPPING
        # rebuild by value and let existing keys win: sharing the source dicts would alias what the proxy
        # splats into the client's HTTP headers, and copying non-header keys would carry response_cost
        target.hidden_params = {
            "additional_headers": {**headers},
            "headers": {**raw_headers},
            **_stamped_bill_hidden_params(source),
            **{key: source[key] for key in (AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY,) if key in source},
            **existing,
        }

    def _handle_logging_completed_response(self):
        """Base implementation - should be overridden by subclasses"""

    def _handle_logging_failed_response(self):
        """
        Handle logging for RESPONSE_FAILED events by routing to failure handlers.

        Unlike _handle_logging_completed_response (which calls success handlers),
        this constructs an exception from the response error and routes to
        async_failure_handler / failure_handler so logging integrations correctly
        record the call as failed.
        """
        response_obj: Final[ResponsesAPIResponse | None] = (
            getattr(self.completed_response, "response", None) if self.completed_response else None
        )
        error_info: Final = getattr(response_obj, "error", None) if response_obj else None
        self._ended_in_a_failed_response = True
        self._record_failed_response_usage(response_obj)
        self._handle_failure(self._map_error_event_exception(error_info))

    def _record_failed_response_usage(self, response_obj: ResponsesAPIResponse | None) -> None:
        if response_obj is None or self.logging_obj is None:
            return
        reported_usage: Final[object] = getattr(response_obj, "usage", None)
        validated_usage: Final = _usage_as_model(reported_usage)
        usage_obj: Final = validated_usage or self._filled_usage(reported_usage)
        if usage_obj is None:
            return
        try:
            chat_usage: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage_obj)
        except (TypeError, ValueError) as usage_error:
            verbose_logger.debug(
                "could not record usage for failed responses stream: %s",
                usage_error,
            )
            return
        failed_usage: Final = usage_with_service_tier(chat_usage, served_service_tier(response_obj, None))
        priced: Final = (
            response_obj if validated_usage is not None else response_obj.model_copy(update={"usage": usage_obj})
        )
        failed_cost: Final = self.logging_obj.response_cost_calculator(result=priced) or 0.0
        if self._earlier_rounds_spend is None:
            self.logging_obj.model_call_details["combined_usage_object"] = failed_usage
            self.logging_obj.model_call_details["response_cost"] = failed_cost
            return
        self.logging_obj.record_failure_after_earlier_rounds(self._earlier_rounds_spend, failed_usage, failed_cost)

    def bill_failure_after_earlier_rounds(self, earlier: BilledRoundsSpend) -> None:
        self._earlier_rounds_spend = earlier

    def _map_error_event_exception(self, error_obj: object) -> Exception:
        return map_stream_error_to_exception(
            error_obj,
            self.model or "",
            self.custom_llm_provider or "",
            headers=provider_request_id_headers(self._raw_response_headers),
            logging_obj=self.logging_obj,
        )

    def _maybe_raise_for_error_event(self, result: object) -> None:
        chunk_type: Final = getattr(result, "type", None)
        if chunk_type not in ("error", "response.failed"):
            return

        error_obj: Final[object] = (
            getattr(getattr(result, "response", None), "error", None)
            if chunk_type == "response.failed"
            else _error_event_error_object(result)
        )

        mapped_exception: Final = self._map_error_event_exception(error_obj)
        if not _mid_stream_fallback_eligible(mapped_exception):
            raise mapped_exception
        mapped_status: Final[object] = getattr(mapped_exception, "status_code", None)
        raise MidStreamFallbackError(
            message=str(mapped_exception),
            model=self.model or "",
            llm_provider=self.custom_llm_provider or "",
            original_exception=mapped_exception,
            response=httpx.Response(
                status_code=int_of(mapped_status) if mapped_status is not None else 503,
                headers=provider_request_id_headers(self._raw_response_headers),
                request=httpx.Request(method="POST", url=f"https://{self.custom_llm_provider or ''}.com/v1/"),
            ),
            generated_content=self._generated_content,
            is_pre_first_chunk=not self._yielded_first_chunk,
        )

    def _get_completed_response_object(self) -> ResponsesAPIResponse | None:
        openai_types: Final = get_openai_response_types()
        completed_response: Final = self.completed_response
        if isinstance(completed_response, openai_types.ResponsesAPIResponse):
            return completed_response

        response_obj: Final = getattr(completed_response, "response", None)
        if isinstance(response_obj, openai_types.ResponsesAPIResponse):
            return response_obj

        return None

    def _response_for_cache(self, response_obj: ResponsesAPIResponse) -> ResponsesAPIResponse:
        return response_obj

    def _persist_completed_response_to_cache(self, *, is_async: bool) -> None:
        if self._completed_response_cached:
            return

        completed_response: Final = self.completed_response
        openai_types: Final = get_openai_response_types()
        cacheable_event_types: Final = (
            (
                openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            )
            if self._caches_incomplete_response
            else (openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,)
        )
        if getattr(completed_response, "type", None) not in cacheable_event_types:
            return

        from litellm.caching.caching_handler import (
            create_cache_write_task,
            is_response_missing_dropped_web_search,
            is_response_without_output,
        )

        response_obj: Final = self._get_completed_response_object()
        if response_obj is None or is_response_without_output(response_obj):
            return

        caching_handler: Final[LLMCachingHandler | None] = getattr(self.logging_obj, "llm_caching_handler", None)
        if caching_handler is None:
            return

        request_kwargs = getattr(caching_handler, "request_kwargs", None)
        if not _is_json_object(request_kwargs):
            return
        if request_kwargs.get("stream") is not True and not converted_stream_requested(request_kwargs):
            return
        if is_response_missing_dropped_web_search(response_obj, request_kwargs):
            return
        request_kwargs = request_kwargs.copy()
        preset_cache_key = getattr(caching_handler, "preset_cache_key", None)
        request_cache_key: Final = request_kwargs.pop("cache_key", None)
        if preset_cache_key is None:
            preset_cache_key = request_cache_key
        if request_kwargs.get("metadata") is None:
            request_kwargs.pop("metadata", None)
        request_kwargs.pop("custom_llm_provider", None)
        if preset_cache_key is not None:
            request_kwargs["cache_key"] = preset_cache_key

        should_store_result_in_cache: Final = _required_attribute(caching_handler, _SHOULD_STORE_RESULT_IN_CACHE_ATTR)
        original_function: Final = attribute_or_none(caching_handler, "original_function")
        if not callable_of(should_store_result_in_cache)(original_function=original_function, kwargs=request_kwargs):
            return

        cache: Final = litellm.cache
        if cache is None:
            return

        cached_response: Final = _dump_json_safely(self._response_for_cache(response_obj))
        if cached_response is None:
            return
        if is_async:
            cache_write_task: Final = create_cache_write_task(
                lambda: cache.async_add_cache(
                    cached_response,
                    dynamic_cache_object=getattr(caching_handler, "dual_cache", None),
                    **request_kwargs,
                )
            )
            cache_write_task.add_done_callback(
                lambda task: _log_background_task_failure(
                    task,
                    task_name="Responses stream cache write",
                )
            )
        else:
            cache.add_cache(
                cached_response,
                dynamic_cache_object=getattr(caching_handler, "dual_cache", None),
                **request_kwargs,
            )

        self._completed_response_cached = True

    async def _call_post_streaming_deployment_hook(
        self, chunk: ResponsesAPIStreamingResponse
    ) -> ResponsesAPIStreamingResponse:
        """
        Allow callbacks to modify streaming chunks before returning (parity with chat).
        """
        try:
            # Align with chat pipeline: use logging_obj model_call_details + call_type
            typed_call_type: CallTypes | None = None
            if self.call_type is not None:
                try:
                    typed_call_type = CallTypes(self.call_type)
                except ValueError:
                    typed_call_type = None
            if typed_call_type is None:
                try:
                    typed_call_type = CallTypes(getattr(self.logging_obj, "call_type", None))
                except Exception:
                    typed_call_type = None

            request_data: Final = self.request_data or getattr(self.logging_obj, "model_call_details", {})
            callbacks: Final[Sequence[object]] = getattr(litellm, "callbacks", None) or []
            hooks_ran = False
            for callback in callbacks:
                if isinstance(callback, _HasPostStreamingDeploymentHook):
                    hooks_ran = True
                    post_streaming_hook: _PostStreamingDeploymentHook = (
                        callback.async_post_call_streaming_deployment_hook
                    )
                    result = await post_streaming_hook(
                        request_data=request_data,
                        response_chunk=chunk,
                        call_type=typed_call_type,
                    )
                    if result is not None:
                        chunk = result
            if hooks_ran:
                setattr(chunk, "_post_streaming_hooks_ran", True)
            return chunk
        except Exception:
            return chunk

    async def call_post_streaming_hooks_for_testing(
        self, chunk: ResponsesAPIStreamingResponse
    ) -> ResponsesAPIStreamingResponse:
        """
        Helper to invoke streaming deployment hooks explicitly (used in tests).
        """
        return await self._call_post_streaming_deployment_hook(chunk)

    def _run_post_success_hooks(self, end_time: datetime):
        """
        Run post-call deployment hooks and update metadata similar to chat pipeline.
        """
        if self.completed_response is None:
            return

        request_payload: Final[dict[str, object]] = {}
        if isinstance(self.request_data, dict):
            request_payload.update(self.request_data)
        try:
            if hasattr(self.logging_obj, "model_call_details"):
                request_payload.update(self.logging_obj.model_call_details)
        except Exception:
            pass
        if "litellm_params" not in request_payload:
            try:
                request_payload["litellm_params"] = getattr(self.logging_obj, "model_call_details", {}).get(
                    "litellm_params", {}
                )
            except Exception:
                request_payload["litellm_params"] = {}

        try:
            update_response_metadata(
                result=self.completed_response,
                logging_obj=self.logging_obj,
                model=self.model,
                kwargs=request_payload,
                start_time=self.start_time,
                end_time=end_time,
                # the provider call was timed to first byte, so the whole stream minus it is not overhead
                include_overhead=False,
            )
        except Exception:
            # Non-blocking
            pass

        try:
            typed_call_type: CallTypes | None = None
            if self.call_type is not None:
                try:
                    typed_call_type = CallTypes(self.call_type)
                except ValueError:
                    typed_call_type = None
        except Exception:
            typed_call_type = None
        if typed_call_type is None:
            try:
                typed_call_type = CallTypes.responses
            except Exception:
                typed_call_type = None

        running_loop: Final = _running_loop()
        if running_loop is not None:
            self._record_pending_logging_task(
                spawn_logging_task(
                    running_loop,
                    async_post_call_success_deployment_hook(
                        request_data=request_payload,
                        response=self.completed_response,
                        call_type=typed_call_type,
                    ),
                    task_name="Responses stream post-call success hook",
                )
            )
            return
        try:
            run_async_function(
                async_function=async_post_call_success_deployment_hook,
                request_data=request_payload,
                response=self.completed_response,
                call_type=typed_call_type,
            )
        except Exception:
            pass

    def _record_partial_usage_for_failure(self) -> None:
        if (
            not self._relayed_billable_output
            or self._replays_stored_stream
            or requests_background(self.request_data)
            or is_background_response(self._created_response)
            or self._completed_response_logged
            or self.logging_obj.model_call_details.get("combined_usage_object") is not None
        ):
            return
        estimate: Final = _estimate_usage_safely(
            usage_tokenizer_model(self.model or "", get_base_model_from_metadata(self.logging_obj.model_call_details)),
            self.request_data.get("input"),
            self.request_data,
            self._generated_content + self._generated_tool_arguments,
            generated_reasoning=self._generated_reasoning,
            use_default_image_token_count=True,
        )
        if estimate is None:
            return
        usage: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(estimate)
        served_tier: Final[object] = getattr(self._created_response, "service_tier", None)
        assembled: Final = ModelResponse(
            model=self.model, usage=usage, service_tier=served_tier if isinstance(served_tier, str) else None
        )
        if self._earlier_rounds_spend is None:
            self.logging_obj.record_assembled_response_for_failure(assembled)
            return
        self.logging_obj.record_failure_after_earlier_rounds(
            self._earlier_rounds_spend,
            usage_with_service_tier(usage, served_service_tier(assembled, None)),
            self.logging_obj.response_cost_calculator(result=assembled) or 0.0,
        )

    def provider_request_ids(self) -> httpx.Headers | None:
        return provider_request_id_headers(getattr(self, "_raw_response_headers", None))

    def _handle_failure(self, exception: Exception):
        """
        Trigger failure handlers before bubbling the exception.
        Only calls handlers once even if called multiple times.
        """
        # Prevent double-calling failure handlers. A failure while reading on after the consumer left is no
        # failure of the request: the stream stays a cut one, billed and released by the disconnect cleanup.
        if self._failure_handled or self._reading_on_after_consumer_left:
            return
        self._failure_handled = True
        if (
            getattr(self.logging_obj, "call_type", None) in _RESPONSES_CALL_TYPES
            and getattr(exception, "litellm_response_headers", None) is None
        ):
            request_ids: Final = self.provider_request_ids()
            setattr(exception, "litellm_response_headers", request_ids)  # noqa: B010  # not declared on httpx errors
        self._record_partial_usage_for_failure()

        traceback_exception: Final = traceback.format_exc()
        end_time: Final = datetime.now()
        running_loop: Final = _running_loop()
        if running_loop is not None:
            self._record_pending_logging_task(
                spawn_logging_task(
                    running_loop,
                    self._run_failure_handlers_in_order(exception, traceback_exception, end_time),
                    task_name="Responses stream failure logging",
                )
            )
            return
        try:
            run_async_function(
                async_function=self.logging_obj.async_failure_handler,
                exception=exception,
                traceback_exception=traceback_exception,
                start_time=self.start_time,
                end_time=end_time,
            )
        except Exception:
            pass
        self._submit_sync_failure_handler(exception, traceback_exception, end_time)

    async def _run_failure_handlers_in_order(
        self, exception: Exception, traceback_exception: str, end_time: datetime
    ) -> None:
        try:
            await self.logging_obj.async_failure_handler(
                exception=exception,
                traceback_exception=traceback_exception,
                start_time=self.start_time,
                end_time=end_time,
            )
        finally:
            self._submit_sync_failure_handler(exception, traceback_exception, end_time)

    def _submit_sync_failure_handler(self, exception: Exception, traceback_exception: str, end_time: datetime) -> None:
        try:
            executor.submit(
                self.logging_obj.failure_handler,
                exception,
                traceback_exception,
                self.start_time,
                end_time,
            )
        except Exception:
            pass

    def _record_pending_logging_task(self, task: asyncio.Task[object]) -> None:
        self._pending_logging_tasks = (*self._pending_logging_tasks, task)

    async def _await_pending_logging(self) -> None:
        pending: Final = self._pending_logging_tasks
        self._pending_logging_tasks = ()
        if pending:
            await asyncio.wait(pending)

    @property
    def started_tool_call(self) -> bool:
        """Whether the stream began a tool call, which a text continuation could never finish."""
        return self._started_tool_call

    @property
    def _relayed_billable_output(self) -> bool:
        return bool(self._generated_content or self._generated_tool_arguments or self._generated_reasoning_chars)

    @property
    def _generated_reasoning(self) -> str:
        return "".join(self._generated_reasoning_parts)

    def record_relayed_reasoning(self, reasoning: str) -> None:
        kept: Final = reasoning[: _MAX_BUFFERED_REASONING_CHARS - self._generated_reasoning_chars]
        if self._replays_stored_stream or not kept:
            return
        self._generated_reasoning_parts.append(kept)
        self._generated_reasoning_chars += len(kept)

    def record_relayed_tool_arguments(self, arguments: str) -> None:
        self._generated_tool_arguments += arguments

    def record_relayed_web_search_call(self, call: ResponseFunctionWebSearch) -> None:
        self._relayed_web_search_calls = (*self._relayed_web_search_calls, call)

    def _record_generated_output(self, event: object) -> None:
        event_type: Final = getattr(event, "type", None)
        delta: Final = getattr(event, "delta", None)
        if not isinstance(delta, str):
            return
        if event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA:
            self._generated_content += delta
        elif event_type in _TOOL_ARGUMENTS_DELTA_EVENTS:
            self._generated_tool_arguments += delta
        elif event_type in _REASONING_DELTA_EVENTS:
            self.record_relayed_reasoning(delta)

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        """
        The response.incomplete event to bill when the client went away mid-stream,
        the same shape the success handler assembles for a natural end of stream.
        Its response is the response.created payload (it carries the served
        service_tier) plus the text, tool arguments and web searches relayed so far, with counted
        usage since the provider never sent any. A stream a guardrail refused before any
        output still bills its prompt. Otherwise None when nothing was relayed yet,
        the stream already reached its terminal event and billed itself, or its failure
        log already billed the relayed output. A response the provider failed while the
        stream was read on has no failure log, so it is billed here, with the usage the
        provider reported on that event when it reported one.
        """
        created: Final = self._created_response
        if self._replays_stored_stream or created is None or self._billed_without_disconnect():
            return None
        reported: Final = self._usage_of_the_response_failed_while_read_on()
        if reported is None and not (
            self._relayed_billable_output or self._relayed_web_search_calls or self.logging_obj.stream_success_refused
        ):
            return None
        usage: Final = reported or _estimate_usage_safely(
            self.model or "",
            self.request_data.get("input"),
            self.request_data,
            self._generated_content + self._generated_tool_arguments,
            generated_reasoning=self._generated_reasoning,
            use_default_image_token_count=not (self._generated_content or self._generated_tool_arguments),
        )
        if usage is None:
            return None
        partial: Final = created.model_copy(
            update={
                "status": "incomplete",
                "usage": usage,
                "output": [*_partial_output_items(self._generated_content), *self._relayed_web_search_calls],
                **self._relayed_search_tool_usage(),
            }
        )
        stamp_responses_usage_cost(partial, self.logging_obj, self._raw_response_headers)
        return ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=partial)

    def _relayed_search_tool_usage(self) -> Mapping[str, ResponsesToolUsage]:
        """response.created reports zero web searches, so the partial reports the relayed searches that ran."""
        if not self._relayed_web_search_calls:
            return {}
        searches_run: Final = sum(1 for call in self._relayed_web_search_calls if call.status == "completed")
        return {"tool_usage": ResponsesToolUsage(web_search=WebSearchToolUsage(num_requests=searches_run))}

    @property
    def relayed_no_billable_output(self) -> bool:
        """Whether a consumer leaving now leaves nothing to bill: no text, tool arguments, reasoning, or web searches were
        relayed, and no terminal event or failure log billed the stream."""
        return not (
            self._replays_stored_stream
            or self._billed_without_disconnect()
            or self._usage_of_the_response_failed_while_read_on() is not None
            or self._relayed_billable_output
            or self._relayed_web_search_calls
        )

    def _billed_without_disconnect(self) -> bool:
        if self._failed_while_read_on():
            return False
        return self.completed_response is not None or self._failure_handled

    def _failed_while_read_on(self) -> bool:
        """The terminal event read after the consumer left reached no log: the provider failed it, or logging it raised."""
        if not self._reading_on_after_consumer_left:
            return False
        return self._ended_in_a_failed_response or (
            self._completed_response_logged and not self._success_handed_to_logging
        )

    def _usage_of_the_response_failed_while_read_on(self) -> ResponseAPIUsage | None:
        if not self._failed_while_read_on():
            return None
        failed: Final[object] = getattr(self.completed_response, "response", None)
        reported_usage: Final[object] = getattr(failed, "usage", None)
        return _usage_as_model(reported_usage) or self._filled_usage(reported_usage)

    def _note_yielded_event(self, event: ResponsesAPIStreamingResponse) -> None:
        self._yielded_first_chunk = True
        event_type: Final[object] = getattr(event, "type", None)
        if event_type not in PRE_OUTPUT_LIFECYCLE_EVENT_TYPES:
            self._output_started = True

    def _fallback_error(self, original: Exception) -> MidStreamFallbackError:
        return MidStreamFallbackError(
            message=str(original),
            model=self.model or "",
            llm_provider=self.custom_llm_provider or "",
            original_exception=original,
            generated_content="",
            is_pre_first_chunk=not self._yielded_first_chunk,
        )

    def _stream_ended_early_error(self) -> litellm.APIConnectionError:
        return litellm.APIConnectionError(
            message=(
                f"{self.custom_llm_provider or 'provider'} closed the responses stream before any terminal event "
                "(response.completed, response.incomplete or response.failed)"
            ),
            llm_provider=self.custom_llm_provider or "",
            model=self.model or "",
        )

    def _with_deployment_debug_info(self, error: Exception) -> Exception:
        return with_deployment_debug_info(
            error, self.model or "", self.custom_llm_provider or "", _logged_litellm_params(self.logging_obj)
        )

    def _raise_if_ended_without_terminal_event(self) -> None:
        if self.completed_response is not None:
            return
        if self._replays_stored_stream and not self._yielded_first_chunk:
            return
        error: Final = self._with_deployment_debug_info(self._stream_ended_early_error())
        self._handle_failure(error)
        if self._output_started:
            raise error
        raise self._fallback_error(error) from error

    def _raise_for_transport_timeout(self, error: httpx.TimeoutException) -> NoReturn:
        self.finished = True
        self._handle_failure(error)
        raise _mapped_exception(error, self.model or "", self.custom_llm_provider or "", self.logging_obj) from error

    def _raise_for_transport_error(self, error: httpx.ReadError | httpx.RemoteProtocolError) -> NoReturn:
        described: Final = self._with_deployment_debug_info(error)
        self._handle_failure(described)
        if self._output_started:
            raise described
        raise self._fallback_error(described) from described


async def call_post_streaming_hooks_for_testing(
    iterator: object, chunk: ResponsesAPIStreamingResponse
) -> ResponsesAPIStreamingResponse:
    """
    Module-level helper for tests to ensure hooks can be invoked even if the iterator is wrapped.
    """
    hook_fn: Final[Callable[[ResponsesAPIStreamingResponse], Awaitable[ResponsesAPIStreamingResponse]] | None] = (
        getattr(iterator, "_call_post_streaming_deployment_hook", None)
    )
    if hook_fn is None:
        return chunk
    return await hook_fn(chunk)


class ResponsesAPIStreamingIterator(BaseResponsesAPIStreamingIterator):
    """
    Async iterator for processing streaming responses from the Responses API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: dict[str, object] | None = None,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,
        call_type: str | None = None,
        replays_stored_stream: bool = False,
        *,
        estimate_usage: UsageEstimator | None = None,
    ):
        super().__init__(
            response,
            model,
            responses_api_provider_config,
            logging_obj,
            litellm_metadata,
            custom_llm_provider,
            request_data,
            call_type,
            estimate_usage=estimate_usage,
        )
        self.async_stream_cleanup: Final = AsyncStreamCleanup()
        self._replays_stored_stream = replays_stored_stream
        self.stream_iterator = SSEDecoder().aiter_bytes(response.aiter_bytes())
        self._outlives_its_consumer = False
        self._settled_after_consumer_left = False
        self._pending_upstream_read: asyncio.Future[ServerSentEvent | None] | None = None
        self._unclaimed_close: asyncio.Task[None] | None = None

    def __aiter__(self):
        return self

    async def __anext__(self) -> ResponsesAPIStreamingResponse:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            try:
                return await self._next_event()
            except Exception:
                await self._await_pending_logging()
                raise

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        if not self._outlives_its_consumer or self._settled_after_consumer_left or self._reached_its_end():
            await self._close_upstream()
            return
        if self._unclaimed_close is None:
            self._unclaimed_close = _spawn_rooted(self._close_unless_settled())

    def outlive_consumer_until_settled(self) -> None:
        """
        A cancelled httpx read closes the provider's connection, and the wrappers around this stream close it
        while a client disconnect unwinds them, so the provider's terminal usage would never arrive.
        Once this is called, every event is read in its own task and aclose() holds the connection open
        until settle_after_consumer_left() decides whether to read on, or the grace period runs out.
        """
        self._outlives_its_consumer = True

    async def settle_after_consumer_left(self, *, drain: bool) -> bool:
        """
        With drain, keep reading the provider's stream so its terminal event bills the usage the provider
        reports (reasoning tokens and the cached split included) instead of a local count; True when that
        event was logged as a success, here or before the consumer left. Otherwise close the stream.
        """
        self._settled_after_consumer_left = True
        unclaimed_close: Final = self._unclaimed_close
        self._unclaimed_close = None
        if unclaimed_close is not None:
            unclaimed_close.cancel()
        if not drain or not self._can_be_read_on():
            await self._close_upstream()
            return drain and self._success_handed_to_logging
        self._reading_on_after_consumer_left = True
        with anyio.move_on_after(RESPONSES_API_DISCONNECT_DRAIN_TIMEOUT_SECONDS):
            try:
                while self.completed_response is None:
                    await self.__anext__()
            except (StopAsyncIteration, Exception) as e:  # noqa: BLE001  # the cleanup bills what was relayed, as for any cut stream
                verbose_logger.debug("Responses API stream ended while draining after a client disconnect: %r", e)
        await self._close_upstream()
        return self._success_handed_to_logging

    def _can_be_read_on(self) -> bool:
        if not self._outlives_its_consumer or self._replays_stored_stream or self._reached_its_end():
            return False
        return not (requests_background(self.request_data) or is_background_response(self._created_response))

    def _reached_its_end(self) -> bool:
        return self.finished or self.completed_response is not None or self._failure_handled

    async def _close_unless_settled(self) -> None:
        await asyncio.sleep(RESPONSES_API_UNCLAIMED_STREAM_CLOSE_GRACE_SECONDS)
        if not self._settled_after_consumer_left:
            self._settled_after_consumer_left = True
            await self._close_upstream()

    async def _close_upstream(self) -> None:
        pending: Final = self._pending_upstream_read
        if pending is not None and not pending.cancel() and not pending.cancelled():
            pending.exception()
        try:
            await self.response.aclose()
        finally:
            await self.async_stream_cleanup.aclose()

    async def _read_upstream_event(self) -> ServerSentEvent | None:
        if not self._outlives_its_consumer:
            return await anext(self.stream_iterator, None)
        pending: Final = self._pending_upstream_read or asyncio.ensure_future(anext(self.stream_iterator, None))
        self._pending_upstream_read = pending
        try:
            event: Final = await asyncio.shield(pending)
        except asyncio.CancelledError:
            if pending.cancelled():
                self._pending_upstream_read = None
            raise
        except Exception:
            self._pending_upstream_read = None
            raise
        self._pending_upstream_read = None
        return event

    async def _next_event(self) -> ResponsesAPIStreamingResponse:
        try:
            self._check_max_streaming_duration()
            while True:
                # Get the next chunk from the stream
                sse = await self._read_upstream_event()
                if sse is None:
                    self.finished = True
                    self._raise_if_ended_without_terminal_event()
                    raise StopAsyncIteration

                self._check_max_streaming_duration()
                event = self._read_chunk(sse.data)
                if event is not None:
                    await self._estimate_terminal_usage_off_loop(event)
                result = None if event is None else self._settled(event)

                if self.finished:
                    self._raise_if_ended_without_terminal_event()
                    raise StopAsyncIteration
                elif result is not None:
                    self._maybe_raise_for_error_event(result)
                    # Await hook directly instead of run_async_function
                    # (which spawns a thread + event loop per call)
                    result = await self._call_post_streaming_deployment_hook(
                        chunk=result,
                    )
                    self._note_yielded_event(result)
                    return result
                # If result is None, continue the loop to get the next chunk

        except StopAsyncIteration:
            # Normal end of stream - don't log as failure
            raise
        except (httpx.ReadError, httpx.RemoteProtocolError) as e:
            self.finished = True
            if self.completed_response is not None:
                raise StopAsyncIteration from e
            self._raise_for_transport_error(e)
        except httpx.TimeoutException as e:
            if self.completed_response is not None:
                self.finished = True
                raise StopAsyncIteration from e
            self._raise_for_transport_timeout(e)
        except Exception as e:
            self.finished = True
            self._handle_failure(self._with_deployment_debug_info(e))
            raise e

    def _handle_logging_completed_response(self):
        """Handle logging for completed responses in async context"""
        self._log_completed_response(is_async=True)


class SyncResponsesAPIStreamingIterator(BaseResponsesAPIStreamingIterator):
    """
    Synchronous iterator for processing streaming responses from the Responses API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: dict[str, object] | None = None,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,
        call_type: str | None = None,
        replays_stored_stream: bool = False,
        *,
        estimate_usage: UsageEstimator | None = None,
    ):
        super().__init__(
            response,
            model,
            responses_api_provider_config,
            logging_obj,
            litellm_metadata,
            custom_llm_provider,
            request_data,
            call_type,
            estimate_usage=estimate_usage,
        )
        self._replays_stored_stream = replays_stored_stream
        self.sync_stream_cleanup: Final = SyncStreamCleanup()
        self.stream_iterator = SSEDecoder().iter_bytes(response.iter_bytes())

    def __iter__(self):
        return self

    def close(self) -> None:
        try:
            self.response.close()
        finally:
            self.sync_stream_cleanup.close()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __next__(self) -> ResponsesAPIStreamingResponse:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            return self._next_chunk()

    def _next_chunk(self) -> ResponsesAPIStreamingResponse:
        try:
            self._check_max_streaming_duration()
            while True:
                # Get the next chunk from the stream
                try:
                    sse = next(self.stream_iterator)
                except StopIteration:
                    self.finished = True
                    self._raise_if_ended_without_terminal_event()
                    raise StopIteration

                self._check_max_streaming_duration()
                result = self._process_chunk(sse.data)

                if self.finished:
                    self._raise_if_ended_without_terminal_event()
                    raise StopIteration
                elif result is not None:
                    self._maybe_raise_for_error_event(result)
                    # Sync path: use run_async_function for the hook
                    result = run_async_function(
                        async_function=self._call_post_streaming_deployment_hook,
                        chunk=result,
                    )
                    self._note_yielded_event(result)
                    return result
                # If result is None, continue the loop to get the next chunk

        except StopIteration:
            # Normal end of stream - don't log as failure
            raise
        except (httpx.ReadError, httpx.RemoteProtocolError) as e:
            self.finished = True
            if self.completed_response is not None:
                raise StopIteration from e
            self._raise_for_transport_error(e)
        except httpx.TimeoutException as e:
            if self.completed_response is not None:
                self.finished = True
                raise StopIteration from e
            self._raise_for_transport_timeout(e)
        except Exception as e:
            self.finished = True
            self._handle_failure(self._with_deployment_debug_info(e))
            raise e

    def _handle_logging_completed_response(self):
        """Handle logging for completed responses in sync context"""
        self._log_completed_response(is_async=False)


class MockResponsesAPIStreamingIterator(BaseResponsesAPIStreamingIterator):
    """
    Mock iterator—fake a stream by slicing the full response text into
    5 char deltas, then emit a completed or incomplete event.

    Models like o1-pro don't support streaming, so we fake it.
    """

    _caches_incomplete_response: bool = True

    CHUNK_SIZE = 5

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: dict[str, object] | None = None,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,
        call_type: str | None = None,
    ):
        self.sync_stream_cleanup = SyncStreamCleanup()
        transformed: Final = responses_api_provider_config.transform_response_api_response(
            model=model,
            raw_response=response,
            logging_obj=logging_obj,
        )
        super().__init__(
            response=httpx.Response(200),
            model=model,
            responses_api_provider_config=None,
            logging_obj=logging_obj,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
            request_data=request_data,
            call_type=call_type,
        )
        self._set_events_from_response(
            transformed=ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=transformed,
                custom_llm_provider=custom_llm_provider,
                litellm_metadata=litellm_metadata,
            ),
            logging_obj=logging_obj,
        )

    def _set_events_from_response(
        self,
        transformed: ResponsesAPIResponse,
        logging_obj: LiteLLMLoggingObj | None,
    ) -> None:
        self._events: Sequence[ResponsesAPIStreamingResponse] = build_synthetic_response_events(
            transformed=transformed,
            logging_obj=logging_obj,
            chunk_size=self.CHUNK_SIZE,
            provider_headers=get_provider_response_headers_from_hidden_params(transformed),
        )
        self._idx = 0
        self.completed_response = self._events[-1]

    def _response_for_cache(self, response_obj: ResponsesAPIResponse) -> ResponsesAPIResponse:
        """The cache keeps the upstream's usage, so a replay that cannot read the served model from provider
        headers does not show litellm's bill for the first request as a cost the upstream reported."""
        hidden: Final = as_str_mapping(getattr(response_obj, "_hidden_params", None))
        usage: Final = response_obj.usage
        if hidden is None or UPSTREAM_USAGE_COST not in hidden or hidden[UPSTREAM_USAGE_COST] is not None:
            return response_obj
        if not isinstance(usage, ResponseAPIUsage) or self._deployment_price_bills(response_obj, usage):
            return response_obj
        return response_obj.model_copy(update={"usage": usage.model_copy(update={"cost": None})})

    def _deployment_price_bills(self, response_obj: ResponsesAPIResponse, usage: ResponseAPIUsage) -> bool:
        """A bill from the deployment's own price stays in the cache, so a replay keeps showing what the first
        request cost after the price changes or on another deployment of the group."""
        unserved: Final = response_obj.model_copy(
            update={
                "usage": ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(
                    usage.model_copy(update={"cost": None})
                )
            }
        )
        unserved.hidden_params = {}
        try:
            cost: Final = self.logging_obj.uncached_price(unserved).cost
        except Exception:  # noqa: BLE001  # a pricing failure means the deployment has no price to keep
            return False
        return cost is not None and cost > 0

    def __aiter__(self):
        return self

    async def __anext__(self) -> ResponsesAPIStreamingResponse:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        evt: Final = self._events[self._idx]
        self._idx += 1
        self._record_generated_output(evt)
        openai_types: Final = get_openai_response_types()
        if getattr(evt, "type", None) in (
            openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        ):
            self.completed_response = evt
            self._log_completed_response(is_async=True)
        return evt

    def __iter__(self):
        return self

    def close(self) -> None:
        self.sync_stream_cleanup.close()

    def __next__(self) -> ResponsesAPIStreamingResponse:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            return self._next_chunk()

    def _next_chunk(self) -> ResponsesAPIStreamingResponse:
        if self._idx >= len(self._events):
            raise StopIteration
        evt: Final = self._events[self._idx]
        self._idx += 1
        self._record_generated_output(evt)
        openai_types: Final = get_openai_response_types()
        if getattr(evt, "type", None) in (
            openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        ):
            self.completed_response = evt
            self._log_completed_response(is_async=False)
        return evt


class AssembledResponsesAPIStreamingIterator(PricedAtStreamEnd, MockResponsesAPIStreamingIterator):
    """Fake a stream from a response litellm assembled from several upstream rounds, such as the emulated
    file_search answer, so a caller that asked to stream gets events instead of one finished object. The replay
    bills what the rounds already billed, since repricing their summed usage misses what the usage does not show,
    such as a round the cache served for free or a built-in tool no provider ran, and a client that leaves before
    reading to the end still owes it, since every round ran before the first event."""

    _rounds_bill: float | None = None

    def __init__(
        self,
        response: ResponsesAPIResponse,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: Mapping[str, object] | None = None,
        custom_llm_provider: str | None = None,
    ) -> None:
        BaseResponsesAPIStreamingIterator.__init__(
            self,
            response=httpx.Response(200),
            model=response.model or "",
            responses_api_provider_config=None,
            logging_obj=logging_obj,
            litellm_metadata=None if litellm_metadata is None else {**litellm_metadata},
            custom_llm_provider=custom_llm_provider,
            call_type=CallTypes.responses.value,
        )
        self.sync_stream_cleanup = SyncStreamCleanup()
        assembled: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            custom_llm_provider=custom_llm_provider,
            litellm_metadata=litellm_metadata,
        )
        bill: Final = assembled.hidden_params.get("response_cost")
        usage: Final = assembled.usage
        if isinstance(bill, bool) or not isinstance(bill, (int, float)) or not isinstance(usage, ResponseAPIUsage):
            self._set_events_from_response(transformed=assembled, logging_obj=logging_obj)
            return
        stamp_litellm_bill_on_usage(assembled, usage, float(bill), custom_llm_provider)
        self._rounds_bill = float(bill)
        self._completed_response_cache_hit = True if bill == 0 and served_from_cache(assembled) else None
        chat_usage: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage)
        logging_obj.record_billed_rounds_for_failure(
            BilledRoundsSpend(chat_usage, self._rounds_bill, logging_obj.cost_breakdown),
            served_service_tier(assembled, chat_usage),
        )
        self._set_events_from_response(transformed=assembled, logging_obj=None)

    def _deferred_price(self, response: ResponsesAPIResponse) -> UncachedPrice:
        if self._rounds_bill is None:
            return super()._deferred_price(response)
        return UncachedPrice(self._rounds_bill, self.logging_obj.cost_breakdown)

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        assembled: Final = getattr(self.completed_response, "response", None)
        if self._completed_response_logged or not isinstance(assembled, ResponsesAPIResponse):
            return None
        return ResponseIncompleteEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            response=assembled.model_copy(update={"status": "incomplete"}),
        )


class CachedResponsesAPIStreamingIterator(BaseResponsesAPIStreamingIterator):
    def __init__(
        self,
        response: ResponsesAPIResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object] | None = None,
        call_type: str | None = None,
    ):
        BaseResponsesAPIStreamingIterator.__init__(
            self,
            response=httpx.Response(200),
            model=getattr(response, "model", ""),
            responses_api_provider_config=None,
            logging_obj=logging_obj,
            litellm_metadata=None,
            custom_llm_provider="cached_response",
            request_data=request_data,
            call_type=call_type,
        )
        self.sync_stream_cleanup: Final = SyncStreamCleanup()
        self._completed_response_cache_hit = True
        self._persist_completed_response_before_logging = False
        self._events: list[ResponsesAPIStreamingResponse] = []
        self._idx = 0
        self._set_events_from_response(transformed=response, logging_obj=logging_obj)

    def _set_events_from_response(
        self,
        transformed: ResponsesAPIResponse,
        logging_obj: LiteLLMLoggingObj,
    ) -> None:
        self._events = build_synthetic_response_events(
            transformed=transformed,
            logging_obj=logging_obj,
            chunk_size=MockResponsesAPIStreamingIterator.CHUNK_SIZE,
        )
        self._idx = 0
        self.completed_response = self._events[-1]

    def __aiter__(self):
        return self

    async def __anext__(self) -> ResponsesAPIStreamingResponse:
        if self._idx >= len(self._events):
            raise StopAsyncIteration
        evt: Final = self._events[self._idx]
        self._idx += 1
        openai_types: Final = get_openai_response_types()
        if getattr(evt, "type", None) in (
            openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        ):
            self.completed_response = evt
            self._log_completed_response(is_async=True)
        return evt

    def __iter__(self):
        return self

    def close(self) -> None:
        self.sync_stream_cleanup.close()

    def __next__(self) -> ResponsesAPIStreamingResponse:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            return self._next_chunk()

    def _next_chunk(self) -> ResponsesAPIStreamingResponse:
        if self._idx >= len(self._events):
            raise StopIteration
        evt: Final = self._events[self._idx]
        self._idx += 1
        openai_types: Final = get_openai_response_types()
        if getattr(evt, "type", None) in (
            openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        ):
            self.completed_response = evt
            self._log_completed_response(is_async=False)
        return evt


@runtime_checkable
class _HasModelDump(Protocol):
    def model_dump(self, *, exclude_none: bool = ...) -> dict[str, object]: ...


@runtime_checkable
class _HasModelDumpJson(Protocol):
    def model_dump_json(self, *, exclude_none: bool = ...) -> str: ...


def _dump_response_object(obj: object) -> Mapping[str, object]:
    if isinstance(obj, _HasModelDump):
        return obj.model_dump()
    if _is_json_object(obj):
        return obj
    return {}


def _build_response_status_event(
    event_type: Literal[
        "response.created",
        "response.in_progress",
    ],
    transformed: ResponsesAPIResponse,
) -> ResponsesAPIStreamingResponse:
    openai_types: Final = get_openai_response_types()
    in_progress_response: Final = transformed.model_copy(
        deep=True,
        update={"status": "in_progress", "output": []},
    )
    if event_type == openai_types.ResponsesAPIStreamEvents.RESPONSE_CREATED:
        return openai_types.ResponseCreatedEvent(type=event_type, response=in_progress_response)
    return openai_types.ResponseInProgressEvent(type=event_type, response=in_progress_response)


def _build_content_part_done_event(
    *,
    item_id: str,
    output_index: int,
    content_index: int,
    part_payload: Mapping[str, object],
) -> ResponsesAPIStreamingResponse | None:
    openai_types: Final = get_openai_response_types()
    part_type: Final = part_payload.get("type")
    part: PART_UNION_TYPES
    if part_type == "output_text":
        raw_annotations: Final[object] = part_payload.get("annotations", []) or []
        part = openai_types.ContentPartDonePartOutputText.model_validate(
            {
                "type": "output_text",
                "text": str(part_payload.get("text") or ""),
                "annotations": raw_annotations,
                "logprobs": part_payload.get("logprobs"),
            }
        )
    elif part_type == "refusal":
        part = openai_types.ContentPartDonePartRefusal(
            type="refusal",
            refusal=str(part_payload.get("refusal") or ""),
        )
    elif part_type == "reasoning_text":
        part = openai_types.ContentPartDonePartReasoningText(
            type="reasoning_text",
            text=str(part_payload.get("text") or ""),
        )
    else:
        return None

    return openai_types.ContentPartDoneEvent(
        type=openai_types.ResponsesAPIStreamEvents.CONTENT_PART_DONE,
        item_id=item_id,
        output_index=output_index,
        content_index=content_index,
        part=part,
    )


def _add_text_like_part_events(
    *,
    events: list[ResponsesAPIStreamingResponse],
    item_id: str,
    output_index: int,
    content_index: int,
    part_payload: Mapping[str, object],
    chunk_size: int,
) -> None:
    openai_types: Final = get_openai_response_types()
    part_type: Final = part_payload.get("type")
    if part_type == "output_text":
        text: Final = str(part_payload.get("text") or "")
        for i in range(0, len(text), chunk_size):
            events.append(
                openai_types.OutputTextDeltaEvent(
                    type=openai_types.ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    delta=text[i : i + chunk_size],
                )
            )
        raw_annotation_items: Final = part_payload.get("annotations")
        annotation_items: Final[Sequence[object]] = raw_annotation_items if _is_json_array(raw_annotation_items) else []
        for annotation_index, annotation in enumerate(annotation_items):
            events.append(
                openai_types.OutputTextAnnotationAddedEvent.model_validate(
                    {
                        "type": openai_types.ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": content_index,
                        "annotation_index": annotation_index,
                        "annotation": annotation,
                    }
                )
            )
        events.append(
            openai_types.OutputTextDoneEvent(
                type=openai_types.ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                text=text,
            )
        )
    elif part_type == "refusal":
        refusal: Final = str(part_payload.get("refusal") or "")
        for i in range(0, len(refusal), chunk_size):
            events.append(
                openai_types.RefusalDeltaEvent(
                    type=openai_types.ResponsesAPIStreamEvents.REFUSAL_DELTA,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    delta=refusal[i : i + chunk_size],
                )
            )
        events.append(
            openai_types.RefusalDoneEvent(
                type=openai_types.ResponsesAPIStreamEvents.REFUSAL_DONE,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                refusal=refusal,
            )
        )


@runtime_checkable
class _BillsPartialStreamOnDisconnect(Protocol):
    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None: ...


def partial_responses_incomplete_event_on_disconnect(stream: object) -> ResponseIncompleteEvent | None:
    """Ask the stream behind a proxy or router wrapper for the partial response to bill, if it can build one."""
    if not isinstance(stream, _BillsPartialStreamOnDisconnect):
        return None
    try:
        partial: Final = stream.partial_response_on_disconnect()
    except Exception as e:  # noqa: BLE001  # disconnect billing is best-effort; never break stream teardown
        verbose_logger.debug("Failed to build partial Responses API response for disconnect billing: %s", e)
        return None
    return partial if isinstance(partial, ResponseIncompleteEvent) else None


def provider_request_id_headers_of_responses_stream(stream: object) -> httpx.Headers | None:
    return stream.provider_request_ids() if isinstance(stream, BaseResponsesAPIStreamingIterator) else None


@runtime_checkable
class OutlivesItsConsumer(Protocol):
    def outlive_consumer_until_settled(self) -> None: ...

    def settle_after_consumer_left(self, *, drain: bool) -> Awaitable[bool]: ...


def keep_responses_stream_open_for_disconnect_drain(stream: object) -> None:
    """Have the Responses API stream behind a proxy or router wrapper stay open when its consumer is cancelled."""
    if isinstance(stream, OutlivesItsConsumer):
        stream.outlive_consumer_until_settled()


async def settle_responses_stream_after_consumer_left(stream: object, *, drain: bool) -> bool:
    """Read the stream kept open above on to the provider's terminal usage (drain), or close it. True when drained."""
    if not isinstance(stream, OutlivesItsConsumer):
        return False
    return await stream.settle_after_consumer_left(drain=drain)


def _partial_output_items(generated_text: str) -> Sequence[GenericResponseOutputItem]:
    if not generated_text:
        return []
    return [
        GenericResponseOutputItem(
            type="message",
            id=f"msg_{uuid.uuid4()}",
            status="incomplete",
            role="assistant",
            content=[OutputText(type="output_text", text=generated_text, annotations=[])],
        )
    ]


def _billed_terminal_response(
    response_obj: object, estimate: Callable[[], ResponseAPIUsage | None] | None
) -> ResponsesAPIResponse | None:
    if isinstance(response_obj, ResponsesAPIResponse):
        return (
            response_obj
            if response_obj.usage is not None or estimate is None
            else response_obj.model_copy(update={"usage": estimate()})
        )
    fields: Final = as_str_mapping(response_obj)
    if fields is None:
        return None
    usage: Final = fields.get("usage")
    return responses_api_response_keeping_valid_fields(fields).model_copy(
        update={"usage": usage if usage is not None or estimate is None else estimate()}
    )


def _served_as_the_provider_sent_it(
    terminal_chunk: ResponsesAPIStreamingResponse, response_obj: object
) -> ResponsesAPIStreamingResponse:
    provider_fields: Final = None if isinstance(response_obj, ResponsesAPIResponse) else as_str_mapping(response_obj)
    billed: Final = getattr(terminal_chunk, "response", None)
    if provider_fields is None or not isinstance(billed, ResponsesAPIResponse):
        return terminal_chunk
    return terminal_chunk.model_copy(
        update={"response": billed.model_copy(update={**provider_fields, "usage": billed.usage})}
    )


def _dump_json_safely(response: BaseModel) -> str | None:
    try:
        return response.model_dump_json()
    except Exception as exc:
        verbose_logger.debug("could not serialize completed response for cache: %s", exc)
        return None


def _stamped_bill_hidden_params(source: Mapping[str, object]) -> Mapping[str, object]:
    stamped: Final = UPSTREAM_USAGE_COST in source
    return {key: source[key] for key in (UPSTREAM_USAGE_COST, "response_cost") if stamped and key in source}


def _logging_copy(event: object) -> object:
    """Hand logging callbacks a copy, so their usage rewrite (Responses shape to chat shape) and message
    redaction never reach the event the caller and the MCP auto-execute loop are iterating. The round trip
    through ``model_dump`` sidesteps the deepcopy pickle errors of #17192. When a provider payload fails
    validation, the nested response keeps its typed fields and gets its own output items, so none is shared
    with the caller's event."""
    if not isinstance(event, BaseModel):
        return event
    try:
        return type(event).model_validate(event.model_dump())
    except Exception:
        return _detached_copy(event)


def _detached_copy(event: BaseModel) -> BaseModel:
    nested: Final[object] = getattr(event, "response", None)
    if isinstance(nested, ResponsesAPIResponse):
        return event.model_copy(update={"response": _response_by_value(nested)})
    if isinstance(nested, BaseModel):
        return event.model_copy(update={"response": nested.model_copy()})
    return event.model_copy()


def _response_by_value(response: ResponsesAPIResponse) -> ResponsesAPIResponse:
    output: Final[object] = getattr(response, "output", None)
    copied_output: Final[object] = copy.deepcopy(output)
    return response.model_copy(update={"output": copied_output} if isinstance(output, list) else {})


def _converts_to_chat_usage(usage: Mapping[str, object]) -> bool:
    try:
        _ = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage)
    except ValueError:
        return False
    return True


def _usage_as_model(usage: object) -> ResponseAPIUsage | None:
    if isinstance(usage, ResponseAPIUsage):
        return usage
    if not isinstance(usage, dict):
        return None
    try:
        return ResponseAPIUsage.model_validate(usage)
    except ValidationError:
        return None


_CLIENT_RUN_TOOL_CALL_ITEM_TYPES: Final = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "mcp_approval_request",
        "computer_call",
        "local_shell_call",
        "shell_call",
        "apply_patch_call",
    }
)


def _answered_approval_ids(items: Iterable[Mapping[str, object]]) -> frozenset[str]:
    approval_ids: Final = (
        item.get("approval_request_id") for item in items if item.get("type") == "mcp_approval_response"
    )
    return frozenset(approval_id for approval_id in approval_ids if isinstance(approval_id, str))


def _call_ids(items: Iterable[Mapping[str, object]]) -> frozenset[str]:
    return frozenset(call_id for call_id in (item.get("call_id") for item in items) if isinstance(call_id, str))


def _unanswered_call_ids(items: Sequence[Mapping[str, object]]) -> frozenset[str]:
    call_ids: Final = tuple(call_id for call_id in (item.get("call_id") for item in items) if isinstance(call_id, str))
    return frozenset(call_id for call_id in call_ids if call_ids.count(call_id) == 1)


def _has_call_id_in(item: Mapping[str, object], call_ids: frozenset[str]) -> bool:
    call_id: Final = item.get("call_id")
    return isinstance(call_id, str) and call_id in call_ids


def _is_replayed_call_item(item: Mapping[str, object], answered_approval_ids: frozenset[str]) -> bool:
    item_type: Final = item.get("type")
    if (isinstance(item_type, str) and item_type in _CLIENT_RUN_TOOL_CALL_ITEM_TYPES) or isinstance(
        item.get("call_id"), str
    ):
        return True
    approval_request_id: Final = item.get("approval_request_id")
    return (
        item_type == "mcp_call"
        and isinstance(approval_request_id, str)
        and approval_request_id in answered_approval_ids
    )


_CLIENT_RUN_TOOL_ARGUMENTS_DELTA_EVENTS: Final = frozenset(
    {
        ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
        ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA,
    }
)
_TOOL_ARGUMENTS_DELTA_EVENTS: Final = _CLIENT_RUN_TOOL_ARGUMENTS_DELTA_EVENTS | {
    ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA
}
_MAX_BUFFERED_REASONING_CHARS: Final = 1_000_000
_REASONING_DELTA_EVENTS: Final = frozenset(
    {ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA.value, "response.reasoning_text.delta"}
)
_STRING_TOOL_INPUT_FIELD_BY_EVENT: Final[Mapping[str, str]] = MappingProxyType(
    {
        ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA.value: "delta",
        ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE.value: "arguments",
        ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA.value: "delta",
        ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DONE.value: "arguments",
        "response.mcp_call.arguments.delta": "delta",
        "response.mcp_call.arguments.done": "arguments",
        ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value: "delta",
        ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DONE.value: "input",
    }
)


def _string_tool_input_fix(chunk: Mapping[str, object]) -> Mapping[str, str]:
    field_name: Final = _STRING_TOOL_INPUT_FIELD_BY_EVENT.get(str(chunk.get("type")))
    if field_name is None:
        return {}
    value: Final = chunk.get(field_name)
    if isinstance(value, str):
        return {}
    return {field_name: "" if value is None else json.dumps(value, ensure_ascii=False)}


def _response_token_count(model: str, text: str) -> int:
    return litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # token_counter's public signature is untyped
        model=model, text=text, count_response_tokens=True
    )


def _estimate_usage_from_text(
    model: str,
    request_input: object,
    responses_api_request: Mapping[str, object],
    generated_text: str,
    *,
    generated_reasoning: str = "",
    use_default_image_token_count: bool = False,
) -> ResponseAPIUsage:
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(  # pyright: ignore[reportUnknownMemberType]  # the transformer's signature is partially untyped
        input=request_input,  # pyright: ignore[reportArgumentType]  # the raw Responses API input is a str or ResponseInputParam list, matching the helper's declared union
        responses_api_request=dict(responses_api_request),
        only_since_compaction=True,
    )
    input_tokens: Final = litellm.token_counter(  # pyright: ignore[reportUnknownMemberType]  # token_counter's public signature is untyped
        model=model, messages=messages, use_default_image_token_count=use_default_image_token_count
    )
    reasoning_tokens: Final = _response_token_count(model, generated_reasoning) if generated_reasoning else 0
    output_tokens: Final = reasoning_tokens + _response_token_count(model, generated_text)
    return ResponseAPIUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning_tokens) if reasoning_tokens else None,
        total_tokens=input_tokens + output_tokens,
    )


def _estimate_usage_safely(
    model: str,
    request_input: object,
    responses_api_request: Mapping[str, object],
    generated_text: str,
    *,
    generated_reasoning: str = "",
    use_default_image_token_count: bool,
) -> ResponseAPIUsage | None:
    if litellm.disable_token_counter is True:
        return ResponseAPIUsage(input_tokens=0, output_tokens=0, total_tokens=0)
    try:
        return _estimate_usage_from_text(
            model=model,
            request_input=request_input,
            responses_api_request=responses_api_request,
            generated_text=generated_text,
            generated_reasoning=generated_reasoning,
            use_default_image_token_count=use_default_image_token_count,
        )
    except Exception as e:
        verbose_logger.debug("Could not estimate usage from stream text, billing $0: %s", e)
        return None


def stamp_responses_usage_cost(
    response_obj: ResponsesAPIResponse | None,
    logging_obj: LiteLLMLoggingObj | None,
    provider_headers: Mapping[str, str] | None = None,
) -> None:
    """The terminal response's ``usage.cost`` is the bill litellm writes to the spend row. It is priced on a copy
    shaped the way the success handler shapes the spend row's result (the reported ``usage.cost`` in the
    response-cost header, the usage in chat shape), so the client and the row read the same number."""
    if response_obj is None:
        return
    usage_obj: Final[ResponseAPIUsage | None] = _usage_as_model(getattr(response_obj, "usage", None))
    if usage_obj is None:
        return
    response_obj.usage = usage_obj  # rebind-ok: the typed usage has to ride on the response the client receives
    if logging_obj is None:
        return
    priced: Final = response_obj.model_copy(
        update={"usage": ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage_obj)}
    )
    custom_llm_provider: Final = logging_obj.model_call_details.get("custom_llm_provider")
    reported: Final = provider_reported_usage_cost(usage_obj, custom_llm_provider)
    if custom_llm_provider == LlmProviders.EMPIRIOLABS.value and reported is not None:
        priced.hidden_params = {UPSTREAM_USAGE_COST: reported}
    else:
        priced.hidden_params = {"headers": {**provider_headers}} if provider_headers else {}
        set_response_cost_in_hidden_params(priced, reported)
    try:
        bill: Final = logging_obj.response_cost_calculator(result=priced)
    except Exception:  # noqa: BLE001  # a pricing failure leaves the client usage as the upstream sent it
        return
    if isinstance(bill, bool) or not isinstance(bill, (int, float)):
        return
    if (
        bill > 0
        or isinstance(usage_obj.cost, (int, float))
        or (bill == 0 and logging_obj.is_usage_explicitly_free(priced))
    ):
        stamp_litellm_bill_on_usage(response_obj, usage_obj, float(bill), custom_llm_provider)


def opening_item_payload(payload: Mapping[str, object]) -> Mapping[str, object]:
    match payload.get("type"):
        case "message":
            return {**payload, "content": [], "status": "in_progress"}
        case "function_call":
            return {**payload, "arguments": "", "status": "in_progress"}
        case "custom_tool_call":
            return {**payload, "input": ""}
        case "reasoning":
            return {**payload, "summary": []}
        case "file_search_call":
            return {**payload, "status": "in_progress", "queries": [], "results": None, "search_results": None}
        case _:
            return payload


def opening_part_payload(payload: Mapping[str, object]) -> Mapping[str, object]:
    match payload.get("type"):
        case "output_text":
            return {**payload, "text": ""}
        case "refusal":
            return {**payload, "refusal": ""}
        case _:
            return payload


def build_synthetic_response_events(
    *,
    transformed: ResponsesAPIResponse,
    logging_obj: LiteLLMLoggingObj | None,
    chunk_size: int,
    provider_headers: Mapping[str, str] | None = None,
) -> list[ResponsesAPIStreamingResponse]:
    openai_types: Final = get_openai_response_types()
    stamp_responses_usage_cost(transformed, logging_obj, provider_headers)

    events: Final[list[ResponsesAPIStreamingResponse]] = [
        _build_response_status_event(openai_types.ResponsesAPIStreamEvents.RESPONSE_CREATED, transformed),
        _build_response_status_event(openai_types.ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS, transformed),
    ]

    output_items: Final[Sequence[object]] = getattr(transformed, "output", []) or []
    for output_index, output_item in enumerate(output_items):
        output_item_payload = _dump_response_object(output_item)
        item_id = str(output_item_payload.get("id") or transformed.id)
        item_type = output_item_payload.get("type")

        events.append(
            openai_types.OutputItemAddedEvent(
                type=openai_types.ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                output_index=output_index,
                item=openai_types.BaseLiteLLMOpenAIResponseObject(**opening_item_payload(output_item_payload)),
            )
        )

        if item_type == "message":
            content_parts: Sequence[object] = _json_array_or_empty(output_item_payload.get("content"))
            for content_index, part in enumerate(content_parts):
                part_payload = _dump_response_object(part)
                events.append(
                    openai_types.ContentPartAddedEvent(
                        type=openai_types.ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
                        item_id=item_id,
                        output_index=output_index,
                        content_index=content_index,
                        part=openai_types.BaseLiteLLMOpenAIResponseObject(**opening_part_payload(part_payload)),
                    )
                )
                _add_text_like_part_events(
                    events=events,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    part_payload=part_payload,
                    chunk_size=chunk_size,
                )
                done_event = _build_content_part_done_event(
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    part_payload=part_payload,
                )
                if done_event is not None:
                    events.append(done_event)
        elif item_type == "function_call":
            arguments = str(output_item_payload.get("arguments") or "")
            for i in range(0, len(arguments), chunk_size):
                events.append(
                    openai_types.FunctionCallArgumentsDeltaEvent(
                        type=openai_types.ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
                        item_id=item_id,
                        output_index=output_index,
                        delta=arguments[i : i + chunk_size],
                    )
                )
            events.append(
                openai_types.FunctionCallArgumentsDoneEvent(
                    type=openai_types.ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
                    item_id=item_id,
                    output_index=output_index,
                    arguments=arguments,
                )
            )
        elif item_type == "custom_tool_call":
            tool_input = str(output_item_payload.get("input") or "")
            for i in range(0, len(tool_input), chunk_size):
                events.append(
                    openai_types.GenericEvent.model_validate(
                        {
                            "type": openai_types.ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value,
                            "item_id": item_id,
                            "output_index": output_index,
                            "delta": tool_input[i : i + chunk_size],
                        }
                    )
                )
            events.append(
                openai_types.GenericEvent.model_validate(
                    {
                        "type": openai_types.ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DONE.value,
                        "item_id": item_id,
                        "output_index": output_index,
                        "input": tool_input,
                    }
                )
            )
        elif item_type == "file_search_call":
            events.extend(
                (
                    openai_types.FileSearchCallInProgressEvent(
                        type=openai_types.ResponsesAPIStreamEvents.FILE_SEARCH_CALL_IN_PROGRESS,
                        item_id=item_id,
                        output_index=output_index,
                    ),
                    openai_types.FileSearchCallSearchingEvent(
                        type=openai_types.ResponsesAPIStreamEvents.FILE_SEARCH_CALL_SEARCHING,
                        item_id=item_id,
                        output_index=output_index,
                    ),
                    openai_types.FileSearchCallCompletedEvent(
                        type=openai_types.ResponsesAPIStreamEvents.FILE_SEARCH_CALL_COMPLETED,
                        item_id=item_id,
                        output_index=output_index,
                    ),
                )
            )
        elif item_type == "reasoning":
            summaries: Sequence[object] = _json_array_or_empty(output_item_payload.get("summary"))
            for summary_index, summary in enumerate(summaries):
                summary_payload = _dump_response_object(summary)
                summary_text = str(summary_payload.get("text") or "")
                events.append(
                    openai_types.ResponsePartAddedEvent(
                        type=openai_types.ResponsesAPIStreamEvents.RESPONSE_PART_ADDED,
                        item_id=item_id,
                        output_index=output_index,
                        summary_index=summary_index,
                        part={**summary_payload, "text": ""},
                    )
                )
                for i in range(0, len(summary_text), chunk_size):
                    events.append(
                        openai_types.ReasoningSummaryTextDeltaEvent(
                            type=openai_types.ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
                            item_id=item_id,
                            output_index=output_index,
                            summary_index=summary_index,
                            delta=summary_text[i : i + chunk_size],
                        )
                    )
                events.append(
                    openai_types.ReasoningSummaryTextDoneEvent(
                        type=openai_types.ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE,
                        item_id=item_id,
                        output_index=output_index,
                        sequence_number=SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
                        summary_index=summary_index,
                        text=summary_text,
                    )
                )
                events.append(
                    openai_types.ReasoningSummaryPartDoneEvent(
                        type=openai_types.ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE,
                        item_id=item_id,
                        output_index=output_index,
                        sequence_number=SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
                        summary_index=summary_index,
                        part=openai_types.BaseLiteLLMOpenAIResponseObject(**summary_payload),
                    )
                )

        events.append(
            openai_types.OutputItemDoneEvent(
                type=openai_types.ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=output_index,
                item=openai_types.BaseLiteLLMOpenAIResponseObject(**output_item_payload),
            )
        )

    events.append(
        openai_types.ResponseIncompleteEvent(
            type=openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            response=transformed,
        )
        if transformed.status == "incomplete"
        else openai_types.ResponseCompletedEvent(
            type=openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=transformed,
        )
    )
    return [event.model_copy(update={"sequence_number": number}) for number, event in enumerate(events)]


# ---------------------------------------------------------------------------
# WebSocket mode streaming (bidirectional forwarding)
# ---------------------------------------------------------------------------

from litellm._logging import verbose_logger

# Conservative per-frame output-token floor used when a response.create
# frame omits max_output_tokens, so a project OTPM quota can't be bypassed
# by simply never declaring an output cap.
_FRAME_NO_MAX_OUTPUT_TOKENS_FLOOR: Final = 1024

# Rough chars-per-token ratio for estimating a frame's input tokens without
# resolving a real per-model tokenizer, matching the conservative estimate
# the proxy's own rate limiter uses for the same purpose.
_FRAME_CHARS_PER_TOKEN_ESTIMATE: Final = 4


def is_warmup_response_create(raw_message: str) -> bool:
    frame: Final = _json_object_or_none(raw_message)
    return frame is not None and _response_create_params(frame).get("generate") is False


def _response_create_params(msg_obj: Mapping[str, object]) -> Mapping[str, object]:
    """The request params of a ``response.create`` frame, in either wire shape:
    flat:   {"type": "response.create", "input": ..., "max_output_tokens": ...}
    nested: {"type": "response.create", "response": {"input": ..., "max_output_tokens": ...}}
    """
    nested: Final = msg_obj.get("response")
    return (
        nested
        if _is_json_object(nested) and nested
        else MappingProxyType({k: v for k, v in msg_obj.items() if k != "type"})
    )


def _frame_quota_estimate(msg_obj: Mapping[str, object]) -> tuple[int, int]:
    """Estimate a ``response.create`` frame's input tokens and the output tokens it may generate."""
    params: Final = _response_create_params(msg_obj)
    text_parts: Final[list[str]] = []  # mutable-ok: local accumulator built in one pass, not shared
    pending: Final[list[object]] = [  # mutable-ok: explicit worklist avoids recursion
        params.get("input"),
        params.get("instructions"),
    ]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            text_parts.append(value)
        elif _is_json_array(value):
            for item in value:
                if isinstance(item, str):
                    text_parts.append(item)
                elif _is_json_object(item):
                    pending.append(item.get("content"))
                    pending.append(item.get("text"))
    total_chars: Final = sum(len(part) for part in text_parts)
    estimated_input_tokens: Final = max(1, total_chars // _FRAME_CHARS_PER_TOKEN_ESTIMATE) if total_chars else 0
    return estimated_input_tokens, _frame_output_token_allowance(params)


def _frame_output_token_allowance(params: Mapping[str, object]) -> int:
    if params.get("generate") is False:
        return 0
    max_output_tokens: Final = params.get("max_output_tokens")
    return (
        max_output_tokens
        if isinstance(max_output_tokens, int) and max_output_tokens > 0
        else _FRAME_NO_MAX_OUTPUT_TOKENS_FLOOR
    )


def _connection_model_group(litellm_metadata: Mapping[str, object]) -> str | None:
    model_group: Final = litellm_metadata.get("model_group") or litellm_metadata.get("deployment_model_name")
    return model_group if isinstance(model_group, str) else None


def _files_copied_to(
    model_file_id_mapping: Mapping[str, Mapping[str, str]], model_info: object
) -> Mapping[str, Mapping[str, str]]:
    model_id: Final = (as_str_mapping(model_info) or {}).get("id")
    return {
        file_id: dict(provider_file_ids)
        for file_id, provider_file_ids in model_file_id_mapping.items()
        if isinstance(model_id, str) and model_id in provider_file_ids
    }


async def _enforce_frame_project_quota(
    quota_callbacks: Sequence[ProjectQuotaCallback],
    user_api_key_dict: UserAPIKeyAuth | None,
    model: str | None,
    raw_message: str,
) -> tuple[ResponsesWsFrameQuotaSettlement, ...]:
    """Charge one response.create frame's estimated tokens against every
    registered project ITPM/OTPM quota callback, in isolation from PII
    masking / logging so a malformed frame still reaches those callbacks."""
    if not quota_callbacks:
        return ()
    try:
        msg_obj: Final = _load_json_value(raw_message)
    except (json.JSONDecodeError, TypeError):
        return ()
    if not _is_json_object(msg_obj) or msg_obj.get("type") != "response.create":
        return ()
    estimated_input_tokens, estimated_output_tokens = _frame_quota_estimate(msg_obj)
    settlements: Final = tuple(
        [
            await callback.enforce_project_io_token_quota_for_frame(
                user_api_key_dict=user_api_key_dict,
                requested_model=model,
                estimated_input_tokens=estimated_input_tokens,
                estimated_output_tokens=estimated_output_tokens,
            )
            for callback in quota_callbacks
        ]
    )
    return tuple(settle for settle in settlements if inspect.iscoroutinefunction(settle))


async def _settle_frame_quota(
    settlements: Sequence[ResponsesWsFrameQuotaSettlement], turn_events: Sequence[Mapping[str, object]] = ()
) -> None:
    if not settlements:
        return
    input_tokens, output_tokens = _turn_io_tokens(turn_events)
    for settle in settlements:
        try:
            await settle(input_tokens, output_tokens)
        except Exception as e:  # noqa: BLE001  # a failed settlement must not end the client's socket
            verbose_logger.exception("Responses WS project quota settlement failed: %s", e)


def _turn_io_tokens(turn_events: Sequence[Mapping[str, object]]) -> tuple[int, int]:
    from litellm.cost.realtime.calculator import ResponsesWebSocketTokenUsageProcessor

    if not turn_events:
        return 0, 0
    usage: Final = ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(
        turn_events
    )
    prompt_details: Final = usage.prompt_tokens_details
    cached_tokens: Final = 0 if prompt_details is None else prompt_details.cached_tokens or 0
    return max(usage.prompt_tokens - cached_tokens, 0), usage.completion_tokens


async def _refund_frame_quota(refunds: Sequence[ResponsesWsQuotaRefund]) -> None:
    for refund in refunds:
        try:
            await refund()
        except Exception as e:  # noqa: BLE001  # a failed refund must not end the client's socket
            verbose_logger.exception("Responses WS project quota refund failed: %s", e)


@dataclass(frozen=True, slots=True)
class _AdmittedTurn:
    reservation: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class _RefusedTurn:
    rejection: Exception


ResponsesWsTurnAdmission: TypeAlias = Callable[[Mapping[str, object]], Awaitable[Mapping[str, object]]]


@dataclass(frozen=True, slots=True)
class ResponsesWsTokenLimits:
    callbacks: tuple[TokenLimitCallback, ...]
    user_api_key_dict: UserAPIKeyAuth
    requested_model: str | None


def responses_ws_token_limits(
    callbacks: Sequence[TokenLimitCallback], user_api_key_dict: UserAPIKeyAuth | None, requested_model: str | None
) -> ResponsesWsTokenLimits | None:
    if not callbacks or user_api_key_dict is None:
        return None
    return ResponsesWsTokenLimits(tuple(callbacks), user_api_key_dict, requested_model)


def _with_served_history(
    served: Mapping[str, ResponsesWsTurnHistory], terminal_event: object
) -> Mapping[str, ResponsesWsTurnHistory]:
    response: Final = terminal_event.get("response") if _is_json_object(terminal_event) else None
    if not _is_json_object(response):
        return served
    response_id: Final = response.get("id")
    usage: Final = response.get("usage")
    input_tokens: Final = usage.get("input_tokens") if _is_json_object(usage) else None
    output_tokens: Final = usage.get("output_tokens") if _is_json_object(usage) else None
    if not isinstance(response_id, str) or not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return served
    input_details: Final = usage.get("input_tokens_details") if _is_json_object(usage) else None
    cached_tokens: Final = input_details.get("cached_tokens") if _is_json_object(input_details) else None
    uncarried_instruction_tokens: Final = (
        len(instruction_text(response.get("instructions"))) // _FRAME_CHARS_PER_TOKEN_ESTIMATE
    )
    tokens_with_cached: Final = input_tokens + output_tokens - uncarried_instruction_tokens
    cached_input_tokens: Final = cached_tokens if isinstance(cached_tokens, int) else 0
    carried_cached_tokens: Final = max(cached_input_tokens - uncarried_instruction_tokens, 0)
    return MappingProxyType(
        {
            **served,
            _original_response_id(response_id): ResponsesWsTurnHistory(
                uncached_tokens=max(tokens_with_cached - carried_cached_tokens, 0),
                tokens_with_cached=max(tokens_with_cached, 0),
            ),
        }
    )


def _chained_history(
    served: Mapping[str, ResponsesWsTurnHistory], turn_params: Mapping[str, object]
) -> ResponsesWsTurnHistory:
    previous_response_id: Final = turn_params.get("previous_response_id")
    if not isinstance(previous_response_id, str):
        return ResponsesWsTurnHistory()
    return served.get(_original_response_id(previous_response_id), ResponsesWsTurnHistory())


def _original_response_id(response_id: str) -> str:
    return ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response_id)


def with_token_limit_checks(
    turn_admission: ResponsesWsTurnAdmission | None,
    token_limits: ResponsesWsTokenLimits | None,
    history: ResponsesWsTurnHistory,
    request_defaults: ResponsesWebSocketRequestDefaults | None = None,
) -> ResponsesWsTurnAdmission | None:
    if token_limits is None:
        return turn_admission

    async def admit(turn_params: Mapping[str, object]) -> Mapping[str, object]:
        sent_params: Final = turn_params if request_defaults is None else request_defaults.merged_into(turn_params)
        async with contextlib.AsyncExitStack() as held:
            reserved: Final = tuple(
                [
                    await _hold_turn_token_reservation(held, callback, token_limits, sent_params, history)
                    for callback in token_limits.callbacks
                ]
            )
            admitted: Final[Mapping[str, object]] = (
                EMPTY_MAPPING if turn_admission is None else await turn_admission(turn_params)
            )
            _ = held.pop_all()
        return MappingProxyType({**admitted, **dict(chain.from_iterable(metadata.items() for metadata in reserved))})

    return admit


async def _hold_turn_token_reservation(
    held: contextlib.AsyncExitStack,
    callback: TokenLimitCallback,
    token_limits: ResponsesWsTokenLimits,
    turn_params: Mapping[str, object],
    history: ResponsesWsTurnHistory,
) -> Mapping[str, object]:
    if not isinstance(callback, ResponsesWsTurnTokenReserver):
        await callback.enforce_token_limits_for_frame(
            user_api_key_dict=token_limits.user_api_key_dict, requested_model=token_limits.requested_model
        )
        return EMPTY_MAPPING
    reservation: Final = await callback.reserve_token_limits_for_turn(
        user_api_key_dict=token_limits.user_api_key_dict,
        requested_model=token_limits.requested_model,
        turn=turn_params,
        history=history,
    )
    if reservation is None:
        return EMPTY_MAPPING
    _ = held.push_async_callback(_refund_frame_quota, (reservation.refund,))
    return reservation.metadata


async def _admit_frame_turn(
    turn_admission: ResponsesWsTurnAdmission | None,
    token_limits: ResponsesWsTokenLimits | None,
    served_histories: Mapping[str, ResponsesWsTurnHistory],
    raw_message: str,
    request_defaults: ResponsesWebSocketRequestDefaults | None = None,
) -> _AdmittedTurn | _RefusedTurn:
    frame: Final = _json_object_or_none(raw_message)
    if frame is None or frame.get("type") != "response.create":
        return _AdmittedTurn()
    turn_params: Final = _response_create_params(frame)
    admission: Final = with_token_limit_checks(
        turn_admission, token_limits, _chained_history(served_histories, turn_params), request_defaults
    )
    if admission is None:
        return _AdmittedTurn()
    try:
        return _AdmittedTurn(await admission(turn_params))
    except Exception as e:
        if error_status_code(e, 500) >= 500:
            verbose_logger.exception("Responses WS turn admission failed: %s", e)
        return _RefusedTurn(e)


def responses_ws_error_frame(
    status: int,
    error_type: str,
    message: str,
    provider_specific_fields: Mapping[str, object] | None = None,
    openai_fields: Mapping[str, str] = MappingProxyType({}),
    headers: Mapping[str, str] = MappingProxyType({}),
) -> str:
    return json.dumps(
        {
            "type": "error",
            "status": status,
            "error": {
                "type": error_type,
                "message": message,
                **openai_fields,
                **({"provider_specific_fields": dict(provider_specific_fields)} if provider_specific_fields else {}),
            },
            **({"headers": dict(headers)} if headers else {}),
        },
        default=str,
    )


def responses_ws_error_type(status: int) -> str:
    match status:
        case 429:
            return "rate_limit_exceeded"
        case _ if 400 <= status < 500:
            return "invalid_request_error"
        case _:
            return "server_error"


def _openai_error_fields(failure: Exception) -> Mapping[str, str]:
    return MappingProxyType(
        {name: value for name in ("code", "param") if isinstance(value := attribute_or_none(failure, name), str)}
    )


def _as_the_client_sent(failure: Exception, client_input: object) -> Exception:
    if not isinstance(failure, MissingResponsesMessageRoleError) or failure.model is None:
        return failure
    return missing_message_role(client_input, failure.model, failure.llm_provider) or failure


def _turn_failure_frame(failure: Exception) -> str:
    status: Final = error_status_code(failure, 500)
    return responses_ws_error_frame(
        status, responses_ws_error_type(status), str(failure), openai_fields=_openai_error_fields(failure)
    )


def _client_error_message(failure: Exception) -> str:
    match attribute_or_none(failure, "detail"):
        case {"error": str() as message}:
            return message
        case _:
            return str(failure)


def turn_refusal_frame(refusal: RateLimitError) -> str:
    return responses_ws_error_frame(
        429, "rate_limit_exceeded", _client_error_message(refusal), headers=refusal.headers or {}
    )


def _turn_rejection_frame(rejection: Exception) -> str:
    if isinstance(rejection, RateLimitError):
        return turn_refusal_frame(rejection)
    status: Final = error_status_code(rejection, 500)
    return responses_ws_error_frame(status, responses_ws_error_type(status), _client_error_message(rejection))


RESPONSES_WS_LOGGED_EVENT_TYPES: Final = [
    "response.created",
    "response.completed",
    "response.failed",
    "response.incomplete",
    "error",
]

_HISTORY_TERMINAL_EVENT_TYPES: Final = frozenset({"response.completed", "response.incomplete"})

RESPONSES_WS_MASKABLE_TEXT_BLOCK_TYPES: Final = frozenset({"input_text", "output_text", "text"})

_RESPONSES_WS_FAILURE_EVENT_TYPES: Final = frozenset({"error", "response.failed"})
_PER_TURN_METADATA_KEYS: Final = frozenset({"metadata", "litellm_metadata"})
_NO_IO_TOKEN_RESERVATION: Final[Mapping[str, object]] = MappingProxyType({})
_GUARDRAIL_INFORMATION_KEY: Final = "standard_logging_guardrail_information"


_CONTENT_TEXT_FIELDS: Final = ("text", "refusal")

_PII_DELTA_EVENT_TYPES: Final = frozenset(
    {
        "response.output_text.delta",
        "response.reasoning_summary_text.delta",
        "response.refusal.delta",
        "response.function_call_arguments.delta",
    }
)


def _unmask_responses_event(response_str: str, pii_tokens: Mapping[str, str], unmask_pii_text: object) -> str:
    """Put the original PII back into one client-bound event: a completed or incomplete response's text, or a delta."""
    try:
        evt_obj: Final = _load_json_object(response_str)
    except (json.JSONDecodeError, TypeError):
        return response_str
    event_type: Final = evt_obj.get("type")

    if event_type in _HISTORY_TERMINAL_EVENT_TYPES:
        modified = False
        response_obj: Final = evt_obj.get("response")
        if not _is_json_object(response_obj):
            return response_str
        output_items: Final = response_obj.get("output")
        for output_item in output_items if _is_json_array(output_items) else []:
            if not _is_json_object(output_item):
                continue
            content = output_item.get("content")
            if not _is_json_array(content):
                continue
            for content_block in content:
                if not _is_json_object(content_block):
                    continue
                for text_field in _CONTENT_TEXT_FIELDS:
                    text = content_block.get(text_field)
                    if isinstance(text, str):
                        unmasked = callable_of(unmask_pii_text)(text, pii_tokens)
                        if unmasked != text:
                            content_block[text_field] = unmasked
                            modified = True
        return json.dumps(evt_obj) if modified else response_str

    if event_type in _PII_DELTA_EVENT_TYPES:
        delta: Final = evt_obj.get("delta")
        if isinstance(delta, str):
            unmasked = callable_of(unmask_pii_text)(delta, pii_tokens)
            if unmasked != delta:
                evt_obj["delta"] = unmasked
                return json.dumps(evt_obj)

    return response_str


@dataclass(frozen=True, slots=True)
class GuardedResponsesWsFrame:
    """A ``response.create`` frame after the proxy's pre_call guardrails ran on it: the frame to forward (guardrails
    may rewrite ``input`` and ``instructions``), the guardrail records that bill against this turn only, the
    Presidio ``pii_tokens`` the walk masked with, which the handler needs to unmask the provider's reply, how
    to bill the turn as its own failed request when the deployment then refuses it, and each managed file the
    frame names that the key may read, mapped to its provider file id per deployment as on HTTP."""

    frame: str
    guardrail_information: tuple[Mapping[str, object], ...] = ()
    pii_tokens: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    bill_refusal: Callable[[Exception], Awaitable[None]] | None = None
    model_file_id_mapping: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: MappingProxyType({}))


ResponsesWsFrameGuard: TypeAlias = Callable[[str], Awaitable[GuardedResponsesWsFrame]]
ResponsesWsModelCheck: TypeAlias = Callable[[str, Mapping[str, object]], Awaitable[bool | Exception]]
ResponsesWsTurnUsageRecorder: TypeAlias = Callable[[Mapping[str, object], int], Awaitable[None]]


class ResponsesWsFrameRejection(ValueError):
    def __init__(
        self, message: str, provider_specific_fields: Mapping[str, object] | None = None, status_code: int = 400
    ) -> None:
        super().__init__(message)
        self.provider_specific_fields: Final = provider_specific_fields
        self.status_code: Final = status_code


def _frame_rejection_event(rejection: Exception) -> str:
    provider_fields: Final = (
        rejection.provider_specific_fields if isinstance(rejection, ResponsesWsFrameRejection) else None
    )
    status: Final = error_status_code(rejection, 400)
    return responses_ws_error_frame(status, responses_ws_error_type(status), str(rejection), provider_fields)


async def _reject_guarded_turn(
    websocket: ResponsesClientWebSocket,
    guarded: GuardedResponsesWsFrame,
    rejection: Exception,
    quota_settlements: Sequence[ResponsesWsFrameQuotaSettlement],
) -> None:
    """Bills the refused turn as its own failed request, answers it on the open socket, then returns its charge."""
    try:
        if guarded.bill_refusal is not None:
            await guarded.bill_refusal(rejection)
        with contextlib.suppress(Exception):
            await websocket.send_text(_turn_rejection_frame(rejection))
    finally:
        await _settle_frame_quota(quota_settlements)


_RESPONSES_WS_TERMINAL_EVENT_TYPES: Final = _HISTORY_TERMINAL_EVENT_TYPES | _RESPONSES_WS_FAILURE_EVENT_TYPES


def _json_object_or_none(message: object) -> Mapping[str, object] | None:
    if _is_json_object(message):
        return message
    if not isinstance(message, (str, bytes)):
        return None
    try:
        parsed: Final = _load_json_value(message)
    except json.JSONDecodeError:
        return None
    return parsed if _is_json_object(parsed) else None


def _set_turn_guardrail_information(
    turn_logging_obj: LiteLLMLoggingObj, guardrail_information: tuple[Mapping[str, object], ...]
) -> None:
    """A turn bills the guardrails that ran on its own ``response.create`` frame, never the records the
    connection-level logging object carries from an earlier frame."""
    litellm_params: Final = _json_object_or_none(
        turn_logging_obj.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
    )
    if litellm_params is None:
        return
    for key in _PER_TURN_METADATA_KEYS:
        _replace_guardrail_information(litellm_params.get(key), guardrail_information)


def _set_turn_io_token_reservation(turn_logging_obj: LiteLLMLoggingObj, reservation: Mapping[str, object]) -> None:
    litellm_params: Final = _json_object_or_none(
        turn_logging_obj.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
    )
    if litellm_params is None or not reservation:
        return
    for bucket in (litellm_params.get(key) for key in _PER_TURN_METADATA_KEYS):
        if _is_json_object(bucket):
            bucket.update(reservation)


def _replace_guardrail_information(bucket: object, guardrail_information: tuple[Mapping[str, object], ...]) -> None:
    if not _is_json_object(bucket):
        return
    bucket.pop(_GUARDRAIL_INFORMATION_KEY, None)
    if guardrail_information:
        bucket[_GUARDRAIL_INFORMATION_KEY] = [  # rebind-ok: the turn copy's own metadata bucket
            dict(entry) for entry in guardrail_information
        ]


def _logged_input_items(client_frame: object) -> tuple[object, ...]:
    frame: Final = _json_object_or_none(client_frame)
    if frame is None or frame.get("type") != "response.create":
        return ()
    input_items: Final = _response_create_params(frame).get("input", [])
    if isinstance(input_items, str):
        return ({"role": "user", "content": input_items},)
    return tuple(_json_array_or_empty(input_items))


def _record_usage_for_failure(turn_logging_obj: LiteLLMLoggingObj, events: Sequence[Mapping[str, object]]) -> None:
    from litellm.cost.realtime.calculator import ResponsesWebSocketTokenUsageProcessor

    logging_result: Final = ResponsesWebSocketTokenUsageProcessor.create_logging_object(events)
    response_cost: Final = turn_logging_obj.response_cost_calculator(result=logging_result) or 0.0
    turn_logging_obj.record_partial_usage_for_failure(
        usage_with_service_tier(logging_result.usage, logging_result.service_tier), response_cost
    )


@dataclass(frozen=True, slots=True)
class _ResponsesWsTurn:
    """One ``response.create`` on a native Responses socket, logged and billed as its own call once a terminal
    event (``response.completed``, ``response.incomplete``, ``response.failed`` or ``error``) closes it."""

    logging_obj: LiteLLMLoggingObj
    events: tuple[Mapping[str, object], ...] = ()
    reservation: Mapping[str, object] = field(default_factory=lambda: _NO_IO_TOKEN_RESERVATION)
    quota_settlements: tuple[ResponsesWsFrameQuotaSettlement, ...] = ()
    response_id: str | None = None
    unmatched_error: Mapping[str, object] | None = None
    stream_id: str | None = None
    """The lane the client put the frame on. The provider answers each lane's frames in order and independently
    of the other lanes, and echoes the lane on every event."""

    held: bool = False
    """True once an ``error`` arrived that this turn or another frame could have caused. The turn keeps its
    estimate charged and can still take its own response."""

    @property
    def unanswered(self) -> bool:
        return self.response_id is None and not self.held

    @property
    def held_on_an_error(self) -> bool:
        return self.response_id is None and self.held

    def with_event(self, event: Mapping[str, object]) -> _ResponsesWsTurn:
        return replace(self, events=(*self.events, event), response_id=self.response_id or _ws_event_response_id(event))

    def failure(
        self, model: str, custom_llm_provider: str, connection_logging_obj: LiteLLMLoggingObj
    ) -> Exception | None:
        failed_event: Final = next(
            (event for event in self.events if event.get("type") in _RESPONSES_WS_FAILURE_EVENT_TYPES), None
        )
        if failed_event is None:
            return None
        return map_stream_error_to_exception(
            _ws_event_error(failed_event), model, custom_llm_provider, logging_obj=connection_logging_obj
        )


def _ws_event_response_id(event: Mapping[str, object]) -> str | None:
    response: Final = event.get("response")
    response_id: Final = response.get("id") if _is_json_object(response) else None
    return response_id if isinstance(response_id, str) else None


def _ws_stream_id(frame_or_event: Mapping[str, object]) -> str | None:
    """The lane a client frame or a provider event is on. A ``stream_id`` that is not a string is its own lane,
    since the provider rejects the frame for it."""
    stream_id: Final = frame_or_event.get("stream_id")
    return stream_id if stream_id is None or isinstance(stream_id, str) else f"\x00{json.dumps(stream_id)}"


def _lane_indexes(turns: Sequence[_ResponsesWsTurn], event: Mapping[str, object]) -> tuple[int, ...]:
    return tuple(index for index, turn in enumerate(turns) if turn.stream_id == _ws_stream_id(event))


def _turn_index_for_event(
    turns: Sequence[_ResponsesWsTurn], event: Mapping[str, object], answered_lanes: frozenset[str]
) -> int | None:
    """The open turn a response event belongs to, or None when no open turn can take it.

    A response nobody is waiting for goes to a turn held on an ``error`` that another frame may have caused. An
    event with no ``stream_id`` that no turn on the default lane can take goes to a turn on a lane the provider
    has not answered on yet, since an OpenAI-compatible upstream can accept a ``stream_id`` without echoing it."""
    own_lane: Final = _lane_indexes(turns, event)
    unechoed_lanes: Final = tuple(
        index
        for index, turn in enumerate(turns)
        if _ws_stream_id(event) is None and turn.stream_id is not None and turn.stream_id not in answered_lanes
    )
    lane: Final = (*own_lane, *unechoed_lanes)
    waiting: Final = (
        *(index for index in own_lane if turns[index].unanswered),
        *(index for index in own_lane if turns[index].held_on_an_error),
        *(index for index in unechoed_lanes if turns[index].unanswered),
        *(index for index in unechoed_lanes if turns[index].held_on_an_error),
    )
    response_id: Final = _ws_event_response_id(event)
    if response_id is None:
        return next((index for index in lane if turns[index].response_id is not None), next(iter(waiting), None))
    return next(
        (index for index, turn in enumerate(turns) if turn.response_id == response_id), next(iter(waiting), None)
    )


@dataclass(frozen=True, slots=True)
class _WsErrorPlacement:
    """What a socket ``error``, which carries no response id, does to the open turns."""

    turns: tuple[_ResponsesWsTurn, ...]
    closed: _ResponsesWsTurn | None = None
    """The turn in ``turns`` the error ends at zero tokens, when only that turn could have caused it."""
    logged_alone: bool = False
    """True when no turn in ``turns`` carries the error, so it is logged as its own failed call."""


def _place_ws_error(
    turns: tuple[_ResponsesWsTurn, ...],
    event: Mapping[str, object],
    *,
    other_frames_unanswered: bool,
    answered_lanes: frozenset[str],
) -> _WsErrorPlacement:
    """Decide which open turn a socket ``error`` ends, if any.

    The turns that could have caused it are those with no response yet on its lane. When it has no ``stream_id``
    they are also those on a lane the provider has not answered on yet, since a turn rejected for its
    ``stream_id`` is answered that way. The provider answers the
    turns of one lane in order, so the oldest of them caused the error when nothing else could have. Something
    else could have when a turn is running on the lane, when one of them is on another lane or already held on
    an earlier ``error``, or when the client has sent a frame that is not a ``response.create`` and no ``error``
    has arrived since, as the provider answers such a frame without waiting for the turns sent before it. Then
    every turn that could have caused the error keeps its estimate charged and none is ended at zero tokens."""
    stream_id: Final = _ws_stream_id(event)
    on_its_lane: Final = tuple(
        index
        for index, turn in enumerate(turns)
        if turn.stream_id == stream_id or (stream_id is None and turn.stream_id not in answered_lanes)
    )
    running: Final = next((index for index in on_its_lane if turns[index].response_id is not None), None)
    suspects: Final = tuple(index for index in on_its_lane if turns[index].response_id is None)
    answered_in_order: Final = all(not turns[index].held and turns[index].stream_id == stream_id for index in suspects)
    answered_out_of_turn: Final = running is not None or other_frames_unanswered
    if suspects and answered_in_order and not answered_out_of_turn:
        closed: Final = turns[suspects[0]].with_event(event)
        return _WsErrorPlacement((*turns[: suspects[0]], closed, *turns[suspects[0] + 1 :]), closed=closed)
    keeps_error: Final = (
        next((index for index in suspects if turns[index].unmatched_error is None), None)
        if running is None
        else next((index for index in (running,) if turns[index].unmatched_error is None), None)
    )
    return _WsErrorPlacement(
        tuple(
            replace(
                turn,
                held=turn.held or index in suspects,
                unmatched_error=event if index == keeps_error else turn.unmatched_error,
            )
            for index, turn in enumerate(turns)
        ),
        logged_alone=keeps_error is None,
    )


_MAX_OTHER_WS_FRAMES_UNANSWERED: Final = 256


def _with_other_frame_unanswered(
    other_frame_lanes: tuple[str | None, ...], stream_id: str | None
) -> tuple[str | None, ...]:
    """The lanes of the frames that are not a ``response.create`` still waiting for an ``error``, once the
    client has sent one more. The provider accepts most such frames with no reply, so no more than
    ``_MAX_OTHER_WS_FRAMES_UNANSWERED`` are remembered."""
    if len(other_frame_lanes) >= _MAX_OTHER_WS_FRAMES_UNANSWERED:
        return other_frame_lanes
    return (*other_frame_lanes, stream_id)


def _other_frames_still_unanswered(
    other_frame_lanes: tuple[str | None, ...], error: Mapping[str, object]
) -> tuple[str | None, ...]:
    """The lanes of the frames that are not a ``response.create`` still waiting for an ``error``, once this one
    has arrived. It answers the oldest of them on its lane, or the oldest of all when it has no ``stream_id``
    and none is on the default lane, since the provider may not echo a ``stream_id``. An ``error`` on a lane
    none of them is on answers none of them. Once as many are waiting as are remembered, how many more the
    client sent is unknown, so none is ever counted as answered again."""
    if len(other_frame_lanes) >= _MAX_OTHER_WS_FRAMES_UNANSWERED:
        return other_frame_lanes
    stream_id: Final = _ws_stream_id(error)
    answered: Final = next(
        (index for index, lane in enumerate(other_frame_lanes) if lane == stream_id),
        0 if stream_id is None and other_frame_lanes else None,
    )
    return (
        other_frame_lanes if answered is None else (*other_frame_lanes[:answered], *other_frame_lanes[answered + 1 :])
    )


def _ws_event_error(event: Mapping[str, object]) -> object:
    if event.get("type") == "error":
        return _error_event_error_object(event)
    response: Final = event.get("response")
    return response.get("error") if _is_json_object(response) else None


def _replayable_input_items(items: Sequence[object], model: str, custom_llm_provider: str | None) -> object:
    sendable_items: Final = [item for item in items if not is_gemini_web_search_call(item)]
    return replayable_responses_input(
        responses_input_without_foreign_thought_signatures(
            ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(copy.deepcopy(sendable_items)),
            model,
            custom_llm_provider,
        )
    )


def _upstream_container_fields(
    container: Mapping[str, object], model: str, custom_llm_provider: str | None, keeps_responses_lite: bool
) -> Mapping[str, object]:
    input_items: Final = container.get("input")
    previous_response_id: Final = container.get("previous_response_id")
    client_metadata: Final = container.get("client_metadata")
    upstream: Final = {
        "input": (
            _replayable_input_items(input_items, model, custom_llm_provider)
            if _is_json_array(input_items)
            else input_items
        ),
        "previous_response_id": (
            ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(previous_response_id)
            if isinstance(previous_response_id, str)
            else previous_response_id
        ),
        "client_metadata": (
            {key: value for key, value in client_metadata.items() if not is_codex_responses_lite_metadata_key(key)}
            if _is_json_object(client_metadata) and not keeps_responses_lite
            else client_metadata
        ),
    }
    return MappingProxyType({key: value for key, value in upstream.items() if value != container.get(key)})


def _frame_model(msg_obj: Mapping[str, object]) -> object:
    nested: Final = msg_obj.get("response")
    return nested.get("model", msg_obj.get("model")) if _is_json_object(nested) else msg_obj.get("model")


def _upstream_response_create(
    msg_obj: Mapping[str, object], model: str, custom_llm_provider: str | None, keeps_responses_lite: bool
) -> dict[str, object] | None:
    nested: Final = msg_obj.get("response")
    nested_fields: Final = (
        _upstream_container_fields(nested, model, custom_llm_provider, keeps_responses_lite)
        if _is_json_object(nested)
        else EMPTY_MAPPING
    )
    top_fields: Final = _upstream_container_fields(msg_obj, model, custom_llm_provider, keeps_responses_lite)
    if not nested_fields and not top_fields:
        return None
    upstream_nested: Final = (
        {"response": {**nested, **nested_fields}} if _is_json_object(nested) and nested_fields else EMPTY_MAPPING
    )
    return {**msg_obj, **top_fields, **upstream_nested}


class ResponsesWebSocketStreaming:
    """
    Manages bidirectional WebSocket forwarding for the Responses API
    WebSocket mode (wss://.../v1/responses).

    Unlike the Realtime API, the Responses API WebSocket mode:
    - Uses response.create as the client-to-server event
    - Streams back the same events as the HTTP streaming Responses API
    - Supports previous_response_id for incremental continuation
    - Supports generate: false for warmup
    - One response at a time per connection (sequential, no multiplexing)
    """

    def __init__(
        self,
        websocket: ResponsesClientWebSocket,
        backend_ws: ResponsesBackendWebSocket,
        logging_obj: LiteLLMLoggingObj,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        request_data: dict[str, object] | None = None,
        first_message: str | None = None,
        guardrail_callbacks: Sequence[PresidioGuardrailCallback] | None = None,
        output_guardrail_callbacks: list[PresidioGuardrailCallback] | None = None,
        quota_callbacks: Sequence[ProjectQuotaCallback] | None = None,
        authorized_model: str | None = None,
        custom_llm_provider: str | None = None,
        request_defaults: ResponsesWebSocketRequestDefaults | None = None,
        turn_admission: ResponsesWsTurnAdmission | None = None,
        turn_usage_recorder: ResponsesWsTurnUsageRecorder | None = None,
        frame_guard: ResponsesWsFrameGuard | None = None,
        on_unfinished_turn: Callable[[], None] | None = None,
        token_limits: ResponsesWsTokenLimits | None = None,
    ):
        self.websocket = websocket
        self.backend_ws = backend_ws
        self.on_unfinished_turn: Callable[[], None] | None = on_unfinished_turn
        self.logging_obj = logging_obj
        self.user_api_key_dict = user_api_key_dict
        self.frame_guard: ResponsesWsFrameGuard | None = frame_guard
        self.request_data: dict[str, object] = request_data or {}
        litellm_metadata: Final = self.request_data.get("litellm_metadata")
        self.litellm_metadata: dict[str, object] = litellm_metadata if _is_json_object(litellm_metadata) else {}
        self.model_group: str | None = _connection_model_group(self.litellm_metadata)
        self.custom_llm_provider: str | None = custom_llm_provider
        self._open_turns: tuple[_ResponsesWsTurn, ...] = ()
        self._answered_lanes: frozenset[str] = frozenset()
        self._other_frames_unanswered: tuple[str | None, ...] = ()
        """How many frames that are not a ``response.create`` the client has sent the provider with no ``error``
        seen for them yet. The provider answers such a frame out of turn, so while one is outstanding no
        ``error`` is taken as one turn's answer, and each ``error`` accounts for one of them."""
        self._failure: Exception | None = None
        self.first_message = first_message
        self.guardrail_callbacks: Sequence[PresidioGuardrailCallback] = guardrail_callbacks or []
        self.output_guardrail_callbacks: list[PresidioGuardrailCallback] = output_guardrail_callbacks or []
        self.quota_callbacks: tuple[ProjectQuotaCallback, ...] = tuple(quota_callbacks) if quota_callbacks else ()
        # Model name authorized at connection time; enforced on every
        # response.create frame to prevent deployment-substitution attacks.
        self.authorized_model: str | None = authorized_model
        self._opening_model: Final = _frame_model(_json_object_or_none(first_message) or EMPTY_MAPPING)
        self.request_defaults: ResponsesWebSocketRequestDefaults | None = request_defaults
        self.turn_admission: ResponsesWsTurnAdmission | None = turn_admission
        self.turn_usage_recorder: ResponsesWsTurnUsageRecorder | None = turn_usage_recorder
        self.token_limits: ResponsesWsTokenLimits | None = token_limits
        self._served_histories: Mapping[str, ResponsesWsTurnHistory] = MappingProxyType({})
        self._connection_timing: tuple[Mapping[str, object], ...] = ()

    def _start_turn(
        self,
        client_frame: str | None,
        guardrail_information: tuple[Mapping[str, object], ...] = (),
        io_token_reservation: Mapping[str, object] = _NO_IO_TOKEN_RESERVATION,
        quota_settlements: tuple[ResponsesWsFrameQuotaSettlement, ...] = (),
        *,
        stream_id: str | None = None,
    ) -> None:
        start_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline start_time
        turn_logging_obj: Final = self.logging_obj.copy_for_new_call(
            litellm_call_id=str(uuid.uuid4()), start_time=start_time
        )
        self._detach_budget_reservation()
        _set_turn_guardrail_information(turn_logging_obj, guardrail_information)
        _set_turn_io_token_reservation(turn_logging_obj, io_token_reservation)
        turn_logging_obj.update_messages(list(_logged_input_items(client_frame)))
        turn_logging_obj.pre_call(input=client_frame, api_key="")
        self._open_turns = (
            *self._open_turns,
            _ResponsesWsTurn(
                logging_obj=turn_logging_obj,
                reservation=io_token_reservation,
                quota_settlements=quota_settlements,
                stream_id=stream_id,
            ),
        )

    def _detach_budget_reservation(self) -> None:
        """Only the first turn settles the connection's admission reservation; later turns charge their cost directly."""
        litellm_params: Final = _json_object_or_none(
            self.logging_obj.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
        )
        if litellm_params is None:
            return
        self.logging_obj.litellm_params = {
            key: without_budget_reservation(value)
            if key in _PER_TURN_METADATA_KEYS and _is_json_object(value)
            else value
            for key, value in litellm_params.items()
        }

    def _record_client_frame(
        self,
        client_frame: str,
        guardrail_information: tuple[Mapping[str, object], ...] = (),
        io_token_reservation: Mapping[str, object] = _NO_IO_TOKEN_RESERVATION,
        quota_settlements: tuple[ResponsesWsFrameQuotaSettlement, ...] = (),
    ) -> None:
        frame: Final = _json_object_or_none(client_frame)
        if frame is not None and frame.get("type") == "response.create":
            self._start_turn(
                client_frame,
                guardrail_information,
                io_token_reservation,
                quota_settlements,
                stream_id=_ws_stream_id(frame),
            )
        else:
            self._other_frames_unanswered = _with_other_frame_unanswered(
                self._other_frames_unanswered, None if frame is None else _ws_stream_id(frame)
            )

    async def _guard_frame(self, message: str) -> GuardedResponsesWsFrame | None:
        """Run the proxy's pre_call guardrails on one ``response.create`` frame.

        Returns None when a guardrail rejects the frame: the client gets an ``error`` event and the
        frame is dropped while the connection stays open for the next turn.
        """
        frame: Final = _json_object_or_none(message)
        if self.frame_guard is None or frame is None or frame.get("type") != "response.create":
            return GuardedResponsesWsFrame(frame=message)
        try:
            return await self.frame_guard(message)
        except Exception as e:  # noqa: BLE001  # any guardrail rejection maps to one client-facing error event
            verbose_logger.info("Responses WebSocket: pre_call guardrail rejected a response.create frame: %s", e)
            with contextlib.suppress(Exception):
                await self.websocket.send_text(_frame_rejection_event(e))
            return None

    async def _forward_guarded_frame(
        self,
        message: str,
        turn_admission: ResponsesWsTurnAdmission | None = None,
        quota_settlements: tuple[ResponsesWsFrameQuotaSettlement, ...] = (),
    ) -> None:
        guarded: Final = await self._guard_frame(message)
        if guarded is None:
            await _settle_frame_quota(quota_settlements)
            return
        admitted: Final = await self._admit_or_reject_turn(guarded, message, turn_admission, quota_settlements)
        if admitted is None:
            return
        if guarded.pii_tokens:
            self._remember_pii_tokens(guarded.pii_tokens)
        masked: Final = await self._mask_response_create(guarded.frame)
        self._record_client_frame(masked, guarded.guardrail_information, admitted.reservation, quota_settlements)
        try:
            await self.backend_ws.send(masked)
        except Exception:
            await give_back_turn_reservations(admitted.reservation.values())
            raise

    def _remember_pii_tokens(self, pii_tokens: Mapping[str, str]) -> None:
        metadata: Final = self.request_data.get("metadata")
        known: Final = metadata.get("pii_tokens") if _is_json_object(metadata) else None
        self.request_data["metadata"] = {
            **(metadata if _is_json_object(metadata) else {}),
            "pii_tokens": {**(known if _is_str_mapping(known) else {}), **pii_tokens},
        }

    async def _record_backend_event(self, event: str) -> None:
        event_obj: Final = _json_object_or_none(event)
        if event_obj is None:
            return
        answered_lane: Final = _ws_stream_id(event_obj)
        if answered_lane is not None:
            self._answered_lanes = self._answered_lanes | {answered_lane}
        if event_obj.get("type") not in RESPONSES_WS_LOGGED_EVENT_TYPES:
            return
        turn: Final = (
            self._turn_ended_by_error(event_obj)
            if event_obj.get("type") == "error"
            else self._turn_taking_response_event(event_obj)
        )
        if turn is None:
            return
        if event_obj.get("type") not in _RESPONSES_WS_TERMINAL_EVENT_TYPES:
            return
        await _finish_even_if_cancelled(_settle_frame_quota(turn.quota_settlements, turn.events))
        if event_obj.get("type") in _HISTORY_TERMINAL_EVENT_TYPES:
            self._served_histories = _with_served_history(self._served_histories, event_obj)
            served_response: Final = event_obj.get("response")
            self._remember_connection_timing(
                served_response.get("output") if _is_json_object(served_response) else None
            )
            await self._record_turn_usage(turn)
        self._open_turns = tuple(open_turn for open_turn in self._open_turns if open_turn is not turn)
        self._log_turn(turn)
        if turn.unmatched_error is not None:
            self._log_error_alone(turn.unmatched_error)

    def _turn_taking_response_event(self, event: Mapping[str, object]) -> _ResponsesWsTurn:
        matched: Final = _turn_index_for_event(self._open_turns, event, self._answered_lanes)
        if matched is None:
            self._start_turn(None, stream_id=_ws_stream_id(event))
        index: Final = len(self._open_turns) - 1 if matched is None else matched
        turn: Final = self._open_turns[index].with_event(event)
        self._open_turns = (*self._open_turns[:index], turn, *self._open_turns[index + 1 :])
        return turn

    def _turn_ended_by_error(self, error: Mapping[str, object]) -> _ResponsesWsTurn | None:
        placement: Final = _place_ws_error(
            self._open_turns,
            error,
            other_frames_unanswered=bool(self._other_frames_unanswered),
            answered_lanes=self._answered_lanes,
        )
        self._other_frames_unanswered = _other_frames_still_unanswered(self._other_frames_unanswered, error)
        self._open_turns = placement.turns
        if placement.logged_alone:
            self._log_error_alone(error)
        return placement.closed

    def _log_error_alone(self, error: Mapping[str, object]) -> None:
        """Log as its own failed call an ``error`` no open turn is ended by: one about a frame that is not a
        ``response.create``, or one that arrived while a turn was running, once that turn has closed on its own
        result."""
        self._start_turn(None)
        errored: Final = self._open_turns[-1].with_event(error)
        self._open_turns = self._open_turns[:-1]
        self._log_turn(errored)

    async def _record_turn_usage(self, turn: _ResponsesWsTurn) -> None:
        from litellm.cost.realtime.calculator import ResponsesWebSocketTokenUsageProcessor

        turn_litellm_params: Final = _json_object_or_none(
            turn.logging_obj.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
        )
        if self.turn_usage_recorder is None or turn_litellm_params is None:
            return
        try:
            usage: Final = ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(
                turn.events
            )
            await _finish_even_if_cancelled(self.turn_usage_recorder(turn_litellm_params, usage.total_tokens))
        except Exception as e:  # noqa: BLE001  # a turn not counted early is still counted by its logging
            verbose_logger.debug("Responses WS turn usage not counted before its terminal event: %s", e)

    def _log_open_turns(self) -> None:
        open_turns: Final = self._open_turns
        self._open_turns = ()
        if open_turns and self.on_unfinished_turn is not None:
            self.on_unfinished_turn()
        for turn in open_turns:
            keep_turn_reservations(turn.reservation.values())
            if turn.events or turn.unmatched_error is not None:
                self._log_turn(turn if turn.unmatched_error is None else turn.with_event(turn.unmatched_error))

    def _log_turn(self, turn: _ResponsesWsTurn) -> None:
        events: Final = list(turn.events)
        exception: Final = turn.failure(self.authorized_model or "", self.custom_llm_provider or "", self.logging_obj)
        if exception is None:
            spawn_logging_task(
                asyncio.get_running_loop(),
                turn.logging_obj.dispatch_success_handlers(events, prefer_async_handlers=True),
                task_name="Responses WebSocket success logging",
            )
            return
        if self._failure is None:
            self._failure = exception
        _record_usage_for_failure(turn.logging_obj, events)
        traceback_exception: Final = "".join(traceback.format_exception(exception))
        spawn_logging_task(
            asyncio.get_running_loop(),
            turn.logging_obj.dispatch_failure_handlers(exception, traceback_exception, prefer_async_handlers=True),
            task_name="Responses WebSocket failure logging",
        )

    def _wrap_response_event(self, response_str: str) -> str:
        try:
            event_obj: Final = _load_json_object(response_str)
        except (json.JSONDecodeError, TypeError):
            return response_str
        response: Final = event_obj.get("response")
        if _is_json_object(response):
            wrapped_response: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=response,
                custom_llm_provider=self.custom_llm_provider,
                litellm_metadata=self.litellm_metadata,
            )
            return json.dumps({**event_obj, "response": wrapped_response})
        affinity_model_id: Final = ResponsesAPIRequestUtils.affinity_model_id(self.litellm_metadata)
        wrapped_event: Final = (
            None
            if affinity_model_id is None
            else ResponsesAPIRequestUtils.affinity_encoded_stream_event(event_obj, affinity_model_id)
        )
        return response_str if wrapped_event is None else json.dumps(wrapped_event)

    async def backend_to_client(self) -> None:
        """Forward events from backend WebSocket to the client."""
        import websockets

        try:
            while True:
                try:
                    raw_response = await self.backend_ws.recv(decode=False)
                except TypeError:
                    raw_response = await self.backend_ws.recv()

                if isinstance(raw_response, bytes):
                    response_str = raw_response.decode("utf-8")
                else:
                    response_str = raw_response

                # When apply_to_output masking is active, suppress delta events
                # and the text-bearing "done" events. Per-fragment Presidio
                # cannot reliably catch PII spanning multiple delta chunks (e.g.
                # "alice@" + "example.com"), and the done events carry the full
                # output text that the terminal event (response.completed or
                # response.incomplete) already delivers in fully-masked form;
                # forwarding them would leak unmasked PII before it arrives. The
                # client receives only the masked terminal event.
                if self.output_guardrail_callbacks:
                    try:
                        _evt_payload: Mapping[str, object] = _load_json_object(response_str)
                        _evt_type = _evt_payload.get("type")
                    except (json.JSONDecodeError, TypeError):
                        _evt_type = None
                    if _evt_type in self._DELTA_EVENT_TYPES or _evt_type in self._OUTPUT_DONE_EVENT_TYPES:
                        continue

                unmasked_str = self._unmask_response_event(response_str)
                output_masked_str = await self._mask_response_completed(unmasked_str)
                wrapped_str = self._wrap_response_event(output_masked_str)

                # Log the output-masked form so PII redacted by apply_to_output
                # guardrails does not appear in success logs.
                await self._record_backend_event(wrapped_str)

                await self.websocket.send_text(wrapped_str)

        except websockets.exceptions.ConnectionClosed as e:
            verbose_logger.debug("Responses WS backend connection closed: %s", e)
        except Exception as e:
            verbose_logger.exception("Error in responses WS backend_to_client: %s", e)
        finally:
            self._log_open_turns()

    def _enforce_authorized_model(self, msg_obj: _MutableJsonObject) -> bool:
        """
        Overwrite any ``model`` field in a ``response.create`` frame with the
        connection-authorized model to prevent deployment-substitution attacks.

        Handles both shapes:
          flat:   ``{"type": "response.create", "model": "...", ...}``
          nested: ``{"type": "response.create", "response": {"model": "...", ...}}``

        Returns True if the object was modified.
        """
        if not self.authorized_model:
            return False
        modified = False
        nested: Final = msg_obj.get("response")
        if _is_json_object(nested):
            if nested.get("model") != self.authorized_model:
                nested["model"] = self.authorized_model
                modified = True
            if "model" in msg_obj and msg_obj["model"] != self.authorized_model:
                msg_obj["model"] = self.authorized_model
                modified = True
        elif msg_obj.get("model") != self.authorized_model:
            msg_obj["model"] = self.authorized_model
            modified = True
        return modified

    def _resends_opening_model_elsewhere(self, client_model: object) -> bool:
        return (
            bool(self.authorized_model)
            and client_model != self.authorized_model
            and (self._opening_model is None or client_model == self._opening_model)
        )

    def _with_request_defaults(self, msg_obj: dict[str, object]) -> dict[str, object]:
        if self.request_defaults is None:
            return msg_obj
        nested: Final = msg_obj.get("response")
        turn: Final = self.request_defaults.merged_into(
            nested if _is_json_object(nested) else msg_obj, self._connection_timing
        )
        self._remember_connection_timing(turn.get("input"))
        if _is_json_object(nested):
            return {**msg_obj, "response": turn}
        return {**turn, "type": msg_obj["type"]}

    def _remember_connection_timing(self, items: object) -> None:
        if self.request_defaults is None or self._connection_timing:
            return
        self._connection_timing = reasoning_deadline_items(as_object_list(items) or ())

    async def _mask_response_create(self, message: str) -> str:
        """
        Merge deployment defaults, enforce the authorized model, and apply
        Presidio PII masking to a ``response.create`` message before it is
        forwarded to the upstream provider.

        - Fills the deployment's ``litellm_params`` request defaults into the
          frame the way the HTTP ``/v1/responses`` path does: client-set keys
          win, ``extra_body`` entries override.
        - Overwrites any ``model`` field with the connection-authorized model
          to prevent deployment-substitution attacks (always applied).
        - Drops Codex's Responses-Lite marker from ``client_metadata`` when
          the frame names the socket's opening model and the gateway sends
          the turn to another model.
        - Walks the ``input`` and ``instructions`` fields, calls ``check_pii``
          on every text block, and stores the resulting ``pii_tokens`` map in
          ``self.request_data["metadata"]`` for later unmasking.

        Non-``response.create`` messages are returned unchanged.
        """
        try:
            parsed: Final = _load_json_object(message)
        except (json.JSONDecodeError, TypeError):
            return message

        if parsed.get("type") != "response.create":
            return message

        named_model: Final = _frame_model(parsed)
        client_model: Final = self._opening_model if named_model is None else named_model
        authorized_obj: Final = self._with_request_defaults(parsed)
        defaults_applied: Final = authorized_obj != parsed

        # Always enforce the authorized model, even when PII masking is off.
        model_modified: Final = self._enforce_authorized_model(authorized_obj)
        upstream_obj: Final = _upstream_response_create(
            authorized_obj,
            self.authorized_model or "",
            self.custom_llm_provider,
            keeps_responses_lite=not self._resends_opening_model_elsewhere(client_model),
        )
        msg_obj: Final = authorized_obj if upstream_obj is None else upstream_obj
        frame_modified: Final = model_modified or upstream_obj is not None or defaults_applied

        if not self.guardrail_callbacks:
            return json.dumps(msg_obj) if frame_modified else message

        if "metadata" not in self.request_data:
            self.request_data["metadata"] = {}

        modified = frame_modified
        guardrail_cbs: Final[tuple[PresidioGuardrailCallback, ...]] = tuple(self.guardrail_callbacks)
        for cb in guardrail_cbs:
            presidio_config = cb.get_presidio_settings_from_request_data(self.request_data)
            # response.create carries client text in two shapes:
            #   flat:   {"type": "response.create", "input": ..., "instructions": ...}
            #   nested: {"type": "response.create", "response": {"input": ..., "instructions": ...}}
            # Mask "input" and "instructions" in both shapes so PII is never
            # forwarded unmasked regardless of where the client places it.
            nested_candidate = msg_obj.get("response")
            nested_response = nested_candidate if _is_json_object(nested_candidate) else None
            text_containers: list[tuple[_MutableJsonObject, str]] = []
            for container in (msg_obj, nested_response):
                if container is None:
                    continue
                if "input" in container:
                    text_containers.append((container, "input"))
                if isinstance(container.get("instructions"), str):
                    text_containers.append((container, "instructions"))

            for container, key in text_containers:
                field_value = container[key]

                if isinstance(field_value, str):
                    container[key] = await cb.check_pii(
                        text=field_value,
                        output_parse_pii=True,
                        presidio_config=presidio_config,
                        request_data=self.request_data,
                    )
                    modified = True

                elif _is_json_array(field_value):
                    for item in field_value:
                        if not _is_json_object(item):
                            continue
                        for item_field in ("content", "output"):
                            value = item.get(item_field)
                            if isinstance(value, str):
                                item[item_field] = await cb.check_pii(
                                    text=value,
                                    output_parse_pii=True,
                                    presidio_config=presidio_config,
                                    request_data=self.request_data,
                                )
                                modified = True
                            elif _is_json_array(value):
                                for block in value:
                                    if not _is_json_object(block):
                                        continue
                                    block_text = block.get("text")
                                    if block.get("type") in RESPONSES_WS_MASKABLE_TEXT_BLOCK_TYPES and isinstance(
                                        block_text, str
                                    ):
                                        block["text"] = await cb.check_pii(
                                            text=block_text,
                                            output_parse_pii=True,
                                            presidio_config=presidio_config,
                                            request_data=self.request_data,
                                        )
                                        modified = True

        return json.dumps(msg_obj) if modified else message

    # Delta event types whose ``delta`` field may contain PII tokens.
    _DELTA_EVENT_TYPES = _PII_DELTA_EVENT_TYPES

    # Terminal events that carry the full output text or tool-call arguments
    # already delivered by ``response.completed``. Suppressed when output masking
    # is active so the unmasked copy never reaches the client before the masked
    # completed event.
    _OUTPUT_DONE_EVENT_TYPES = frozenset(
        {
            "response.output_text.done",
            "response.refusal.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.function_call_arguments.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
        }
    )

    def _unmask_response_event(self, response_str: str) -> str:
        """
        Apply Presidio PII unmasking to backend events before forwarding to
        the client.

        Handles two shapes:
        - ``response.completed``: walks ``response.output[*].content[*].text``
        - streaming delta events (``response.output_text.delta``, etc.):
          replaces tokens in the ``delta`` field

        Uses the ``pii_tokens`` map stored during ``_mask_response_create`` to
        replace every token (e.g. ``<EMAIL_ADDRESS_1>``) with the original
        value.  Events with no stored tokens are returned unchanged.
        """
        if not self.guardrail_callbacks:
            return response_str

        metadata: Final = self.request_data.get("metadata")
        raw_pii_tokens: Final = metadata.get("pii_tokens") if _is_json_object(metadata) else None
        pii_tokens: Final[Mapping[str, str]] = raw_pii_tokens if _is_str_mapping(raw_pii_tokens) else {}
        if not pii_tokens:
            return response_str

        cb: Final = self.guardrail_callbacks[0]
        unmask_pii_text: Final = _required_attribute(cb, _UNMASK_PII_TEXT_ATTR)
        return _unmask_responses_event(response_str, pii_tokens, unmask_pii_text)

    async def _mask_response_completed(self, response_str: str) -> str:
        """
        Apply Presidio output masking (apply_to_output=True) to the terminal
        ``response.completed`` or ``response.incomplete`` event before it is
        forwarded to the client.

        Walks ``response.output[*].content[*]`` and masks every ``text`` and ``refusal``,
        as well as ``response.output[*].arguments`` on function-call items and
        ``response.output[*].summary[*].text`` on reasoning items. Delta and
        ``*.done`` events are suppressed upstream in ``backend_to_client`` when
        output masking is active, so only the authoritative full-output view
        reaches this method; events of other types are returned unchanged.
        """
        if not self.output_guardrail_callbacks:
            return response_str

        try:
            evt_obj: Final[Mapping[str, object]] = _load_json_object(response_str)
        except (json.JSONDecodeError, TypeError):
            return response_str

        if evt_obj.get("type") not in _HISTORY_TERMINAL_EVENT_TYPES:
            return response_str

        modified = False
        for cb in self.output_guardrail_callbacks:
            presidio_config = cb.get_presidio_settings_from_request_data(self.request_data)
            response_obj = evt_obj.get("response")
            if not _is_json_object(response_obj):
                continue
            output_items = response_obj.get("output")
            for output_item in output_items if _is_json_array(output_items) else []:
                if not _is_json_object(output_item):
                    continue
                arguments = output_item.get("arguments")
                if isinstance(arguments, str):
                    masked_args = await cb.check_pii(
                        text=arguments,
                        output_parse_pii=False,
                        presidio_config=presidio_config,
                        request_data=self.request_data,
                    )
                    if masked_args != arguments:
                        output_item["arguments"] = masked_args
                        modified = True
                summary = output_item.get("summary")
                if _is_json_array(summary):
                    for summary_block in summary:
                        if not _is_json_object(summary_block):
                            continue
                        summary_text = summary_block.get("text")
                        if isinstance(summary_text, str):
                            masked_summary = await cb.check_pii(
                                text=summary_text,
                                output_parse_pii=False,
                                presidio_config=presidio_config,
                                request_data=self.request_data,
                            )
                            if masked_summary != summary_text:
                                summary_block["text"] = masked_summary
                                modified = True
                content = output_item.get("content")
                if not _is_json_array(content):
                    continue
                for content_block in content:
                    if not _is_json_object(content_block):
                        continue
                    for text_field in _CONTENT_TEXT_FIELDS:
                        text = content_block.get(text_field)
                        if not isinstance(text, str):
                            continue
                        masked = await cb.check_pii(
                            text=text,
                            output_parse_pii=False,
                            presidio_config=presidio_config,
                            request_data=self.request_data,
                        )
                        if masked != text:
                            content_block[text_field] = masked
                            modified = True

        return json.dumps(evt_obj) if modified else response_str

    async def _enforce_or_reject_frame(self, message: str) -> tuple[ResponsesWsFrameQuotaSettlement, ...] | None:
        """Run the per-frame project quota check and return the charge's settlements.

        On rejection, sends an ``error`` event to the client and returns None
        so the frame is dropped instead of forwarded, and the connection
        stays open for the client to retry once the window resets.
        """
        try:
            return await _enforce_frame_project_quota(
                self.quota_callbacks, self.user_api_key_dict, self.model_group or self.authorized_model, message
            )
        except RateLimitError as e:
            await self._send_turn_refusal(e)
            return None

    async def _admit_or_reject_turn(
        self,
        guarded: GuardedResponsesWsFrame,
        message: str,
        turn_admission: ResponsesWsTurnAdmission | None,
        quota_settlements: Sequence[ResponsesWsFrameQuotaSettlement],
    ) -> _AdmittedTurn | None:
        verdict: Final = await _admit_frame_turn(
            turn_admission, self.token_limits, self._served_histories, message, self.request_defaults
        )
        match verdict:
            case _AdmittedTurn():
                return verdict
            case _RefusedTurn(rejection=rejection):
                if self._failure is None:
                    self._failure = rejection
                await _reject_guarded_turn(self.websocket, guarded, rejection, quota_settlements)
                return None

    async def _send_turn_refusal(self, refusal: RateLimitError) -> None:
        try:
            await self.websocket.send_text(turn_refusal_frame(refusal))
        except Exception:  # noqa: BLE001, S110  # client may already be gone
            pass

    async def client_to_backend(self) -> None:
        """Forward response.create events from client to backend."""
        try:
            if (
                self.first_message is not None
                and (first_quota_settlements := await self._enforce_or_reject_frame(self.first_message)) is not None
            ):
                await self._forward_guarded_frame(self.first_message, quota_settlements=first_quota_settlements)

            while True:
                message = await self.websocket.receive_text()
                if (quota_settlements := await self._enforce_or_reject_frame(message)) is None:
                    continue
                await self._forward_guarded_frame(message, self.turn_admission, quota_settlements)

        except Exception as e:
            verbose_logger.debug("Responses WS client_to_backend ended: %s", e)

    async def bidirectional_forward(self) -> Exception | None:
        forward_task: Final = asyncio.create_task(self.backend_to_client())
        try:
            await self.client_to_backend()
        except Exception:
            pass
        finally:
            if not forward_task.done():
                forward_task.cancel()
                try:
                    await forward_task
                except asyncio.CancelledError:
                    pass
            try:
                await self.backend_ws.close()
            except Exception:
                pass
        return self._failure


# ---------------------------------------------------------------------------
# Managed WebSocket mode (HTTP-backed, provider-agnostic)
# ---------------------------------------------------------------------------

_RESPONSE_CREATE_PARAMS: Final[frozenset[str]] = (
    get_openai_response_types().ResponsesAPIRequestParams.__required_keys__
    | get_openai_response_types().ResponsesAPIRequestParams.__optional_keys__
    | {"drop_params"}
)

_MANAGED_WS_SKIP_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "litellm_logging_obj",
        "litellm_call_id",
        "aresponses",
        "_aresponses_websocket",
        "user_api_key_dict",
    }
)

_WARMUP_RESPONSE_ID_PREFIX: Final = "resp_warmup_"
# A warmup is answered without a provider call, so no quota or rate limit slows a client that keeps sending them.
# Past either limit a connection forgets its oldest, and refuses a turn continuing from one it forgot.
_MAX_RETAINED_WARMUP_INPUT_BYTES: Final = 8_000_000
_MAX_RETAINED_WARMUPS: Final = 1_000


@dataclass(frozen=True, slots=True)
class _WarmupTurn:
    """What a ``generate: false`` frame carried, which the turn continuing from its synthetic response inherits."""

    input_json: bytes = b"null"
    previous_response_id: str | None = None

    @property
    def retained_bytes(self) -> int:
        return len(self.input_json) + len((self.previous_response_id or "").encode())


class ManagedResponsesWebSocketHandler:
    """
    Handles Responses API WebSocket mode for providers that do not expose a
    native ``wss://`` responses endpoint.

    Instead of proxying to a provider WebSocket, this handler:
    - Listens for ``response.create`` events from the client
    - Makes HTTP streaming calls via ``litellm.aresponses(stream=True)``
    - Serialises and forwards every streaming event back over the WebSocket
    - Supports ``previous_response_id`` for multi-turn conversations via
      in-memory session tracking (avoids async DB-write timing issues)
    - Supports sequential requests over a single persistent connection

    This makes every provider that LiteLLM can reach over HTTP available on
    the WebSocket transport without any provider-specific changes.
    """

    def __init__(
        self,
        websocket: ResponsesClientWebSocket,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        litellm_metadata: Mapping[str, object] | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | None = None,
        custom_llm_provider: str | None = None,
        first_message: str | None = None,
        quota_callbacks: Sequence[ProjectQuotaCallback] | None = None,
        turn_admission: ResponsesWsTurnAdmission | None = None,
        frame_guard: ResponsesWsFrameGuard | None = None,
        guardrail_callbacks: Sequence[PresidioGuardrailCallback] | None = None,
        on_unfinished_turn: Callable[[], None] | None = None,
        token_limits: ResponsesWsTokenLimits | None = None,
        socket_model_check: ResponsesWsModelCheck | None = None,
        **kwargs: object,
    ) -> None:
        self.websocket = websocket
        self.model = model
        self.frame_guard = frame_guard
        self.on_unfinished_turn: Callable[[], None] | None = on_unfinished_turn
        self.guardrail_callbacks: tuple[PresidioGuardrailCallback, ...] = tuple(guardrail_callbacks or ())
        self._pii_tokens: Mapping[str, str] = {}
        self._model_file_id_mapping: Mapping[str, Mapping[str, str]] = MappingProxyType({})
        self.logging_obj = logging_obj
        self.user_api_key_dict = user_api_key_dict
        self.litellm_metadata: Mapping[str, object] = litellm_metadata or {}
        self.model_group: str | None = _connection_model_group(self.litellm_metadata)
        self.socket_model_check: ResponsesWsModelCheck | None = socket_model_check
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.custom_llm_provider = custom_llm_provider
        self._connection_provider = self._resolve_provider(model) or custom_llm_provider
        self.first_message = first_message
        self.quota_callbacks: tuple[ProjectQuotaCallback, ...] = tuple(quota_callbacks) if quota_callbacks else ()
        self.turn_admission: ResponsesWsTurnAdmission | None = turn_admission
        self.token_limits: ResponsesWsTokenLimits | None = token_limits
        self._served_histories: Mapping[str, ResponsesWsTurnHistory] = MappingProxyType({})
        self._failure: Exception | None = None
        # Carry through safe pass-through kwargs (e.g. extra_headers)
        self.extra_kwargs: dict[str, object] = {k: v for k, v in kwargs.items() if k not in _MANAGED_WS_SKIP_KWARGS}
        deployment_extra_body: Final = self.extra_kwargs.get("extra_body")
        self.deployment_request_params: ResponsesWebSocketRequestDefaults = ResponsesWebSocketRequestDefaults(
            fill_missing=MappingProxyType({}),
            overrides=MappingProxyType(
                {
                    **ResponsesAPIRequestUtils.get_requested_response_api_optional_param(dict(self.extra_kwargs)),
                    **(deployment_extra_body if _is_json_object(deployment_extra_body) else {}),
                }
            ),
        )
        # In-memory session history: response_id → full accumulated message list.
        # Keyed by the DECODED (pre-encoding) response ID from response.completed.
        # This avoids the async DB-write race condition where spend logs haven't
        # been committed yet when the next response.create arrives.
        self._session_history: dict[str, list[dict[str, object]]] = {}
        self._cut_off_call_ids: Mapping[str, frozenset[str]] = MappingProxyType({})
        self._warmup_turns: Final[OrderedDict[str, _WarmupTurn]] = (  # mutable-ok: oldest-first eviction queue
            OrderedDict()
        )
        self._retained_warmup_input_bytes: int = 0
        self._own_warmup_id_prefix: Final = f"{_WARMUP_RESPONSE_ID_PREFIX}{uuid.uuid4().hex}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_chunk(chunk: object) -> str | None:
        """Serialize a streaming chunk to a JSON string for WebSocket transmission."""
        try:
            if isinstance(chunk, _HasModelDumpJson):
                return chunk.model_dump_json(exclude_none=True)
            if isinstance(chunk, _HasModelDump):
                return json.dumps(chunk.model_dump(exclude_none=True), default=str)
            if _is_json_object(chunk):
                return json.dumps(chunk, default=str)
            return json.dumps(str(chunk))
        except Exception as exc:
            verbose_logger.debug("ManagedResponsesWS: failed to serialize chunk: %s", exc)
            return None

    async def _send_error(self, status: int, message: str, error_type: str = "server_error") -> None:
        await self._send_frame(responses_ws_error_frame(status, error_type, message))

    async def _send_frame(self, frame: str) -> None:
        with contextlib.suppress(Exception):
            await self.websocket.send_text(frame)

    def _get_history_messages(
        self, previous_response_id: str, current_messages: Sequence[Mapping[str, object]]
    ) -> list[dict[str, object]]:
        """
        Return accumulated message history for *previous_response_id*.

        The key is the *decoded* response ID (the raw provider response ID before
        LiteLLM base64-encodes it into the ``resp_...`` format).
        """
        decoded: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(previous_response_id)
        raw_id: Final = decoded.get("response_id", previous_response_id)
        skipped_call_ids: Final = self._cut_off_call_ids.get(raw_id, frozenset()) - _call_ids(current_messages)
        return [item for item in self._session_history.get(raw_id, []) if not _has_call_id_in(item, skipped_call_ids)]

    def _store_history(self, response_id: str, messages: list[dict[str, object]]) -> None:
        """
        Store the complete accumulated message history for *response_id*.

        Replaces any prior value — callers are responsible for passing the full
        history (prior turns + current input + new output).
        """
        self._session_history[response_id] = messages

    @staticmethod
    def _extract_response_id(completed_event: _TerminalEvent) -> str | None:
        """
        Pull the raw (decoded) response ID out of a terminal (``response.completed`` or ``response.incomplete``) event.
        Returns *None* if the event doesn't contain a usable ID.
        """
        resp_obj: Final = completed_event.get("response", {})
        raw_id: Final = resp_obj.get("id") if _is_json_object(resp_obj) else None
        encoded_id: Final[str | None] = raw_id if isinstance(raw_id, str) else None
        if not encoded_id:
            return None
        decoded: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(encoded_id)
        return decoded.get("response_id", encoded_id)

    @staticmethod
    def _extract_output_messages(
        completed_event: _TerminalEvent,
        answered_approval_ids: frozenset[str] = frozenset(),
    ) -> list[dict[str, object]]:
        """
        Convert output items in a terminal (``response.completed`` or ``response.incomplete``) event into Responses
        API message dicts suitable for the next turn's ``input``, keeping every item a later turn can answer.
        """
        resp_obj: Final = completed_event.get("response", {})
        if not _is_json_object(resp_obj):
            return []
        output: Final = resp_obj.get("output")
        messages: Final[list[dict[str, object]]] = []
        for item in output if _is_json_array(output) else []:
            if not _is_json_object(item):
                continue
            item_type = item.get("type")
            role = item.get("role", "assistant")
            if item_type == "message":
                content_parts = item.get("content")
                text_parts = [
                    p.get("text", "")
                    for p in (content_parts if _is_json_array(content_parts) else [])
                    if isinstance(p, dict) and p.get("type") in ("output_text", "text")
                ]
                text = "".join(text_parts)
                if text:
                    messages.append(
                        {
                            "type": "message",
                            "role": role,
                            "content": [{"type": "output_text", "text": text}],
                        }
                    )
            elif _is_replayed_call_item(item, answered_approval_ids):
                messages.append(item)
        return messages

    @staticmethod
    def _input_to_messages(input_val: object) -> list[dict[str, object]]:
        """
        Normalise the ``input`` field of a ``response.create`` event to a list
        of Responses API message dicts.
        """
        if isinstance(input_val, str):
            return [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": input_val}],
                }
            ]
        if _is_json_array(input_val):
            return [item for item in input_val if _is_json_object(item)]
        return []

    # ------------------------------------------------------------------
    # _process_response_create sub-methods
    # ------------------------------------------------------------------

    async def _parse_message(self, raw_message: str) -> _MutableJsonObject | None:
        """Parse raw WS text; return the message dict or None (JSON error / ignored type)."""
        try:
            msg_obj: Final = _load_json_object(raw_message)
        except json.JSONDecodeError:
            await self._send_error(400, "Invalid JSON in response.create event", "invalid_request_error")
            return None
        if msg_obj.get("type") != "response.create":
            # Silently ignore non-response.create messages (e.g. warmup pings)
            return None
        return msg_obj

    @staticmethod
    def _is_warmup_frame(msg_obj: _MutableJsonObject) -> bool:
        """Return True for a response.create whose generate flag is false."""
        nested: Final = msg_obj.get("response")
        source: Final = nested if _is_json_object(nested) and nested else msg_obj
        return source.get("generate") is False

    @staticmethod
    def _is_warmup_response_id(response_id: str | None) -> bool:
        """Return True for synthetic warmup IDs that only exist on this connection."""
        if not response_id:
            return False
        decoded: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id)
        raw_id: Final = decoded.get("response_id", response_id)
        return str(raw_id).startswith(_WARMUP_RESPONSE_ID_PREFIX)

    @staticmethod
    def _warmup_source_params(msg_obj: _MutableJsonObject) -> dict[str, object]:
        nested: Final = msg_obj.get("response")
        if _is_json_object(nested) and nested:
            return nested
        return {k: v for k, v in msg_obj.items() if k != "type"}

    def _warmup_chain(self, response_id: str | None) -> tuple[tuple[Mapping[str, object], ...], str | None]:
        """Everything the warmups ending at *response_id* carried, oldest first, and the response the first of them
        continued from."""
        newest_first: Final = tuple(
            self._warmup_turns.get(warmup_id, _WarmupTurn()) for warmup_id in self._warmup_ids_ending_at(response_id)
        )
        carried: Final = tuple(
            chain.from_iterable(
                self._input_to_messages(_load_json_value(warmup.input_json)) for warmup in reversed(newest_first)
            )
        )
        return carried, newest_first[-1].previous_response_id if newest_first else response_id

    def _warmup_ids_ending_at(self, response_id: str | None) -> Iterator[str]:
        link: str | None = response_id  # rebind-ok: walks back one warmup per pass
        while link is not None and self._is_warmup_response_id(link):
            warmup_id = _original_response_id(link)
            yield warmup_id
            link = self._warmup_turns.get(warmup_id, _WarmupTurn()).previous_response_id

    def _continues_a_forgotten_warmup(self, msg_obj: _MutableJsonObject) -> bool:
        previous_response_id: Final = _optional_str(self._warmup_source_params(msg_obj).get("previous_response_id"))
        return any(
            warmup_id.startswith(self._own_warmup_id_prefix) and warmup_id not in self._warmup_turns
            for warmup_id in self._warmup_ids_ending_at(previous_response_id)
        )

    def _without_warmup_link(self, msg_obj: _MutableJsonObject) -> _MutableJsonObject:
        """Swap a ``previous_response_id`` naming a warmup for what that warmup carried: its input, ahead of this
        frame's own, and the response it continued from when this connection served it. The frame then gets the same
        quota, guardrail, and history handling as a turn that sent all of it itself."""
        params: Final = self._warmup_source_params(msg_obj)
        previous_response_id: Final = _optional_str(params.get("previous_response_id"))
        if previous_response_id is None or not self._is_warmup_response_id(previous_response_id):
            return msg_obj
        warmup_input, continued_response_id = self._warmup_chain(previous_response_id)
        served_here: Final = (
            continued_response_id is not None
            and ResponsesAPIRequestUtils.decode_responses_api_response_id(continued_response_id).get(
                "response_id", continued_response_id
            )
            in self._session_history
        )
        turn: Final[Mapping[str, object]] = {
            **{key: value for key, value in params.items() if key != "previous_response_id"},
            **({"previous_response_id": continued_response_id} if served_here else {}),
            **({"input": [*warmup_input, *self._input_to_messages(params.get("input"))]} if warmup_input else {}),
        }
        spliced: Final[dict[str, object]] = (  # mutable-ok: stands in for the parsed frame, which is a dict
            {**dict(msg_obj.items()), "response": turn}
            if msg_obj.get("response") is params
            else {"type": "response.create", **turn}
        )
        return spliced

    def _build_warmup_response(self, msg_obj: _MutableJsonObject) -> dict[str, object]:
        """Build a minimal completed Responses API object for a warmup ack."""
        source: Final = self._warmup_source_params(msg_obj)
        wire_model: Final = source.get("model") or self.model_group or self.model
        return {
            "id": f"{self._own_warmup_id_prefix}{uuid.uuid4().hex}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": wire_model,
            "output": [],
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        }

    async def _send_warmup_ack(self, msg_obj: _MutableJsonObject) -> None:
        """
        Acknowledge a generate=false prewarm without calling the provider.

        Codex blocks on the warmup turn until it receives response.created and
        response.completed over the WebSocket. Managed HTTP providers cannot
        honor a warmup, so we synthesize the completion locally and keep what
        the frame carried for the turn that continues from it.
        """
        response: Final = self._build_warmup_response(msg_obj)
        source: Final = self._warmup_source_params(msg_obj)
        warmup: Final = _WarmupTurn(
            input_json=json.dumps(source.get("input"), ensure_ascii=False).encode(),
            previous_response_id=_optional_str(source.get("previous_response_id")),
        )
        if warmup.retained_bytes <= _MAX_RETAINED_WARMUP_INPUT_BYTES:
            self._warmup_turns[str(response["id"])] = warmup
            self._retained_warmup_input_bytes += warmup.retained_bytes
        while (
            self._retained_warmup_input_bytes > _MAX_RETAINED_WARMUP_INPUT_BYTES
            or len(self._warmup_turns) > _MAX_RETAINED_WARMUPS
        ):
            self._retained_warmup_input_bytes -= self._warmup_turns.popitem(last=False)[1].retained_bytes
        for event_type, status in (
            ("response.created", "in_progress"),
            ("response.completed", "completed"),
        ):
            event = {
                "type": event_type,
                "response": {**response, "status": status},
            }
            serialized = self._serialize_chunk(event)
            if serialized is None:
                continue
            await self.websocket.send_text(serialized)

    @staticmethod
    def _build_base_call_kwargs(msg_obj: _MutableJsonObject) -> dict[str, object]:
        """
        Extract Responses API params from the event, handling both wire formats:
          Nested: {"type": "response.create", "response": {"input": [...], ...}}
          Flat:   {"type": "response.create", "input": [...], "model": "...", ...}
        """
        nested: Final = msg_obj.get("response")
        response_params: Final[dict[str, object]] = (
            nested if _is_json_object(nested) and nested else {k: v for k, v in msg_obj.items() if k != "type"}
        )
        return {
            param: response_params[param]
            for param in _RESPONSE_CREATE_PARAMS
            if param in response_params and response_params[param] is not None
        }

    def _apply_history(
        self,
        call_kwargs: dict[str, object],
        previous_response_id: str | None,
        current_messages: list[dict[str, object]],
        prior_history: list[dict[str, object]],
    ) -> None:
        """Prepend in-memory turn history, or fall back to DB-based reconstruction."""
        if not previous_response_id:
            return
        if prior_history:
            call_kwargs["input"] = prior_history + current_messages
            verbose_logger.debug(
                "ManagedResponsesWS: prepended %d history messages for previous_response_id=%s",
                len(prior_history),
                previous_response_id,
            )
        else:
            verbose_logger.debug(
                "ManagedResponsesWS: no in-memory history for previous_response_id=%s; "
                "falling back to DB-based session reconstruction",
                previous_response_id,
            )
            # Fall back to DB-based session reconstruction (may work for
            # cross-connection multi-turn when spend logs are committed)
            call_kwargs["previous_response_id"] = previous_response_id

    async def _is_socket_model(self, name: str, turn: Mapping[str, object]) -> bool | Exception:
        return name == self.model_group or (
            self.socket_model_check is not None and await self.socket_model_check(name, turn)
        )

    @staticmethod
    def _resolve_provider(model: str | None) -> str | None:
        """Resolve the LLM provider for a model string, or None if unresolvable."""
        if not model:
            return None
        try:
            from litellm import get_llm_provider

            _, provider, _, _ = get_llm_provider(model=model)
            return provider
        except Exception:
            return None

    def _same_provider(self, model: str | None) -> bool:
        """Return True if model uses the same LLM provider as the connection model."""
        if model is None or model == self.model:
            return True
        event_provider: Final = self._resolve_provider(model)
        if event_provider is None:
            return False
        return event_provider == self._connection_provider

    def _inject_credentials(self, call_kwargs: dict[str, object], model: str | None = None) -> None:
        """Inject connection-level credentials and metadata into call_kwargs."""
        if self.api_key is not None:
            call_kwargs["api_key"] = self.api_key
        if self.api_base is not None:
            call_kwargs["api_base"] = self.api_base
        if self.timeout is not None:
            call_kwargs["timeout"] = self.timeout
        # Only force connection-level custom_llm_provider when the per-event model
        # uses the same provider as the connection model. If the provider differs
        # (e.g., connection is vertex_ai but event says openai/gpt-4), let litellm
        # re-resolve from the model string. Same-provider model variants (e.g.,
        # vertex_ai/gemini-2.0 -> vertex_ai/gemini-1.5) still inherit the provider.
        if self.custom_llm_provider is not None and self._same_provider(model):
            call_kwargs["custom_llm_provider"] = self.custom_llm_provider
        if self.litellm_metadata:
            call_kwargs["litellm_metadata"] = dict(self.litellm_metadata)

    async def _guard_frame(self, raw_message: str) -> GuardedResponsesWsFrame | None:
        """Same per-frame pre_call guardrail walk as the native socket: a rejected frame errors and is not sent."""
        if self.frame_guard is None:
            return GuardedResponsesWsFrame(frame=raw_message)
        try:
            return await self.frame_guard(raw_message)
        except Exception as e:  # noqa: BLE001  # any guardrail rejection maps to one client-facing error event
            verbose_logger.info("ManagedResponsesWS: pre_call guardrail rejected a response.create frame: %s", e)
            await self._send_frame(_frame_rejection_event(e))
            return None

    @staticmethod
    def _metadata_with_turn_guardrails(
        existing: object, guardrail_information: tuple[Mapping[str, object], ...]
    ) -> Mapping[str, object]:
        """Each turn is its own ``litellm.aresponses`` call, so its guardrail records ride on that call's metadata."""
        return {
            **(existing if _is_json_object(existing) else {}),
            _GUARDRAIL_INFORMATION_KEY: [dict(record) for record in guardrail_information],
        }

    @staticmethod
    def _update_proxy_request(call_kwargs: dict[str, object], model: str) -> None:
        """Update proxy_server_request body so spend logs record the full request."""
        litellm_metadata: Final = require_attributes(
            call_kwargs.get("litellm_metadata") or dict[str, object](), _GetsByKey, "get"
        )
        proxy_server_request: Final = litellm_metadata.get("proxy_server_request") or {}
        if not isinstance(proxy_server_request, dict):
            return
        body: Final = dict(proxy_server_request.get("body") or {})
        body["input"] = call_kwargs.get("input")
        body["store"] = call_kwargs.get("store")
        body["model"] = model
        for k in ("tools", "tool_choice", "instructions", "metadata"):
            if k in call_kwargs and call_kwargs[k] is not None:
                body[k] = call_kwargs[k]
        forwarded_request: Final[dict[str, object]] = {**proxy_server_request, "body": body}
        if "litellm_metadata" not in call_kwargs:
            call_kwargs["litellm_metadata"] = {}
        set_item(call_kwargs["litellm_metadata"], "proxy_server_request", forwarded_request)
        call_kwargs["proxy_server_request"] = forwarded_request

    async def _stream_and_forward(
        self, model: str, call_kwargs: dict[str, object], reservation: Mapping[str, object]
    ) -> object:
        """
        Stream ``litellm.aresponses`` and forward every chunk over the WebSocket.

        Captures the first terminal (``response.completed`` or ``response.incomplete``) event from the chunk object
        directly (before serialization) to avoid a redundant JSON round-trip on every chunk. Returns the terminal
        event dict, or ``None``.
        """
        terminal_event: object = None
        try:
            stream_response: Final = await litellm.aresponses(model=model, **call_kwargs)
            async for chunk in cast(AsyncIterable[object], stream_response):  # cast-ok: aresponses returns a stream
                if chunk is None:
                    continue
                # Read type from the object before serializing to avoid double JSON parse
                chunk_type = getattr(chunk, "type", None) or (chunk.get("type") if _is_json_object(chunk) else None)
                serialized = self._serialize_chunk(chunk)
                if serialized is None:
                    continue
                if chunk_type in _HISTORY_TERMINAL_EVENT_TYPES and terminal_event is None:
                    try:
                        terminal_event = _load_json_value(serialized)
                    except Exception:
                        pass
                try:
                    await self.websocket.send_text(self._unmask_for_client(serialized))
                except Exception as send_exc:
                    verbose_logger.debug("ManagedResponsesWS: error sending chunk to client: %s", send_exc)
                    self._report_unfinished_turn(terminal_event, reservation)
                    return terminal_event  # Client disconnected
        except asyncio.CancelledError:
            self._report_unfinished_turn(terminal_event, reservation)
            raise
        return terminal_event

    def _report_unfinished_turn(self, terminal_event: object, reservation: Mapping[str, object]) -> None:
        if terminal_event is not None:
            return
        forget_turn_give_backs(reservation.values())
        if self.on_unfinished_turn is not None:
            self.on_unfinished_turn()

    def _unmask_for_client(self, serialized: str) -> str:
        """The provider and the turn history keep Presidio's tokens, the client gets the original text back."""
        if not self._pii_tokens or not self.guardrail_callbacks:
            return serialized
        unmask_pii_text: Final = _required_attribute(self.guardrail_callbacks[0], _UNMASK_PII_TEXT_ATTR)
        return _unmask_responses_event(serialized, self._pii_tokens, unmask_pii_text)

    def _save_turn_history(
        self,
        terminal_event: object,
        prior_history: list[dict[str, object]],
        current_messages: list[dict[str, object]],
    ) -> None:
        """Store this terminal (``response.completed`` or ``response.incomplete``) event for future history lookups."""
        if terminal_event is None:
            return
        event: Final = require_attributes(terminal_event, _TerminalEvent, "get")
        new_response_id: Final = self._extract_response_id(event)
        if not new_response_id:
            return
        earlier_messages: Final = prior_history + current_messages
        output_msgs: Final = self._extract_output_messages(event, _answered_approval_ids(earlier_messages))
        all_messages: Final = earlier_messages + output_msgs
        self._store_history(new_response_id, all_messages)
        if event.get("type", None) == "response.incomplete":
            self._cut_off_call_ids = MappingProxyType(
                {**self._cut_off_call_ids, new_response_id: _unanswered_call_ids(output_msgs)}
            )
        verbose_logger.debug(
            "ManagedResponsesWS: stored %d messages for response_id=%s",
            len(all_messages),
            new_response_id,
        )

    # ------------------------------------------------------------------
    # Core request handler
    # ------------------------------------------------------------------

    async def _process_response_create(
        self, raw_message: str, turn_admission: ResponsesWsTurnAdmission | None = None
    ) -> None:
        """
        Parse one ``response.create`` event, call ``litellm.aresponses(stream=True)``,
        and forward every streaming event to the client.

        Multi-turn support via in-memory session history
        ------------------------------------------------
        When ``previous_response_id`` is present in the event:
        1. Look up the accumulated message history in ``self._session_history``
           (keyed by the decoded provider response ID).
        2. Prepend those messages to the current ``input`` so the model has full
           conversation context.
        3. After the stream completes, extract the new response ID and output
           messages from the terminal (``response.completed`` or
           ``response.incomplete``) event and store them in
           ``self._session_history`` for the next turn.

        This in-memory approach avoids the async DB-write race condition that
        occurs when spend logs haven't been committed by the time the second
        ``response.create`` arrives over the same WebSocket connection.
        """
        parsed: Final = await self._parse_message(raw_message)
        if parsed is None:
            return

        # generate=false is a prompt-cache warmup hint (sent by codex prewarm).
        # Native provider sockets handle it server-side, but there is no HTTP
        # equivalent. Managed providers must synthesize a completion so clients
        # like Codex can proceed.
        if self._is_warmup_frame(parsed):
            try:
                await self._send_warmup_ack(parsed)
            except Exception as exc:
                verbose_logger.debug("ManagedResponsesWS: error sending warmup ack: %s", exc)
            return

        if self._continues_a_forgotten_warmup(parsed):
            await self._send_frame(
                responses_ws_error_frame(
                    400,
                    "invalid_request_error",
                    "Previous response was not found on this connection. Send the full request again.",
                    openai_fields={"code": "previous_response_not_found"},
                )
            )
            return

        msg_obj: Final = self._without_warmup_link(parsed)
        turn_message: Final = raw_message if msg_obj is parsed else json.dumps(msg_obj)
        try:
            quota_settlements: Final = await _enforce_frame_project_quota(
                self.quota_callbacks, self.user_api_key_dict, self.model_group or self.model, turn_message
            )
        except RateLimitError as e:
            await self._send_frame(turn_refusal_frame(e))
            return
        guarded: Final = await self._guard_frame(turn_message)
        if guarded is None:
            await _settle_frame_quota(quota_settlements)
            return
        call_kwargs: Final = self._build_base_call_kwargs(_load_json_object(guarded.frame))
        call_kwargs["stream"] = True

        requested_model: Final[str | None] = _optional_str(call_kwargs.pop("model", None))
        socket_model: Final = (
            True
            if requested_model is None
            else await self._is_socket_model(requested_model, MappingProxyType(dict(call_kwargs)))
        )
        if isinstance(socket_model, Exception):
            if self._failure is None:
                self._failure = socket_model
            await _reject_guarded_turn(self.websocket, guarded, socket_model, quota_settlements)
            return
        model: Final[str] = requested_model if requested_model is not None and not socket_model else self.model

        previous_response_id: Final[str | None] = _optional_str(call_kwargs.pop("previous_response_id", None))
        current_messages: Final = self._input_to_messages(call_kwargs.get("input"))

        # Fetch history once; reused in both _apply_history and _save_turn_history
        prior_history: Final = (
            self._get_history_messages(previous_response_id, current_messages) if previous_response_id else []
        )

        client_input: Final = call_kwargs.get("input")
        self._apply_history(call_kwargs, previous_response_id, current_messages, prior_history)
        self._inject_credentials(call_kwargs, model=model)
        self._model_file_id_mapping = MappingProxyType({**self._model_file_id_mapping, **guarded.model_file_id_mapping})
        own_copies: Final = _files_copied_to(self._model_file_id_mapping, self.extra_kwargs.get("model_info"))
        if own_copies:
            call_kwargs["model_file_id_mapping"] = own_copies
        if guarded.guardrail_information:
            call_kwargs["litellm_metadata"] = self._metadata_with_turn_guardrails(
                call_kwargs.get("litellm_metadata"), guarded.guardrail_information
            )
        self._update_proxy_request(call_kwargs, requested_model or self.model_group or model)
        call_kwargs.update(
            {key: value for key, value in self.extra_kwargs.items() if key != "drop_params" or key not in call_kwargs}
        )
        verdict: Final = await _admit_frame_turn(
            turn_admission, self.token_limits, self._served_histories, turn_message, self.deployment_request_params
        )
        if isinstance(verdict, _RefusedTurn):
            if self._failure is None:
                self._failure = verdict.rejection
            await _reject_guarded_turn(self.websocket, guarded, verdict.rejection, quota_settlements)
            return
        if guarded.pii_tokens:
            self._pii_tokens = {**self._pii_tokens, **guarded.pii_tokens}
        turn_litellm_metadata: Final = call_kwargs.get("litellm_metadata")
        call_kwargs["litellm_metadata"] = {
            **(turn_litellm_metadata if _is_json_object(turn_litellm_metadata) else {}),
            **verdict.reservation,
            RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY: self.logging_obj.litellm_call_id,
        }

        try:
            terminal_event: Final = await self._stream_and_forward(model, call_kwargs, verdict.reservation)
        except Exception as exc:
            verbose_logger.exception("ManagedResponsesWS: error processing response.create: %s", exc)
            _ = spawn_logging_task(
                asyncio.get_running_loop(),
                give_back_turn_reservations(verdict.reservation.values()),
                task_name="Responses WebSocket failed turn reservation give-back",
            )
            await self._send_frame(_turn_failure_frame(_as_the_client_sent(exc, client_input)))
            await _settle_frame_quota(quota_settlements)
            return

        if _is_json_object(terminal_event):
            await _settle_frame_quota(quota_settlements, (terminal_event,))
        self._served_histories = _with_served_history(self._served_histories, terminal_event)
        self._save_turn_history(terminal_event, prior_history, current_messages)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def _reject_buffer_first_frame(self, raw_message: str) -> bool:
        with contextlib.suppress(json.JSONDecodeError):
            msg_type: Final = _load_json_object(raw_message).get("type")
            if isinstance(msg_type, str) and msg_type.startswith("content_part_buffer."):
                await self._send_error(
                    400,
                    f"{msg_type} is not supported for this model. It has no native Responses WebSocket.",
                    "invalid_request_error",
                )
                return True
        return False

    async def run(self) -> Exception | None:
        """
        Main loop: accept ``response.create`` events sequentially and handle
        each one before waiting for the next message.

        Each turn runs in its own task, so the request-scoped context a turn sets, such as how much of the cold
        storage sign-in wait it used up, stays with that turn the way it stays with one HTTP request.
        """
        try:
            if self.first_message is not None and not await self._reject_buffer_first_frame(self.first_message):
                await asyncio.create_task(self._process_response_create(self.first_message))

            while True:
                try:
                    message = await self.websocket.receive_text()
                except Exception as exc:
                    verbose_logger.debug("ManagedResponsesWS: client disconnected: %s", exc)
                    break

                await asyncio.create_task(self._process_response_create(message, self.turn_admission))

        except Exception as exc:
            verbose_logger.exception("ManagedResponsesWS: unexpected error: %s", exc)
            await self._send_error(500, f"Internal server error: {exc}")
        return self._failure
