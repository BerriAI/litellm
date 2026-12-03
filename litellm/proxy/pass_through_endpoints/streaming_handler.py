import json
import re
import traceback
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from typing import Final, Literal, Protocol

import httpx
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    bind_budget_reservation_to_callbacks,
    proxy_request_headers,
    stream_cost_injection_requested,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception
from litellm.proxy._types import PassThroughEndpointLoggingResultValues
from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import StandardPassThroughResponseObject, Usage

from .background_response_creator import (
    NOT_A_SETTLEMENT,
    BackgroundResponseSettlementDecision,
    SettlesForCreator,
    leaves_the_caller_unbilled,
)
from .llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)
from .llm_provider_handlers.gemini_passthrough_logging_handler import (
    GeminiPassthroughLoggingHandler,
)
from .llm_provider_handlers.openai_agents_turn_billing import (
    agents_turn_start_from_stream,
    openai_agents_sessions_call,
)
from .llm_provider_handlers.openai_passthrough_logging_handler import (
    OpenAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    TinyFishPassthroughLoggingHandler,
    run_id_from_sse_frames,
    sse_poller_spawned,
)
from .llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from .success_handler import PassThroughEndpointLogging, strip_response_body_for_logging

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_REQUEST_FIELDS: Final = TypeAdapter(dict[str, object])


_SCAN_WINDOW_BYTES: Final = 8192
_RESPONSES_EVENT_RE: Final = re.compile(rb'"type"\s*:\s*"response\.(?:created|completed|incomplete|failed)"')
_MODEL_FIELD_RE: Final = re.compile(rb'"model"\s*:\s*"([^"\\]{1,200})"')
_RESPONSE_ID_RE: Final = re.compile(rb'"id"\s*:\s*"(resp_[^"\\]{1,200})"')
_USAGE_KEY_RE: Final = re.compile(rb'"usage"\s*:\s*\{')


_MAX_USAGE_JSON_BYTES: Final = 4096


def _extract_balanced_json_object(buf: bytes, open_brace_idx: int) -> tuple[bytes | None, int]:
    depth = 0  # rebind-ok: JSON brace nesting counter
    in_string = False  # rebind-ok: tracks whether scanner is inside a JSON string literal
    escaped = False  # rebind-ok: tracks backslash escape inside a JSON string literal
    end_limit: Final = min(len(buf), open_brace_idx + _MAX_USAGE_JSON_BYTES)
    for idx in range(open_brace_idx, end_limit):
        ch = buf[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == 92:  # '\\'
                escaped = True
            elif ch == 34:  # '"'
                in_string = False
            continue
        if ch == 34:
            in_string = True
        elif ch == 123:  # '{'
            depth += 1
        elif ch == 125:  # '}'
            depth -= 1
            if depth == 0:
                return buf[open_brace_idx : idx + 1], idx + 1
    return None, end_limit


class _BoundedStreamBuffer:
    __slots__ = (
        "_chunks",
        "_head",
        "_head_limit",
        "_is_responses_stream",
        "_last_model",
        "_last_response_id",
        "_last_usage_json",
        "_max_bytes",
        "_scan_tail",
        "_tail",
        "_tail_limit",
        "_total_bytes",
        "_truncated",
    )

    def __init__(self, max_bytes: int | None) -> None:
        self._max_bytes: Final[int | None] = max_bytes
        head_limit: Final[int] = 0 if (max_bytes is None or max_bytes <= 0) else max_bytes // 2
        self._head_limit: Final[int] = head_limit
        self._tail_limit: Final[int] = 0 if (max_bytes is None or max_bytes <= 0) else max_bytes - head_limit
        self._chunks: Final[list[bytes]] = []  # mutable-ok: stores original chunk boundaries until cap is exceeded
        self._head: Final = bytearray()
        self._tail: Final = bytearray()
        self._scan_tail: Final = bytearray()
        self._is_responses_stream = False
        self._last_model: str | None = None
        self._last_response_id: str | None = None
        self._last_usage_json: bytes | None = None
        self._total_bytes = 0
        self._truncated = False

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def truncated(self) -> bool:
        return self._truncated

    def _build_scan_window(self, chunk: bytes) -> bytes:
        if len(chunk) >= _SCAN_WINDOW_BYTES:
            large_window: Final = bytes(self._scan_tail) + chunk
            self._scan_tail.clear()
            self._scan_tail.extend(chunk[-_SCAN_WINDOW_BYTES:])
            return large_window
        self._scan_tail.extend(chunk)
        small_window: Final = bytes(self._scan_tail)
        if len(self._scan_tail) > _SCAN_WINDOW_BYTES:
            del self._scan_tail[: len(self._scan_tail) - _SCAN_WINDOW_BYTES]
        return small_window

    def _scan_usage_metadata(self, chunk: bytes) -> None:
        window: Final = self._build_scan_window(chunk)

        if not self._is_responses_stream and _RESPONSES_EVENT_RE.search(window):
            self._is_responses_stream = True
        if self._last_model is None:
            model_match: Final = _MODEL_FIELD_RE.search(window)
            if model_match is not None:
                self._last_model = model_match.group(1).decode("utf-8", errors="ignore")
        if self._last_response_id is None:
            id_match: Final = _RESPONSE_ID_RE.search(window)
            if id_match is not None:
                self._last_response_id = id_match.group(1).decode("utf-8", errors="ignore")

        scan_pos = 0  # rebind-ok: single-pass cursor over window
        for match in _USAGE_KEY_RE.finditer(window):
            open_idx = match.end() - 1
            if open_idx < scan_pos:
                continue
            raw_usage, next_pos = _extract_balanced_json_object(window, open_idx)
            scan_pos = next_pos
            if raw_usage is not None:
                self._last_usage_json = raw_usage

    def _synthetic_usage_chunk(self) -> bytes | None:
        if not self._truncated or self._last_usage_json is None:
            return None
        try:
            usage_obj: Final = json.loads(self._last_usage_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(usage_obj, dict):
            return None
        payload: Final[Mapping[str, object]] = (
            {
                "type": "response.completed",
                "response": {
                    "id": self._last_response_id or "",
                    "object": "response",
                    "status": "completed",
                    "model": self._last_model or "",
                    "output": [],
                    "usage": usage_obj,
                },
            }
            if self._is_responses_stream
            else {
                "id": self._last_response_id or "",
                "model": self._last_model or "",
                "choices": [],
                "usage": usage_obj,
            }
        )
        return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"

    def _append_bounded(self, chunk: bytes) -> None:
        remaining_head: Final = self._head_limit - len(self._head)
        if remaining_head > 0:
            self._head.extend(chunk[:remaining_head])
        overflow: Final = chunk[remaining_head:] if remaining_head > 0 else chunk

        if not overflow or self._tail_limit == 0:
            return

        if len(overflow) >= self._tail_limit:
            self._tail.clear()
            self._tail.extend(overflow[-self._tail_limit :])
            return

        self._tail.extend(overflow)
        excess: Final = len(self._tail) - self._tail_limit
        if excess > 0:
            del self._tail[:excess]

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._total_bytes += len(chunk)
        if self._max_bytes is None:
            self._chunks.append(chunk)
            return
        if self._max_bytes <= 0:
            self._truncated = True
            return

        self._scan_usage_metadata(chunk)

        if not self._truncated:
            if self._total_bytes <= self._max_bytes:
                self._chunks.append(chunk)
                return
            self._truncated = True
            prior: Final = tuple(self._chunks)
            self._chunks.clear()
            for item in prior:
                self._append_bounded(item)

        self._append_bounded(chunk)

    def to_chunks(self) -> list[bytes]:
        if not self._truncated:
            return list(self._chunks)
        if not self._head and not self._tail:
            return []
        synthetic: Final = self._synthetic_usage_chunk()
        base_chunks: Final = (
            [bytes(self._head), b"\n", bytes(self._tail)]
            if (self._head and self._tail)
            else [bytes(self._head or self._tail)]
        )
        return [*base_chunks, b"\n", synthetic] if synthetic is not None else base_chunks


class RouteStreamingLogging(Protocol):
    def __call__(
        self,
        *,
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: list[bytes],
        end_time: datetime,
    ) -> Coroutine[None, None, None]: ...


@dataclass(frozen=True, slots=True)
class PassThroughStreamContext:
    passthrough_success_handler_obj: PassThroughEndpointLogging
    url_route: str
    start_time: datetime


def _custom_llm_provider_of(litellm_logging_obj: LiteLLMLoggingObj) -> str | None:
    call_details: Final = as_str_mapping(litellm_logging_obj.model_call_details) or {}
    custom_llm_provider: Final = call_details.get("custom_llm_provider")
    return custom_llm_provider if isinstance(custom_llm_provider, str) else None


def _interactions_provider(
    url_route: str, litellm_logging_obj: LiteLLMLoggingObj
) -> Literal["vertex_ai", "gemini"] | None:
    return VertexPassthroughLoggingHandler.interactions_provider(
        url_route, _custom_llm_provider_of(litellm_logging_obj)
    )


class PassThroughStreamingHandler:
    @staticmethod
    def _stamp_first_chunk_if_needed(litellm_logging_obj: LiteLLMLoggingObj) -> None:
        if litellm_logging_obj.completion_start_time is None:
            litellm_logging_obj.update_completion_start_time(completion_start_time=datetime.now())

    @staticmethod
    async def schedule_stream_failure_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],
        raw_bytes: Sequence[bytes],
        exception: Exception,
        stream_context: PassThroughStreamContext | None = None,
    ) -> None:
        # the tinyfish poller writes the one authoritative row; a failure row here would collide on its request_id
        if endpoint_type == EndpointType.TINYFISH and sse_poller_spawned(litellm_logging_obj):
            return
        await asyncify(PassThroughStreamingHandler._record_partial_usage_for_failure)(
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            request_body=request_body,
            raw_bytes=raw_bytes,
            stream_context=stream_context,
        )
        try:
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                async_coroutine=litellm_logging_obj.dispatch_attempt_failure_handlers(exception, traceback.format_exc())
            )
        except Exception as e:
            verbose_proxy_logger.error("Error scheduling stream failure logging: %s", e)

    @staticmethod
    async def _schedule_stream_end_logging(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: Mapping[str, object],
        raw_bytes: Sequence[bytes],
        error_event: tuple[str, str, int] | None,
        success_logging: Callable[[], Coroutine[None, None, None]],
    ) -> None:
        if error_event is None:
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=success_logging())
            return
        error_type, message, status_code = error_event
        await PassThroughStreamingHandler.schedule_stream_failure_logging(
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=endpoint_type,
            request_body=dict(request_body),
            raw_bytes=raw_bytes,
            exception=anthropic_error_frame_exception(error_type, message, status_code, str(litellm_logging_obj.model)),
        )

    @staticmethod
    def _record_partial_usage_for_failure(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: dict[str, object],
        raw_bytes: Sequence[bytes],
        stream_context: PassThroughStreamContext | None,
    ) -> None:
        if endpoint_type == EndpointType.ANTHROPIC:
            AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
                litellm_logging_obj=litellm_logging_obj,
                request_body=request_body,
                all_chunks=raw_bytes,
                url_route=stream_context.url_route if stream_context is not None else None,
            )
            return
        if stream_context is None or not raw_bytes:
            return
        try:
            partial_response, kwargs = PassThroughStreamingHandler._build_passthrough_logging_result(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=stream_context.passthrough_success_handler_obj,
                url_route=stream_context.url_route,
                request_body=request_body,
                endpoint_type=endpoint_type,
                start_time=stream_context.start_time,
                raw_bytes=raw_bytes,
                end_time=datetime.now(timezone.utc),
                model=None,
            )
        except Exception as e:
            verbose_proxy_logger.warning(
                "Could not recover the partial usage of a failed %s pass-through stream: %s", endpoint_type.value, e
            )
            return
        usage: Final = getattr(partial_response, "usage", None)
        if not isinstance(usage, Usage):
            return
        logger_cost: Final = litellm_logging_obj.response_cost_calculator(result=partial_response)
        handler_cost: Final = kwargs.get("response_cost")
        fallback_cost: Final = float(handler_cost) if isinstance(handler_cost, (int, float)) else 0.0
        litellm_logging_obj.record_partial_usage_for_failure(
            usage=usage, response_cost=fallback_cost if logger_cost is None else logger_cost
        )

    @staticmethod
    def _build_stream_logging_coroutine(
        *,
        route_streaming_logging: RouteStreamingLogging | None,
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],  # mutable-ok: downstream logging protocol expects dict[str, object]
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: list[bytes],  # mutable-ok: downstream logging protocol expects list[bytes]
        log_body: bool,
    ) -> Coroutine[None, None, None]:
        raw_tz: Final = start_time.tzinfo
        tz: Final = raw_tz if isinstance(raw_tz, tzinfo) else None
        end_time: Final = datetime.now(tz=tz)
        if route_streaming_logging is not None:
            return route_streaming_logging(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=end_time,
            )
        return PassThroughStreamingHandler.route_streaming_logging_to_handler(
            litellm_logging_obj=litellm_logging_obj,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
            request_body=request_body,
            endpoint_type=endpoint_type,
            start_time=start_time,
            raw_bytes=raw_bytes,
            end_time=end_time,
            log_body=log_body,
        )

    @staticmethod
    async def chunk_processor(
        response: httpx.Response,
        request_body: dict[str, object] | None,
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        start_time: datetime,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        route_streaming_logging: RouteStreamingLogging | None = None,
        on_upstream_error: Callable[[Exception], object] = lambda _: None,
        log_body: bool = True,
        max_logged_bytes: int | None = -1,
    ):
        PassThroughStreamingHandler._retain_anthropic_response_headers(response, endpoint_type, litellm_logging_obj)
        configured_cap: Final[int | None] = (
            litellm.pass_through_max_logged_response_bytes if max_logged_bytes == -1 else max_logged_bytes
        )
        effective_cap: Final[int | None] = (
            0 if (not log_body and endpoint_type == EndpointType.GENERIC) else configured_cap
        )
        stream_buffer: Final = _BoundedStreamBuffer(effective_cap)
        resolved_request_body: Final[dict[str, object]] = request_body or {}

        def _build_logging_coroutine() -> Coroutine[None, None, None]:
            return PassThroughStreamingHandler._build_stream_logging_coroutine(
                route_streaming_logging=route_streaming_logging,
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=resolved_request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=stream_buffer.to_chunks(),
                log_body=log_body,
            )

        logging_scheduled = False
        stream_ended = False  # rebind-ok: flipped once the upstream ran to its end, so the finally can tell a close-at-frame from a completed stream
        model_name: Final = PassThroughStreamingHandler._extract_model_for_cost_injection(
            request_body=request_body,
            url_route=url_route,
            endpoint_type=endpoint_type,
            litellm_logging_obj=litellm_logging_obj,
        )

        request_headers: Final = proxy_request_headers(
            as_str_mapping(litellm_logging_obj.model_call_details.get("litellm_params"))
        )
        cost_injection_active: Final = (
            stream_cost_injection_requested(request_headers)
            and bool(model_name)
            and (
                endpoint_type in (EndpointType.ANTHROPIC, EndpointType.OPENAI)
                or (
                    endpoint_type == EndpointType.VERTEX_AI
                    and ("streamRawPredict" in url_route or "rawPredict" in url_route)
                )
            )
        )
        # TinyFish SSE bills via a detached poller spawned on the first run_id frame, so disconnects can't lose the charge
        tinyfish_scan_active = endpoint_type == EndpointType.TINYFISH  # rebind-ok: scan stops once the poller spawns
        tinyfish_pending = b""  # rebind-ok: SSE frame reassembly buffer across transport chunks
        try:
            if not cost_injection_active:
                # Hot path: just buffer for end-of-stream logging and forward.
                async for chunk in response.aiter_bytes():
                    stream_buffer.append(chunk)
                    PassThroughStreamingHandler._stamp_first_chunk_if_needed(litellm_logging_obj)
                    if tinyfish_scan_active:
                        complete_frames, tinyfish_pending = split_complete_sse_frames(tinyfish_pending + chunk)
                        run_id = run_id_from_sse_frames(complete_frames) if b"run_id" in complete_frames else None
                        if run_id:
                            TinyFishPassthroughLoggingHandler.start_sse_run_billing(
                                run_id=run_id,
                                litellm_logging_obj=litellm_logging_obj,
                                start_time=start_time,
                            )
                            tinyfish_scan_active = False
                    yield chunk
            else:
                # ``cost_injection_active`` already requires ``model_name`` to
                # be truthy; pin to a typed local so mypy narrows ``Optional[str]``
                # -> ``str`` for the per-chunk call site.
                from litellm.litellm_core_utils.stream_cost_injection import process_chunk_with_cost_injection

                assert model_name is not None
                resolved_model_name: Final[str] = model_name
                pending = b""
                async for chunk in response.aiter_bytes():
                    stream_buffer.append(chunk)
                    PassThroughStreamingHandler._stamp_first_chunk_if_needed(litellm_logging_obj)
                    complete_frames, pending = split_complete_sse_frames(pending + chunk)
                    if complete_frames:
                        yield process_chunk_with_cost_injection(
                            complete_frames, resolved_model_name, litellm_logging_obj, request_headers=request_headers
                        )
                if pending:
                    yield pending
            stream_ended = True  # rebind-ok: the finally reads it to spot a close-at-frame
            # Stream completed cleanly.  When the proxy armed deferred
            # dispatch (post-call guardrails active), park the logging
            # coroutine on logging_obj instead of enqueueing now, so
            # ProxyLogging._fire_deferred_stream_logging fires it after
            # guardrail end-of-stream blocks populate guardrail_information.
            # Disconnect paths skip this and fall through to the immediate
            # enqueue in ``finally`` to keep partial billing (LIT-2642);
            # upstream exceptions log a failure instead (LIT-3798).
            if (
                getattr(litellm_logging_obj, "_on_deferred_stream_complete", None) is not None
                and stream_buffer.total_bytes > 0
                and response.status_code < 400
            ):
                logging_scheduled = True
                bind_budget_reservation_to_callbacks(litellm_logging_obj.litellm_params)
                litellm_logging_obj._deferred_stream_complete_args = (_build_logging_coroutine(),)
        except Exception as e:
            verbose_proxy_logger.error("Error in chunk_processor: %s", e)
            on_upstream_error(e)
            if response.status_code < 400:
                logging_scheduled = True
                await PassThroughStreamingHandler.schedule_stream_failure_logging(
                    litellm_logging_obj=litellm_logging_obj,
                    endpoint_type=endpoint_type,
                    request_body=resolved_request_body,
                    raw_bytes=stream_buffer.to_chunks(),
                    exception=e,
                    stream_context=PassThroughStreamContext(
                        passthrough_success_handler_obj=passthrough_success_handler_obj,
                        url_route=url_route,
                        start_time=start_time,
                    ),
                )
            raise
        finally:
            # GeneratorExit (raised on client disconnect) is not caught by
            # `except Exception`; the finally block ensures partial usage
            # still gets logged for spend tracking. See LIT-2642.
            # Upstream 4xx/5xx responses are already logged as a failure by
            # the caller before this generator starts (see
            # _log_passthrough_upstream_failure); logging them again here as
            # a success would double-log the same request.
            collected_chunks: Final = stream_buffer.to_chunks()
            if not logging_scheduled and stream_buffer.total_bytes > 0 and response.status_code < 400:
                logging_scheduled = True
                superseded_error_event: Final = (
                    None
                    if stream_ended
                    else PassThroughStreamingHandler._error_frame_closed_at(endpoint_type, collected_chunks)
                )
                try:
                    await PassThroughStreamingHandler._schedule_stream_end_logging(
                        litellm_logging_obj=litellm_logging_obj,
                        endpoint_type=endpoint_type,
                        request_body=resolved_request_body,
                        raw_bytes=tuple(collected_chunks),
                        error_event=superseded_error_event,
                        success_logging=_build_logging_coroutine,
                    )
                except Exception as e:
                    verbose_proxy_logger.error("Error scheduling chunk_processor logging: %s", e)
                else:
                    bind_budget_reservation_to_callbacks(litellm_logging_obj.litellm_params)
            PassThroughStreamingHandler._schedule_background_create_registration(
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                endpoint_type=endpoint_type,
                response=response,
                raw_bytes=collected_chunks,
                request_body=resolved_request_body,
                litellm_logging_obj=litellm_logging_obj,
                url_route=url_route,
                start_time=start_time,
            )

    @staticmethod
    def _schedule_background_create_registration(
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        endpoint_type: EndpointType,
        response: httpx.Response,
        raw_bytes: Sequence[bytes],
        request_body: Mapping[str, object],
        litellm_logging_obj: LiteLLMLoggingObj,
        url_route: str,
        start_time: datetime,
    ) -> None:
        if response.status_code >= 400 or not raw_bytes:
            return
        if not (
            OpenAIPassthroughLoggingHandler.creates_in_background(url_route, request_body)
            if endpoint_type == EndpointType.OPENAI
            else _interactions_provider(url_route, litellm_logging_obj) is not None
            and request_body.get("background") is True
        ):
            return
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
            async_coroutine=PassThroughStreamingHandler._register_background_create_left_unfinished(
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                create_request=response.request,
                raw_bytes=tuple(raw_bytes),
                request_body=request_body,
                litellm_logging_obj=litellm_logging_obj,
                url_route=url_route,
                start_time=start_time,
            )
        )

    @staticmethod
    async def _register_background_create_left_unfinished(
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        create_request: httpx.Request,
        raw_bytes: Sequence[bytes],
        request_body: Mapping[str, object],
        litellm_logging_obj: LiteLLMLoggingObj,
        url_route: str,
        start_time: datetime,
    ) -> None:
        created: Final = await asyncify(PassThroughStreamingHandler._background_create_left_unfinished_by_stream)(
            raw_bytes, _interactions_provider(url_route, litellm_logging_obj) is not None
        )
        if created is None:
            return
        await passthrough_success_handler_obj.register_background_response_create(
            create_request=create_request,
            response_fields=created,
            request_body=request_body,
            logging_obj=litellm_logging_obj,
            url_route=url_route,
            start_time=start_time,
            custom_llm_provider=_custom_llm_provider_of(litellm_logging_obj),
        )

    @staticmethod
    def _background_create_left_unfinished_by_stream(
        raw_bytes: Sequence[bytes], is_interaction: bool
    ) -> Mapping[str, object] | None:
        all_chunks: Final = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
        if is_interaction:
            return VertexPassthroughLoggingHandler.background_interaction_left_unfinished_by_stream(all_chunks)
        created: Final = OpenAIPassthroughLoggingHandler.background_response_left_unfinished_by_stream(all_chunks)
        return None if created is None else _REQUEST_FIELDS.validate_python(created.model_dump(mode="json"))

    @staticmethod
    def _retain_anthropic_response_headers(
        response: httpx.Response, endpoint_type: EndpointType, logging_obj: LiteLLMLoggingObj
    ) -> None:
        response_headers: Final = as_str_mapping(attribute_or_none(response, "headers"))
        details: Final = logging_obj.model_call_details
        if endpoint_type == EndpointType.ANTHROPIC and response_headers is not None:
            details["response_headers"] = dict(response_headers)

    @staticmethod
    def _error_frame_closed_at(endpoint_type: EndpointType, raw_bytes: Sequence[bytes]) -> tuple[str, str, int] | None:
        from litellm.llms.anthropic.messages.native.streaming_iterator import (
            closing_superseded_attempt,
            parse_anthropic_error_event,
        )

        if endpoint_type != EndpointType.ANTHROPIC or not closing_superseded_attempt():
            return None

        complete_frames, _ = split_complete_sse_frames(b"".join(raw_bytes))
        return parse_anthropic_error_event(complete_frames)

    @staticmethod
    async def route_streaming_logging_to_handler(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None = None,
        log_body: bool = True,
    ):
        """
        Route the logging for the collected chunks to the appropriate handler

        Supported endpoint types:
        - Anthropic
        - Vertex AI
        - OpenAI
        """
        if not litellm_logging_obj.claim_stream_success():
            return
        from litellm.llms.anthropic.messages.native.streaming_iterator import (
            is_message_stop_chunk,  # pyright: ignore[reportPrivateUsage]  # both native stream paths share terminal-event detection
            is_provider_error_chunk,  # pyright: ignore[reportPrivateUsage]  # provider errors must not become cache evidence
        )

        # Transport reads can split event names and JSON payloads. Recognize terminal
        # events only after the shared SSE framer has reassembled the collected bytes.
        complete_frames, incomplete_tail = split_complete_sse_frames(
            b"".join(raw_bytes) if endpoint_type == EndpointType.ANTHROPIC else b""
        )
        litellm_logging_obj.model_call_details[  # rebind-ok: stamp evidence on the per-request state read by callbacks
            "prompt_cache_response_complete"
        ] = (
            endpoint_type == EndpointType.ANTHROPIC
            and not incomplete_tail.strip()
            and is_message_stop_chunk(complete_frames)
            and not is_provider_error_chunk(complete_frames)
        )
        try:
            # TinyFish billing is owned by the detached poller; the $0 fallback below is only for streams with no run_id
            if endpoint_type == EndpointType.TINYFISH:
                if sse_poller_spawned(litellm_logging_obj):
                    return
                late_run_id: Final = run_id_from_sse_frames(b"".join(raw_bytes))
                if late_run_id:
                    # the run_id arrived in an unterminated frame; poll to terminal instead of mispricing a RUNNING run
                    TinyFishPassthroughLoggingHandler.start_sse_run_billing(
                        run_id=late_run_id,
                        litellm_logging_obj=litellm_logging_obj,
                        start_time=start_time,
                    )
                    return
                tinyfish_payload: Final = (
                    await TinyFishPassthroughLoggingHandler.handle_logging_tinyfish_collected_chunks(
                        litellm_logging_obj=litellm_logging_obj,
                        url_route=url_route,
                        start_time=start_time,
                        all_chunks=PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes),
                        end_time=end_time,
                    )
                )
                await litellm_logging_obj.dispatch_success_handlers(
                    result=tinyfish_payload["result"],
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=litellm_logging_obj.model_call_details.get("cache_hit") is True,
                    prefer_async_handlers=True,
                    **tinyfish_payload["kwargs"],
                )
                return
            settlement: Final = (
                await PassThroughStreamingHandler._stream_background_response_settlement(
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=_REQUEST_FIELDS.validate_python(request_body),
                    raw_bytes=raw_bytes,
                )
                if endpoint_type == EndpointType.OPENAI
                else NOT_A_SETTLEMENT
            )
            if isinstance(settlement, SettlesForCreator):
                await passthrough_success_handler_obj.settle_for_creator(settlement)
            (
                raw_logging_response_object,
                raw_kwargs,
            ) = await asyncify(PassThroughStreamingHandler._build_passthrough_logging_result)(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=end_time,
                model=model,
                background_response_settled_before=leaves_the_caller_unbilled(settlement),
            )
            passthrough_payload: Final = litellm_logging_obj.model_call_details.get("passthrough_logging_payload")
            kwargs: Final[Mapping[str, object]] = (
                passthrough_success_handler_obj.apply_cost_per_request(
                    logging_obj=litellm_logging_obj,
                    passthrough_logging_payload=passthrough_payload,
                    kwargs=raw_kwargs,
                )
                if (
                    isinstance(passthrough_payload, Mapping)
                    and raw_kwargs.get("response_cost") is None
                    and litellm_logging_obj.model_call_details.get("response_cost") is None
                )
                else raw_kwargs
            )
            standard_logging_response_object: Final[PassThroughEndpointLoggingResultValues] = (
                raw_logging_response_object
                if log_body
                else strip_response_body_for_logging(raw_logging_response_object)
            )
            agents_call: Final = (
                openai_agents_sessions_call(
                    url_route, litellm_logging_obj.model_call_details.get("custom_llm_provider")
                )
                if endpoint_type == EndpointType.OPENAI
                else None
            )
            agents_turn_start: Final = (
                None
                if agents_call is None
                else agents_turn_start_from_stream(
                    call=agents_call,
                    request_body=_JSON_OBJECT.validate_python(request_body),
                    request_headers=proxy_request_headers(
                        as_str_mapping(litellm_logging_obj.model_call_details.get("litellm_params"))
                    ),
                    raw_bytes=raw_bytes,
                    start_time=start_time,
                )
            )
            if agents_turn_start is not None:
                passthrough_success_handler_obj.defer_agents_turn_logging(
                    turn_start=agents_turn_start,
                    logging_obj=litellm_logging_obj,
                    standard_logging_response_object=standard_logging_response_object,
                    result="",
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=litellm_logging_obj.model_call_details.get("cache_hit") is True,
                    kwargs=_JSON_OBJECT.validate_python(kwargs),
                )
                return
            # Always reached from an async context (anthropic_messages,
            # google_genai, and proxy pass-through stream tasks). prefer_async_handlers
            # keeps async-only loggers running even when call_type isn't pass_through
            # and litellm_params lacks an async flag (e.g. aanthropic_messages).
            await litellm_logging_obj.dispatch_success_handlers(
                result=standard_logging_response_object,
                start_time=start_time,
                end_time=end_time,
                cache_hit=litellm_logging_obj.model_call_details.get("cache_hit") is True,
                prefer_async_handlers=True,
                **kwargs,
            )
        except Exception as e:
            verbose_proxy_logger.error("Error in _route_streaming_logging_to_handler: %s", e)

    _route_streaming_logging_to_handler = route_streaming_logging_to_handler

    @staticmethod
    async def _stream_background_response_settlement(
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        raw_bytes: Sequence[bytes],
    ) -> BackgroundResponseSettlementDecision:
        if not OpenAIPassthroughLoggingHandler.stream_may_settle_background_response(url_route, request_body):
            return NOT_A_SETTLEMENT
        terminal_response: Final = await asyncify(PassThroughStreamingHandler._background_response_settled_by_stream)(
            raw_bytes
        )
        if terminal_response is None:
            return NOT_A_SETTLEMENT
        return await passthrough_success_handler_obj.background_response_settlement_for(
            terminal_response.id,
            _REQUEST_FIELDS.validate_python(terminal_response.model_dump(mode="json")),
            url_route,
        )

    @staticmethod
    def _background_response_settled_by_stream(raw_bytes: Sequence[bytes]) -> ResponsesAPIResponse | None:
        return OpenAIPassthroughLoggingHandler.background_response_settled_by_stream(
            PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
        )

    @staticmethod
    def _build_passthrough_logging_result(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None,
        background_response_settled_before: bool = False,
    ) -> tuple[PassThroughEndpointLoggingResultValues, dict[str, object]]:
        """
        Synchronous, CPU-bound reconstruction of the standard logging payload
        from collected raw SSE bytes. Extracted from
        _route_streaming_logging_to_handler so the per-endpoint dispatch can
        be unit-tested in isolation. The async callers run it in a worker
        thread so the token counts inside stay off the event loop.
        """
        all_chunks: Final = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
        standard_logging_response_object: PassThroughEndpointLoggingResultValues | None = None
        kwargs: dict[str, object] = {}
        if endpoint_type == EndpointType.ANTHROPIC:
            anthropic_passthrough_logging_handler_result: Final = (
                AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                )
            )
            standard_logging_response_object = anthropic_passthrough_logging_handler_result["result"]
            kwargs = anthropic_passthrough_logging_handler_result["kwargs"]
        elif endpoint_type == EndpointType.VERTEX_AI:
            vertex_passthrough_logging_handler_result: Final = (
                VertexPassthroughLoggingHandler.handle_logging_vertex_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                    model=model,
                )
            )
            standard_logging_response_object = vertex_passthrough_logging_handler_result["result"]
            kwargs = vertex_passthrough_logging_handler_result["kwargs"]
        elif endpoint_type == EndpointType.GEMINI:
            gemini_passthrough_logging_handler_result: Final = (
                GeminiPassthroughLoggingHandler._handle_logging_gemini_collected_chunks(  # pyright: ignore[reportPrivateUsage]  # mirrors sibling handler dispatch
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                    model=model,
                )
            )
            standard_logging_response_object = (  # rebind-ok: branch bind in shared if/elif dispatch
                gemini_passthrough_logging_handler_result["result"]
            )
            kwargs = (  # rebind-ok: branch bind in shared if/elif dispatch
                gemini_passthrough_logging_handler_result["kwargs"]
            )
        elif endpoint_type == EndpointType.OPENAI:
            openai_passthrough_logging_handler_result: Final = (
                OpenAIPassthroughLoggingHandler.handle_logging_openai_collected_chunks(
                    litellm_logging_obj=litellm_logging_obj,
                    passthrough_success_handler_obj=passthrough_success_handler_obj,
                    url_route=url_route,
                    request_body=request_body,
                    endpoint_type=endpoint_type,
                    start_time=start_time,
                    all_chunks=all_chunks,
                    end_time=end_time,
                    background_response_settled_before=background_response_settled_before,
                )
            )
            standard_logging_response_object = openai_passthrough_logging_handler_result["result"]
            kwargs = openai_passthrough_logging_handler_result["kwargs"]

        elif (interactions_provider := _interactions_provider(url_route, litellm_logging_obj)) is not None:
            interactions_logging_result: Final = (
                VertexPassthroughLoggingHandler.interactions_stream_passthrough_handler(
                    all_chunks=all_chunks,
                    request_body=request_body,
                    logging_obj=litellm_logging_obj,
                    start_time=start_time,
                    end_time=end_time,
                    custom_llm_provider=interactions_provider,
                    url_route=url_route,
                )
            )
            standard_logging_response_object = (  # rebind-ok: branch bind in shared if/elif dispatch
                interactions_logging_result[0]
            )
            kwargs = (  # rebind-ok: branch bind in shared if/elif dispatch
                interactions_logging_result[1]
            )

        if standard_logging_response_object is None:
            standard_logging_response_object = StandardPassThroughResponseObject(
                response=""
                if not all_chunks
                else f"cannot parse chunks to standard response object. Chunks={all_chunks}"
            )
        return standard_logging_response_object, kwargs

    @staticmethod
    def _extract_model_for_cost_injection(
        request_body: dict | None,
        url_route: str,
        endpoint_type: EndpointType,
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> str | None:
        """
        Extract model name for cost injection from various sources.
        """
        # Try to get model from request body
        if request_body:
            model = request_body.get("model")
            if model:
                return model

        # Try to get model from logging object
        if hasattr(litellm_logging_obj, "model_call_details"):
            model = litellm_logging_obj.model_call_details.get("model")
            if model:
                return model

        # For Vertex AI, try to extract from URL
        if endpoint_type == EndpointType.VERTEX_AI:
            model = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)
            if model and model != "unknown":
                return model

        return None

    @staticmethod
    def _convert_raw_bytes_to_str_lines(raw_bytes: Sequence[bytes]) -> list[str]:
        """
        Converts a list of raw bytes into a list of string lines, similar to aiter_lines()

        Args:
            raw_bytes: List of bytes chunks from aiter.bytes()

        Returns:
            List of string lines, with each line being a complete data: {} chunk
        """
        # errors="replace" so a stream cut mid-multibyte-sequence (client disconnect)
        # still decodes and logs the usage events already received, instead of raising
        # and dropping the whole request from SpendLogs
        joined: Final = raw_bytes[0] if len(raw_bytes) == 1 else b"".join(raw_bytes)
        combined_str: Final = joined.decode("utf-8", errors="replace")

        # Split by newlines and filter out empty lines
        lines: Final = [line.strip() for line in combined_str.split("\n") if line.strip()]

        return lines
