import traceback
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Final, Literal, Protocol

import httpx
from pydantic import TypeAdapter, ValidationError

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
from litellm.litellm_core_utils.litellm_logging import StreamedBytesSuccess, tracked_stream_success_log
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import anthropic_error_frame_exception
from litellm.llms.custom_httpx.stream_close import cut_at_first_output_deadline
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
from .llm_provider_handlers.fal_ai_passthrough_logging_handler import (
    FalAIPassthroughLoggingHandler,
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
from .success_handler import PassThroughEndpointLogging

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_REQUEST_FIELDS: Final = TypeAdapter(dict[str, object])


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


def _may_settle_a_background_response(
    endpoint_type: EndpointType, url_route: str, request_body: Mapping[str, object]
) -> bool:
    return (
        endpoint_type == EndpointType.OPENAI
        and OpenAIPassthroughLoggingHandler.stream_may_settle_background_response(url_route, request_body)
    )


def _fal_ai_response_body(raw_bytes: Sequence[bytes]) -> Mapping[str, object] | None:
    try:
        return _REQUEST_FIELDS.validate_json(b"".join(raw_bytes))
    except ValidationError:
        return None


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
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                async_coroutine=tracked_stream_success_log(litellm_logging_obj, success_logging())
            )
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
    async def _log_stream_end(
        litellm_logging_obj: LiteLLMLoggingObj,
        endpoint_type: EndpointType,
        request_body: Mapping[str, object],
        raw_bytes: tuple[bytes, ...],
        stream_ended: bool,
        stream_context: PassThroughStreamContext,
        success_logging: Callable[[], Coroutine[None, None, None]],
    ) -> None:
        superseded_error_event: Final = (
            None if stream_ended else PassThroughStreamingHandler._error_frame_closed_at(endpoint_type, raw_bytes)
        )
        try:
            if cut_at_first_output_deadline():
                PassThroughStreamingHandler._record_partial_usage_for_failure(
                    litellm_logging_obj=litellm_logging_obj,
                    endpoint_type=endpoint_type,
                    request_body=dict(request_body),
                    raw_bytes=raw_bytes,
                    stream_context=stream_context,
                )
                return
            await PassThroughStreamingHandler._schedule_stream_end_logging(
                litellm_logging_obj=litellm_logging_obj,
                endpoint_type=endpoint_type,
                request_body=request_body,
                raw_bytes=raw_bytes,
                error_event=superseded_error_event,
                success_logging=success_logging,
            )
        except Exception as e:
            verbose_proxy_logger.error("Error scheduling chunk_processor logging: %s", e)
            return
        bind_budget_reservation_to_callbacks(litellm_logging_obj.litellm_params)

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
    ):
        resolved_route_streaming_logging: Final[RouteStreamingLogging] = (
            route_streaming_logging or PassThroughStreamingHandler.route_streaming_logging_to_handler
        )
        PassThroughStreamingHandler._retain_anthropic_response_headers(response, endpoint_type, litellm_logging_obj)
        raw_bytes: Final[list[bytes]] = []
        resolved_request_body: Final[dict[str, object]] = request_body or {}

        def _build_logging_coroutine() -> Coroutine[None, None, None]:
            return resolved_route_streaming_logging(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=resolved_request_body,
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=datetime.now(),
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
                    raw_bytes.append(chunk)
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
                    raw_bytes.append(chunk)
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
                and raw_bytes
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
                    raw_bytes=raw_bytes,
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
            if not logging_scheduled and raw_bytes and response.status_code < 400:
                logging_scheduled = True
                await PassThroughStreamingHandler._log_stream_end(
                    litellm_logging_obj=litellm_logging_obj,
                    endpoint_type=endpoint_type,
                    request_body=resolved_request_body,
                    raw_bytes=tuple(raw_bytes),
                    stream_ended=stream_ended,
                    stream_context=PassThroughStreamContext(
                        passthrough_success_handler_obj=passthrough_success_handler_obj,
                        url_route=url_route,
                        start_time=start_time,
                    ),
                    success_logging=_build_logging_coroutine,
                )
            PassThroughStreamingHandler._schedule_background_create_registration(
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                endpoint_type=endpoint_type,
                response=response,
                raw_bytes=raw_bytes,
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
        custom_llm_provider: Final = _custom_llm_provider_of(litellm_logging_obj)
        if FalAIPassthroughLoggingHandler.is_fal_ai_route(url_route, custom_llm_provider):
            if response.request.method != "POST":
                return
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                async_coroutine=passthrough_success_handler_obj.register_fal_ai_job(
                    create_request=response.request,
                    response_body=_fal_ai_response_body(raw_bytes),
                    logging_obj=litellm_logging_obj,
                    start_time=start_time,
                    custom_llm_provider=custom_llm_provider,
                )
            )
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
    def route_streaming_logging_to_handler(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None = None,
    ) -> Coroutine[None, object, None]:
        parse: Final = partial(
            PassThroughStreamingHandler._parsed_streaming_chunks,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
            request_body=request_body,
            endpoint_type=endpoint_type,
            start_time=start_time,
            raw_bytes=raw_bytes,
            end_time=end_time,
            model=model,
        )
        if endpoint_type != EndpointType.TINYFISH and not _may_settle_a_background_response(
            endpoint_type, url_route, request_body
        ):
            litellm_logging_obj.hand_off_stream_success(StreamedBytesSuccess(parse))
        return PassThroughStreamingHandler._log_streaming_chunks(
            litellm_logging_obj=litellm_logging_obj,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
            request_body=request_body,
            endpoint_type=endpoint_type,
            start_time=start_time,
            raw_bytes=raw_bytes,
            end_time=end_time,
            model=model,
            parse=parse,
        )

    @staticmethod
    def _parsed_streaming_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None,
        background_response_settled_before: bool = False,
    ) -> object:
        return PassThroughStreamingHandler._build_passthrough_logging_result(
            litellm_logging_obj=litellm_logging_obj,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
            request_body=dict(request_body),
            endpoint_type=endpoint_type,
            start_time=start_time,
            raw_bytes=raw_bytes,
            end_time=end_time,
            model=model,
            background_response_settled_before=background_response_settled_before,
        )[0]

    @staticmethod
    async def _log_streaming_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        raw_bytes: Sequence[bytes],
        end_time: datetime,
        model: str | None,
        parse: "partial[object]",
    ) -> None:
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
            if _may_settle_a_background_response(endpoint_type, url_route, request_body):
                litellm_logging_obj.hand_off_stream_success(
                    StreamedBytesSuccess(
                        partial(parse, background_response_settled_before=leaves_the_caller_unbilled(settlement))
                    )
                )
            if isinstance(settlement, SettlesForCreator):
                await passthrough_success_handler_obj.settle_for_creator(settlement)
            (
                standard_logging_response_object,
                kwargs,
            ) = await asyncify(PassThroughStreamingHandler._build_passthrough_logging_result)(
                litellm_logging_obj=litellm_logging_obj,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
                request_body=dict(request_body),
                endpoint_type=endpoint_type,
                start_time=start_time,
                raw_bytes=raw_bytes,
                end_time=end_time,
                model=model,
                background_response_settled_before=leaves_the_caller_unbilled(settlement),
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
        elif FalAIPassthroughLoggingHandler.is_fal_ai_route(url_route, _custom_llm_provider_of(litellm_logging_obj)):
            fal_ai_handler_result: Final = FalAIPassthroughLoggingHandler().fal_ai_passthrough_handler(
                response_body=_fal_ai_response_body(raw_bytes) or {},
                request_body=request_body,
                logging_obj=litellm_logging_obj,
                url_route=url_route,
                kwargs=kwargs,
            )
            standard_logging_response_object = fal_ai_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = _REQUEST_FIELDS.validate_python(fal_ai_handler_result["kwargs"])  # rebind-ok: elif-chain

        if standard_logging_response_object is None:
            standard_logging_response_object = StandardPassThroughResponseObject(
                response=f"cannot parse chunks to standard response object. Chunks={all_chunks}"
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
        combined_str: Final = b"".join(raw_bytes).decode("utf-8", errors="replace")

        # Split by newlines and filter out empty lines
        lines: Final = [line.strip() for line in combined_str.split("\n") if line.strip()]

        return lines
