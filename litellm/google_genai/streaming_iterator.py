import asyncio
import contextvars
import json
import traceback
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Generator, Iterator, Mapping, Sequence
from contextlib import suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

import httpx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.llms.custom_httpx.stream_close import (
    AsyncStreamCleanup,
    AsyncStreamCloser,
    SyncStreamCleanup,
    close_async_stream,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import ModelResponse, TextCompletionResponse, Usage

if TYPE_CHECKING:
    from litellm.llms.base_llm.google_genai.transformation import (
        BaseGoogleGenAIGenerateContentConfig,
    )
else:
    BaseGoogleGenAIGenerateContentConfig = Any

GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ: Final = PassThroughEndpointLogging()


def _encode_google_genai_sse_event(event_lines: list[str]) -> bytes:
    return ("\n".join(event_lines) + "\n\n").encode("utf-8")


def _next_google_genai_sse_chunk(line_iter: Iterator[str]) -> bytes:
    event_lines: Final[list[str]] = []
    while True:
        try:
            line = next(line_iter)
        except StopIteration:
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            raise
        if line == "":
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            continue
        event_lines.append(line)


async def _anext_google_genai_sse_chunk(line_iter: AsyncIterator[str]) -> bytes:
    event_lines: Final[list[str]] = []
    while True:
        try:
            line = await line_iter.__anext__()
        except StopAsyncIteration:
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            raise
        if line == "":
            if event_lines:
                return _encode_google_genai_sse_event(event_lines)
            continue
        event_lines.append(line)


class BaseGoogleGenAIGenerateContentStreamingIterator:
    """
    Base class for Google GenAI Generate Content streaming iterators that provides common logic
    for streaming response handling and logging.
    """

    def __init__(
        self,
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: dict[str, object],
        model: str,
        custom_llm_provider: str,
        hidden_params: dict[str, object] | None = None,
    ):
        self.litellm_logging_obj = litellm_logging_obj
        self.request_body = request_body
        self.start_time = litellm_logging_obj.start_time
        self.collected_chunks: list[bytes] = []
        self.model = model
        self.custom_llm_provider = custom_llm_provider
        self.endpoint_type: Final = (
            EndpointType.GEMINI if custom_llm_provider == litellm.LlmProviders.GEMINI.value else EndpointType.VERTEX_AI
        )
        self._hidden_params: dict[str, object] = hidden_params or {}
        self._stream_logging_task: asyncio.Task[object] | None = None
        self._stream_failed: bool = False

    def _stream_failure(self, chunk: bytes, provider_config: BaseGoogleGenAIGenerateContentConfig) -> Exception | None:
        """The mapped error of a failure event in this stream, which is logged and raised instead of a success."""
        error: Final = None if self._stream_failed else provider_config.stream_event_error(chunk)
        if not isinstance(error, Exception):
            return None
        self._stream_failed = True
        self._record_partial_usage()
        return _mapped_custom_stream_error(error, self.model, self.custom_llm_provider)

    def _count_request_prompt_tokens(self) -> int:
        """The prompt's token count from the request, for a stream that failed before upstream reported one."""
        from litellm.google_genai.adapters.transformation import generate_content_body_to_completion
        from litellm.litellm_core_utils.token_counter import token_counter

        request: Final = generate_content_body_to_completion(self.request_body or {}, self.model)
        if request is None:
            return 0
        tools: Final = request.get("tools")
        tools_tokens: Final = token_counter(model=self.model, text=json.dumps(tools, default=str)) if tools else 0
        return token_counter(model=self.model, messages=request["messages"]) + tools_tokens

    def _record_partial_usage(self) -> None:
        """The failure log bills the events the caller received before the failure event, the last one collected."""
        bodies: Final = [
            body
            for body in (chunk.decode().strip().removeprefix("data:").strip() for chunk in self.collected_chunks[:-1])
            if body
        ]
        if not bodies:
            return
        try:
            partial_response: Final = VertexPassthroughLoggingHandler.build_gemini_stream_response(
                _bodies_billing_prompt_tokens(bodies, self._count_request_prompt_tokens),
                self.litellm_logging_obj,
                count_prompt_tokens=self._count_request_prompt_tokens,
            )
            usage: Final[object] = getattr(partial_response, "usage", None)
            if isinstance(usage, Usage):
                self.litellm_logging_obj.record_partial_usage_for_failure(
                    usage, self.litellm_logging_obj.response_cost_calculator(result=partial_response) or 0.0
                )
        except Exception as recover_error:  # noqa: BLE001  # billing the sent events must never mask the stream's own error
            verbose_logger.debug("could not recover partial usage for failed native stream: %s", recover_error)

    def _start_stream_logging(self) -> asyncio.Task[object]:
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        if self._stream_logging_task is None:
            self._stream_logging_task = spawn_logging_task(
                asyncio.get_running_loop(),
                PassThroughStreamingHandler.route_streaming_logging_to_handler(
                    litellm_logging_obj=self.litellm_logging_obj,
                    passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
                    url_route="/v1/generateContent",
                    request_body=self.request_body or {},
                    endpoint_type=self.endpoint_type,
                    start_time=self.start_time,
                    raw_bytes=tuple(self.collected_chunks),
                    end_time=datetime.now(),
                    model=self.model,
                ),
                task_name="Google GenAI stream success log",
            )
            self.litellm_logging_obj.track_stream_success_log(self._stream_logging_task)
        return self._stream_logging_task

    async def log_collected_stream(self) -> bool:
        """Finish success logging for the chunks collected so far, which runs at most once per stream.
        Returns whether a success event was dispatched for this stream."""
        if self._stream_failed or (self._stream_logging_task is None and not self.collected_chunks):
            return False
        _ = await asyncio.shield(self._start_stream_logging())
        return self.litellm_logging_obj.model_call_details.get("has_dispatched_final_stream_success") is True

    async def _handle_async_streaming_logging(
        self,
    ):
        """Handle the logging after all chunks have been collected."""
        if not self._stream_failed:
            _ = self._start_stream_logging()


class GoogleGenAIGenerateContentStreamingIterator(BaseGoogleGenAIGenerateContentStreamingIterator):
    """
    Streaming iterator specifically for Google GenAI generate content API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        litellm_metadata: Mapping[str, object],
        custom_llm_provider: str,
        request_body: dict[str, object] | None = None,
        hidden_params: dict[str, object] | None = None,
    ):
        super().__init__(
            litellm_logging_obj=logging_obj,
            request_body=request_body or {},
            model=model,
            custom_llm_provider=custom_llm_provider,
            hidden_params=hidden_params,
        )
        self.response = response
        self.model = model
        self.generate_content_provider_config = generate_content_provider_config
        self.litellm_metadata = litellm_metadata
        self.sync_stream_cleanup: Final = SyncStreamCleanup()
        # Gemini streamGenerateContent uses SSE line framing; iter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = iter_sse_lines(response.iter_text())

    def __iter__(self):
        return self

    def __next__(self) -> bytes:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            chunk: Final = _next_google_genai_sse_chunk(self.stream_iterator)
            self.collected_chunks.append(chunk)
            failure: Final = self._stream_failure(chunk, self.generate_content_provider_config)
            if failure is not None:
                _ = executor.submit(
                    contextvars.copy_context().run,
                    self.litellm_logging_obj.failure_handler,
                    failure,
                    "".join(traceback.format_exception(failure)),
                )
                raise failure
            return chunk

    def close(self) -> None:
        try:
            self.response.close()
        finally:
            self.sync_stream_cleanup.close()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        # This should not be used for sync responses
        # If you need async iteration, use AsyncGoogleGenAIGenerateContentStreamingIterator
        raise NotImplementedError("Use AsyncGoogleGenAIGenerateContentStreamingIterator for async iteration")


def _first_event_error(error: httpx.TransportError, model: str, custom_llm_provider: str) -> Exception:
    if isinstance(error, httpx.TimeoutException):
        return litellm.Timeout(
            message=f"The stream timed out before its first event. {error}",
            model=model,
            llm_provider=custom_llm_provider,
        )
    return litellm.InternalServerError(
        message=f"The stream failed before its first event. {error}",
        model=model,
        llm_provider=custom_llm_provider,
    )


class AsyncGoogleGenAIGenerateContentStreamingIterator(BaseGoogleGenAIGenerateContentStreamingIterator):
    """
    Async streaming iterator specifically for Google GenAI generate content API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        generate_content_provider_config: BaseGoogleGenAIGenerateContentConfig,
        litellm_metadata: Mapping[str, object],
        custom_llm_provider: str,
        request_body: dict[str, object] | None = None,
        hidden_params: dict[str, object] | None = None,
    ):
        super().__init__(
            litellm_logging_obj=logging_obj,
            request_body=request_body or {},
            model=model,
            custom_llm_provider=custom_llm_provider,
            hidden_params=hidden_params,
        )
        self.response = response
        self.model = model
        self.generate_content_provider_config = generate_content_provider_config
        self.litellm_metadata = litellm_metadata
        self.async_stream_cleanup: Final = AsyncStreamCleanup()
        self._async_closer: Final = AsyncStreamCloser()
        # Gemini streamGenerateContent uses SSE line framing; aiter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = aiter_sse_lines(response.aiter_text())
        self._prefetched_chunk: bytes | None = None

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            return await self._next_chunk()

    async def read_first_event(self) -> None:
        try:
            with suppress(StopAsyncIteration):
                self._prefetched_chunk = await self._next_chunk()
        except BaseException as error:
            with suppress(Exception):
                await self.aclose()
            if not isinstance(error, httpx.TransportError):
                raise
            mapped: Final = _first_event_error(error, self.model, self.custom_llm_provider)
            _ = spawn_logging_task(
                asyncio.get_running_loop(),
                self.litellm_logging_obj.dispatch_failure_handlers(
                    mapped, traceback.format_exc(), prefer_async_handlers=True
                ),
                task_name="Google GenAI stream failure log",
            )
            raise mapped from error

    async def _next_chunk(self) -> bytes:
        if self._prefetched_chunk is not None:
            prefetched: Final = self._prefetched_chunk
            self._prefetched_chunk = None
            return prefetched
        try:
            chunk: Final = await _anext_google_genai_sse_chunk(self.stream_iterator)
            if self.litellm_logging_obj.completion_start_time is None:
                self.litellm_logging_obj.update_completion_start_time(completion_start_time=datetime.now())
            self.collected_chunks.append(chunk)
            failure: Final = self._stream_failure(chunk, self.generate_content_provider_config)
            if failure is not None:
                _ = spawn_logging_task(
                    asyncio.get_running_loop(),
                    self.litellm_logging_obj.dispatch_failure_handlers(
                        failure, "".join(traceback.format_exception(failure)), prefer_async_handlers=True
                    ),
                    task_name="Google GenAI stream failure log",
                )
                raise failure
            return chunk
        except StopAsyncIteration:
            await self._handle_async_streaming_logging()
            raise StopAsyncIteration

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        await self._async_closer.aclose(self._close_stream)

    async def _close_stream(self) -> None:
        try:
            await self.response.aclose()
        finally:
            await self.async_stream_cleanup.aclose()


@runtime_checkable
class AsyncClosable(Protocol):
    def aclose(self) -> Awaitable[object]: ...


@runtime_checkable
class Closable(Protocol):
    def close(self) -> object: ...


_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _usage_metadata(chunk: Mapping[str, JsonValue]) -> Mapping[str, JsonValue] | None:
    usage: Final = chunk.get("usageMetadata")
    return usage if isinstance(usage, dict) else None


def _token_count(usage: Mapping[str, JsonValue], key: str) -> int:
    count: Final = usage.get(key)
    return count if isinstance(count, int) else 0


def _totals_without_the_prompt(usage: Mapping[str, JsonValue]) -> tuple[int, int]:
    answer_tokens: Final = _token_count(usage, "candidatesTokenCount") + _token_count(usage, "toolUsePromptTokenCount")
    return (answer_tokens, answer_tokens + _token_count(usage, "thoughtsTokenCount"))


def _with_prompt_tokens(
    usage: Mapping[str, JsonValue], prompt_tokens: int, prompt_details: Mapping[str, JsonValue]
) -> Mapping[str, JsonValue]:
    total: Final = usage.get("totalTokenCount")
    return {
        **usage,
        **prompt_details,
        "promptTokenCount": prompt_tokens,
        **(
            {"totalTokenCount": total + prompt_tokens}
            if isinstance(total, int) and total in _totals_without_the_prompt(usage)
            else {}
        ),
    }


def _modality_prompt_tokens(usage: Mapping[str, JsonValue]) -> int:
    details: Final = usage.get("promptTokensDetails")
    if not isinstance(details, list):
        return 0
    counts: Final = tuple(detail.get("tokenCount") for detail in details if isinstance(detail, dict))
    return sum(count for count in counts if isinstance(count, int))


def _bodies_billing_prompt_tokens(bodies: Sequence[str], count_prompt_tokens: Callable[[], int]) -> tuple[str, ...]:
    chunks: Final = tuple(_JSON_OBJECT.validate_python(json.loads(body)) for body in bodies)
    usages: Final = tuple(_usage_metadata(chunk) for chunk in chunks)
    reported: Final = tuple(usage for usage in usages if usage is not None)
    if not reported or any("promptTokenCount" in usage for usage in reported):
        return tuple(bodies)
    richest: Final = max(reported, key=_modality_prompt_tokens)
    modality_prompt_tokens: Final = _modality_prompt_tokens(richest)
    prompt_tokens: Final = modality_prompt_tokens or count_prompt_tokens()
    prompt_details: Final[Mapping[str, JsonValue]] = (
        {"promptTokensDetails": richest["promptTokensDetails"]} if modality_prompt_tokens else {}
    )
    return tuple(
        body
        if usage is None
        else json.dumps({**chunk, "usageMetadata": _with_prompt_tokens(usage, prompt_tokens, prompt_details)})
        for body, chunk, usage in zip(bodies, chunks, usages)
    )


def _mapped_custom_stream_error(error: Exception, model: str, custom_llm_provider: str) -> Exception:
    try:
        return litellm.exception_type(model=model, original_exception=error, custom_llm_provider=custom_llm_provider)
    except Exception as raised:  # noqa: BLE001  # exception_type raises the mapped error for most providers
        return raised


class _CustomStreamFrames:
    def __init__(
        self,
        logging_obj: LiteLLMLoggingObj,
        model: str,
        custom_llm_provider: str,
        count_prompt_tokens: Callable[[], int],
    ) -> None:
        self.logging_obj: Final = logging_obj
        self.model: Final = model
        self.custom_llm_provider: Final = custom_llm_provider
        self.count_prompt_tokens: Final = count_prompt_tokens
        self.bodies: Final[list[str]] = []  # mutable-ok: one entry per streamed chunk, read once at stream end

    def frame(self, chunk: Mapping[str, JsonValue]) -> bytes:
        if self.logging_obj.completion_start_time is None:
            self.logging_obj.update_completion_start_time(
                completion_start_time=datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline start_time
            )
        body: Final = json.dumps(chunk)
        self.bodies.append(body)
        return f"data: {body}\n\n".encode()

    def claim_success(self) -> bool:
        return bool(self.bodies) and self.logging_obj.claim_stream_success()

    def assembled_response(self) -> ModelResponse | TextCompletionResponse | None:
        return VertexPassthroughLoggingHandler.build_gemini_stream_response(
            _bodies_billing_prompt_tokens(self.bodies, self.count_prompt_tokens),
            self.logging_obj,
            count_prompt_tokens=self.count_prompt_tokens,
        )

    def failure(self, error: Exception) -> tuple[Exception, str]:
        traceback_exception: Final = traceback.format_exc()
        self._record_partial_usage()
        return _mapped_custom_stream_error(error, self.model, self.custom_llm_provider), traceback_exception

    def _record_partial_usage(self) -> None:
        if not self.bodies:
            return
        try:
            partial_response: Final = self.assembled_response()
            usage: Final[object] = getattr(partial_response, "usage", None)
            if isinstance(usage, Usage):
                self.logging_obj.record_partial_usage_for_failure(
                    usage, self.logging_obj.response_cost_calculator(result=partial_response) or 0.0
                )
        except Exception as recover_error:  # noqa: BLE001  # billing the sent frames must never mask the stream's own error
            verbose_logger.debug("could not recover partial usage for interrupted custom stream: %s", recover_error)


class AsyncCustomGenerateContentStreamingIterator:
    """Gemini SSE frames for the chunks a custom provider's native agenerate_content_stream hook yields."""

    def __init__(
        self,
        chunks: AsyncGenerator[Mapping[str, JsonValue], None],
        source: AsyncClosable | None,
        logging_obj: LiteLLMLoggingObj,
        model: str,
        custom_llm_provider: str,
        count_prompt_tokens: Callable[[], int],
    ) -> None:
        self._chunks: Final = chunks
        self._source: Final = source
        self._frames: Final = _CustomStreamFrames(logging_obj, model, custom_llm_provider, count_prompt_tokens)
        self.litellm_logging_obj: Final = logging_obj
        self._hidden_params: Final[dict[str, object]] = {}  # mutable-ok: the router and proxy tag the deployment here
        self._stream_logging_task: asyncio.Task[object] | None = None

    def __aiter__(self) -> "AsyncCustomGenerateContentStreamingIterator":
        return self

    async def __anext__(self) -> bytes:
        try:
            chunk: Final = await anext(self._chunks)
        except StopAsyncIteration:
            _ = self._start_stream_logging()
            raise
        except Exception as error:
            mapped, traceback_exception = self._frames.failure(error)
            _ = spawn_logging_task(
                asyncio.get_running_loop(),
                self.litellm_logging_obj.dispatch_failure_handlers(
                    mapped, traceback_exception, prefer_async_handlers=True
                ),
                task_name="Custom generateContent stream failure log",
            )
            raise mapped from error
        return self._frames.frame(chunk)

    async def aclose(self) -> None:
        await self._chunks.aclose()
        if self._source is not None:
            with suppress(Exception):
                _ = await self._source.aclose()

    def _start_stream_logging(self) -> asyncio.Task[object]:
        if self._stream_logging_task is None:
            self._stream_logging_task = spawn_logging_task(
                asyncio.get_running_loop(),
                self._log_success(datetime.now()),  # noqa: DTZ005  # naive to match the logging pipeline start_time
                task_name="Custom generateContent stream success log",
            )
        return self._stream_logging_task

    async def _log_success(self, end_time: datetime) -> None:
        if not self._frames.claim_success():
            return
        response: Final = await asyncio.to_thread(self._frames.assembled_response)
        if response is None:
            return
        await self.litellm_logging_obj.dispatch_success_handlers(  # pyright: ignore[reportUnknownMemberType]  # start_time, end_time and cache_hit are untyped there
            response,
            start_time=self.litellm_logging_obj.start_time,
            end_time=end_time,
            cache_hit=False,
            prefer_async_handlers=True,
        )

    async def log_collected_stream(self) -> bool:
        """Finish success logging for the chunks streamed so far, at most once per stream.
        Returns whether a success event was dispatched for this stream."""
        if self._stream_logging_task is None and not self._frames.bodies:
            return False
        _ = await asyncio.shield(self._start_stream_logging())
        return self.litellm_logging_obj.model_call_details.get("has_dispatched_final_stream_success") is True


class CustomGenerateContentStreamingIterator:
    """Gemini SSE frames for the chunks a custom provider's native generate_content_stream hook yields."""

    def __init__(
        self,
        chunks: Generator[Mapping[str, JsonValue], None, None],
        source: Closable | None,
        logging_obj: LiteLLMLoggingObj,
        model: str,
        custom_llm_provider: str,
        count_prompt_tokens: Callable[[], int],
    ) -> None:
        self._chunks: Final = chunks
        self._source: Final = source
        self._frames: Final = _CustomStreamFrames(logging_obj, model, custom_llm_provider, count_prompt_tokens)
        self.litellm_logging_obj: Final = logging_obj
        self._hidden_params: Final[dict[str, object]] = {}  # mutable-ok: the router tags the deployment here
        self._success_logged: bool = False

    def __iter__(self) -> "CustomGenerateContentStreamingIterator":
        return self

    def __next__(self) -> bytes:
        try:
            chunk: Final = next(self._chunks)
        except StopIteration:
            self._log_success()
            raise
        except Exception as error:
            mapped, traceback_exception = self._frames.failure(error)
            _ = executor.submit(
                contextvars.copy_context().run, self.litellm_logging_obj.failure_handler, mapped, traceback_exception
            )
            raise mapped from error
        return self._frames.frame(chunk)

    def close(self) -> None:
        self._chunks.close()
        if self._source is not None:
            with suppress(Exception):
                _ = self._source.close()

    def _log_success(self) -> None:
        if self._success_logged:
            return
        self._success_logged = True
        end_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the logging pipeline start_time
        if not self._frames.claim_success():
            return
        response: Final = self._frames.assembled_response()
        if response is None:
            return
        _ = executor.submit(
            contextvars.copy_context().run,
            self.litellm_logging_obj.success_handler,
            response,
            self.litellm_logging_obj.start_time,
            end_time,
            False,
        )
