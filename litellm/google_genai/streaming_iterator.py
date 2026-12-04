import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime
from itertools import chain, groupby
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.proxy.common_utils.sse_keepalive import split_complete_sse_frames
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

if TYPE_CHECKING:
    from litellm.llms.base_llm.google_genai.transformation import (
        BaseGoogleGenAIGenerateContentConfig,
    )
else:
    BaseGoogleGenAIGenerateContentConfig = Any

GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ: Final = PassThroughEndpointLogging()
UPSTREAM_CONNECTION_LOST: Final = (httpx.ReadError, httpx.RemoteProtocolError)
_SSE_LINE_BREAK: Final = re.compile(r"\r\n|\r|\n")
_JSON_DECODER: Final = json.JSONDecoder()
_JSON_ARRAY_SEPARATORS: Final = re.compile(r"[\s,]*")


class _StreamedCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int | None = None
    finish_reason: str | None = Field(default=None, alias="finishReason")

    @property
    def names_its_finish(self) -> bool:
        return bool(self.finish_reason) and self.finish_reason != "FINISH_REASON_UNSPECIFIED"


class _StreamedEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidates: tuple[_StreamedCandidate, ...] = ()


def _sse_event_payloads(stream: bytes) -> Iterator[str]:
    complete_events, _ = split_complete_sse_frames(stream)
    lines: Final = _SSE_LINE_BREAK.split(complete_events.decode("utf-8", errors="replace"))
    for is_event_line, event_lines in groupby(lines, key=bool):
        if is_event_line:
            yield "\n".join(
                line.removeprefix("data:").removeprefix(" ") for line in event_lines if line.startswith("data:")
            )


def _candidate_finishes(payload: str) -> tuple[tuple[int, bool], ...]:
    try:
        parsed: Final = _StreamedEvent.model_validate_json(payload)
    except ValidationError:
        return ()
    return tuple(
        (candidate.index if candidate.index is not None else position, candidate.names_its_finish)
        for position, candidate in enumerate(parsed.candidates)
    )


def _after_json_array_separators(text: str, position: int) -> int:
    separators: Final = _JSON_ARRAY_SEPARATORS.match(text, position)
    return separators.end() if separators is not None else position


def _json_item_end(text: str, start: int) -> int | None:
    try:
        return _JSON_DECODER.raw_decode(text, start)[1]
    except json.JSONDecodeError:
        return None


def _json_array_item_spans(text: str) -> Iterator[tuple[int, int]]:
    start = _after_json_array_separators(text, text.index("[") + 1)  # rebind-ok: walks the array one item at a time
    while (end := _json_item_end(text, start)) is not None:
        yield start, end
        start = _after_json_array_separators(text, end)


def _is_json_array(stream: bytes) -> bool:
    return stream.lstrip().startswith(b"[")


def _json_array_item_payloads(stream: bytes) -> Iterator[str]:
    text: Final = stream.decode("utf-8", errors="replace")
    return (text[start:end] for start, end in _json_array_item_spans(text))


def _event_payloads(stream: bytes) -> Iterator[str]:
    return _json_array_item_payloads(stream) if _is_json_array(stream) else _sse_event_payloads(stream)


def closing_bytes_for_cut_stream(stream: bytes) -> bytes | None:
    if not _is_json_array(stream):
        _, unterminated_tail = split_complete_sse_frames(stream)
        return None if unterminated_tail.strip() else b""
    text: Final = stream.decode("utf-8", errors="replace")
    last_end: Final = max((end for _, end in _json_array_item_spans(text)), default=text.index("[") + 1)
    match text[last_end:].strip():
        case "":
            return b"]"
        case "]":
            return b""
        case _:
            return None


def every_candidate_finished(stream: bytes) -> bool:
    candidates: Final = tuple(chain.from_iterable(map(_candidate_finishes, _event_payloads(stream))))
    streamed: Final = frozenset(index for index, _ in candidates)
    finished: Final = frozenset(index for index, names_its_finish in candidates if names_its_finish)
    return bool(streamed) and streamed <= finished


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
        return self._stream_logging_task

    async def log_collected_stream(self) -> bool:
        """Finish success logging for the chunks collected so far, which runs at most once per stream.
        Returns whether a success event was dispatched for this stream."""
        if self._stream_logging_task is None and not self.collected_chunks:
            return False
        _ = await asyncio.shield(self._start_stream_logging())
        return self.litellm_logging_obj.model_call_details.get("has_dispatched_final_stream_success") is True

    async def _handle_async_streaming_logging(
        self,
    ):
        """Handle the logging after all chunks have been collected."""
        _ = self._start_stream_logging()

    def _upstream_finished_every_candidate(self, error: httpx.HTTPError) -> bool:
        if not every_candidate_finished(b"".join(self.collected_chunks)):
            return False
        verbose_logger.warning(
            "%s stream lost its upstream connection after every candidate finished, ending it normally: %s: %s",
            self.custom_llm_provider,
            type(error).__name__,
            error,
        )
        return True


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
        # Gemini streamGenerateContent uses SSE line framing; iter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = iter_sse_lines(response.iter_text())

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk: Final = _next_google_genai_sse_chunk(self.stream_iterator)
            self.collected_chunks.append(chunk)
            return chunk
        except StopIteration:
            raise StopIteration
        except UPSTREAM_CONNECTION_LOST as e:
            if not self._upstream_finished_every_candidate(e):
                raise
            raise StopIteration from e

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        # This should not be used for sync responses
        # If you need async iteration, use AsyncGoogleGenAIGenerateContentStreamingIterator
        raise NotImplementedError("Use AsyncGoogleGenAIGenerateContentStreamingIterator for async iteration")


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
        # Gemini streamGenerateContent uses SSE line framing; aiter_sse_lines keeps
        # large inlineData payloads (e.g. image/jpeg) intact within one event.
        self.stream_iterator = aiter_sse_lines(response.aiter_text())

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk: Final = await _anext_google_genai_sse_chunk(self.stream_iterator)
            if self.litellm_logging_obj.completion_start_time is None:
                self.litellm_logging_obj.update_completion_start_time(completion_start_time=datetime.now())
            self.collected_chunks.append(chunk)
            return chunk
        except StopAsyncIteration:
            await self._handle_async_streaming_logging()
            raise StopAsyncIteration
        except UPSTREAM_CONNECTION_LOST as e:
            if not self._upstream_finished_every_candidate(e):
                raise
            await self._handle_async_streaming_logging()
            raise StopAsyncIteration from e
