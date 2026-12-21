import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

import litellm
from litellm._logging import verbose_logger
from litellm.caching.caching_handler import create_cache_write_task, is_response_without_output
from litellm.litellm_core_utils.core_helpers import (
    FinishEvidence,
    as_str_mapping,
    finish_evidence_of,
    loads_json_object,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import anthropic_message_from_sse
from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
from litellm.llms.anthropic.messages.native.streaming_iterator import (
    AnthropicMessagesStreamingResponse,
    BaseAnthropicMessagesStreamingIterator,
    aclose_if_supported,
    is_message_stop_chunk,
    is_provider_error_chunk,
)
from litellm.llms.anthropic.messages.stream_assembly import anthropic_message_delta_fields, anthropic_stream_usage
from litellm.responses.streaming_iterator import partial_responses_incomplete_event_on_disconnect
from litellm.types.caching import CACHED_STREAM_EVENTS_KEY
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse

if TYPE_CHECKING:
    from litellm.caching.caching_handler import LLMCachingHandler
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import AllMessageValues, ResponseIncompleteEvent
    from litellm.types.utils import ModelResponseStream

_EMPTY_MAPPING: Final[Mapping[str, object]] = MappingProxyType({})

_SSE_EVENT_BOUNDARY: Final = re.compile(r"(?<=\n\n)")


def _decode(chunk: bytes | str) -> str:
    return chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk


def _split_sse_events(stream_text: str) -> tuple[str, ...]:
    return tuple(event for event in _SSE_EVENT_BOUNDARY.split(stream_text) if event)


class AnthropicMessagesStreamCacheWriter:
    def __init__(
        self,
        stream: AsyncIterator[bytes | str],
        caching_handler: "LLMCachingHandler",
    ) -> None:
        self.stream = stream
        self.caching_handler = caching_handler
        self.collected_chunks: list[bytes] = []  # mutable-ok: rebuilding a tuple per SSE chunk is quadratic
        self.persisted = False
        self._hidden_params: dict[str, object] = dict(  # mutable-ok: callers stamp cache_key in here
            stream.hidden_params
            if isinstance(stream, AnthropicMessagesStreamingResponse)
            else get_hidden_params(stream) or _EMPTY_MAPPING
        )

    @property
    def has_buffered_provider_output(self) -> bool:
        return getattr(self.stream, "has_buffered_provider_output", False) is True

    @property
    def litellm_logging_obj(self) -> "LiteLLMLoggingObj | None":
        return self.stream.litellm_logging_obj if isinstance(self.stream, AnthropicMessagesStreamingResponse) else None

    @property
    def chunks(self) -> "list[ModelResponseStream] | None":
        return cast(  # cast-ok: chunks is a list of ModelResponseStream on the inner stream
            "list[ModelResponseStream] | None", getattr(self.stream, "chunks", None)
        )

    @property
    def finish_evidence(self) -> FinishEvidence:
        return finish_evidence_of(self.stream)

    @property
    def messages(self) -> "list[AllMessageValues] | None":
        return cast(  # cast-ok: messages is a list of AllMessageValues on the inner stream
            "list[AllMessageValues] | None", getattr(self.stream, "messages", None)
        )

    @property
    def model(self) -> str | None:
        return cast(  # cast-ok: model is a str on the inner stream
            "str | None", getattr(self.stream, "model", None)
        )

    def partial_response_on_disconnect(self) -> "ResponseIncompleteEvent | None":
        return partial_responses_incomplete_event_on_disconnect(self.stream)

    def __aiter__(self) -> "AnthropicMessagesStreamCacheWriter":
        return self

    async def __anext__(self) -> bytes | str:
        try:
            chunk: Final = await self.stream.__anext__()
        except StopAsyncIteration:
            self._persist()
            raise
        self.collected_chunks.append(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)
        return chunk

    async def aclose(self) -> None:
        await aclose_if_supported(self.stream)

    def _persist(self) -> None:
        cache: Final = litellm.cache
        if self.persisted or cache is None:
            return
        collected_stream: Final = b"".join(self.collected_chunks)
        if not is_message_stop_chunk(collected_stream) or is_provider_error_chunk(collected_stream):
            return
        self.persisted = True

        if not self.caching_handler.should_store_result_in_cache(
            original_function=self.caching_handler.original_function,
            kwargs=self.caching_handler.request_kwargs,
        ):
            return
        preset_cache_key: Final = self.caching_handler.preset_cache_key
        cache_key_override: Final[Mapping[str, object]] = (
            MappingProxyType({"cache_key": preset_cache_key}) if preset_cache_key is not None else _EMPTY_MAPPING
        )
        request_kwargs: Final[Mapping[str, object]] = MappingProxyType(
            {**self.caching_handler.request_kwargs, **cache_key_override}
        )

        try:
            events: Final = _split_sse_events(collected_stream.decode("utf-8"))
        except UnicodeDecodeError as e:
            verbose_logger.exception("Anthropic Messages stream cache write failed: %s", e)
            return
        cached_payload: Final = {CACHED_STREAM_EVENTS_KEY: events}
        if is_response_without_output(cached_payload):
            verbose_logger.debug("LiteLLM Cache: not caching a stream with no output")
            return
        dual_cache: Final = self.caching_handler.dual_cache

        async def _write() -> None:
            try:
                await cache.async_add_cache(cached_payload, dynamic_cache_object=dual_cache, **request_kwargs)
            except Exception as e:  # noqa: BLE001  # a cache write must never surface as a client-visible stream error
                verbose_logger.exception("Anthropic Messages stream cache write failed: %s", e)

        create_cache_write_task(_write)


class CachedAnthropicMessagesStreamIterator(BaseAnthropicMessagesStreamingIterator):
    def __init__(
        self,
        events: Sequence[str],
        litellm_logging_obj: "LiteLLMLoggingObj",
        request_body: Mapping[str, object],
    ) -> None:
        body: Final = dict(request_body)
        super().__init__(litellm_logging_obj=litellm_logging_obj, request_body=body)
        self.chunks: Final[tuple[bytes, ...]] = tuple(event.encode("utf-8") for event in events)
        self.current_index = 0
        self.logged = False
        self._hidden_params: dict[str, object] = {"cache_hit": True}  # mutable-ok: callers stamp cache_key in here
        litellm_logging_obj.model_call_details["cache_hit"] = True

    def __aiter__(self) -> "CachedAnthropicMessagesStreamIterator":
        return self

    async def __anext__(self) -> bytes:
        if self.current_index >= len(self.chunks):
            if not self.logged:
                self.logged = True
                chunks: Final = list(self.chunks)
                await self._handle_streaming_logging(chunks)
            raise StopAsyncIteration
        chunk: Final = self.chunks[self.current_index]
        if self.completion_start_time is None:
            self.completion_start_time = datetime.now()
        self.current_index += 1
        return chunk


def get_cached_stream_events(cached_result: Mapping[str, object]) -> tuple[str, ...] | None:
    events: Final = cached_result.get(CACHED_STREAM_EVENTS_KEY)
    if isinstance(events, (list, tuple)):
        return tuple(_decode(event) for event in events if isinstance(event, (bytes, str)))
    return None


def _event_with_usage(event: str, usage: Mapping[str, object]) -> str:
    name, _, data = event.removesuffix("\n\n").partition("\ndata: ")
    fields: Final = loads_json_object(data)
    if fields is None:
        return event
    match fields.get("type"):
        case "message_start":
            message: Final = as_str_mapping(fields.get("message")) or _EMPTY_MAPPING
            start_usage: Final = as_str_mapping(message.get("usage")) or _EMPTY_MAPPING
            full_usage: Final = {**usage, "output_tokens": start_usage.get("output_tokens", 0)}
            return f"{name}\ndata: {json.dumps({**fields, 'message': {**message, 'usage': full_usage}})}\n\n"
        case "message_delta":
            delta_usage: Final = {**(as_str_mapping(fields.get("usage")) or _EMPTY_MAPPING), **usage}
            return f"{name}\ndata: {json.dumps({**fields, 'usage': delta_usage})}\n\n"
        case _:
            return event


def stream_entry_from_message(message: Mapping[str, object]) -> Mapping[str, object]:
    chunks: Final = FakeAnthropicMessagesStreamIterator(
        response=cast(  # cast-ok: a cached /v1/messages JSON entry is the stored AnthropicMessagesResponse payload
            AnthropicMessagesResponse, message
        )
    ).chunks
    usage: Final = as_str_mapping(message.get("usage")) or _EMPTY_MAPPING
    return {CACHED_STREAM_EVENTS_KEY: tuple(_event_with_usage(_decode(chunk), usage) for chunk in chunks)}


def message_from_stream_entry(entry: Mapping[str, object]) -> Mapping[str, object] | None:
    events: Final = get_cached_stream_events(entry)
    if events is None:
        return None
    frames: Final = [event.encode() for event in events]
    message: Final = anthropic_message_from_sse(frames)
    if message is None:
        return None
    usage: Final = anthropic_stream_usage(frames)
    return {**message, **anthropic_message_delta_fields(frames), **({"usage": dict(usage)} if usage else {})}


def convert_cached_anthropic_messages_result(
    cached_result: Mapping[str, object],
    logging_obj: "LiteLLMLoggingObj",
    kwargs: Mapping[str, object],
) -> Mapping[str, object] | CachedAnthropicMessagesStreamIterator:
    events: Final = get_cached_stream_events(cached_result)
    if events is None:
        return cached_result
    return CachedAnthropicMessagesStreamIterator(
        events=events,
        litellm_logging_obj=logging_obj,
        request_body=kwargs,
    )
