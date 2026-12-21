from __future__ import annotations

import datetime
import json
import traceback
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Final, Protocol

import anyio
from openai import AsyncStream, Stream
from openai.types.audio import (
    TranscriptionStreamEvent,
    TranscriptionTextDeltaEvent,
    TranscriptionTextDoneEvent,
)
from pydantic import TypeAdapter, ValidationError

from litellm.cost.shared.usage import (
    TranscriptionUsageObjectTransformation,
)
from litellm.litellm_core_utils.core_helpers import process_response_headers
from litellm.llms.custom_httpx.stream_close import AsyncStreamCleanup, AsyncStreamCloser, aclose_if_supported
from litellm.types.utils import TranscriptionResponse, TranscriptionUsageTokensObject, Usage

_STREAM_FLAG: Final = TypeAdapter(bool)


def transcription_stream_flag(value: object) -> bool | None:
    try:
        return _STREAM_FLAG.validate_python(value)
    except ValidationError:
        return None


def transcription_stream_unset(value: object) -> bool:
    return value is None or value == ""


def transcription_stream_requested(value: object) -> bool:
    return transcription_stream_flag(value) is True


TRANSCRIPTION_STREAM_DONE_FRAME: Final = "data: [DONE]\n\n"

TranscriptionStreamExceptionMapper = Callable[[Exception], Exception]


def litellm_exception_mapper(call_details: Mapping[str, object]) -> TranscriptionStreamExceptionMapper:
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type, with_deployment_api_base

    model: Final = call_details.get("model")
    custom_llm_provider: Final = call_details.get("custom_llm_provider")
    extra_kwargs: Final = MappingProxyType(
        {**with_deployment_api_base(call_details.get("litellm_params")), "call_type": call_details.get("call_type")}
    )

    def map_exception(exception: Exception) -> Exception:
        try:
            mapped: Final[object] = exception_type(
                model=model if isinstance(model, str) else None,
                original_exception=exception,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                extra_kwargs=extra_kwargs,
            )
        except Exception as mapped_exception:  # noqa: BLE001  # exception_type raises the mapped exception
            return mapped_exception
        return mapped if isinstance(mapped, Exception) else exception

    return map_exception


def _guarded_transcription_event_payloads(
    response: TranscriptionResponse,
) -> tuple[dict[str, object], dict[str, object]]:
    text: Final = response.text or ""
    usage: Final = response.usage
    languages: Final = TranscriptionResponse.detected_languages(getattr(response, "languages", None))
    return (
        {"type": "transcript.text.delta", "delta": text},
        {
            "type": "transcript.text.done",
            "text": text,
            **({} if usage is None else {"usage": usage.model_dump(exclude_none=True)}),
            **({} if languages is None else {"languages": [language.model_dump() for language in languages]}),
        },
    )


def guarded_transcription_events(response: TranscriptionResponse) -> tuple[str, ...]:
    return (
        *(
            f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
            for event in _guarded_transcription_event_payloads(response)
        ),
        TRANSCRIPTION_STREAM_DONE_FRAME,
    )


class GuardedTranscriptionReplay:
    def __init__(self, response: TranscriptionResponse) -> None:
        self.response: Final = response
        self._hidden_params: dict[str, object] = response.hidden_params

    def __aiter__(self) -> AsyncIterator[TranscriptionStreamEvent]:
        return self._events()

    async def _events(self) -> AsyncIterator[TranscriptionStreamEvent]:
        delta, done = _guarded_transcription_event_payloads(self.response)
        yield TranscriptionTextDeltaEvent.model_construct(**delta)
        yield TranscriptionTextDoneEvent.model_construct(**done)


class TranscriptionStreamLogging(Protocol):
    def success_handler(
        self,
        result: TranscriptionResponse,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None: ...

    async def async_success_handler(
        self,
        result: TranscriptionResponse,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None: ...

    def handle_sync_success_callbacks_for_async_calls(
        self,
        result: TranscriptionResponse,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None: ...

    def failure_handler(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        *,
        for_async_request: bool = False,
    ) -> None: ...

    async def async_failure_handler(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None: ...

    def response_cost_calculator(self, result: TranscriptionResponse) -> float | None: ...

    def record_partial_usage_for_failure(self, usage: Usage, response_cost: float) -> None: ...


class _TranscriptionEventCollector:
    def __init__(self, duration: float | None) -> None:
        self.duration = duration
        self.text_deltas: list[str] = []  # mutable-ok: streaming deltas accumulate until the terminal event
        self.done_event: TranscriptionTextDoneEvent | None = None

    def add(self, event: TranscriptionStreamEvent) -> None:
        if isinstance(event, TranscriptionTextDeltaEvent):
            self.text_deltas.append(event.delta)
        elif isinstance(event, TranscriptionTextDoneEvent):
            self.done_event = event

    def response(self) -> TranscriptionResponse:
        done_event: Final = self.done_event
        response: Final = TranscriptionResponse(
            text=done_event.text if done_event is not None else "".join(self.text_deltas),
            usage=done_event.usage.model_dump() if done_event is not None and done_event.usage is not None else None,
            languages=getattr(done_event, "languages", None) if done_event is not None else None,
        )
        if self.duration is not None:
            response.set_audio_transcription_duration(self.duration)
        return response


def _billed_usage(response: TranscriptionResponse) -> Usage:
    usage: Final = response.usage
    token_usage: Final = (
        TranscriptionUsageObjectTransformation.transform_transcription_usage_object(usage)
        if isinstance(usage, TranscriptionUsageTokensObject)
        else None
    )
    return token_usage or Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)


def _record_billable_partial_spend(
    logging_obj: TranscriptionStreamLogging, collector: _TranscriptionEventCollector
) -> None:
    partial_response: Final = collector.response()
    partial_cost: Final = logging_obj.response_cost_calculator(result=partial_response) or 0.0
    if partial_cost <= 0:
        return
    logging_obj.record_partial_usage_for_failure(_billed_usage(partial_response), partial_cost)


class LoggingTranscriptionStream(Stream[TranscriptionStreamEvent]):
    def __init__(
        self,
        stream: Stream[TranscriptionStreamEvent],
        logging_obj: TranscriptionStreamLogging,
        start_time: datetime.datetime,
        map_exception: TranscriptionStreamExceptionMapper,
    ) -> None:
        self.__dict__.update(stream.__dict__)
        self._hidden_params: dict[str, object] = {  # mutable-ok: ResponseMetadata fills in the call's metadata
            "additional_headers": process_response_headers(stream.response.headers)
        }
        self._logging_obj = logging_obj
        self._start_time = start_time
        self._map_exception = map_exception
        self._collector = _TranscriptionEventCollector(getattr(stream, "_litellm_audio_duration", None))
        self._finalized = False
        self._failed = False
        source_iterator: Final = self._iterator
        self._iterator = self._logging_iterator(source_iterator)

    def _logging_iterator(
        self, source_iterator: Iterator[TranscriptionStreamEvent]
    ) -> Iterator[TranscriptionStreamEvent]:
        try:
            for event in source_iterator:
                self._collector.add(event)
                yield event
        except Exception as exception:
            self._failed = True
            _record_billable_partial_spend(self._logging_obj, self._collector)
            mapped_exception: Final = self._map_exception(exception)
            end_time: Final = datetime.datetime.now()  # noqa: DTZ005  # callback timestamps use the legacy naive contract
            self._logging_obj.failure_handler(mapped_exception, traceback.format_exc(), self._start_time, end_time)
            raise mapped_exception from exception
        finally:
            self._finalize()

    def _finalize(self) -> None:
        if self._finalized or self._failed:
            return
        self._finalized = True
        self._logging_obj.success_handler(
            self._collector.response(),
            self._start_time,
            datetime.datetime.now(),  # noqa: DTZ005  # callback timestamps use the legacy naive contract
        )

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._finalize()

    @property
    def logging_obj(self) -> TranscriptionStreamLogging:
        return self._logging_obj


class LoggingAsyncTranscriptionStream(AsyncStream[TranscriptionStreamEvent]):
    def __init__(
        self,
        stream: AsyncStream[TranscriptionStreamEvent],
        logging_obj: TranscriptionStreamLogging,
        start_time: datetime.datetime,
        map_exception: TranscriptionStreamExceptionMapper,
    ) -> None:
        self.__dict__.update(stream.__dict__)
        self.async_stream_cleanup: Final = AsyncStreamCleanup()
        self._closer: Final = AsyncStreamCloser()
        self._hidden_params: dict[str, object] = {  # mutable-ok: ResponseMetadata fills in the call's metadata
            "additional_headers": process_response_headers(stream.response.headers)
        }
        self._logging_obj = logging_obj
        self._start_time = start_time
        self._map_exception = map_exception
        self._collector = _TranscriptionEventCollector(getattr(stream, "_litellm_audio_duration", None))
        self._finalized = False
        self._failed = False
        source_iterator: Final = self._iterator
        self._iterator = self._logging_iterator(source_iterator)

    async def _logging_iterator(
        self, source_iterator: AsyncIterator[TranscriptionStreamEvent]
    ) -> AsyncIterator[TranscriptionStreamEvent]:
        try:
            async for event in source_iterator:
                self._collector.add(event)
                yield event
        except Exception as exception:
            self._failed = True
            _record_billable_partial_spend(self._logging_obj, self._collector)
            mapped_exception: Final = self._map_exception(exception)
            end_time: Final = datetime.datetime.now()  # noqa: DTZ005  # callback timestamps use the legacy naive contract
            self._logging_obj.failure_handler(
                mapped_exception, traceback.format_exc(), self._start_time, end_time, for_async_request=True
            )
            await self._logging_obj.async_failure_handler(
                mapped_exception,
                traceback.format_exc(),
                self._start_time,
                end_time,
            )
            raise mapped_exception from exception
        finally:
            await self._finalize()

    async def _finalize(self) -> None:
        if self._finalized or self._failed:
            return
        self._finalized = True
        response: Final = self._collector.response()
        end_time: Final = datetime.datetime.now()  # noqa: DTZ005  # callback timestamps use the legacy naive contract
        self._logging_obj.handle_sync_success_callbacks_for_async_calls(
            result=response,
            start_time=self._start_time,
            end_time=end_time,
        )
        with anyio.CancelScope(shield=True):
            await self._logging_obj.async_success_handler(
                result=response,
                start_time=self._start_time,
                end_time=end_time,
            )

    async def __aiter__(self) -> AsyncIterator[TranscriptionStreamEvent]:
        while True:
            try:
                yield await anext(self)
            except StopAsyncIteration:
                return

    async def __anext__(self) -> TranscriptionStreamEvent:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            return await super().__anext__()

    async def close(self) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._closer.aclose(self._close_stream)

    async def _close_stream(self) -> None:
        try:
            try:
                await aclose_if_supported(self._iterator)
            finally:
                await super().close()
        finally:
            try:
                await self._finalize()
            finally:
                await self.async_stream_cleanup.aclose()

    @property
    def logging_obj(self) -> TranscriptionStreamLogging:
        return self._logging_obj


def wrap_transcription_stream(
    stream: Stream[TranscriptionStreamEvent] | AsyncStream[TranscriptionStreamEvent],
    logging_obj: TranscriptionStreamLogging,
    start_time: datetime.datetime,
    map_exception: TranscriptionStreamExceptionMapper,
) -> LoggingTranscriptionStream | LoggingAsyncTranscriptionStream:
    if isinstance(stream, AsyncStream):
        return LoggingAsyncTranscriptionStream(stream, logging_obj, start_time, map_exception)
    return LoggingTranscriptionStream(stream, logging_obj, start_time, map_exception)
