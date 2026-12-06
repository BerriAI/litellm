import json
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

from pydantic import BaseModel, ConfigDict, ValidationError

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.sse_lines import is_sse_payload_line

if TYPE_CHECKING:
    import httpx
from litellm.types.utils import (
    Choices,
    Delta,
    GenericStreamingChunk,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)


def convert_model_response_to_streaming(
    model_response: ModelResponse,
) -> ModelResponseStream:
    """
    Convert a ModelResponse to ModelResponseStream.

    This function transforms a standard completion response into a streaming chunk format
    by converting 'message' fields to 'delta' fields.

    Args:
        model_response: The ModelResponse to convert

    Returns:
        ModelResponseStream: A streaming chunk version of the response

    Raises:
        ValueError: If the conversion fails
    """
    try:
        streaming_choices: Final[list[StreamingChoices]] = []
        for choice in model_response.choices:
            streaming_choices.append(
                StreamingChoices(
                    index=choice.index,
                    delta=Delta(
                        **cast(Choices, choice).message.model_dump(),
                    ),
                    finish_reason=choice.finish_reason,
                    logprobs=getattr(choice, "logprobs", None),
                )
            )
        streaming_chunk: Final = ModelResponseStream(
            id=model_response.id,
            object="chat.completion.chunk",
            created=model_response.created,
            model=model_response.model,
            system_fingerprint=model_response.system_fingerprint,
            choices=streaming_choices,
        )
        service_tier: Final[object] = getattr(model_response, "service_tier", None)
        processed_chunk: Final = (
            streaming_chunk
            if service_tier is None
            else streaming_chunk.model_copy(update={"service_tier": service_tier})
        )
        # Carry usage onto the streaming chunk so fake-streamed responses
        # (e.g. Vertex AI Gemma :predict) still report token counts.
        usage: Final = getattr(model_response, "usage", None)
        if usage is not None:
            setattr(processed_chunk, "usage", usage)
        return processed_chunk
    except Exception as e:
        raise ValueError(f"Failed to convert ModelResponse to ModelResponseStream: {model_response}. Error: {e}")


UPSTREAM_ABORT_MESSAGE: Final = "Upstream generation aborted (finish_reason=abort)"


class _StreamedChoice(BaseModel):
    model_config = ConfigDict(frozen=True)
    finish_reason: object = None


class _StreamedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    choices: tuple[_StreamedChoice, ...] | None = None


class UpstreamAbortError(BaseLLMException):
    pass


def upstream_abort_error() -> UpstreamAbortError:
    return UpstreamAbortError(status_code=500, message=UPSTREAM_ABORT_MESSAGE)


def raise_on_upstream_abort(chunk: object) -> None:
    try:
        choices: Final = _StreamedChunk.model_validate(chunk).choices or ()
    except ValidationError:
        return
    if any(choice.finish_reason == "abort" for choice in choices):
        raise upstream_abort_error()


@dataclass(frozen=True, slots=True)
class StreamErrorFrame:
    status_code: int
    message: str
    body: Mapping[str, object] | None


class InBodyStreamError(Exception):
    def __init__(self, frame: StreamErrorFrame) -> None:
        super().__init__(frame.message)
        self.frame: Final = frame


_CLIENT_ERROR_TYPE_STATUS: Final = MappingProxyType(
    {
        "invalid_request_error": 400,
        "authentication_error": 401,
        "permission_error": 403,
        "not_found_error": 404,
        "rate_limit_error": 429,
    }
)


def _digit_code(code: str) -> int | None:
    return int(code) if len(code) == 3 and code.isdecimal() else None


def _code_status(code: object) -> int | None:
    status: Final = code if isinstance(code, int) else _digit_code(code) if isinstance(code, str) else None
    return status if status is not None and 400 <= status < 600 else None


def _error_status_code(error_object: Mapping[str, object]) -> int:
    error_type: Final = error_object.get("type")
    return _code_status(error_object.get("code")) or (
        _CLIENT_ERROR_TYPE_STATUS.get(error_type, 500) if isinstance(error_type, str) else 500
    )


def stream_error_frame(chunk: Mapping[str, object]) -> StreamErrorFrame | None:
    error: Final = chunk.get("error")
    if not error:
        return None
    error_object: Final = as_str_mapping(error)
    if error_object is None:
        return StreamErrorFrame(status_code=500, message=str(error), body=None)
    message: Final = error_object.get("message")
    return StreamErrorFrame(
        status_code=_error_status_code(error_object),
        message=message if isinstance(message, str) else json.dumps(error),
        body=error_object,
    )


class BaseModelResponseIterator:
    def __init__(self, streaming_response, sync_stream: bool, json_mode: bool | None = False):
        self.streaming_response = streaming_response
        self.response_iterator = self.streaming_response
        self.json_mode = json_mode
        self.http_response: httpx.Response | None = None

    async def aclose(self) -> None:
        """Close the upstream HTTP response so the provider connection is
        released (and a backend like vLLM aborts generation) when the stream
        is abandoned before its natural end.

        ``streaming_response`` is usually a bare ``aiter_lines()`` generator
        that holds no reference to the response, so the handler that owns the
        response attaches it here after construction."""
        if self.http_response is not None:
            await self.http_response.aclose()

    def close(self) -> None:
        if self.http_response is not None:
            self.http_response.close()

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk | ModelResponseStream:
        return GenericStreamingChunk(
            text="",
            is_finished=False,
            finish_reason="",
            usage=None,
            index=0,
            tool_use=None,
        )

    # Sync iterator
    def __iter__(self):
        return self

    @staticmethod
    def _string_to_dict_parser(str_line: str) -> dict | None:
        stripped_chunk: Final = litellm.CustomStreamWrapper.strip_sse_data_from_chunk(str_line)
        decoded: Final = None if stripped_chunk is None else loads_json_object(stripped_chunk)
        return decoded if isinstance(decoded, dict) else None

    @classmethod
    def string_to_dict_parser(
        cls,
        str_line: str,
    ) -> dict[str, object] | None:  # mutable-ok: mirrors override contract
        return cls._string_to_dict_parser(str_line)

    def _handle_string_chunk(self, str_line: str) -> GenericStreamingChunk | ModelResponseStream:
        # chunk is a str at this point
        stripped_json_chunk: Final = BaseModelResponseIterator._string_to_dict_parser(str_line=str_line)
        if "[DONE]" in str_line:
            return GenericStreamingChunk(
                text="",
                is_finished=True,
                finish_reason="stop",
                usage=None,
                index=0,
                tool_use=None,
            )
        elif stripped_json_chunk:
            parsed_chunk: Final = self.chunk_parser(chunk=stripped_json_chunk)
            if '"abort"' in str_line:
                raise_on_upstream_abort(stripped_json_chunk)
            return parsed_chunk
        else:
            return GenericStreamingChunk(
                text="",
                is_finished=False,
                finish_reason="",
                usage=None,
                index=0,
                tool_use=None,
            )

    def __next__(self):
        while True:
            try:
                chunk = self.response_iterator.__next__()
            except StopIteration:
                raise StopIteration
            except ValueError as e:
                raise RuntimeError(f"Error receiving chunk from stream: {e}")

            try:
                str_line = chunk
                if isinstance(chunk, bytes):  # Handle binary data
                    str_line = chunk.decode("utf-8")  # Convert bytes to string
                    index = str_line.find("data:")
                    if index != -1:
                        str_line = str_line[index:]

                # Only apply to str chunks — non-string objects (e.g. Pydantic
                # BaseModel events from the Responses API) must pass through.
                if isinstance(str_line, str) and not is_sse_payload_line(str_line):
                    continue

                # chunk is a str at this point
                return self._handle_string_chunk(str_line=str_line)
            except StopIteration:
                raise StopIteration
            except ValueError as e:
                raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")

    # Async iterator
    def __aiter__(self):
        self.async_response_iterator = self.streaming_response.__aiter__()
        return self

    async def __anext__(self):
        while True:
            try:
                chunk = await self.async_response_iterator.__anext__()

            except StopAsyncIteration:
                raise StopAsyncIteration
            except ValueError as e:
                raise RuntimeError(f"Error receiving chunk from stream: {e}")

            try:
                str_line = chunk
                if isinstance(chunk, bytes):  # Handle binary data
                    str_line = chunk.decode("utf-8")  # Convert bytes to string
                    index = str_line.find("data:")
                    if index != -1:
                        str_line = str_line[index:]

                # Only apply to str chunks — non-string objects (e.g. Pydantic
                # BaseModel events from the Responses API) must pass through.
                if isinstance(str_line, str) and not is_sse_payload_line(str_line):
                    continue

                # chunk is a str at this point
                chunk = self._handle_string_chunk(str_line=str_line)

                return chunk
            except StopAsyncIteration:
                raise StopAsyncIteration
            except ValueError as e:
                raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")


class MockResponseIterator:  # for returning ai21 streaming responses
    def __init__(self, model_response: ModelResponse, json_mode: bool | None = False):
        self.model_response = model_response
        self.json_mode = json_mode
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    def _chunk_parser(self, chunk_data: ModelResponse) -> ModelResponseStream:
        return convert_model_response_to_streaming(chunk_data)

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self._chunk_parser(self.model_response)

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self._chunk_parser(self.model_response)


class FakeStreamResponseIterator:
    def __init__(self, model_response, json_mode: bool | None = False):
        self.model_response = model_response
        self.json_mode = json_mode
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    @abstractmethod
    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk:
        pass

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self.chunk_parser(self.model_response)

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self.chunk_parser(self.model_response)
