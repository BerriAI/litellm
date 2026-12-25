from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Final, Protocol

from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM, VLLM_CHOICE_FIELDS
from litellm.litellm_core_utils.core_helpers import (
    decoded_json_object,
    json_contains,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.hidden_params import recorded_model_prefix, set_hidden_param
from litellm.litellm_core_utils.stream_usage_chunks import is_injected_stream_usage_artifact
from litellm.llms.custom_httpx.stream_close import (
    AsyncStreamCloser,
    SupportsAclose,
    close_async_stream,
    close_if_supported,
)
from litellm.types.utils import Choices, ModelResponse, ModelResponseStream, TextChoices, TextCompletionResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _StreamHolder(Protocol):
    @property
    def completion_stream(self) -> object: ...


def _text_choice(chat_choice: object) -> TextChoices:
    choice_fields: Final = decoded_json_object(
        {field: subscript(chat_choice, field) for field in VLLM_CHOICE_FIELDS if json_contains(chat_choice, field)}
    )
    delta: Final = require_attributes(subscript(chat_choice, "delta"), _SupportsGet, "get")
    reasoning_details: Final = delta.get("reasoning_details")
    text_choices: Final = TextChoices(
        index=0, **choice_fields, **({"reasoning_details": reasoning_details} if reasoning_details else {})
    )
    text_choices["text"] = subscript(delta, "content")
    text_choices["reasoning_content"] = delta.get("reasoning_content")
    text_choices["index"] = subscript(chat_choice, "index")
    text_choices["finish_reason"] = subscript(chat_choice, "finish_reason")
    return text_choices


class TextCompletionStreamWrapper:
    def __init__(
        self,
        completion_stream,
        model: object,
        stream_options: Mapping[str, object] | None = None,
        custom_llm_provider: str | None = None,
        usage_injected_by_proxy: bool = False,
    ) -> None:
        self.completion_stream = completion_stream
        self.model = model
        self.stream_options = stream_options
        self.custom_llm_provider = custom_llm_provider
        self.usage_injected_by_proxy: Final = usage_injected_by_proxy
        self.include_usage: Final = (
            not usage_injected_by_proxy
            and stream_options is not None
            and stream_options.get("include_usage", False) is True
        )
        self.on_close: Callable[[], None] | None = None
        self.on_aclose: Callable[[], Awaitable[None]] | None = None
        self._closer: Final = AsyncStreamCloser()

    def set_close_callback(self, callback: Callable[[], None]) -> None:
        self.on_close = callback

    def set_async_close_callback(self, callback: Callable[[], Awaitable[None]]) -> None:
        self.on_aclose = callback

    def close(self) -> None:
        if self.on_aclose is not None and self.on_close is None:
            close_async_stream(self.aclose)
            return
        try:
            stream: Final = require_attributes(self, _StreamHolder, "completion_stream").completion_stream
            close_if_supported(stream)
        finally:
            if self.on_close is not None:
                self.on_close()

    async def aclose(self) -> None:
        if self.on_aclose is not None and self.on_close is None:
            await self._closer.aclose(self._close_stream)
        else:
            await self._close_stream()

    async def _close_stream(self) -> None:
        try:
            stream: Final = require_attributes(self, _StreamHolder, "completion_stream").completion_stream
            if isinstance(stream, SupportsAclose):
                await stream.aclose()
            elif self.on_close is not None:
                close_if_supported(stream)
        finally:
            if self.on_aclose is not None:
                await self.on_aclose()

    def __iter__(self):
        return self

    def __aiter__(self):
        return self

    def convert_to_text_completion_object(self, chunk: ModelResponse | ModelResponseStream) -> TextCompletionResponse:
        try:
            response: Final = TextCompletionResponse()
            response["id"] = chunk.get("id", None)
            response["object"] = "text_completion"
            response["created"] = chunk.get("created", None)
            response["model"] = chunk.get("model", None)
            if isinstance(chunk, Choices):  # chunk should always be of type StreamingChoices
                raise Exception

            response["choices"] = [_text_choice(chat_choice) for chat_choice in chunk.choices]

            if self.include_usage:
                response["usage"] = chunk.get("usage", None)
            else:
                response.usage = None

            model_prefix: Final = recorded_model_prefix(chunk)
            if model_prefix is not None:
                set_hidden_param(response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, model_prefix)
            return response
        except Exception as e:
            raise Exception(f"Error occurred converting to text completion object - chunk: {chunk}; Error: {e}")

    def _is_injected_usage_artifact(self, chunk: ModelResponseStream) -> bool:
        return self.usage_injected_by_proxy and is_injected_stream_usage_artifact(chunk)

    def _close_after_iteration(self) -> None:
        if self.on_close is not None:
            with suppress(BaseException):
                self.close()

    async def _aclose_after_iteration(self) -> None:
        if self.on_aclose is not None:
            with suppress(BaseException):
                await self.aclose()

    def __next__(self):
        # model_response = ModelResponse(stream=True, model=self.model)
        TextCompletionResponse()
        try:
            for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception
                if isinstance(chunk, ModelResponseStream) and self._is_injected_usage_artifact(chunk):
                    continue
                return self.convert_to_text_completion_object(chunk=chunk)
            raise StopIteration
        except StopIteration:
            self._close_after_iteration()
            raise
        except Exception as e:
            self._close_after_iteration()
            from litellm.litellm_core_utils.exception_mapping_utils import exception_type

            raise exception_type(
                model=self.model,
                custom_llm_provider=self.custom_llm_provider or "",
                original_exception=e,
                completion_kwargs={},
                extra_kwargs={},
            )
        except BaseException:
            self._close_after_iteration()
            raise

    async def __anext__(self):
        try:
            async for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception
                if isinstance(chunk, ModelResponseStream) and self._is_injected_usage_artifact(chunk):
                    continue
                return self.convert_to_text_completion_object(chunk=chunk)
            raise StopIteration
        except (StopIteration, StopAsyncIteration):
            await self._aclose_after_iteration()
            raise StopAsyncIteration
        except BaseException:
            await self._aclose_after_iteration()
            raise


class CachedTextCompletionStream(TextCompletionStreamWrapper):
    """A cache hit replayed as text completion chunks, read by the proxy as the cached stream it wraps."""

    def __init__(
        self,
        cached_stream: "CustomStreamWrapper",
        model: object,
        stream_options: Mapping[str, object] | None = None,
        usage_injected_by_proxy: bool = False,
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # the base takes an untyped stream
            completion_stream=cached_stream,
            model=model,
            stream_options=stream_options,
            custom_llm_provider=cached_stream.custom_llm_provider,
            usage_injected_by_proxy=usage_injected_by_proxy,
        )
        self._cached_stream: Final = cached_stream

    @property
    def _hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._cached_stream.hidden_params

    @_hidden_params.setter
    def _hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._cached_stream.hidden_params = hidden_params

    @property
    def chunks(self) -> list[ModelResponseStream]:  # mutable-ok: disconnect billing reads the stream's own list
        return self._cached_stream.chunks

    @property
    def messages(self) -> object:
        return self._cached_stream.messages
