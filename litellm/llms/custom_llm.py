# What is this?
## Handler file for a Custom Chat LLM

"""
- completion
- acompletion
- streaming
- async_streaming
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    TypeAlias,
    Union,
)

import httpx
from openai.types.audio.transcription_create_params import FileTypes

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import GenericStreamingChunk
from litellm.utils import EmbeddingResponse, ImageResponse, ModelResponse

from .base import BaseLLM

if TYPE_CHECKING:
    from litellm import CustomStreamWrapper
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
    from litellm.types.google_genai.main import GenerateContentResponse
    from litellm.types.router import GenericLiteLLMParams

    _AsyncGenerateContentChunks: TypeAlias = AsyncIterator[GenerateContentResponse | Mapping[str, object]]


class CustomLLMError(Exception):  # use this for all your exceptions
    def __init__(
        self,
        status_code: int,
        message: str,
    ):
        self.status_code = status_code
        self.message = message
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


class CustomLLM(BaseLLM):
    def __init__(self) -> None:
        super().__init__()

    def decisions_config(self, model: str) -> "BaseDecisionsConfig | None":
        """The config that serves `/v1/systemone` and `/v1/decisions` for `model`, or None when it has none."""
        return None

    def get_supported_openai_params(self, model: str) -> list[str] | None:
        """The OpenAI parameters this handler supports for `model`, or None for the OpenAI-compatible defaults.

        Returning a list declares the full set, so an empty list supports no optional parameters.
        """
        return None

    def generate_content(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: "GenericLiteLLMParams",
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "GenerateContentResponse | Mapping[str, object]":
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def agenerate_content(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: "GenericLiteLLMParams",
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "GenerateContentResponse | Mapping[str, object]":
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def generate_content_stream(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: "GenericLiteLLMParams",
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "Iterator[GenerateContentResponse | Mapping[str, object]]":
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def agenerate_content_stream(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None,
        tools: object | None,
        litellm_params: "GenericLiteLLMParams",
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> "_AsyncGenerateContentChunks | Awaitable[_AsyncGenerateContentChunks]":
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def completion(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[[object], object],
        encoding: object,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        acompletion: bool | None = None,
        litellm_params: Mapping[str, object] | None = None,
        logger_fn: Callable[..., object] | None = None,
        headers: Mapping[str, object] = {},
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | None = None,
    ) -> Union[ModelResponse, "CustomStreamWrapper"]:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def streaming(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[[object], object],
        encoding: object,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        acompletion: bool | None = None,
        litellm_params: Mapping[str, object] | None = None,
        logger_fn: Callable[..., object] | None = None,
        headers: Mapping[str, object] = {},
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | None = None,
    ) -> Iterator[GenericStreamingChunk]:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def acompletion(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[[object], object],
        encoding: object,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        acompletion: bool | None = None,
        litellm_params: Mapping[str, object] | None = None,
        logger_fn: Callable[..., object] | None = None,
        headers: Mapping[str, object] = {},
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
    ) -> (
        Coroutine[None, None, Union[ModelResponse, "CustomStreamWrapper"]] | Union[ModelResponse, "CustomStreamWrapper"]
    ):
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def astreaming(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[[object], object],
        encoding: object,
        api_key: str | None,
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        acompletion: bool | None = None,
        litellm_params: Mapping[str, object] | None = None,
        logger_fn: Callable[..., object] | None = None,
        headers: Mapping[str, object] = {},
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
    ) -> AsyncIterator[GenericStreamingChunk]:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def image_generation(
        self,
        model: str,
        prompt: str,
        api_key: str | None,
        api_base: str | None,
        model_response: ImageResponse,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | None = None,
    ) -> ImageResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def aimage_generation(
        self,
        model: str,
        prompt: str,
        model_response: ImageResponse,
        api_key: str | None,  # dynamically set api_key - https://docs.litellm.ai/docs/set_keys#api_key
        api_base: str | None,  # dynamically set api_base - https://docs.litellm.ai/docs/set_keys#api_base
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
    ) -> ImageResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def embedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: EmbeddingResponse,
        print_verbose: Callable[[object], object],
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def aembedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: EmbeddingResponse,
        print_verbose: Callable[[object], object],
        logging_obj: "LiteLLMLoggingObj",
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    def image_edit(
        self,
        model: str,
        image: Sequence[FileTypes],
        prompt: str | None,
        model_response: ImageResponse,
        api_key: str | None,
        api_base: str | None,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | None = None,
    ) -> ImageResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")

    async def aimage_edit(
        self,
        model: str,
        image: Sequence[FileTypes],
        prompt: str | None,
        model_response: ImageResponse,
        api_key: str | None,
        api_base: str | None,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        timeout: float | httpx.Timeout | None = None,
        client: AsyncHTTPHandler | None = None,
    ) -> ImageResponse:
        raise CustomLLMError(status_code=500, message="Not implemented yet!")


def custom_chat_llm_router(async_fn: bool, stream: bool | None, custom_llm: CustomLLM):
    """
    Routes call to CustomLLM completion/acompletion/streaming/astreaming functions, based on call type

    Validates if response is in expected format
    """
    if async_fn:
        if stream:
            return custom_llm.astreaming
        return custom_llm.acompletion
    if stream:
        return custom_llm.streaming
    return custom_llm.completion
