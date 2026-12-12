import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from typing import Final

from openai import AsyncOpenAI, OpenAI

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.base import BaseLLM
from litellm.types.llms.openai import AllMessageValues, OpenAITextCompletionUserMessage
from litellm.types.utils import LlmProviders, ModelResponse, ModelResponseStream, TextCompletionResponse
from litellm.utils import ProviderConfigManager

from ..common_utils import BaseOpenAILLM, OpenAIError, upstream_error_body, upstream_error_response
from ..workload_identity import build_async_openai_client, build_openai_client
from .transformation import OpenAITextCompletionConfig
from .utils import as_create_arguments


class OpenAITextCompletion(BaseLLM):
    openai_text_completion_global_config = OpenAITextCompletionConfig()

    def __init__(self) -> None:
        super().__init__()

    def validate_environment(self, api_key: str):
        headers: Final = {
            "content-type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def completion(
        self,
        model_response: ModelResponse,
        api_key: str,
        model: str,
        messages: list[AllMessageValues] | list[OpenAITextCompletionUserMessage],
        timeout: float,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict[str, object],
        print_verbose: Callable[..., object] | None = None,
        api_base: str | None = None,
        acompletion: bool = False,
        litellm_params: Mapping[str, object] | None = None,
        logger_fn=None,
        client=None,
        organization: str | None = None,
        headers: dict | None = None,
    ):
        try:
            if headers:
                optional_params = {**optional_params, "extra_headers": headers}
            if headers is None:
                headers = self.validate_environment(api_key=api_key)
            if model is None or messages is None:
                raise OpenAIError(status_code=422, message="Missing model or messages")

            # don't send max retries to the api, if set

            provider_config: Final = ProviderConfigManager.get_provider_text_completion_config(
                model=model,
                provider=LlmProviders(custom_llm_provider),
            )

            request: Final = provider_config.transform_text_completion_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                headers=headers,
            )
            max_retries: Final = request.pop("max_retries", 2)
            data: Final = as_create_arguments(request)
            ## LOGGING
            logging_obj.pre_call(
                input=messages,
                api_key=api_key,
                additional_args={
                    "headers": headers,
                    "api_base": api_base,
                    "complete_input_dict": data,
                },
            )
            if acompletion is True:
                if optional_params.get("stream", False):
                    return self.async_streaming(
                        logging_obj=logging_obj,
                        api_base=api_base,
                        api_key=api_key,
                        data=data,
                        headers=headers,
                        model_response=model_response,
                        model=model,
                        timeout=timeout,
                        max_retries=max_retries,
                        client=client,
                        organization=organization,
                        litellm_params=litellm_params,
                    )
                else:
                    return self.acompletion(
                        api_base=api_base,
                        data=data,
                        headers=headers,
                        model_response=model_response,
                        api_key=api_key,
                        logging_obj=logging_obj,
                        model=model,
                        timeout=timeout,
                        max_retries=max_retries,
                        organization=organization,
                        client=client,
                        litellm_params=litellm_params,
                    )
            elif optional_params.get("stream", False):
                return self.streaming(
                    logging_obj=logging_obj,
                    api_base=api_base,
                    api_key=api_key,
                    data=data,
                    headers=headers,
                    model_response=model_response,
                    model=model,
                    timeout=timeout,
                    max_retries=max_retries,
                    client=client,
                    organization=organization,
                    litellm_params=litellm_params,
                )
            else:
                openai_client: Final = (
                    client
                    if client is not None
                    else build_openai_client(
                        api_key=api_key,
                        api_base=api_base,
                        timeout=timeout,
                        max_retries=max_retries,
                        organization=organization,
                        litellm_params=litellm_params,
                        static_key_http_client_factory=lambda: litellm.client_session,
                    )
                )

                raw_response: Final = openai_client.completions.with_raw_response.create(**data)
                response: Final = raw_response.parse()
                response_json: Final = response.model_dump()

                ## LOGGING
                logging_obj.post_call(
                    api_key=api_key,
                    original_response=response_json,
                    additional_args={
                        "headers": headers,
                        "api_base": api_base,
                    },
                )

                ## RESPONSE OBJECT
                return TextCompletionResponse(**response_json)
        except Exception as e:
            status_code: Final = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text: Final = getattr(e, "text", str(e))
            error_response: Final[object] = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            raise OpenAIError(
                status_code=status_code,
                message=error_text,
                response=upstream_error_response(e),
                headers=error_headers,
                body=upstream_error_body(e),
            )

    async def acompletion(
        self,
        logging_obj: LiteLLMLoggingObj,
        api_base: str | None,
        data: dict,
        headers: Mapping[str, object],
        model_response: ModelResponse,
        api_key: str,
        model: str,
        timeout: float,
        max_retries: int,
        organization: str | None = None,
        client: AsyncOpenAI | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ):
        try:
            openai_aclient: Final = (
                client
                if client is not None
                else build_async_openai_client(
                    api_key=api_key,
                    api_base=api_base,
                    timeout=timeout,
                    max_retries=max_retries,
                    organization=organization,
                    litellm_params=litellm_params,
                    static_key_http_client_factory=BaseOpenAILLM.get_async_http_client,
                )
            )

            raw_response: Final = await openai_aclient.completions.with_raw_response.create(**data)
            response: Final = raw_response.parse()
            response_json: Final = response.model_dump()

            ## LOGGING
            logging_obj.post_call(
                api_key=api_key,
                original_response=response,
                additional_args={
                    "headers": headers,
                    "api_base": api_base,
                },
            )
            ## RESPONSE OBJECT
            response_obj: Final = TextCompletionResponse(**response_json)
            response_obj.hidden_params.original_response = json.dumps(response_json)
            return response_obj
        except Exception as e:
            status_code: Final = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text: Final = getattr(e, "text", str(e))
            error_response: Final[object] = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            raise OpenAIError(
                status_code=status_code,
                message=error_text,
                response=upstream_error_response(e),
                headers=error_headers,
                body=upstream_error_body(e),
            )

    def streaming(
        self,
        logging_obj: LiteLLMLoggingObj,
        api_key: str,
        data: dict,
        headers: Mapping[str, object],
        model_response: ModelResponse,
        model: str,
        timeout: float,
        api_base: str | None = None,
        max_retries: int | None = None,
        client: OpenAI | None = None,
        organization: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ):
        openai_client: Final = (
            client
            if client is not None
            else build_openai_client(
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
                max_retries=max_retries,
                organization=organization,
                litellm_params=litellm_params,
                static_key_http_client_factory=lambda: litellm.client_session,
            )
        )

        try:
            raw_response: Final = openai_client.completions.with_raw_response.create(**data)
            response: Final = raw_response.parse()
        except Exception as e:
            status_code = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text = getattr(e, "text", str(e))
            error_response: object = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            raise OpenAIError(
                status_code=status_code,
                message=error_text,
                response=upstream_error_response(e),
                headers=error_headers,
                body=upstream_error_body(e),
            )
        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=response,
            model=model,
            custom_llm_provider="text-completion-openai",
            logging_obj=logging_obj,
            stream_options=data.get("stream_options", None),
        )

        try:
            for chunk in streamwrapper:
                yield chunk
        except Exception as e:
            status_code = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text = getattr(e, "text", str(e))
            error_response = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            raise OpenAIError(
                status_code=status_code, message=error_text, headers=error_headers, body=upstream_error_body(e)
            )

    def async_streaming(
        self,
        logging_obj: LiteLLMLoggingObj,
        api_key: str,
        data: dict,
        headers: Mapping[str, object],
        model_response: ModelResponse,
        model: str,
        timeout: float,
        max_retries: int,
        api_base: str | None = None,
        client: AsyncOpenAI | None = None,
        organization: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "OpenAITextCompletionStream":
        async def open_stream() -> CustomStreamWrapper:
            openai_client: Final = (
                client
                if client is not None
                else build_async_openai_client(
                    api_key=api_key,
                    api_base=api_base,
                    timeout=timeout,
                    max_retries=max_retries,
                    organization=organization,
                    litellm_params=litellm_params,
                    static_key_http_client_factory=lambda: litellm.aclient_session,
                )
            )
            raw_response: Final = await openai_client.completions.with_raw_response.create(**data)
            return CustomStreamWrapper(
                completion_stream=raw_response.parse(),
                model=model,
                custom_llm_provider="text-completion-openai",
                logging_obj=logging_obj,
                stream_options=data.get("stream_options", None),
            )

        return OpenAITextCompletionStream(open_stream)


class OpenAITextCompletionStream:
    def __init__(self, open_stream: Callable[[], Awaitable[CustomStreamWrapper]]) -> None:
        self._serving: CustomStreamWrapper | None = None
        self._chunks: Final = self._relay(open_stream)

    async def _relay(
        self, open_stream: Callable[[], Awaitable[CustomStreamWrapper]]
    ) -> AsyncGenerator[ModelResponseStream, None]:
        streamwrapper: Final = await open_stream()
        self._serving = streamwrapper
        try:
            async for transformed_chunk in streamwrapper:
                yield transformed_chunk
        except Exception as e:
            status_code: Final = getattr(e, "status_code", 500)
            error_headers = getattr(e, "headers", None)
            error_text: Final = getattr(e, "text", str(e))
            error_response: Final[object] = getattr(e, "response", None)
            if error_headers is None and error_response:
                error_headers = getattr(error_response, "headers", None)
            raise OpenAIError(
                status_code=status_code, message=error_text, headers=error_headers, body=upstream_error_body(e)
            )

    def __aiter__(self) -> "OpenAITextCompletionStream":
        return self

    async def __anext__(self) -> ModelResponseStream:
        return await anext(self._chunks)

    async def aclose(self) -> None:
        try:
            await self._chunks.aclose()
        finally:
            if self._serving is not None:
                await self._serving.aclose()

    @property
    def has_streamed_usage_to_record(self) -> bool:
        return self._serving is not None and self._serving.has_streamed_usage_to_record

    def record_streamed_usage_for_failure(self) -> bool:
        return self._serving is not None and self._serving.record_streamed_usage_for_failure()
