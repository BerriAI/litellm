"""
OpenAI-like chat completion handler

For handling OpenAI-like chat completions, like IBM WatsonX, etc.
"""

import json
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Final

import httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm import LlmProviders
from litellm.litellm_core_utils.core_helpers import keyword_arguments
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.common_utils import without_text_offsets
from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, decode_error_body
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.llms.databricks.streaming_utils import ModelResponseIterator
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.openai.openai import OpenAIConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CustomStreamingDecoder, ModelResponse
from litellm.utils import CustomStreamWrapper, ProviderConfigManager

from ..common_utils import OpenAILikeBase, OpenAILikeError
from .transformation import OpenAILikeChatConfig

_DECODED_JSON: Final = TypeAdapter(object)


class _ModelResponseFields(TypedDict, total=False, extra_items=object):
    pass


def openai_like_chat_messages(
    messages: list[AllMessageValues],  # mutable-ok: the provider transform takes and returns a list
    model: str,
    custom_llm_provider: str | None,
) -> list[AllMessageValues]:  # mutable-ok: the handler sends a list
    """The messages this handler sends for ``custom_llm_provider``, before it drops their text offsets."""
    provider_config: Final = (
        None
        if not messages or custom_llm_provider is None
        else ProviderConfigManager.get_provider_chat_config(model=model, provider=LlmProviders(custom_llm_provider))
    )
    if not isinstance(provider_config, OpenAIGPTConfig | OpenAIConfig):
        return messages
    transformed: Final = provider_config.transform_messages(messages=messages, model=model)
    return messages if isinstance(transformed, Coroutine) else transformed


def _fake_streamed_model_response(payload: object) -> ModelResponse:
    """Build the single response a fake-streamed provider call replays as one chunk."""
    return ModelResponse(**_ModelResponseFields(**keyword_arguments(payload, ModelResponse)))


async def make_call(
    client: AsyncHTTPHandler | None,
    api_base: str,
    headers: Mapping[str, object],
    data: str,
    model: str,
    messages: Sequence[object],
    logging_obj: LiteLLMLoggingObj,
    streaming_decoder: CustomStreamingDecoder | None = None,
    fake_stream: bool = False,
    timeout: float | httpx.Timeout | None = None,
):
    if client is None:
        client = litellm.module_level_aclient

    response: Final = await client.post(api_base, headers=headers, data=data, stream=not fake_stream, timeout=timeout)

    if streaming_decoder is not None:
        completion_stream = streaming_decoder.aiter_bytes(response.aiter_bytes(chunk_size=1024))
    elif fake_stream:
        model_response: Final = _fake_streamed_model_response(_DECODED_JSON.validate_python(response.json()))
        completion_stream = MockResponseIterator(model_response=model_response)
    else:
        completion_stream = ModelResponseIterator(
            streaming_response=aiter_sse_lines(response.aiter_text()), sync_stream=False
        )
    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response=completion_stream,  # Pass the completion stream for logging
        additional_args={"complete_input_dict": data},
    )

    return completion_stream


def make_sync_call(
    client: HTTPHandler | None,
    api_base: str,
    headers: Mapping[str, object],
    data: str,
    model: str,
    messages: Sequence[object],
    logging_obj: LiteLLMLoggingObj,
    streaming_decoder: CustomStreamingDecoder | None = None,
    fake_stream: bool = False,
    timeout: float | httpx.Timeout | None = None,
):
    if client is None:
        client = litellm.module_level_client  # Create a new client if none provided

    response: Final = client.post(api_base, headers=headers, data=data, stream=not fake_stream, timeout=timeout)

    if response.status_code != 200:
        raise OpenAILikeError(status_code=response.status_code, message=decode_error_body(response.read(), response))

    if streaming_decoder is not None:
        completion_stream = streaming_decoder.iter_bytes(response.iter_bytes(chunk_size=1024))
    elif fake_stream:
        model_response: Final = _fake_streamed_model_response(_DECODED_JSON.validate_python(response.json()))
        completion_stream = MockResponseIterator(model_response=model_response)
    else:
        completion_stream = ModelResponseIterator(
            streaming_response=iter_sse_lines(response.iter_text()), sync_stream=True
        )

    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response="first stream response received",
        additional_args={"complete_input_dict": data},
    )

    return completion_stream


class OpenAILikeChatHandler(OpenAILikeBase):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)

    async def acompletion_stream_function(
        self,
        model: str,
        messages: Sequence[object],
        custom_llm_provider: str,
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: object,
        logging_obj: LiteLLMLoggingObj,
        stream: object,
        data: dict,
        optional_params: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers={},
        client: AsyncHTTPHandler | None = None,
        streaming_decoder: CustomStreamingDecoder | None = None,
        fake_stream: bool = False,
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        data["stream"] = True
        completion_stream: Final = await make_call(
            client=client,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            streaming_decoder=streaming_decoder,
            timeout=timeout,
        )
        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

        return streamwrapper

    async def acompletion_function(
        self,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_prompt_dict: Mapping[str, object],
        model_response: ModelResponse,
        custom_llm_provider: str,
        print_verbose: Callable[..., object],
        client: AsyncHTTPHandler | None,
        encoding: object,
        api_key: str | None,
        logging_obj: LiteLLMLoggingObj,
        stream: bool,
        data: dict,
        base_model: str | None,
        optional_params: dict[str, object],
        litellm_params: object = None,
        logger_fn: object = None,
        headers={},
        timeout: float | httpx.Timeout | None = None,
        json_mode: bool = False,
    ) -> ModelResponse:
        if timeout is None:
            timeout = httpx.Timeout(timeout=600.0, connect=5.0)

        if client is None:
            client = litellm.module_level_aclient

        try:
            response: Final = await client.post(api_base, headers=headers, data=json.dumps(data), timeout=timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise OpenAILikeError(
                status_code=e.response.status_code,
                message=e.response.text,
            )
        except (litellm.Timeout, httpx.TimeoutException) as e:
            raise OpenAILikeError(status_code=408, message=str(e))
        except Exception as e:
            raise OpenAILikeError(status_code=500, message=str(e))

        return OpenAILikeChatConfig._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
            data=data,
            messages=messages,
            print_verbose=print_verbose,
            encoding=encoding,
            json_mode=json_mode,
            custom_llm_provider=custom_llm_provider,
            base_model=base_model,
        )

    def completion(
        self,
        *,
        model: str,
        messages: list[AllMessageValues],
        api_base: str,
        custom_llm_provider: str,
        custom_prompt_dict: dict,
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: str | None,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        acompletion: object = None,
        litellm_params: dict[str, object] = {},
        logger_fn: object = None,
        headers: dict[str, object] | None = None,  # mutable-ok: dict-typed callees take it
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        custom_endpoint: bool | None = None,
        streaming_decoder: CustomStreamingDecoder
        | None = None,  # if openai-compatible api needs custom stream decoder - e.g. sagemaker
        fake_stream: bool = False,
    ):
        custom_endpoint = custom_endpoint or optional_params.pop("custom_endpoint", None)
        base_model: Final[str | None] = optional_params.pop("base_model", None)
        api_base, headers = self._validate_environment(
            api_base=api_base,
            api_key=api_key,
            endpoint_type="chat_completions",
            custom_endpoint=custom_endpoint,
            headers=headers,
        )

        stream: Final[bool] = optional_params.pop("stream", None) or False
        extra_body: Final = optional_params.pop("extra_body", {})
        json_mode: Final = optional_params.pop("json_mode", None)
        optional_params.pop("max_retries", None)
        if not fake_stream:
            optional_params["stream"] = stream

        messages = openai_like_chat_messages(messages, model, custom_llm_provider)

        data: Final = {
            "model": model,
            "messages": messages and list(map(without_text_offsets, messages)),
            **optional_params,
            **extra_body,
        }

        ## LOGGING
        logging_obj.pre_call(
            input=messages,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "api_base": api_base,
                "headers": headers,
            },
        )
        if acompletion is True:
            if client is None or not isinstance(client, AsyncHTTPHandler):
                client = None
            if (
                stream is True
            ):  # if function call - fake the streaming (need complete blocks for output parsing in openai format)
                data["stream"] = stream
                return self.acompletion_stream_function(
                    model=model,
                    messages=messages,
                    data=data,
                    api_base=api_base,
                    custom_prompt_dict=custom_prompt_dict,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    encoding=encoding,
                    api_key=api_key,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    stream=stream,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=headers,
                    client=client,
                    custom_llm_provider=custom_llm_provider,
                    streaming_decoder=streaming_decoder,
                    fake_stream=fake_stream,
                    timeout=timeout,
                )
            else:
                return self.acompletion_function(
                    model=model,
                    messages=messages,
                    data=data,
                    api_base=api_base,
                    custom_prompt_dict=custom_prompt_dict,
                    custom_llm_provider=custom_llm_provider,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    encoding=encoding,
                    api_key=api_key,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    stream=stream,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=headers,
                    timeout=timeout,
                    base_model=base_model,
                    client=client,
                    json_mode=json_mode,
                )
        else:
            ## COMPLETION CALL
            if stream is True:
                completion_stream: Final = make_sync_call(
                    client=(client if client is not None and isinstance(client, HTTPHandler) else None),
                    api_base=api_base,
                    headers=headers,
                    data=json.dumps(data),
                    model=model,
                    messages=messages,
                    logging_obj=logging_obj,
                    streaming_decoder=streaming_decoder,
                    fake_stream=fake_stream,
                    timeout=timeout,
                )
                # completion_stream.__iter__()
                return CustomStreamWrapper(
                    completion_stream=completion_stream,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    logging_obj=logging_obj,
                )
            else:
                if client is None or not isinstance(client, HTTPHandler):
                    client = HTTPHandler(timeout=timeout)
                try:
                    response: Final = client.post(url=api_base, headers=headers, data=json.dumps(data), timeout=timeout)
                    response.raise_for_status()

                except httpx.HTTPStatusError as e:
                    raise OpenAILikeError(
                        status_code=e.response.status_code,
                        message=e.response.text,
                    )
                except litellm.Timeout as e:
                    raise OpenAILikeError(status_code=408, message=str(e))
                except Exception as e:
                    raise OpenAILikeError(status_code=500, message=str(e))
        return OpenAILikeChatConfig._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
            data=data,
            messages=messages,
            print_verbose=print_verbose,
            encoding=encoding,
            json_mode=json_mode,
            custom_llm_provider=custom_llm_provider,
            base_model=base_model,
        )
