"""
The call `OpenAILikeChatHandler.completion` made, as provider config hooks.

Providers that called that handler from their own dispatch function in `main.py` mix this in so the shared
HTTP handler sends, returns, raises, and logs what the handler did.
"""

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse
from litellm.utils import CustomStreamWrapper

from ..common_utils import OpenAILikeError, join_api_base
from .handler import make_call, make_sync_call
from .transformation import OpenAILikeChatConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


def new_sync_client(timeout: float | httpx.Timeout) -> HTTPHandler:
    return HTTPHandler(timeout=timeout)


class OpenAILikeHandlerStreamCall:
    """Streams and errors as `OpenAILikeChatHandler` produced them."""

    def streamed_chunk_model(self, model: str, optional_params: Mapping[str, object]) -> str:
        return model

    # FIXME: the handler's errors carried neither the provider's response headers nor its reply
    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OpenAILikeError(  # pyright: ignore[reportReturnType]  # the handler's own error type, which the exception mapper reads by attribute
            status_code=status_code, message=error_message
        )

    # FIXME: the handler raised every failure without an HTTP status as a 500, so a refused connection
    # reaches the caller as `InternalServerError`
    @property
    def marks_statusless_errors_as_synthesized(self) -> bool:
        return False

    @property
    def attaches_provider_reply_to_errors(self) -> bool:
        return False

    # FIXME: the handler's async calls were not timed, so they reported no `litellm_overhead_time_ms`
    @property
    def tracks_async_llm_api_timing(self) -> bool:
        return False

    # FIXME: the handler never ran the agentic loop hooks on an async call's response
    @property
    def runs_agentic_chat_completion_hooks(self) -> bool:
        return False

    # FIXME: the handler sent each sync call with a new client and each async call with the module client,
    # neither of which reads the call's `ssl_verify`
    def own_sync_client(self, timeout: float | httpx.Timeout) -> HTTPHandler | None:
        return new_sync_client(timeout)

    def own_async_client(self) -> AsyncHTTPHandler | None:
        return litellm.module_level_aclient

    # FIXME: the handler let `extra_body` decide a sync stream's `stream` field and overrode it on an async stream
    def add_stream_param_to_request_body(
        self,
        data: dict[str, object],  # mutable-ok: the http handler sends this dict as the request body
        fake_stream: bool,
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this dict as the request body
        if fake_stream is True:
            return {name: value for name, value in data.items() if name != "stream"}
        return data

    # FIXME: the handler's streams carried no response headers and raised httpx errors unwrapped
    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: "LiteLLMLoggingObj",
        api_base: str,
        headers: dict[str, object],  # mutable-ok: the base hook's signature
        data: dict[str, object],  # mutable-ok: the base hook's signature
        messages: list[AllMessageValues],  # mutable-ok: the base hook's signature
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        chunk_model: Final = self.streamed_chunk_model(model=model, optional_params=data)
        return CustomStreamWrapper(
            completion_stream=make_sync_call(
                client=client if isinstance(client, HTTPHandler) else None,
                api_base=api_base,
                headers=headers,
                data=json.dumps(data),
                model=chunk_model,
                messages=messages,
                logging_obj=logging_obj,
                timeout=timeout,
            ),
            model=chunk_model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: "LiteLLMLoggingObj",
        api_base: str,
        headers: dict[str, object],  # mutable-ok: the base hook's signature
        data: dict[str, object],  # mutable-ok: the base hook's signature
        messages: list[AllMessageValues],  # mutable-ok: the base hook's signature
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        chunk_model: Final = self.streamed_chunk_model(model=model, optional_params=data)
        data["stream"] = True  # rebind-ok: the handler set the flag on the body the caller built
        return CustomStreamWrapper(
            completion_stream=await make_call(
                client=client,
                api_base=api_base,
                headers=headers,
                data=json.dumps(data),
                model=chunk_model,
                messages=messages,
                logging_obj=logging_obj,
                timeout=timeout,
            ),
            model=chunk_model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )


class OpenAILikeHandlerCall(OpenAILikeHandlerStreamCall):
    """The whole handler call, for providers whose dispatch function passed it a key and a base and nothing else."""

    _handler_provider: str

    # FIXME: the dispatch functions passed the handler no headers, so call headers and `litellm.headers` are dropped
    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: the base hook's signature
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: dict[str, object],  # mutable-ok: the base hook's signature
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: the http handler signs and sends these headers
        if api_key is None:
            raise OpenAILikeError(
                status_code=400,
                message="Missing API Key - A call is being made to LLM Provider but no key is set either in the environment variables ({LLM_PROVIDER}_API_KEY) or via params",
            )
        if api_base is None:
            raise OpenAILikeError(
                status_code=400,
                message="Missing API Base - A call is being made to LLM Provider but no api base is set either in the environment variables ({LLM_PROVIDER}_API_KEY) or via params",
            )
        return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: the handler popped `custom_endpoint` off the call's params
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        if optional_params.pop("custom_endpoint", None):
            return api_base  # pyright: ignore[reportReturnType]  # `validate_environment` raised on a missing base
        return join_api_base(api_base, "chat/completions")  # pyright: ignore[reportArgumentType]  # same

    def transform_request(
        self,
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: dict[str, object],  # mutable-ok: the handler popped these keys off the call's params
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this dict as the request body
        optional_params.pop("base_model", None)
        optional_params.pop("max_retries", None)
        stream: Final = optional_params.pop("stream", None) or False
        optional_params["stream"] = stream  # rebind-ok: the handler set it on the call's params
        return {
            "model": model,
            "messages": (
                self.transform_messages(messages=list(messages), model=model)
                if isinstance(self, OpenAIGPTConfig)
                else messages
            ),
            **optional_params,
        }

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        return OpenAILikeChatConfig._transform_response(  # pyright: ignore[reportPrivateUsage]  # the response parser the handler used
            model=model,
            response=raw_response,
            model_response=model_response,
            stream=bool(optional_params.get("stream")),
            logging_obj=logging_obj,
            optional_params=dict(optional_params),
            api_key=api_key,
            data=dict(request_data),
            messages=list(messages),
            print_verbose=None,
            encoding=encoding,
            json_mode=json_mode,
            custom_llm_provider=self._handler_provider,
            base_model=None,
        )
