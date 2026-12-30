from collections.abc import Callable
from typing import Final, cast  # noqa: TID251  # narrows the untyped optional_params dict for its pops

import httpx

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import CustomStreamingDecoder, ModelResponse

from ...openai_like.chat.handler import OpenAILikeChatHandler
from ..common_utils import (
    WatsonXCallAuth,
    credential_str,
    get_api_params,
    watsonx_authorization_header,
    with_watsonx_credentials,
)
from .transformation import IBMWatsonXChatConfig

watsonx_chat_transformation: Final = IBMWatsonXChatConfig()


class WatsonXChatHandler(OpenAILikeChatHandler):
    def __init__(self, **kwargs: object):
        super().__init__(**kwargs)

    def completion(
        self,
        *,
        model: str,
        messages: list,
        api_base: str | None,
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
        headers: dict[str, object] | None = None,
        logger_fn: object = None,
        timeout: float | httpx.Timeout | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        custom_endpoint: bool | None = None,
        streaming_decoder: CustomStreamingDecoder | None = None,
        fake_stream: bool = False,
    ):
        call_params: Final = cast(  # cast-ok: the caller's optional_params dict is untyped, popped here as plain values
            "dict[str, object]", optional_params
        )
        credentials: Final = call_params.pop("wx_credentials", call_params.pop("watsonx_credentials", None))
        auth: Final = with_watsonx_credentials(
            credentials,
            WatsonXCallAuth(
                api_key=api_key,
                api_base=api_base,
                token=credential_str(call_params.get("token")),
                zen_api_key=credential_str(call_params.get("zen_api_key")),
            ),
        )
        call_headers: Final = headers or {}
        credential_headers: Final = (
            {"Authorization": watsonx_authorization_header(auth.token, auth.zen_api_key, auth.api_key)}
            if credentials is not None and "Authorization" not in call_headers
            else {}
        )
        api_params: Final = get_api_params(params=optional_params, model=model)

        ## UPDATE HEADERS
        headers = watsonx_chat_transformation.validate_environment(
            headers={**call_headers, **credential_headers},
            model=model,
            messages=messages,
            optional_params=optional_params,
            api_key=auth.api_key,
            litellm_params=litellm_params,
        )

        ## UPDATE PAYLOAD (optional params and special cases for models deployed in spaces)
        watsonx_auth_payload: Final = watsonx_chat_transformation.prepare_payload(
            model=model,
            api_params=api_params,
        )
        optional_params.update(watsonx_auth_payload)

        ## GET API URL
        api_base = watsonx_chat_transformation.get_complete_url(
            api_base=auth.api_base,
            api_key=auth.api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=optional_params.get("stream", False),
        )

        return super().completion(
            model=watsonx_auth_payload.get("model_id") or "",
            messages=messages,
            api_base=api_base,
            custom_llm_provider=custom_llm_provider,
            custom_prompt_dict=custom_prompt_dict,
            model_response=model_response,
            print_verbose=print_verbose,
            encoding=encoding,
            api_key=auth.api_key,
            logging_obj=logging_obj,
            optional_params=optional_params,
            acompletion=acompletion,
            litellm_params=litellm_params,
            logger_fn=logger_fn,
            headers=headers,
            timeout=timeout,
            client=client,
            custom_endpoint=True,
            streaming_decoder=streaming_decoder,
        )
