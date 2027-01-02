"""
Legacy /v1/embedding handler for Bedrock Cohere.
"""

import json
from collections.abc import Coroutine, Mapping
from typing import TYPE_CHECKING, Final

import httpx2 as httpx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
)
from litellm.types.llms.bedrock import CohereEmbeddingRequest
from litellm.types.utils import EmbeddingResponse

from .v1_transformation import CohereEmbeddingConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


def validate_environment(api_key: str | None, headers: dict[str, str]) -> dict[str, str]:
    # Create a lowercase key lookup to avoid duplicate headers with different cases
    # This is important when headers come from AWS signed requests (which use Title-Case)
    existing_keys_lower: Final = {k.lower(): k for k in headers}

    # Only add headers if they don't already exist (case-insensitive check)
    if "request-source" not in existing_keys_lower:
        headers["Request-Source"] = "unspecified:litellm"
    if "accept" not in existing_keys_lower:
        headers["accept"] = "application/json"
    if "content-type" not in existing_keys_lower:
        headers["content-type"] = "application/json"
    if api_key and "authorization" not in existing_keys_lower:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class CohereError(Exception):
    def __init__(self, status_code: int, message: object) -> None:
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url="https://api.cohere.ai/v1/generate")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


async def async_embedding(
    model: str,
    data: dict[str, object] | CohereEmbeddingRequest,
    input: list[str],
    model_response: litellm.utils.EmbeddingResponse,
    timeout: float | httpx.Timeout | None,
    logging_obj: LiteLLMLoggingObj,
    optional_params: Mapping[str, object],
    api_base: str,
    api_key: str | None,
    headers: dict[str, str],
    encoding: "Tokenizer | None",
    client: AsyncHTTPHandler | None = None,
) -> EmbeddingResponse:
    ## LOGGING
    logging_obj.pre_call(
        input=input,
        api_key=api_key,
        additional_args={
            "complete_input_dict": data,
            "headers": headers,
            "api_base": api_base,
        },
    )
    ## COMPLETION CALL

    if client is None:
        client = get_async_httpx_client(
            llm_provider=litellm.LlmProviders.COHERE,
            params={"timeout": timeout},
        )

    try:
        response: Final = await client.post(api_base, headers=headers, data=json.dumps(data), timeout=timeout)
    except httpx.HTTPStatusError as e:
        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=e.response.text,
        )
        raise e
    except Exception as e:
        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=str(e),
        )
        raise e

    ## PROCESS RESPONSE ##
    return CohereEmbeddingConfig().transform_response(
        response=response,
        api_key=api_key,
        logging_obj=logging_obj,
        data=data,
        model_response=model_response,
        model=model,
        encoding=encoding,
        input=input,
    )


def embedding(
    model: str,
    input: list[str],
    model_response: EmbeddingResponse,
    logging_obj: LiteLLMLoggingObj,
    optional_params: dict[str, object],
    headers: dict[str, str],
    encoding: "Tokenizer | None",
    data: dict[str, object] | CohereEmbeddingRequest | None = None,
    complete_api_base: str | None = None,
    api_key: str | None = None,
    aembedding: bool | None = None,
    timeout: float | httpx.Timeout | None = httpx.Timeout(None),
    client: HTTPHandler | AsyncHTTPHandler | None = None,
) -> EmbeddingResponse | Coroutine[object, object, EmbeddingResponse]:
    headers = validate_environment(api_key, headers=headers)
    embed_url: Final = complete_api_base or "https://api.cohere.ai/v1/embed"
    model = model

    data = data or CohereEmbeddingConfig()._transform_request(
        model=model, input=input, inference_params=optional_params
    )

    ## ROUTING
    if aembedding is True:
        return async_embedding(
            model=model,
            data=data,
            input=input,
            model_response=model_response,
            timeout=timeout,
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_base=embed_url,
            api_key=api_key,
            headers=headers,
            encoding=encoding,
            client=(client if client is not None and isinstance(client, AsyncHTTPHandler) else None),
        )

    ## LOGGING
    logging_obj.pre_call(
        input=input,
        api_key=api_key,
        additional_args={"complete_input_dict": data},
    )

    ## COMPLETION CALL
    if client is None or not isinstance(client, HTTPHandler):
        client = HTTPHandler(concurrent_limit=1)

    response: Final = client.post(embed_url, headers=headers, data=json.dumps(data), timeout=timeout)

    return CohereEmbeddingConfig().transform_response(
        response=response,
        api_key=api_key,
        logging_obj=logging_obj,
        data=data,
        model_response=model_response,
        model=model,
        encoding=encoding,
        input=input,
    )
