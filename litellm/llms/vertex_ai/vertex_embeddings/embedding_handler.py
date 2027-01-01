from collections.abc import Coroutine
from typing import Final, Literal

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.vertex_ai.vertex_ai_non_gemini import VertexAIError
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.vertex_ai import *
from litellm.types.utils import EmbeddingResponse

from .types import *

_JSON_VALUE: Final = TypeAdapter(object)
_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))


class VertexEmbedding(VertexBase):
    def __init__(self) -> None:
        super().__init__()

    def embedding(
        self,
        model: str,
        input: list | str,
        print_verbose: object,
        model_response: EmbeddingResponse,
        optional_params: dict,
        logging_obj: LiteLLMLoggingObject,
        custom_llm_provider: Literal[
            "vertex_ai", "vertex_ai_beta", "gemini"
        ],  # if it's vertex_ai or gemini (google ai studio)
        timeout: float | httpx.Timeout | None,
        api_key: str | None = None,
        encoding: object = None,
        aembedding: bool | None = False,
        api_base: str | None = None,
        client: AsyncHTTPHandler | HTTPHandler | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None,
        gemini_api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        litellm_params: dict[str, object] | None = None,
    ) -> EmbeddingResponse | Coroutine[object, object, EmbeddingResponse]:
        if aembedding is True:
            return self.async_embedding(
                model=model,
                input=input,
                logging_obj=logging_obj,
                model_response=model_response,
                optional_params=optional_params,
                encoding=encoding,
                custom_llm_provider=custom_llm_provider,
                timeout=timeout,
                api_base=api_base,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
                vertex_credentials=vertex_credentials,
                gemini_api_key=gemini_api_key,
                extra_headers=extra_headers,
                litellm_params=litellm_params,
            )

        _auth_header, vertex_project = self._ensure_access_token(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider=custom_llm_provider,
        )
        use_psc_endpoint_format: Final = optional_params.get("use_psc_endpoint_format", False)

        auth_header, api_base = self._get_token_and_url(
            model=model,
            gemini_api_key=gemini_api_key,
            auth_header=_auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=False,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            mode="embedding",
            use_psc_endpoint_format=use_psc_endpoint_format,
        )
        headers: Final = self.set_headers(auth_header=auth_header, extra_headers=extra_headers)
        vertex_request: Final[VertexEmbeddingRequest] = (
            litellm.vertexAITextEmbeddingConfig.transform_openai_request_to_vertex_embedding_request(
                input=input,
                optional_params=optional_params,
                model=model,
                litellm_params=litellm_params,
            )
        )

        _client_params: Final = {}
        if timeout:
            _client_params["timeout"] = timeout
        if client is None or not isinstance(client, HTTPHandler):
            client = get_httpx_client(params=_client_params)
        else:
            client = client
        ## LOGGING
        logging_obj.pre_call(
            input=vertex_request,
            api_key="",
            additional_args={
                "complete_input_dict": vertex_request,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = client.post(url=api_base, headers=headers, json=vertex_request)
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise VertexAIError(status_code=error_code, message=err.response.text)
        except httpx.TimeoutException:
            raise VertexAIError(status_code=408, message="Timeout error occurred.")

        _json_response: Final = _JSON_VALUE.validate_python(response.json())
        ## LOGGING POST-CALL
        logging_obj.post_call(input=input, api_key=None, original_response=_json_response)

        model_response = litellm.vertexAITextEmbeddingConfig.transform_vertex_response_to_openai(
            response=_JSON_DICT.validate_python(_json_response), model=model, model_response=model_response
        )

        return model_response

    async def async_embedding(
        self,
        model: str,
        input: list | str,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObject,
        optional_params: dict,
        custom_llm_provider: Literal[
            "vertex_ai", "vertex_ai_beta", "gemini"
        ],  # if it's vertex_ai or gemini (google ai studio)
        timeout: float | httpx.Timeout | None,
        api_base: str | None = None,
        client: AsyncHTTPHandler | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None,
        gemini_api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        encoding: object = None,
        litellm_params: dict[str, object] | None = None,
    ) -> EmbeddingResponse:
        """
        Async embedding implementation
        """
        _auth_header, vertex_project = await self._ensure_access_token_async(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider=custom_llm_provider,
        )
        # Extract use_psc_endpoint_format from optional_params
        use_psc_endpoint_format: Final = optional_params.get("use_psc_endpoint_format", False)

        auth_header, api_base = self._get_token_and_url(
            model=model,
            gemini_api_key=gemini_api_key,
            auth_header=_auth_header,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=False,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            mode="embedding",
            use_psc_endpoint_format=use_psc_endpoint_format,
        )
        headers: Final = self.set_headers(auth_header=auth_header, extra_headers=extra_headers)
        vertex_request: Final[VertexEmbeddingRequest] = (
            litellm.vertexAITextEmbeddingConfig.transform_openai_request_to_vertex_embedding_request(
                input=input,
                optional_params=optional_params,
                model=model,
                litellm_params=litellm_params,
            )
        )

        _async_client_params: Final = {}
        if timeout:
            _async_client_params["timeout"] = timeout
        if client is None or not isinstance(client, AsyncHTTPHandler):
            client = get_async_httpx_client(params=_async_client_params, llm_provider=litellm.LlmProviders.VERTEX_AI)
        else:
            client = client
        ## LOGGING
        logging_obj.pre_call(
            input=vertex_request,
            api_key="",
            additional_args={
                "complete_input_dict": vertex_request,
                "api_base": api_base,
                "headers": headers,
            },
        )

        try:
            response: Final = await client.post(api_base, headers=headers, json=vertex_request)
            response.raise_for_status()
        except httpx.HTTPStatusError as err:
            error_code: Final = err.response.status_code
            raise VertexAIError(status_code=error_code, message=err.response.text)
        except httpx.TimeoutException:
            raise VertexAIError(status_code=408, message="Timeout error occurred.")

        _json_response: Final = _JSON_VALUE.validate_python(response.json())
        ## LOGGING POST-CALL
        logging_obj.post_call(input=input, api_key=None, original_response=_json_response)

        model_response = litellm.vertexAITextEmbeddingConfig.transform_vertex_response_to_openai(
            response=_JSON_DICT.validate_python(_json_response), model=model, model_response=model_response
        )

        return model_response
