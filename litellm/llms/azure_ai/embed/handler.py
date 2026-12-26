from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import OpenAI

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_param
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import decoded_json
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.azure_ai.common_utils import (
    OPENAI_V1_PATH,
    is_foundry_model_inference_base,
    is_openai_v1_resource_base,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
)
from litellm.llms.openai.openai import OpenAIChatCompletion, non_ascii_api_key_error
from litellm.types.llms.azure_ai import ImageEmbeddingRequest
from litellm.types.utils import EmbeddingResponse, Usage
from litellm.utils import convert_to_model_response_object

from .cohere_transformation import AzureAICohereConfig

if TYPE_CHECKING:
    from aiohttp import ClientSession

_SUMMED_HEADERS: Final = frozenset(
    {
        "llm_provider-num_tokens",
        "llm_provider-num_chars",
        "llm_provider-prompt_token_len",
        "llm_provider-sampling_token_len",
    }
)
_LOWEST_HEADERS: Final = frozenset(
    {
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-remaining-requests",
        "llm_provider-x-ratelimit-remaining-tokens",
        "llm_provider-x-ratelimit-remaining-requests",
    }
)
_GRPC_UNIMPLEMENTED: Final = "12"


def _foundry_models_route_base(api_base: str | None) -> str | None:
    if api_base is None or not is_foundry_model_inference_base(api_base):
        return api_base
    parts: Final = urlsplit(api_base)
    path: Final = parts.path.rstrip("/")
    if path.endswith("/models"):
        return api_base
    return urlunsplit((parts.scheme, parts.netloc, f"{path}/models", parts.query, parts.fragment))


def _embedding_api_base(api_base: str | None) -> str | None:
    if api_base is None:
        return None
    base_url: Final = httpx.URL(api_base)
    if is_openai_v1_resource_base(base_url):
        return str(base_url.copy_with(path="/" + "/".join(OPENAI_V1_PATH), params={}))
    return _foundry_models_route_base(api_base)


def _image_route_base(api_base: str | None) -> str | None:
    if api_base is None:
        return None
    base_url: Final = httpx.URL(api_base)
    if is_openai_v1_resource_base(base_url):
        return str(base_url.copy_with(path="/models", params={}))
    return _foundry_models_route_base(api_base)


def _at_index(item: object, index: int) -> object:
    if isinstance(item, dict):
        return {**item, "index": index}
    return item


def _text_route_input(input: str | list[str], image_embeddings_idx: list[int]) -> str | list[str]:
    if not image_embeddings_idx or isinstance(input, str):
        return input
    return [item for idx, item in enumerate(input) if idx not in image_embeddings_idx]


def _image_route_data(image_response: EmbeddingResponse | None) -> list[object] | None:
    if image_response is None:
        return None
    if image_response.data is None:
        raise Exception("/image/embeddings route returned None Embeddings.")
    return image_response.data


def _text_route_data(text_response: EmbeddingResponse | None) -> list[object] | None:
    if text_response is None:
        return None
    if text_response.data is None:
        raise Exception("/v1/embeddings route returned None Embeddings.")
    return text_response.data


def _raise_if_image_route_unimplemented(response: httpx.Response, model: str) -> None:
    if response.headers.get("grpc-status") != _GRPC_UNIMPLEMENTED:
        return
    raise litellm.BadRequestError(
        message=f"Azure AI deployment {model!r} does not support image embeddings: {response.headers.get('grpc-message')}",
        model=model,
        llm_provider="azure_ai",
    )


def _usage_snapshot(response: EmbeddingResponse | None) -> Usage | None:
    if response is None or response.usage is None:
        return None
    return response.usage.model_copy()


def _headers_snapshot(response: EmbeddingResponse | None) -> Mapping[str, object]:
    hidden_params: Final = None if response is None else get_hidden_params(response)
    headers: Final = None if hidden_params is None else as_str_mapping(hidden_params.get("additional_headers"))
    return dict(headers or {})


def _combined_header(name: str, text_value: object, image_value: object) -> object:
    if not (isinstance(text_value, str) and text_value.isdigit()):
        return text_value
    if not (isinstance(image_value, str) and image_value.isdigit()):
        return text_value
    if name in _SUMMED_HEADERS:
        return str(int(text_value) + int(image_value))
    if name in _LOWEST_HEADERS:
        return str(min(int(text_value), int(image_value)))
    return text_value


def _combined_headers(text_headers: Mapping[str, object], image_headers: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **image_headers,
        **{name: _combined_header(name, value, image_headers.get(name)) for name, value in text_headers.items()},
    }


def _summed_usage(text_usage: Usage | None, image_usage: Usage | None) -> Usage | None:
    if text_usage is None or image_usage is None:
        return text_usage or image_usage
    return Usage(
        prompt_tokens=text_usage.prompt_tokens + image_usage.prompt_tokens,
        completion_tokens=0,
        total_tokens=text_usage.total_tokens + image_usage.total_tokens,
    )


class AzureAIEmbedding(OpenAIChatCompletion):
    def _process_response(
        self,
        image_embedding_responses: list[object] | None,
        image_usage: Usage | None,
        image_headers: Mapping[str, object],
        text_embedding_responses: list[object] | None,
        image_embeddings_idx: list[int],
        model_response: EmbeddingResponse,
        input: Sequence[object],
    ) -> EmbeddingResponse:
        if image_embedding_responses is not None and text_embedding_responses is not None:
            image_items: Final = iter(image_embedding_responses)
            text_items: Final = iter(text_embedding_responses)
            model_response.data = [
                _at_index(next(image_items) if idx in image_embeddings_idx else next(text_items), idx)
                for idx in range(len(input))
            ]
            combined: Final = AzureAICohereConfig().transform_response(response=model_response)
            combined.usage = _summed_usage(combined.usage, image_usage)
            set_hidden_param(
                combined, "additional_headers", _combined_headers(_headers_snapshot(combined), image_headers)
            )
            return combined

        single_route_data: Final = (
            image_embedding_responses if image_embedding_responses is not None else text_embedding_responses
        )
        if single_route_data is not None:
            model_response.data = single_route_data

        response: Final = AzureAICohereConfig().transform_response(response=model_response)

        return response

    async def async_image_embedding(
        self,
        model: str,
        data: ImageEmbeddingRequest,
        timeout: float,
        logging_obj: object,
        model_response: EmbeddingResponse,
        optional_params: Mapping[str, object],
        api_key: str | None,
        api_base: str | None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ) -> EmbeddingResponse:
        if api_base is None:
            raise ValueError(
                "api_base is None. Please set AZURE_AI_API_BASE or dynamically via `api_base` param, "
                "to make the request."
            )
        if client is None or not isinstance(client, AsyncHTTPHandler):
            client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.AZURE_AI,
                params={"timeout": timeout},
            )

        url: Final = join_api_base(api_base, "images/embeddings")

        try:
            response: Final = await client.post(
                url=url,
                json=data,
                headers={"Authorization": f"Bearer {api_key}"},
            )
        except UnicodeEncodeError as e:
            api_key_error: Final = non_ascii_api_key_error(e, api_key)
            if api_key_error is None:
                raise
            raise api_key_error from e

        _raise_if_image_route_unimplemented(response, model)
        embedding_response: Final = decoded_json(response)
        embedding_headers: Final = dict(response.headers)
        returned_response: Final[EmbeddingResponse] = convert_to_model_response_object(
            response_object=embedding_response,
            model_response_object=model_response,
            response_type="embedding",
            stream=False,
            _response_headers=embedding_headers,
        )
        return returned_response

    def image_embedding(
        self,
        model: str,
        data: ImageEmbeddingRequest,
        timeout: float,
        logging_obj: object,
        model_response: EmbeddingResponse,
        optional_params: Mapping[str, object],
        api_key: str | None,
        api_base: str | None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ):
        if api_base is None:
            raise ValueError(
                "api_base is None. Please set AZURE_AI_API_BASE or dynamically via `api_base` param, to make the request."
            )
        if api_key is None:
            raise ValueError(
                "api_key is None. Please set AZURE_AI_API_KEY or dynamically via `api_key` param, to make the request."
            )

        if client is None or not isinstance(client, HTTPHandler):
            client = HTTPHandler(timeout=timeout, concurrent_limit=1)

        url: Final = join_api_base(api_base, "images/embeddings")

        try:
            response: Final = client.post(
                url=url,
                json=data,
                headers={"Authorization": f"Bearer {api_key}"},
            )
        except UnicodeEncodeError as e:
            api_key_error: Final = non_ascii_api_key_error(e, api_key)
            if api_key_error is None:
                raise
            raise api_key_error from e

        _raise_if_image_route_unimplemented(response, model)
        embedding_response: Final = decoded_json(response)
        embedding_headers: Final = dict(response.headers)
        returned_response: Final[EmbeddingResponse] = convert_to_model_response_object(
            response_object=embedding_response,
            model_response_object=model_response,
            response_type="embedding",
            stream=False,
            _response_headers=embedding_headers,
        )
        return returned_response

    async def async_embedding(
        self,
        model: str,
        input: str | list[str],
        timeout: float,
        logging_obj: object,
        model_response: EmbeddingResponse,
        optional_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        client=None,
    ) -> EmbeddingResponse:
        inputs: Final = [input] if isinstance(input, str) else input
        (
            image_embeddings_request,
            v1_embeddings_request,
            image_embeddings_idx,
        ) = AzureAICohereConfig().transform_request(input=inputs, optional_params=optional_params, model=model)

        image_response: Final = (
            await self.async_image_embedding(
                model=model,
                data=image_embeddings_request,
                timeout=timeout,
                logging_obj=logging_obj,
                model_response=model_response,
                optional_params=optional_params,
                api_key=api_key,
                api_base=_image_route_base(api_base),
                client=client,
            )
            if image_embeddings_request["input"]
            else None
        )
        image_embedding_responses: Final = _image_route_data(image_response)
        image_usage: Final = _usage_snapshot(image_response)
        image_headers: Final = _headers_snapshot(image_response)

        text_response: Final[EmbeddingResponse | None] = (
            await super().embedding(
                model=model,
                input=_text_route_input(input, image_embeddings_idx),
                timeout=timeout,
                logging_obj=logging_obj,
                model_response=model_response,
                optional_params=optional_params,
                api_key=api_key,
                api_base=_embedding_api_base(api_base),
                client=client,
                aembedding=True,
            )
            if v1_embeddings_request["input"]
            else None
        )

        return self._process_response(
            image_embedding_responses=image_embedding_responses,
            image_usage=image_usage,
            image_headers=image_headers,
            text_embedding_responses=_text_route_data(text_response),
            image_embeddings_idx=image_embeddings_idx,
            model_response=model_response,
            input=inputs,
        )

    def embedding(
        self,
        model: str,
        input: str | list[str],
        timeout: float,
        logging_obj: object,
        model_response: EmbeddingResponse,
        optional_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        client=None,
        aembedding: object = None,
        max_retries: int | None = None,
        shared_session: "ClientSession | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        """
        - Separate image url from text
        -> route image url call to `/image/embeddings`
        -> route text call to `/v1/embeddings` (OpenAI route)

        assemble result in-order, and return
        """
        if aembedding is True:
            return self.async_embedding(
                model,
                input,
                timeout,
                logging_obj,
                model_response,
                optional_params,
                api_key,
                api_base,
                client,
            )

        inputs: Final = [input] if isinstance(input, str) else input
        (
            image_embeddings_request,
            v1_embeddings_request,
            image_embeddings_idx,
        ) = AzureAICohereConfig().transform_request(input=inputs, optional_params=optional_params, model=model)

        image_response: Final = (
            self.image_embedding(
                model=model,
                data=image_embeddings_request,
                timeout=timeout,
                logging_obj=logging_obj,
                model_response=model_response,
                optional_params=optional_params,
                api_key=api_key,
                api_base=_image_route_base(api_base),
                client=client,
            )
            if image_embeddings_request["input"]
            else None
        )
        image_embedding_responses: Final = _image_route_data(image_response)
        image_usage: Final = _usage_snapshot(image_response)
        image_headers: Final = _headers_snapshot(image_response)

        text_response: Final[EmbeddingResponse | None] = (
            super().embedding(
                model,
                _text_route_input(input, image_embeddings_idx),
                timeout,
                logging_obj,
                model_response,
                optional_params,
                api_key,
                _embedding_api_base(api_base),
                client=(client if client is not None and isinstance(client, OpenAI) else None),
                aembedding=aembedding,
                shared_session=shared_session,
            )
            if v1_embeddings_request["input"]
            else None
        )

        return self._process_response(
            image_embedding_responses=image_embedding_responses,
            image_usage=image_usage,
            image_headers=image_headers,
            text_embedding_responses=_text_route_data(text_response),
            image_embeddings_idx=image_embeddings_idx,
            model_response=model_response,
            input=inputs,
        )
