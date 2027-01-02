"""
Google AI Studio /batchEmbedContents Embeddings Endpoint
"""

import functools
import json
from asyncio import CancelledError
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, Literal, Protocol

import httpx
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.core_helpers import keyword_arguments
from litellm.litellm_core_utils.secret_redaction import redact_string
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    MaskedHTTPStatusError,
    get_async_httpx_client,
)
from litellm.types.llms.vertex_ai import (
    VERTEX_CREDENTIALS_TYPES,
    GeminiEmbeddingInput,
    VertexAIBatchEmbeddingsRequestBody,
    VertexAIBatchEmbeddingsResponseObject,
)
from litellm.types.utils import EmbeddingResponse

from ..common_utils import VertexAIError
from ..gemini.vertex_and_google_ai_studio_gemini import VertexLLM
from .batch_embed_content_transformation import (
    audio_track_extraction_enabled,
    batch_embed_contents_chunks,
    checked_batch_embed_contents_reply,
    file_reference_name,
    flatten_media_sources,
    is_file_reference,
    process_batch_embed_contents_responses,
    process_embed_content_response,
    process_response,
    transform_openai_input_gemini_content,
    transform_openai_input_gemini_embed_content_requests,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_DECODED_JSON: Final = TypeAdapter(object)
_HTTPX_RESPONSE: Final = TypeAdapter(httpx.Response, config=ConfigDict(arbitrary_types_allowed=True))
_OPTIONAL_PARAMS: Final = TypeAdapter(Mapping[str, object])


class _GeminiFileResource(TypedDict, total=False):
    mimeType: ReadOnly[str]
    uri: ReadOnly[str]


def _vertex_error(response: httpx.Response) -> VertexAIError:
    try:
        body: Final = response.text
    except httpx.ResponseNotRead:
        return VertexAIError(status_code=response.status_code, message=response.reason_phrase, headers=response.headers)
    return VertexAIError(status_code=response.status_code, message=redact_string(body), headers=response.headers)


@contextmanager
def _raise_status_errors_as_vertex_errors() -> Generator[None, None, None]:
    try:
        yield
    except MaskedHTTPStatusError:
        raise
    except httpx.HTTPStatusError as err:
        raise _vertex_error(err.response) from err


def _embed_content_json(response: httpx.Response) -> object:
    if response.status_code != 200:
        raise _vertex_error(response)
    return _DECODED_JSON.validate_python(response.json())


def _bill_answered_chunks(logging_obj: "LiteLLMLoggingObj | None", answered_chunks: EmbeddingResponse) -> None:
    """Bill the chunks Vertex answered when a later chunk of the same input failed."""
    if logging_obj is None or answered_chunks.usage is None:
        return
    logging_obj.record_partial_usage_for_failure(
        answered_chunks.usage, logging_obj.response_cost_calculator(result=answered_chunks) or 0.0
    )


class _ChunksAnswer(Protocol):
    def __call__(self, *, response_jsons: Sequence[object]) -> EmbeddingResponse: ...


def _post_chunks(
    logging_obj: "LiteLLMLoggingObj | None", answer: _ChunksAnswer, posts: Iterable[Callable[[], object]]
) -> EmbeddingResponse:
    answered: tuple[object, ...] = ()
    for post in posts:
        try:
            answered = (*answered, post())
        except Exception:
            if answered:
                _bill_answered_chunks(logging_obj, answer(response_jsons=answered))
            raise
    return answer(response_jsons=answered)


async def _async_post_chunks(
    logging_obj: "LiteLLMLoggingObj | None", answer: _ChunksAnswer, posts: Iterable[Callable[[], Awaitable[object]]]
) -> EmbeddingResponse:
    answered: tuple[object, ...] = ()
    for post in posts:
        try:
            answered = (*answered, await post())
        except (Exception, CancelledError):
            if answered:
                _bill_answered_chunks(logging_obj, answer(response_jsons=answered))
            raise
    return answer(response_jsons=answered)


def _batch_embed_contents_url(embed_content_url: str) -> str:
    before_method, _, after_method = embed_content_url.rpartition(":embedContent")
    return f"{before_method}:batchEmbedContents{after_method}"


def _log_request(
    logging_obj: "LiteLLMLoggingObj",
    input: GeminiEmbeddingInput,
    request_data: Mapping[str, object],
    url: str,
    headers: Mapping[str, str],
) -> None:
    logging_obj.pre_call(
        input=input,
        api_key="",
        additional_args={"complete_input_dict": request_data, "api_base": url, "headers": headers},
    )


def _post_json(
    sync_handler: HTTPHandler, url: str, headers: Mapping[str, str], request_body: Mapping[str, object]
) -> object:
    with _raise_status_errors_as_vertex_errors():
        response: Final[httpx.Response] = sync_handler.post(url=url, headers=headers, data=json.dumps(request_body))
    return _embed_content_json(response)


async def _async_post_json(
    async_handler: AsyncHTTPHandler, url: str, headers: Mapping[str, str], request_body: Mapping[str, object]
) -> object:
    with _raise_status_errors_as_vertex_errors():
        response: Final[httpx.Response] = await async_handler.post(
            url=url, headers=headers, data=json.dumps(request_body)
        )
    return _embed_content_json(response)


def _post_chunk(
    sync_handler: HTTPHandler, url: str, headers: Mapping[str, str], chunk: Sequence[Mapping[str, object]]
) -> object:
    return checked_batch_embed_contents_reply(_post_json(sync_handler, url, headers, {"requests": chunk}), len(chunk))


async def _async_post_chunk(
    async_handler: AsyncHTTPHandler, url: str, headers: Mapping[str, str], chunk: Sequence[Mapping[str, object]]
) -> object:
    return checked_batch_embed_contents_reply(
        await _async_post_json(async_handler, url, headers, {"requests": chunk}), len(chunk)
    )


class GoogleBatchEmbeddings(VertexLLM):
    @staticmethod
    def _flatten_and_detect_file_refs(
        input: GeminiEmbeddingInput,
    ) -> tuple[list[str], bool]:
        """Flatten nested input lists and file content blocks into their sources and detect file references."""
        flat_elements: Final = list(flatten_media_sources(input))
        has_file_refs: Final = any(is_file_reference(e) for e in flat_elements)
        return flat_elements, has_file_refs

    def _resolve_file_references(
        self,
        input: GeminiEmbeddingInput,
        api_key: str,
        sync_handler: HTTPHandler,
    ) -> dict[str, dict[str, str]]:
        """
        Resolve Gemini file references (files/...) to get mime_type and uri.

        Args:
            input: GeminiEmbeddingInput that may contain file references
            api_key: Gemini API key
            sync_handler: HTTP client

        Returns:
            Dict mapping file name to {mime_type, uri}
        """
        input_list: Final = [input] if isinstance(input, str) else input
        resolved_files: Final[dict[str, dict[str, str]]] = {}

        for element in input_list:
            if isinstance(element, str) and is_file_reference(element):
                url = f"https://generativelanguage.googleapis.com/v1beta/{file_reference_name(element)}"
                headers = {"x-goog-api-key": api_key}
                response = sync_handler.get(url=url, headers=headers)

                if response.status_code != 200:
                    raise Exception(f"Error fetching file {element}: {response.status_code} {response.text}")

                file_data: _GeminiFileResource = response.json()
                resolved_files[element] = {
                    "mime_type": file_data.get("mimeType", ""),
                    "uri": file_data.get("uri", element),
                }

        return resolved_files

    async def _async_resolve_file_references(
        self,
        input: GeminiEmbeddingInput,
        api_key: str,
        async_handler: AsyncHTTPHandler,
    ) -> dict[str, dict[str, str]]:
        """
        Async version of _resolve_file_references.

        Args:
            input: GeminiEmbeddingInput that may contain file references
            api_key: Gemini API key
            async_handler: Async HTTP client

        Returns:
            Dict mapping file name to {mime_type, uri}
        """
        input_list: Final = [input] if isinstance(input, str) else input
        resolved_files: Final[dict[str, dict[str, str]]] = {}

        for element in input_list:
            if isinstance(element, str) and is_file_reference(element):
                url = f"https://generativelanguage.googleapis.com/v1beta/{file_reference_name(element)}"
                headers = {"x-goog-api-key": api_key}
                response = await async_handler.get(url=url, headers=headers)

                if response.status_code != 200:
                    raise Exception(f"Error fetching file {element}: {response.status_code} {response.text}")

                file_data: _GeminiFileResource = response.json()
                resolved_files[element] = {
                    "mime_type": file_data.get("mimeType", ""),
                    "uri": file_data.get("uri", element),
                }

        return resolved_files

    def batch_embeddings(
        self,
        model: str,
        input: GeminiEmbeddingInput,
        print_verbose: object,
        model_response: EmbeddingResponse,
        custom_llm_provider: Literal["gemini", "vertex_ai"],
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        api_key: str | None = None,
        api_base: str | None = None,
        encoding: object = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None,
        aembedding: bool | None = False,
        timeout: float | httpx.Timeout | None = 300,
        client: HTTPHandler | None = None,
        extra_headers: dict | None = None,
        drop_params: bool = False,
    ) -> EmbeddingResponse:
        _auth_header, vertex_project = self._ensure_access_token(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider=custom_llm_provider,
        )

        if client is None:
            _params: Final = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    _httpx_timeout: Final = httpx.Timeout(timeout)
                    _params["timeout"] = _httpx_timeout
            else:
                _params["timeout"] = httpx.Timeout(timeout=600.0, connect=5.0)

            sync_handler: HTTPHandler = HTTPHandler(**_params)
        else:
            sync_handler = client

        optional_params = optional_params or {}

        use_embed_content: Final = custom_llm_provider == "vertex_ai"
        mode: Literal["embedding", "batch_embedding"]
        if use_embed_content:
            mode = "embedding"
        else:
            mode = "batch_embedding"

        auth_header, url = self._get_token_and_url(
            model=model,
            auth_header=_auth_header,
            gemini_api_key=api_key,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
            stream=None,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
            should_use_v1beta1_features=False,
            mode=mode,
        )

        headers: Final = {
            "Content-Type": "application/json; charset=utf-8",
        }
        if auth_header is not None:
            if isinstance(auth_header, dict):
                headers.update(auth_header)
            else:
                headers["Authorization"] = f"Bearer {auth_header}"
        if extra_headers is not None:
            headers.update(extra_headers)

        if aembedding is True:
            return self.async_batch_embeddings(
                model=model,
                api_base=api_base,
                url=url,
                data=None,
                model_response=model_response,
                timeout=timeout,
                headers=headers,
                input=input,
                use_embed_content=use_embed_content,
                api_key=api_key,
                optional_params=optional_params,
                logging_obj=logging_obj,
                drop_params=drop_params,
            )

        ### TRANSFORMATION (sync path) ###
        audio_track_extraction: Final = not use_embed_content and audio_track_extraction_enabled(
            _OPTIONAL_PARAMS.validate_python(optional_params)
        )
        flat_elements, has_file_refs = self._flatten_and_detect_file_refs(input)
        if use_embed_content:
            embedded_files: Final[Mapping[str, Mapping[str, str]]] = (
                self._resolve_file_references(input=flat_elements, api_key=api_key, sync_handler=sync_handler)
                if api_key
                else {}
            )
            embed_content_requests: Final = transform_openai_input_gemini_embed_content_requests(
                input=input,
                model=model,
                optional_params=optional_params,
                resolved_files=embedded_files,
                drop_params=drop_params,
            )
            if len(embed_content_requests) == 1:
                _log_request(logging_obj, input, embed_content_requests[0], url, headers)
                return process_embed_content_response(
                    input=input,
                    model_response=model_response,
                    model=model,
                    response_json=_post_json(sync_handler, url, headers, embed_content_requests[0]),
                    resolved_files=embedded_files,
                )
            batch_url: Final = _batch_embed_contents_url(url)
            _log_request(logging_obj, input, {"requests": embed_content_requests}, batch_url, headers)
            answer: Final = functools.partial(
                process_batch_embed_contents_responses,
                input=input,
                model_response=model_response,
                model=model,
                resolved_files=embedded_files,
                audio_track_extraction=audio_track_extraction_enabled(
                    _OPTIONAL_PARAMS.validate_python(optional_params)
                ),
            )
            return _post_chunks(
                logging_obj,
                answer,
                (
                    functools.partial(_post_chunk, sync_handler, batch_url, headers, chunk)
                    for chunk in batch_embed_contents_chunks(embed_content_requests)
                ),
            )

        if has_file_refs and not api_key:
            raise ValueError(
                "An API key is required to resolve Gemini file references (files/...). "
                "Pass api_key= or set GEMINI_API_KEY."
            )
        resolved_files = {}
        if api_key and has_file_refs:
            resolved_files = self._resolve_file_references(
                input=flat_elements, api_key=api_key, sync_handler=sync_handler
            )
        request_data: Final = transform_openai_input_gemini_content(
            input=input,
            model=model,
            optional_params=optional_params,
            resolved_files=resolved_files,
            drop_params=drop_params,
        )

        ## LOGGING
        _log_request(logging_obj, input, request_data, url, headers)

        with _raise_status_errors_as_vertex_errors():
            response: Final[httpx.Response] = sync_handler.post(
                url=url,
                headers=headers,
                data=json.dumps(request_data),
            )

        if response.status_code != 200:
            raise _vertex_error(_HTTPX_RESPONSE.validate_python(response))

        _json_response: Final = response.json()
        _predictions: Final = VertexAIBatchEmbeddingsResponseObject(**_json_response)
        return process_response(
            model=model,
            model_response=model_response,
            _predictions=_predictions,
            input=input,
            resolved_files=resolved_files,
            audio_track_extraction=audio_track_extraction,
        )

    async def async_batch_embeddings(
        self,
        model: str,
        api_base: str | None,
        url: str,
        data: VertexAIBatchEmbeddingsRequestBody | Mapping[str, object] | None,
        model_response: EmbeddingResponse,
        input: GeminiEmbeddingInput,
        timeout: float | httpx.Timeout | None,
        headers: dict[str, str] = {},
        client: AsyncHTTPHandler | None = None,
        use_embed_content: bool = False,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        logging_obj: "LiteLLMLoggingObj | None" = None,
        drop_params: bool = False,
    ) -> EmbeddingResponse:
        if client is None:
            _params: Final[dict[str, httpx.Timeout]] = {}
            if timeout is not None:
                if isinstance(timeout, float) or isinstance(timeout, int):
                    _httpx_timeout: Final = httpx.Timeout(timeout)
                    _params["timeout"] = _httpx_timeout
            else:
                _params["timeout"] = httpx.Timeout(timeout=600.0, connect=5.0)

            async_handler: AsyncHTTPHandler = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.VERTEX_AI,
                params={"timeout": timeout},
            )
        else:
            async_handler = client

        ### TRANSFORMATION (async path) ###
        audio_track_extraction: Final = not use_embed_content and audio_track_extraction_enabled(
            _OPTIONAL_PARAMS.validate_python(optional_params or {})
        )
        flat_elements, has_file_refs = self._flatten_and_detect_file_refs(input)
        if use_embed_content:
            embedded_files: Final[Mapping[str, Mapping[str, str]]] = (
                await self._async_resolve_file_references(
                    input=flat_elements, api_key=api_key, async_handler=async_handler
                )
                if api_key
                else {}
            )
            embed_content_requests: Final = transform_openai_input_gemini_embed_content_requests(
                input=input,
                model=model,
                optional_params=optional_params or {},
                resolved_files=embedded_files,
                drop_params=drop_params,
            )
            if len(embed_content_requests) == 1:
                if logging_obj is not None:
                    _log_request(logging_obj, input, embed_content_requests[0], url, headers)
                return process_embed_content_response(
                    input=input,
                    model_response=model_response,
                    model=model,
                    response_json=await _async_post_json(async_handler, url, headers, embed_content_requests[0]),
                    resolved_files=embedded_files,
                )
            batch_url: Final = _batch_embed_contents_url(url)
            if logging_obj is not None:
                _log_request(logging_obj, input, {"requests": embed_content_requests}, batch_url, headers)
            answer: Final = functools.partial(
                process_batch_embed_contents_responses,
                input=input,
                model_response=model_response,
                model=model,
                resolved_files=embedded_files,
                audio_track_extraction=audio_track_extraction_enabled(
                    _OPTIONAL_PARAMS.validate_python(optional_params or {})
                ),
            )
            return await _async_post_chunks(
                logging_obj,
                answer,
                (
                    functools.partial(_async_post_chunk, async_handler, batch_url, headers, chunk)
                    for chunk in batch_embed_contents_chunks(embed_content_requests)
                ),
            )

        if has_file_refs and not api_key:
            raise ValueError(
                "An API key is required to resolve Gemini file references (files/...). "
                "Pass api_key= or set GEMINI_API_KEY."
            )
        resolved_files = {}
        if api_key and has_file_refs:
            resolved_files = await self._async_resolve_file_references(
                input=flat_elements, api_key=api_key, async_handler=async_handler
            )
        data = transform_openai_input_gemini_content(
            input=input,
            model=model,
            optional_params=optional_params or {},
            resolved_files=resolved_files,
            drop_params=drop_params,
        )

        ## LOGGING
        if logging_obj is not None:
            _log_request(logging_obj, input, data, url, headers)

        with _raise_status_errors_as_vertex_errors():
            response: Final[httpx.Response] = await async_handler.post(
                url=url,
                headers=headers,
                data=json.dumps(data),
            )

        if response.status_code != 200:
            raise _vertex_error(response)

        _predictions_json: Final = _DECODED_JSON.validate_python(response.json())
        _predictions: Final = dict(**keyword_arguments(_predictions_json, VertexAIBatchEmbeddingsResponseObject))
        return process_response(
            model=model,
            model_response=model_response,
            _predictions=_predictions,
            input=input,
            resolved_files=resolved_files,
            audio_track_extraction=audio_track_extraction,
        )
