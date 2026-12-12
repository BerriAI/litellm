from __future__ import annotations

import asyncio
import socket
import ssl
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import loads_json_object
from litellm.litellm_core_utils.url_utils import BlockedDestinationError, SSRFError, join_api_base, validate_url
from litellm.llms.base_llm.vector_store.transformation import (
    BaseQueryEmbeddingVectorStoreConfig,
    VectorStoreEmbeddingExecutor,
)
from litellm.llms.custom_httpx.http_handler import get_ssl_configuration
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.vector_stores import (
    BaseVectorStoreAuthCredentials,
    VectorStoreConnectionDestinationPolicy,
    VectorStoreConnectionFailure,
    VectorStoreConnectionResult,
    VectorStoreConnectionSkipped,
    VectorStoreConnectionSuccess,
    VectorStoreCreateOptionalRequestParams,
    VectorStoreCreateResponse,
    VectorStoreIndexEndpoints,
    VectorStoreResultContent,
    VectorStoreSearchOptionalRequestParams,
    VectorStoreSearchResponse,
    VectorStoreSearchResult,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_DECODED_JSON: Final = TypeAdapter(object)

MILVUS_OPTIONAL_PARAMS: Final = {
    "annsField",
    "limit",
    "filter",
    "offset",
    "groupingField",
    "outputFields",
    "searchParams",
    "consistencyLevel",
}


_CONNECTION_TEST_TIMEOUT_SECONDS: Final = 10.0
_DESCRIBE_COLLECTION_PATH: Final = "v2/vectordb/collections/describe"
_MAX_RESPONSE_BYTES: Final = 64 * 1024
_MAX_ECHOED_MESSAGE_CHARS: Final = 300


def _pinned_request(validated: tuple[str, str], auth_headers: Mapping[str, str]) -> tuple[str, Mapping[str, str]]:
    return validated[0], {**auth_headers, "Host": validated[1]}


def _exception_chain(exc: BaseException | None, seen: frozenset[int] = frozenset()) -> tuple[BaseException, ...]:
    if exc is None or id(exc) in seen:
        return ()
    return (exc, *_exception_chain(exc.__cause__ or exc.__context__, seen | {id(exc)}))


def _describe_connection_error(exc: BaseException, hostname: str, target: str) -> str:
    chain: Final = _exception_chain(exc)
    if any(isinstance(cause, socket.gaierror) for cause in chain):
        return f"Could not resolve {hostname} from the proxy. Check the API base."
    tls_error: Final = next((cause for cause in chain if isinstance(cause, ssl.SSLError)), None)
    if isinstance(tls_error, ssl.SSLCertVerificationError):
        return f"TLS handshake with {hostname} failed: {tls_error.verify_message}."
    if tls_error is not None:
        return f"TLS handshake with {hostname} failed: {tls_error}."
    if any(isinstance(cause, ConnectionRefusedError) for cause in chain):
        return f"Nothing is accepting connections at {target}. Check the API base and port, and that Milvus is running."
    return f"Could not connect to {target}: {exc}"


def _describe_redirect(location: str, describe_url: str) -> str:
    destination: Final = urlparse(urljoin(describe_url, location))
    probe_suffix: Final = f"/{_DESCRIBE_COLLECTION_PATH}"
    if destination.path.endswith(probe_suffix):
        api_base: Final = destination._replace(
            path=destination.path.removesuffix(probe_suffix), query="", fragment=""
        ).geturl()
        return f"The API base redirects to {api_base}. Use that as the API base instead."
    return (
        f"The API base redirects to {destination.geturl()}, which doesn't look like a Milvus REST API. "
        "Check the API base."
    )


async def _read_capped(chunks: AsyncIterator[bytes], limit: int) -> bytes:
    async for chunk in chunks:
        if len(chunk) >= limit:
            return chunk[:limit]
        return chunk + await _read_capped(chunks, limit - len(chunk))
    return b""


def _shortened(text: str) -> str:
    return text if len(text) <= _MAX_ECHOED_MESSAGE_CHARS else f"{text[:_MAX_ECHOED_MESSAGE_CHARS]}…"


def _describe_milvus_response(
    response: httpx.Response, content: bytes, target: str, describe_url: str
) -> VectorStoreConnectionResult:
    if response.is_redirect:
        return VectorStoreConnectionFailure(message=_describe_redirect(response.headers["location"], describe_url))
    if response.status_code in (401, 403):
        return VectorStoreConnectionFailure(message="Milvus rejected the API key.")
    body: Final = loads_json_object(content)
    code: Final = body.get("code") if body is not None else None
    if body is None or code is None:
        return VectorStoreConnectionFailure(
            message=(
                f"{target} responded with HTTP {response.status_code}, but it doesn't look like a Milvus REST API. "
                "Check the API base."
            )
        )
    if code != 0:
        return VectorStoreConnectionFailure(
            message=f"Milvus rejected the request: {_shortened(str(body.get('message') or f'error code {code}'))}"
        )
    return VectorStoreConnectionSuccess()


class MilvusVectorStoreConfig(BaseQueryEmbeddingVectorStoreConfig):
    """
    Configuration for Milvus Vector Store

    This implementation uses the Azure AI Search API for vector store operations.
    Supports vector search with embeddings generated via litellm.embeddings.
    """

    def __init__(self):
        super().__init__()

    def validate_environment(
        self, headers: dict[str, object], litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, object]:
        api_key: str | None = None
        if litellm_params is not None:
            api_key = litellm_params.api_key or get_secret_str("MILVUS_API_KEY")

        if not api_key:
            raise ValueError(
                "MILVUS_API_KEY is not set. Either set it in the litellm_params or set the MILVUS_API_KEY environment variable."
            )

        headers.update({"Authorization": f"Bearer {api_key}"})

        return headers

    def get_auth_credentials(self, litellm_params: Mapping[str, object]) -> BaseVectorStoreAuthCredentials:
        api_key: Final = litellm_params.get("api_key")
        if not api_key:
            raise ValueError(
                "MILVUS_API_KEY is not set. Either set it in the litellm_params or set the MILVUS_API_KEY environment variable."
            )
        return {
            "headers": {
                "Authorization": f"Bearer {api_key}",
            },
        }

    def get_vector_store_endpoints_by_type(self) -> VectorStoreIndexEndpoints:
        return {
            "read": [
                ("POST", "/v2/vectordb/entities/search"),
                ("POST", "/v2/vectordb/entities/get"),
                ("POST", "/v2/vectordb/entities/query"),
            ],
            "write": [
                ("POST", "/v2/vectordb/entities/upsert"),
                ("POST", "/v2/vectordb/entities/insert"),
            ],
        }

    async def test_connection(
        self,
        vector_store_id: str,
        litellm_params: Mapping[str, object],
        destination_policy: VectorStoreConnectionDestinationPolicy,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = _CONNECTION_TEST_TIMEOUT_SECONDS,
    ) -> VectorStoreConnectionResult:
        try:
            typed_params: Final = GenericLiteLLMParams(**litellm_params)
            describe_url: Final = join_api_base(
                self.get_complete_url(typed_params.api_base, litellm_params),
                _DESCRIBE_COLLECTION_PATH,
            )
            auth_headers: Final = {
                name: str(value)
                for name, value in self.validate_environment({"Content-Type": "application/json"}, typed_params).items()
            }
        except ValueError as exc:
            return VectorStoreConnectionFailure(message=str(exc))

        parsed_url: Final = urlparse(describe_url)
        hostname: Final = parsed_url.hostname
        if parsed_url.scheme not in ("http", "https") or not hostname:
            return VectorStoreConnectionFailure(message="Milvus API base must be an http:// or https:// URL.")
        target: Final = f"{hostname}:{parsed_url.port or (443 if parsed_url.scheme == 'https' else 80)}"

        try:
            request_url, request_headers = (
                (describe_url, auth_headers)
                if destination_policy == "any"
                else _pinned_request(await asyncio.to_thread(validate_url, describe_url), auth_headers)
            )
        except BlockedDestinationError as exc:
            return VectorStoreConnectionSkipped(
                message=(
                    f"Saved, but the connection was not tested. {exc.hostname} is a private address, and only "
                    "proxy admins can test private addresses. Ask your proxy admin to add "
                    f"{exc.hostname} to user_url_allowed_hosts."
                )
            )
        except SSRFError as exc:
            return VectorStoreConnectionFailure(message=_describe_connection_error(exc, hostname, target))

        db_name: Final = litellm_params.get("milvus_db_name")

        async def describe_collection() -> VectorStoreConnectionResult:
            async with (
                httpx.AsyncClient(
                    timeout=timeout_seconds,
                    follow_redirects=False,
                    verify=get_ssl_configuration(),
                    transport=transport,
                ) as client,
                client.stream(
                    "POST",
                    request_url,
                    headers=request_headers,
                    json={"collectionName": vector_store_id, **({"dbName": db_name} if db_name else {})},
                ) as response,
            ):
                content: Final = await _read_capped(response.aiter_bytes(chunk_size=4096), _MAX_RESPONSE_BYTES)
                return _describe_milvus_response(response, content, target, describe_url)

        try:
            return await asyncio.wait_for(describe_collection(), timeout=timeout_seconds)
        except (httpx.TimeoutException, asyncio.TimeoutError):
            return VectorStoreConnectionFailure(
                message=(
                    f"No response from {target} within {timeout_seconds:g} seconds. Check the "
                    "address, and any firewall between the proxy and Milvus."
                )
            )
        except httpx.HTTPError as exc:
            return VectorStoreConnectionFailure(message=_describe_connection_error(exc, hostname, target))

    def map_openai_params(
        self, non_default_params: Mapping[str, object], optional_params: dict[str, object], drop_params: bool
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param in MILVUS_OPTIONAL_PARAMS:
                optional_params[param] = value
        return optional_params

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Get the base endpoint for Milvus API

        Expected format: https://{milvus_api_base}.milvus.io
        """
        api_base = api_base or get_secret_str("MILVUS_API_BASE")

        if not api_base:
            raise ValueError(
                "Milvus API base URL is required. Set MILVUS_API_BASE environment variable or pass api_base in litellm_params."
            )

        if api_base:
            return api_base.rstrip("/")

        return api_base

    def transform_search_vector_store_request(
        self,
        vector_store_id: str,
        query: str | Sequence[str],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
        extra_body: Mapping[str, object] | None = None,
        embedding_executor: VectorStoreEmbeddingExecutor | None = None,
    ) -> tuple[str, dict[str, object]]:
        query_text: Final = self.query_text(query)
        query_vector: Final = self.embed_query(query_text, litellm_params, embedding_executor)
        return self._search_request(
            vector_store_id,
            query_text,
            query_vector,
            vector_store_search_optional_params,
            api_base,
            litellm_logging_obj,
            litellm_params,
        )

    async def atransform_search_vector_store_request(
        self,
        vector_store_id: str,
        query: str | Sequence[str],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
        extra_body: Mapping[str, object] | None = None,
        embedding_executor: VectorStoreEmbeddingExecutor | None = None,
    ) -> tuple[str, dict[str, object]]:
        query_text: Final = self.query_text(query)
        query_vector: Final = await self.aembed_query(query_text, litellm_params, embedding_executor)
        return self._search_request(
            vector_store_id,
            query_text,
            query_vector,
            vector_store_search_optional_params,
            api_base,
            litellm_logging_obj,
            litellm_params,
        )

    @staticmethod
    def _search_request(
        vector_store_id: str,
        query_text: str,
        query_vector: Sequence[float],
        vector_store_search_optional_params: VectorStoreSearchOptionalRequestParams,
        api_base: str,
        litellm_logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        scope: Final = {
            key: value
            for key, value in (
                ("dbName", litellm_params.get("milvus_db_name")),
                ("partitionNames", litellm_params.get("milvus_partition_names")),
            )
            if value
        }
        litellm_logging_obj.model_call_details["input"] = query_text
        litellm_logging_obj.model_call_details["embedding_model"] = litellm_params.get("litellm_embedding_model")
        return join_api_base(api_base, "v2/vectordb/entities/search"), {
            "collectionName": vector_store_id,
            "data": [query_vector],
            "annsField": "book_intro_vector",
            **vector_store_search_optional_params,
            **scope,
        }

    def transform_search_vector_store_response(
        self, response: httpx.Response, litellm_logging_obj: LiteLLMLoggingObj
    ) -> VectorStoreSearchResponse:
        """
        Transform Azure AI Search API response to standard vector store search response

        Handles the format from Azure AI Search which returns:
        {
            "value": [
                {
                    "id": "...",
                    "content": "...",
                    "distance": 0.95,
                }
            ]
        }
        """
        try:
            response_json: Final = response.json()

            # Extract results from Azure AI Search API response
            results: Final = response_json.get("data", [])

            # Try to get text_field from optional_params first, then litellm_params
            optional_params: Final = decoded_json_object(
                _DECODED_JSON.validate_python(litellm_logging_obj.model_call_details.get("optional_params", {}))
            )
            text_field = optional_params.get("milvus_text_field", "")

            # Fallback to litellm_params if not in optional_params

            if not text_field:
                text_field = decoded_json_object(
                    _DECODED_JSON.validate_python(litellm_logging_obj.model_call_details.get("litellm_params", {}))
                ).get("milvus_text_field", "")

            # Transform results to standard format
            search_results: Final[list[VectorStoreSearchResult]] = []
            for result in results:
                # Extract text content
                text_content = result.get(text_field, "")

                content = [
                    VectorStoreResultContent(
                        text=text_content,
                        type="text",
                    )
                ]

                # Get the search score (distance from the query vector)
                score = result.get("distance", 0.0)

                # Build attributes with all available metadata
                # Exclude system fields and already-processed fields
                attributes = {
                    key: value
                    for key, value in decoded_json_object(_DECODED_JSON.validate_python(result)).items()
                    if key not in ["id", "content", "distance", text_field]
                }

                result_obj = VectorStoreSearchResult(
                    score=score,
                    content=content,
                    file_id=None,
                    filename=None,
                    attributes=attributes,
                )
                search_results.append(result_obj)

            return VectorStoreSearchResponse(
                object="vector_store.search_results.page",
                search_query=litellm_logging_obj.model_call_details.get("input", ""),
                data=search_results,
            )

        except Exception as e:
            raise self.get_error_class(
                error_message=str(e),
                status_code=response.status_code,
                headers=response.headers,
            )

    def transform_create_vector_store_request(
        self,
        vector_store_create_optional_params: VectorStoreCreateOptionalRequestParams,
        api_base: str,
    ) -> tuple[str, dict[str, object]]:
        raise NotImplementedError

    def transform_create_vector_store_response(self, response: httpx.Response) -> VectorStoreCreateResponse:
        raise NotImplementedError
