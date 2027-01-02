"""
Docker Model Runner Rerank API Configuration.

Docker Model Runner provides rerank via:
/rerank (works with both llama.cpp and vLLM backends)

Docs: https://docs.docker.com/ai/model-runner/api-reference/
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm._uuid import uuid
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import (
    OptionalRerankParams,
    RerankBilledUnits,
    RerankRequest,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)

_RESPONSE_OBJECT: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
_RESPONSE_ITEMS: Final[TypeAdapter[list[dict[str, object]]]] = TypeAdapter(list[dict[str, object]])
_INTEGER: Final[TypeAdapter[int]] = TypeAdapter(int)
_OPTIONAL_INTEGER: Final[TypeAdapter[int | None]] = TypeAdapter(int | None)
_FLOAT: Final[TypeAdapter[float]] = TypeAdapter(float)


class DockerModelRunnerRerankError(BaseLLMException):
    pass


class DockerModelRunnerRerankConfig(BaseRerankConfig):
    def get_supported_cohere_rerank_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: signature dictated by BaseRerankConfig
        return [
            "query",
            "documents",
            "top_n",
            "rank_fields",
            "return_documents",
        ]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object] | None,
        model: str,
        drop_params: bool,
        query: str,
        documents: list[str | dict[str, object]],  # mutable-ok: signature dictated by BaseRerankConfig
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: list[str] | None = None,  # mutable-ok: signature dictated by BaseRerankConfig
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        if max_chunks_per_doc is not None:
            raise ValueError("Docker Model Runner does not support max_chunks_per_doc")

        mapped_params: Final = OptionalRerankParams(
            query=query,
            documents=documents,
            top_n=top_n,
            rank_fields=rank_fields,
            return_documents=return_documents,
        )
        return dict(mapped_params)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        resolved_api_key: Final = api_key if api_key is not None else get_secret_str("DOCKER_MODEL_RUNNER_API_KEY")
        default_headers: Final[dict[str, object]] = {  # mutable-ok: API request headers
            "Content-Type": "application/json",
            "accept": "application/json",
        }
        if resolved_api_key and resolved_api_key != "dummy-key":
            default_headers["Authorization"] = f"Bearer {resolved_api_key}"
        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]
        return {**default_headers, **headers}

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        base_url: Final = (
            (api_base or get_secret_str("DOCKER_MODEL_RUNNER_API_BASE") or "http://localhost:12434")
            .rstrip("/")
            .removesuffix("/v1")
        )
        return base_url if base_url.endswith("/rerank") else f"{base_url}/rerank"

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: dict[str, object],  # mutable-ok: signature dictated by BaseRerankConfig
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        if "query" not in optional_rerank_params:
            raise ValueError("query is required for Docker Model Runner rerank")
        if "documents" not in optional_rerank_params:
            raise ValueError("documents is required for Docker Model Runner rerank")

        rerank_request: Final = RerankRequest.model_validate({"model": model, **optional_rerank_params})
        return _RESPONSE_OBJECT.validate_python(rerank_request.model_dump(exclude_none=True))

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: Mapping[str, object] | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> RerankResponse:
        try:
            raw_response_json: Final = _RESPONSE_OBJECT.validate_python(raw_response.json())
        except Exception as e:
            raise ValueError(
                f"Error parsing response: {raw_response.text}, status_code={raw_response.status_code}"
            ) from e
        return self._transform_response(raw_response_json)

    def _transform_response(self, response: Mapping[str, object]) -> RerankResponse:
        usage_data: Final = _RESPONSE_OBJECT.validate_python(response.get("usage", {}))
        total_tokens: Final = _OPTIONAL_INTEGER.validate_python(usage_data.get("total_tokens", 0))
        _billed_units: Final = RerankBilledUnits(total_tokens=total_tokens)
        _tokens: Final = RerankTokens(input_tokens=total_tokens)
        rerank_meta: Final = RerankResponseMeta(billed_units=_billed_units, tokens=_tokens)

        raw_results: Final = response.get("results")
        if raw_results is None:
            raise ValueError(f"No results found in the response={response}")
        results: Final = _RESPONSE_ITEMS.validate_python(raw_results)

        def _build_result(result: Mapping[str, object]) -> RerankResponseResult:
            if "index" not in result or "relevance_score" not in result:
                raise ValueError(f"Missing required fields in the result={result}")

            document_data: Final = result.get("document")
            document: Final = (
                RerankResponseDocument(text=str(_RESPONSE_OBJECT.validate_python(document_data).get("text", "")))
                if document_data
                else None
            )
            rerank_result: Final = RerankResponseResult(
                index=_INTEGER.validate_python(result["index"]),
                relevance_score=_FLOAT.validate_python(result["relevance_score"]),
            )
            if document is not None:
                rerank_result["document"] = document
            return rerank_result

        rerank_results: Final = [_build_result(result) for result in results]
        response_id: Final = response.get("id")
        return RerankResponse(
            id=str(response_id) if response_id else str(uuid.uuid4()),
            results=rerank_results,
            meta=rerank_meta,
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: signature dictated by BaseRerankConfig
    ) -> BaseLLMException:
        return DockerModelRunnerRerankError(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )
