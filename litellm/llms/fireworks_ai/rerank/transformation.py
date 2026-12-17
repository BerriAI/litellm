"""
Fireworks AI Rerank API transformation

Reference: https://docs.fireworks.ai/inference-api-reference/rerank
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm._uuid import uuid
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.base_llm.unparseable_response import reply_wording_note
from litellm.llms.fireworks_ai.common_utils import FireworksAIMixin
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.rerank import (
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)
from litellm.types.utils import ModelInfo
from litellm.utils import catalog_with_runtime_registrations


class _FireworksAIUsageFields(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    total_tokens: int | None = 0
    prompt_tokens: int | None = 0
    completion_tokens: int | None = 0


class _FireworksAIResultFields(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    index: int | float | str
    relevance_score: int | float | str


_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_STR: Final = TypeAdapter(str, config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
_PRICE: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)


def _catalog_name(model: str) -> str:
    name: Final = model.removeprefix("fireworks_ai/").removeprefix("fireworks/")
    return name if name.startswith("accounts/") else f"accounts/fireworks/models/{name}"


@dataclass(frozen=True, slots=True)
class _Prices:
    per_token: float | None = None
    per_query: float | None = None


def _prices(row: Mapping[str, object]) -> _Prices:
    return _Prices(
        per_token=_PRICE.validate_python(row.get("input_cost_per_token")),
        per_query=_PRICE.validate_python(row.get("input_cost_per_query")),
    )


def _catalog_prices(model: str) -> _Prices | None:
    """The reranker's catalog prices, read without the rows routers register for their deployments."""
    catalog: Final = catalog_with_runtime_registrations()
    entries: Final = (catalog.get(name) for name in (model, f"fireworks_ai/{_catalog_name(model)}"))
    # A row another provider registered under the same bare name is not this reranker's price.
    entry: Final = next((row for row in entries if row and row.get("litellm_provider") in (None, "fireworks_ai")), None)
    return _prices(entry) if entry is not None else None


class FireworksAIRerankConfig(FireworksAIMixin, BaseRerankConfig):
    """
    Fireworks AI Rerank API configuration
    """

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        if api_base:
            # Remove trailing slashes and ensure clean base URL
            api_base = api_base.rstrip("/")
            if not api_base.endswith("/rerank"):
                if api_base.endswith("/v1") or api_base.endswith("/inference/v1"):
                    api_base = join_api_base(api_base, "rerank")
                else:
                    api_base = join_api_base(api_base, "inference/v1/rerank")
            return api_base
        return "https://api.fireworks.ai/inference/v1/rerank"

    def calculate_rerank_cost(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        billed_units: RerankBilledUnits | None = None,
        model_info: ModelInfo | None = None,
    ) -> tuple[float, float]:
        row_prices: Final = _prices(model_info) if model_info is not None else _Prices()
        # A per-token price in a row found under a reranker's name may be another deployment's, so the catalog wins.
        prices: Final = row_prices if row_prices.per_query is not None else _catalog_prices(model) or row_prices
        billed_tokens: Final = billed_units.get("search_units") if billed_units else None
        if billed_tokens is None or billed_tokens < 0:
            return 0.0, 0.0
        if prices.per_query is not None:
            return prices.per_query * billed_tokens, 0.0
        return (prices.per_token or 0.0) * billed_tokens, 0.0

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return [
            "query",
            "documents",
            "top_n",
            "return_documents",
            "instruction",
        ]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object] | None,
        model: str,
        drop_params: bool,
        query: str,
        documents: Sequence[str | Mapping[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: list[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:
        """
        Map Cohere rerank params to Fireworks AI rerank params
        """
        params: Final[dict[str, object]] = {
            "query": query,
            "documents": documents,
        }

        if top_n is not None:
            params["top_n"] = top_n

        if return_documents is not None:
            params["return_documents"] = return_documents

        if instruction is not None and instruction.strip():
            params["task"] = instruction

        # Fireworks AI doesn't support these params
        if rank_fields is not None:
            # Silently ignore rank_fields as Fireworks AI doesn't support it
            pass

        if max_chunks_per_doc is not None:
            # Silently ignore max_chunks_per_doc as Fireworks AI doesn't support it
            pass

        if max_tokens_per_doc is not None:
            # Silently ignore max_tokens_per_doc as Fireworks AI doesn't support it
            pass

        return params

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        api_key = self._get_api_key(api_key)
        if api_key is None:
            raise ValueError(
                "FIREWORKS_API_KEY is not set. Please set 'FIREWORKS_API_KEY' or 'FIREWORKS_AI_API_KEY' in your environment"
            )

        default_headers: Final[dict[str, object]] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # If 'Authorization' is provided in headers, it overrides the default.
        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]

        # Merge other headers, overriding any default ones except Authorization
        return {**default_headers, **headers}

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """
        Transform request to Fireworks AI rerank format
        """
        if "query" not in optional_rerank_params:
            raise ValueError("query is required for Fireworks AI rerank")
        if "documents" not in optional_rerank_params:
            raise ValueError("documents is required for Fireworks AI rerank")

        model_name: Final = model.replace("fireworks_ai/", "") if model.startswith("fireworks_ai/") else model
        is_resource_path: Final = model_name.startswith(("fireworks/", "accounts/"))

        request_data: Final[dict[str, object]] = {
            "model": model_name if is_resource_path else f"fireworks/{model_name}",
            "query": optional_rerank_params["query"],
            "documents": optional_rerank_params["documents"],
        }

        if "top_n" in optional_rerank_params and optional_rerank_params["top_n"] is not None:
            request_data["top_n"] = optional_rerank_params["top_n"]

        if "return_documents" in optional_rerank_params and optional_rerank_params["return_documents"] is not None:
            request_data["return_documents"] = optional_rerank_params["return_documents"]

        if optional_rerank_params.get("task") is not None:
            request_data["task"] = optional_rerank_params["task"]

        return request_data

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: Mapping[str, object] = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> RerankResponse:
        """
        Transform Fireworks AI rerank response to LiteLLM RerankResponse format
        """
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Failed to parse response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        # Fireworks AI response format:
        # {
        #   "object": "list",
        #   "model": "accounts/fireworks/models/qwen3-reranker-8b",
        #   "data": [
        #     {
        #       "index": 0,
        #       "relevance_score": 0.95,
        #       "document": "..."
        #     }
        #   ],
        #   "usage": {
        #     "total_tokens": 100,
        #     "prompt_tokens": 50,
        #     "completion_tokens": 50
        #   }
        # }

        # Extract usage information
        response_json: Final = _JSON_OBJECT.validate_python(raw_response_json)
        usage: Final = _JSON_OBJECT.validate_python(response_json.get("usage", {}))

        # Extract results - Fireworks AI uses "data" instead of "results"
        _results: Final = response_json.get("data") or response_json.get("results")

        if _results is None:
            raise ValueError(
                f"No results found in the response, it has no 'data' or 'results' field"
                f"{reply_wording_note(response_json)}"
            ) from None

        rerank_results: Final[list[RerankResponseResult]] = []

        for result in _JSON_OBJECTS.validate_python(_results):
            # Validate required fields exist
            if not all(key in result for key in ["index", "relevance_score"]):
                raise ValueError(
                    "Missing required fields in a result, each needs 'index' and 'relevance_score'"
                ) from None

            # Get document data - Fireworks AI returns document as a string directly
            document_text = result.get("document")
            document = None
            if document_text:
                # Handle both string and object formats
                if isinstance(document_text, str):
                    document = RerankResponseDocument(text=document_text)
                elif isinstance(document_text, dict):
                    # Handle object format if it exists
                    text = document_text.get("text", "")
                    if text:
                        document = RerankResponseDocument(text=str(text))

            # Create typed result
            fields = _FireworksAIResultFields.model_validate(result)
            rerank_result = RerankResponseResult(
                index=int(fields.index),
                relevance_score=float(fields.relevance_score),
            )

            # Only add document if it exists
            if document:
                rerank_result["document"] = document

            rerank_results.append(rerank_result)

        usage_fields: Final = _FireworksAIUsageFields.model_validate(usage)
        _billed_units: Final = RerankBilledUnits(search_units=usage_fields.total_tokens)
        _tokens: Final = RerankTokens(
            input_tokens=usage_fields.prompt_tokens,
            output_tokens=usage_fields.completion_tokens,
        )
        rerank_meta: Final = RerankResponseMeta(billed_units=_billed_units, tokens=_tokens)

        response_id: Final = _STR.validate_python(response_json.get("id") or str(uuid.uuid4()))

        return RerankResponse(
            id=response_id,
            results=rerank_results,
            meta=rerank_meta,
        )
