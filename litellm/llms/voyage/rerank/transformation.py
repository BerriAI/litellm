"""
Transformation logic for Voyage AI's /v1/rerank endpoint.

Docs - https://docs.voyageai.com/docs/reranker
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm._uuid import uuid
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import LiteLLMLoggingObj
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.base_llm.unparseable_response import reply_wording_note, unparseable_response_message
from litellm.llms.voyage.common_utils import get_default_base_url, get_voyage_api_key
from litellm.types.rerank import (
    RerankBilledUnits,
    RerankResponse,
    RerankResponseMeta,
    RerankTokens,
)
from litellm.types.utils import ModelInfo

from ..embedding.transformation import VoyageError

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_OPTIONAL_INT: Final[TypeAdapter[int | None]] = TypeAdapter(int | None, config=ConfigDict(hide_input_in_errors=True))
_STR: Final = TypeAdapter(str, config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)


class VoyageRerankConfig(BaseRerankConfig):
    """
    ``validate_environment`` stores the credential it authenticates with so ``get_complete_url``
    can select the host that issued it. ``ProviderConfigManager.get_provider_rerank_config``
    builds this config per request, so that key never reaches another one.
    """

    def __init__(self) -> None:
        super().__init__()
        self._api_key: str | None = None

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return ["query", "documents", "top_n", "return_documents"]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object],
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
        # Voyage AI uses 'top_k' instead of 'top_n'
        optional_params: Final[dict[str, object]] = {"query": query, "documents": documents}
        if top_n is not None:
            optional_params["top_k"] = top_n
        if return_documents is not None:
            optional_params["return_documents"] = return_documents
        # Return as dict - OptionalRerankParams is a TypedDict with total=False
        # so all fields are optional and we can return the dict directly
        return optional_params

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        if api_base is None:
            return f"{get_default_base_url(self._api_key)}/rerank"
        api_base = api_base.rstrip("/")
        if not api_base.endswith("/v1/rerank"):
            if api_base.endswith("/v1"):
                api_base = join_api_base(api_base, "rerank")
            else:
                api_base = join_api_base(api_base, "v1/rerank")
        return api_base

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        return {"model": model, **optional_rerank_params}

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
        if raw_response.status_code != 200:
            raise VoyageError(message=raw_response.text, status_code=raw_response.status_code)

        logging_obj.post_call(original_response=raw_response.text)

        try:
            _json_response: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise VoyageError(
                message=unparseable_response_message(raw_response, e),
                status_code=raw_response.status_code,
            ) from None

        # Voyage AI returns results in "data" key, not "results"
        payload: Final = _JSON_OBJECT.validate_python(_json_response)
        _results: Final = payload.get("data")
        if _results is None:
            raise ValueError(
                f"No results found in the response, it has no 'data' field{reply_wording_note(payload)}"
            ) from None

        # Transform to LiteLLM format
        transformed_results: Final = []
        for result in _JSON_OBJECTS.validate_python(_results):
            transformed_result: dict[str, object] = {
                "index": result["index"],
                "relevance_score": result["relevance_score"],
            }
            if "document" in result:
                if isinstance(result["document"], str):
                    transformed_result["document"] = {"text": result["document"]}
                else:
                    transformed_result["document"] = result["document"]
            transformed_results.append(transformed_result)

        usage: Final = _JSON_OBJECT.validate_python(payload.get("usage", {}))
        total_tokens: Final = _OPTIONAL_INT.validate_python(usage.get("total_tokens", 0))
        _billed_units: Final = RerankBilledUnits(total_tokens=total_tokens)
        _tokens: Final = RerankTokens(input_tokens=total_tokens, output_tokens=0)
        rerank_meta: Final = RerankResponseMeta(billed_units=_billed_units, tokens=_tokens)

        return RerankResponse(
            id=_STR.validate_python(payload.get("id") or str(uuid.uuid4())),
            results=transformed_results,
            meta=rerank_meta,
        )

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        resolved_api_key: Final = get_voyage_api_key(api_key)
        if resolved_api_key is None:
            raise ValueError("Voyage AI API key is required. Set via `api_key` parameter or `VOYAGE_API_KEY` env var.")
        self._api_key = resolved_api_key
        return {
            "Authorization": f"Bearer {resolved_api_key}",
            "content-type": "application/json",
        }

    def calculate_rerank_cost(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        billed_units: RerankBilledUnits | None = None,
        model_info: ModelInfo | None = None,
    ) -> tuple[float, float]:
        if (
            model_info is None
            or "input_cost_per_token" not in model_info
            or model_info["input_cost_per_token"] is None
            or billed_units is None
        ):
            return 0.0, 0.0
        total_tokens: Final = billed_units.get("total_tokens")
        if total_tokens is None:
            return 0.0, 0.0
        return model_info["input_cost_per_token"] * total_tokens, 0.0

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers):
        return VoyageError(message=error_message, status_code=status_code, headers=headers)
