from collections.abc import Mapping, Sequence
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.types.rerank import RerankResponse, RerankResponseResult

from ..common_utils import authorization, endpoint

_DOCUMENTS: Final = TypeAdapter(Sequence[str], config=ConfigDict(hide_input_in_errors=True))


class _Hit(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)
    index: int = Field(ge=0)
    relevance_score: float = Field(ge=0, le=1)


class _Usage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)
    search_units: int = Field(ge=1)


class _Response(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)
    id: str
    results: tuple[_Hit, ...] = Field(min_length=1)
    usage: _Usage


def _text(document: str | Mapping[str, object]) -> str:
    if isinstance(document, str):
        return document
    value: Final = document.get("text")
    if len(document) != 1 or not isinstance(value, str):
        raise ValueError("TextMine accepts strings or objects with a single text field")
    return value


def _result(hit: _Hit, docs: Sequence[str], include: bool) -> RerankResponseResult:
    if include:
        return RerankResponseResult(
            index=hit.index, relevance_score=hit.relevance_score, document={"text": docs[hit.index]}
        )
    return RerankResponseResult(index=hit.index, relevance_score=hit.relevance_score)


class TextMineRerankConfig(BaseRerankConfig):
    def get_supported_cohere_rerank_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: BaseRerankConfig requires a list
        return ["query", "documents", "top_n", "return_documents"]

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        return dict(authorization(api_key, headers))

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        return endpoint(api_base, "rerank")

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object],
        model: str,
        drop_params: bool,
        query: str,
        documents: Sequence[str | Mapping[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: Sequence[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        unsupported: Final = (rank_fields, max_chunks_per_doc, max_tokens_per_doc, instruction)
        if not drop_params and any(value is not None for value in unsupported):
            raise ValueError("TextMine rerank supports query, documents, top_n, and return_documents")
        return {
            "query": query,
            "documents": [_text(doc) for doc in documents],
            **({"top_n": top_n} if top_n is not None else {}),
            **({} if return_documents is True else {"return_documents": False}),
        }

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig requires a dict
        return {"model": f"textmine/{model}", **optional_rerank_params}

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
        request: Final = request_data or {}
        docs: Final = _DOCUMENTS.validate_python(request.get("documents"))
        try:
            result: Final = _Response.model_validate_json(raw_response.content)
        except ValidationError:
            raise BaseLLMException(status_code=502, message="Invalid TextMine rerank response") from None
        indices: Final = frozenset(hit.index for hit in result.results)
        if max(indices) >= len(docs) or len(indices) != len(result.results):
            raise BaseLLMException(status_code=502, message="Invalid TextMine result indices")
        include: Final = "return_documents" not in request
        return RerankResponse(
            id=result.id,
            results=[_result(hit, docs, include) for hit in result.results],
            meta={"billed_units": {"search_units": result.usage.search_units}},
            provider_usage={"search_units": result.usage.search_units},
        )
