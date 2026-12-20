import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, TypeAdapter, ValidationError

from litellm._uuid import uuid
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.types.rerank import (
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
)

from ..common_utils import INFERENCE_COMPONENT_HEADER, SagemakerError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

_NO_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
_DROP_PARAMS_HINT: Final = (
    "To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
)


class _CohereRerankInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)

    query: str
    documents: tuple[str | Mapping[str, object], ...]
    top_n: PositiveInt | None = None
    return_documents: bool | None = None


class _TeiRerankItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)

    index: NonNegativeInt
    score: float


_TEI_RERANK_ITEMS: Final = TypeAdapter(tuple[_TeiRerankItem, ...], config=ConfigDict(hide_input_in_errors=True))
_REGION: Final = TypeAdapter(str)
TEI_MAX_CLIENT_BATCH_SIZE: Final = 32


@dataclass(frozen=True, slots=True)
class TeiRerankBatch:
    offset: int
    query: str
    texts: tuple[str, ...]

    def body(self) -> bytes:
        return json.dumps({"query": self.query, "texts": self.texts}).encode("utf-8")


def _rerank_input(optional_rerank_params: Mapping[str, object]) -> _CohereRerankInput:
    try:
        return _CohereRerankInput.model_validate(optional_rerank_params)
    except ValidationError as error:
        raise SagemakerError(status_code=400, message=f"Invalid SageMaker rerank request: {error}") from error


def _document_text(document: str | Mapping[str, object]) -> str:
    if isinstance(document, str):
        return document
    text: Final = document.get("text")
    if isinstance(text, str):
        return text
    raise SagemakerError(
        status_code=400,
        message="SageMaker rerank takes each document as a string or as an object with a string `text` field",
    )


def _document_texts(rerank_input: _CohereRerankInput) -> tuple[str, ...]:
    return tuple(_document_text(document) for document in rerank_input.documents)


def _not_a_tei_reply(detail: str) -> SagemakerError:
    return SagemakerError(
        status_code=502,
        message=f"SageMaker rerank endpoint did not return a TEI rerank list of index and score: {detail}",
    )


def _ranked_result(item: _TeiRerankItem, texts: tuple[str, ...], return_documents: bool) -> RerankResponseResult:
    if not return_documents:
        return RerankResponseResult(index=item.index, relevance_score=item.score)
    return RerankResponseResult(
        index=item.index, relevance_score=item.score, document=RerankResponseDocument(text=texts[item.index])
    )


class SagemakerRerankConfig(BaseRerankConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        params: Final = optional_params or _NO_PARAMS
        custom_url: Final = api_base or params.get("sagemaker_base_url")
        if isinstance(custom_url, str) and custom_url:
            return custom_url
        region: Final = _REGION.validate_python(params.get("aws_region_name"))
        return f"https://runtime.sagemaker.{region}.{get_aws_dns_suffix(region)}/endpoints/{model}/invocations"

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        inference_component: Final = (optional_params or _NO_PARAMS).get("model_id")
        component_header: Final = (
            {INFERENCE_COMPONENT_HEADER: inference_component} if isinstance(inference_component, str) else {}
        )
        return {"Content-Type": "application/json", **headers, **component_header}

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:  # mutable-ok: BaseRerankConfig contract
        return ["query", "documents", "top_n", "return_documents"]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object] | None,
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
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        unsupported: Final = tuple(
            name
            for name, value in (
                ("rank_fields", rank_fields),
                ("max_chunks_per_doc", max_chunks_per_doc),
                ("max_tokens_per_doc", max_tokens_per_doc),
                ("instruction", instruction),
            )
            if value is not None
        )
        if unsupported and not drop_params:
            raise UnsupportedParamsError(
                status_code=400,
                message=f"sagemaker does not support parameters: {list(unsupported)}, for model={model}. "
                + _DROP_PARAMS_HINT,
                llm_provider="sagemaker",
                model=model,
            )
        return {"query": query, "documents": documents, "top_n": top_n, "return_documents": return_documents}

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        rerank_input: Final = _rerank_input(optional_rerank_params)
        return {"query": rerank_input.query, "texts": list(_document_texts(rerank_input))}

    def tei_batches(self, optional_rerank_params: Mapping[str, object]) -> tuple[TeiRerankBatch, ...]:
        rerank_input: Final = _rerank_input(optional_rerank_params)
        texts: Final = _document_texts(rerank_input)
        return tuple(
            TeiRerankBatch(
                offset=offset, query=rerank_input.query, texts=texts[offset : offset + TEI_MAX_CLIENT_BATCH_SIZE]
            )
            for offset in range(0, max(len(texts), 1), TEI_MAX_CLIENT_BATCH_SIZE)
        )

    def tei_batch_items(self, content: bytes, batch: TeiRerankBatch) -> tuple[_TeiRerankItem, ...]:
        try:
            items: Final = _TEI_RERANK_ITEMS.validate_json(content)
        except ValidationError as error:
            raise _not_a_tei_reply(str(error)) from error
        out_of_range: Final = tuple(item.index for item in items if item.index >= len(batch.texts))
        if out_of_range:
            raise _not_a_tei_reply(f"index {out_of_range[0]} is past the {len(batch.texts)} texts sent")
        return tuple(item.model_copy(update={"index": item.index + batch.offset}) for item in items)

    def ranked_response(
        self, items: Iterable[_TeiRerankItem], optional_rerank_params: Mapping[str, object]
    ) -> RerankResponse:
        rerank_input: Final = _rerank_input(optional_rerank_params)
        texts: Final = _document_texts(rerank_input)
        ranked: Final = sorted(items, key=lambda item: item.score, reverse=True)[: rerank_input.top_n]
        return RerankResponse(
            id=str(uuid.uuid4()),
            results=[_ranked_result(item, texts, bool(rerank_input.return_documents)) for item in ranked],
            meta=RerankResponseMeta(billed_units=RerankBilledUnits(search_units=1)),
        )

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: "LiteLLMLoggingObj",
        api_key: str | None = None,
        request_data: Mapping[str, object] = _NO_PARAMS,
        optional_params: Mapping[str, object] = _NO_PARAMS,
        litellm_params: Mapping[str, object] = _NO_PARAMS,
    ) -> RerankResponse:
        rerank_input: Final = _rerank_input(optional_params)
        whole_request: Final = TeiRerankBatch(offset=0, query=rerank_input.query, texts=_document_texts(rerank_input))
        return self.ranked_response(self.tei_batch_items(raw_response.content, whole_request), optional_params)

    def get_error_class(self, error_message: str, status_code: int, headers: Mapping[str, str]) -> BaseLLMException:
        return SagemakerError(
            status_code=status_code,
            message=error_message,
            headers=headers if isinstance(headers, httpx.Headers) else dict(headers),
        )
