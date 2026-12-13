import copy
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.constants import REDACTED_BY_LITELLM
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRResponse
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.interactions.generated import InteractionsAPIResponse
from litellm.types.llms.openai import BatchInputFormat, HttpxBinaryResponseContent
from litellm.types.rerank import RerankResponse, RerankResponseDocument, RerankResponseResult
from litellm.types.utils import (
    ImageObject,
    ImageResponse,
    LiteLLMBatch,
    LiteLLMRealtimeStreamLoggingObject,
    TranscriptionResponse,
    Usage,
)
from litellm.types.videos.main import VideoObject

_TRANSCRIPTION_METADATA_FIELDS: Final = frozenset(("task", "language", "duration"))
_EXTRA_FIELDS: Final = TypeAdapter(dict[str, object])
_BATCH_METADATA_FIELDS: Final = MappingProxyType(
    {field: True for field in LiteLLMBatch.model_fields if field not in ("metadata", "errors")}
)


def redacted_typed_result(result: object) -> object:
    match result:
        case ImageResponse():
            return _redacted_image_response(result)
        case TranscriptionResponse():
            return _redacted_transcription_response(result)
        case RerankResponse():
            return _redacted_rerank_response(result)
        case HttpxBinaryResponseContent(response=httpx.Response() as served):
            return _redacted_binary_response(
                served, result.content_type, result.usage, result.batch_input_format, result.hidden_params
            )
        case OCRResponse():
            return _redacted_ocr_response(result)
        case SearchResponse():
            return _redacted_search_response(result)
        case LiteLLMRealtimeStreamLoggingObject():
            return _redacted_realtime_session(result)
        case InteractionsAPIResponse():
            return _redacted_interaction(result)
        case LiteLLMSendMessageResponse():
            return _redacted_agent_message(result)
        case LiteLLMBatch():
            return _redacted_batch(result)
        case VideoObject():
            return copy.deepcopy(result)
        case _:
            return {"text": REDACTED_BY_LITELLM}


def _redacted_image_response(response: ImageResponse) -> ImageResponse:
    redacted: Final = ImageResponse(data=[ImageObject() for _ in response.data or ()]).model_copy(
        update={
            "created": response.created,
            "usage": copy.deepcopy(response.usage),
            "background": response.background,
            "output_format": response.output_format,
            "quality": response.quality,
            "size": response.size,
            "svg_usage": copy.deepcopy(response.svg_usage),
        }
    )
    redacted.hidden_params = copy.deepcopy(response.hidden_params)
    return redacted


def _redacted_transcription_response(response: TranscriptionResponse) -> TranscriptionResponse:
    extra_fields: Final = _EXTRA_FIELDS.validate_python(response.model_extra or {})
    metadata: Final = {
        field: value
        for field, value in extra_fields.items()
        if field in _TRANSCRIPTION_METADATA_FIELDS and value is not None
    }
    languages: Final = {"languages": response.languages} if hasattr(response, "languages") else {}
    redacted: Final = TranscriptionResponse(text=REDACTED_BY_LITELLM).model_copy(
        update={"usage": copy.deepcopy(response.usage), **languages, **metadata}
    )
    redacted.hidden_params = copy.deepcopy(response.hidden_params)
    return redacted


def _redacted_rerank_result(result: RerankResponseResult) -> RerankResponseResult:
    if "document" not in result:
        return RerankResponseResult(index=result["index"], relevance_score=result["relevance_score"])
    return RerankResponseResult(
        index=result["index"],
        relevance_score=result["relevance_score"],
        document=RerankResponseDocument(text=REDACTED_BY_LITELLM),
    )


def _redacted_rerank_response(response: RerankResponse) -> RerankResponse:
    redacted: Final = RerankResponse().model_copy(
        update={
            "id": response.id,
            "results": None
            if response.results is None
            else [_redacted_rerank_result(item) for item in response.results],
            "meta": copy.deepcopy(response.meta),
            "provider_usage": copy.deepcopy(response.provider_usage),
        }
    )
    redacted.hidden_params = copy.deepcopy(response.hidden_params)
    return redacted


def _redacted_binary_response(
    served: httpx.Response,
    content_type: str | None,
    usage: Usage | None,
    batch_input_format: BatchInputFormat,
    hidden_params: Mapping[str, object],
) -> HttpxBinaryResponseContent[httpx.Response]:
    redacted: Final = HttpxBinaryResponseContent(
        httpx.Response(
            status_code=served.status_code,
            headers={} if content_type is None else {"content-type": content_type},
        ),
        usage=copy.deepcopy(usage),
        batch_input_format=batch_input_format,
    )
    redacted.hidden_params = copy.deepcopy(dict(hidden_params))
    return redacted


def _redacted_ocr_page(page: OCRPage) -> OCRPage:
    return OCRPage(index=page.index, markdown=REDACTED_BY_LITELLM).model_copy(
        update={"dimensions": copy.deepcopy(page.dimensions)}
    )


def _redacted_ocr_response(response: OCRResponse) -> OCRResponse:
    redacted: Final = OCRResponse(pages=[_redacted_ocr_page(page) for page in response.pages], model="").model_copy(
        update={
            "model": response.model,
            "usage_info": copy.deepcopy(response.usage_info),
            "object": response.object,
        }
    )
    redacted.hidden_params = copy.deepcopy(response.hidden_params)
    return redacted


def _redacted_search_response(response: SearchResponse) -> SearchResponse:
    redacted: Final = SearchResponse(
        results=[
            SearchResult(title=REDACTED_BY_LITELLM, url=REDACTED_BY_LITELLM, snippet=REDACTED_BY_LITELLM)
            for _ in response.results
        ]
    ).model_copy(update={"object": response.object})
    redacted.hidden_params = copy.deepcopy(response.hidden_params)
    return redacted


def _redacted_realtime_session(session: LiteLLMRealtimeStreamLoggingObject) -> LiteLLMRealtimeStreamLoggingObject:
    redacted: Final = LiteLLMRealtimeStreamLoggingObject(results=[], usage=Usage()).model_copy(
        update={"usage": copy.deepcopy(session.usage), "service_tier": session.service_tier, "id": session.id}
    )
    redacted.hidden_params = copy.deepcopy(session.hidden_params)
    return redacted


def _redacted_interaction(interaction: InteractionsAPIResponse) -> InteractionsAPIResponse:
    redacted: Final = InteractionsAPIResponse().model_copy(
        update={
            "id": interaction.id,
            "object": interaction.object,
            "model": interaction.model,
            "agent": interaction.agent,
            "status": interaction.status,
            "created": interaction.created,
            "updated": interaction.updated,
            "usage": copy.deepcopy(interaction.usage),
        }
    )
    redacted.hidden_params = copy.deepcopy(interaction.hidden_params)
    return redacted


def _redacted_agent_message(message: LiteLLMSendMessageResponse) -> LiteLLMSendMessageResponse:
    redacted: Final = LiteLLMSendMessageResponse().model_copy(
        update={"id": message.id, "jsonrpc": message.jsonrpc, "usage": copy.deepcopy(message.usage)}
    )
    redacted.hidden_params = copy.deepcopy(message.hidden_params)
    return redacted


def _redacted_batch(batch: LiteLLMBatch) -> LiteLLMBatch:
    redacted: Final = LiteLLMBatch.model_validate(batch.model_dump(include=_BATCH_METADATA_FIELDS))
    redacted.hidden_params = copy.deepcopy(batch.hidden_params)
    return redacted
