import copy
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.constants import REDACTED_BY_LITELLM
from litellm.types.interactions.generated import InteractionsAPIResponse
from litellm.types.rerank import RerankResponse, RerankResponseDocument, RerankResponseResult
from litellm.types.utils import (
    ImageObject,
    ImageResponse,
    LiteLLMBatch,
    LiteLLMRealtimeStreamLoggingObject,
    StandardLoggingHiddenParams,
    TranscriptionResponse,
    Usage,
)
from litellm.types.videos.main import VideoObject

_TRANSCRIPTION_METADATA_FIELDS: Final = frozenset(("task", "language", "duration"))
_EXTRA_FIELDS: Final = TypeAdapter(dict[str, object])
_BATCH_METADATA_FIELDS: Final = MappingProxyType(
    {field: True for field in LiteLLMBatch.model_fields if field not in ("metadata", "errors")}
)
_LOGGING_HIDDEN_PARAMS: Final = (
    StandardLoggingHiddenParams.__required_keys__ | StandardLoggingHiddenParams.__optional_keys__
)


def redacted_typed_result(result: object) -> object:
    match result:
        case ImageResponse():
            return _redacted_image_response(result)
        case TranscriptionResponse():
            return _redacted_transcription_response(result)
        case RerankResponse():
            return _redacted_rerank_response(result)
        case LiteLLMRealtimeStreamLoggingObject():
            return _redacted_realtime_session(result)
        case InteractionsAPIResponse():
            return _redacted_interaction(result)
        case LiteLLMBatch():
            return _redacted_batch(result)
        case VideoObject():
            return _copied_video(result)
        case _:
            return {"text": REDACTED_BY_LITELLM}


def _logging_hidden_params(hidden_params: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    return ((key, value) for key, value in hidden_params.items() if key in _LOGGING_HIDDEN_PARAMS)


def _copied_video(video: VideoObject) -> VideoObject:
    copied: Final = video.model_copy()
    copied.hidden_params = dict(_logging_hidden_params(video.hidden_params))
    return copied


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
    redacted.hidden_params = dict(_logging_hidden_params(response.hidden_params))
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
    redacted.hidden_params = dict(_logging_hidden_params(response.hidden_params))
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
    redacted.hidden_params = dict(_logging_hidden_params(response.hidden_params))
    return redacted


def _redacted_realtime_session(session: LiteLLMRealtimeStreamLoggingObject) -> LiteLLMRealtimeStreamLoggingObject:
    redacted: Final = LiteLLMRealtimeStreamLoggingObject(results=[], usage=Usage()).model_copy(
        update={"usage": copy.deepcopy(session.usage), "service_tier": session.service_tier, "id": session.id}
    )
    redacted.hidden_params = dict(_logging_hidden_params(session.hidden_params))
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
    redacted.hidden_params = dict(_logging_hidden_params(interaction.hidden_params))
    return redacted


def _redacted_batch(batch: LiteLLMBatch) -> LiteLLMBatch:
    redacted: Final = LiteLLMBatch.model_validate(batch.model_dump(include=_BATCH_METADATA_FIELDS))
    redacted.hidden_params = dict(_logging_hidden_params(batch.hidden_params))
    return redacted
