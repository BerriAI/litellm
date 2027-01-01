from collections.abc import Mapping
from typing import Annotated, Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel

from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.types.utils import EmbeddingResponse


class _GoogleField(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", alias_generator=to_camel, populate_by_name=True)


_NonEmpty: TypeAlias = Annotated[str, Field(min_length=1)]


class _InlineData(_GoogleField):
    mime_type: _NonEmpty
    data: _NonEmpty


class _FileData(_GoogleField):
    file_uri: _NonEmpty
    mime_type: str | None = None


class _TextPart(_GoogleField):
    text: str

    def block(self) -> Mapping[str, object]:
        return {"type": "text", "text": self.text}


class _InlinePart(_GoogleField):
    inline_data: _InlineData

    def block(self) -> Mapping[str, object]:
        source: Final = f"data:{self.inline_data.mime_type};base64,{self.inline_data.data}"
        return {"type": "file", "file": {"file_data": source}}


class _FilePart(_GoogleField):
    file_data: _FileData

    def block(self) -> Mapping[str, object]:
        mime: Final = self.file_data.mime_type
        return {"type": "file", "file": {"file_id": self.file_data.file_uri, **({"format": mime} if mime else {})}}


class _Content(_GoogleField):
    role: str | None = None
    parts: Annotated[tuple[_TextPart | _InlinePart | _FilePart, ...], Field(min_length=1)]


class _EmbedContent(_GoogleField):
    model: str | None = None
    content: _Content
    task_type: str | None = None
    title: str | None = None
    output_dimensionality: Annotated[int, Field(strict=True, gt=0)] | None = None
    embed_content_config: Mapping[str, object] | None = None

    def options(self) -> Mapping[str, object]:
        fields: Final = self.model_dump(by_alias=True, exclude_none=True, exclude={"model", "content"})
        return {**fields, **({"content": {"role": self.content.role}} if self.content.role else {})}


class _Batch(_GoogleField):
    model: str | None = None
    requests: Annotated[tuple[_EmbedContent, ...], Field(min_length=1)]


class ContentEmbedding(BaseModel, frozen=True):
    values: tuple[float, ...]


class EmbedContentResponse(_GoogleField):
    embedding: ContentEmbedding
    usage_metadata: Mapping[str, int] | None = None


class BatchEmbedContentsResponse(_GoogleField):
    embeddings: tuple[ContentEmbedding, ...]
    usage_metadata: Mapping[str, int] | None = None


_EXAMPLE: Final[Mapping[str, object]] = {"content": {"parts": [{"text": "The sky looks blue."}]}}
EMBED_BODY: Final = inline_request_body(_EmbedContent, _EXAMPLE)
BATCH_EMBED_BODY: Final = inline_request_body(
    _Batch, {"requests": [_EXAMPLE, {"content": {"parts": [{"text": "Rain falls from clouds."}]}}]}
)


def embedding_request(
    model: str, body: object, *, batch: bool
) -> tuple[Mapping[str, object], int] | ValidationError | str:
    try:
        parsed: Final = _Batch.model_validate(body if batch else {"requests": [body]})
    except ValidationError as error:
        return error
    names: Final = (parsed.model, *(item.model for item in parsed.requests))
    if not model or any(name is not None and name not in (model, f"models/{model}") for name in names):
        return "All embedding requests must name the model in the URL."
    return {
        "model": model,
        "input": [[part.block() for part in item.content.parts] for item in parsed.requests],
        "extra_body": {"requests": [item.options() for item in parsed.requests]},
    }, len(parsed.requests)


class _Vector(BaseModel, frozen=True, from_attributes=True):
    index: int
    embedding: Annotated[tuple[float, ...], Field(min_length=1)]


class _Result(BaseModel, frozen=True, from_attributes=True):
    data: tuple[_Vector, ...]


def embedding_response(response: object, count: int, *, batch: bool) -> Mapping[str, object] | None:
    try:
        result: Final = _Result.model_validate(response)
    except ValidationError:
        return None
    ordered: Final = sorted(result.data, key=lambda item: item.index)
    if tuple(item.index for item in ordered) != tuple(range(count)):
        return None
    vectors: Final = tuple({"values": item.embedding} for item in ordered)
    usage: Final = response.usage if isinstance(response, EmbeddingResponse) else None
    return {
        **({"embeddings": vectors} if batch else {"embedding": vectors[0]}),
        **(
            {"usageMetadata": {"promptTokenCount": usage.prompt_tokens, "totalTokenCount": usage.total_tokens}}
            if usage
            else {}
        ),
    }
