"""
Transformation logic from OpenAI /v1/embeddings format to Google AI Studio /batchEmbedContents format.

Why separate file? Make it easy to see how transformation works
"""

import itertools
import re
from collections.abc import Iterator, Mapping, Sequence, Set
from decimal import Decimal
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias, TypeVar, cast

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from pydantic_core import PydanticCustomError
from typing_extensions import Self

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import iter_items, json_contains, require_get, subscript
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.llms.base_llm.embedding.transformation import (
    extra_body_fields,
    over_extra_body_items,
    split_request_extra_body,
)
from litellm.llms.vertex_ai.common_utils import GEMINI_FILES_API_URI_PREFIX, gemini_video_metadata_from_openai
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.vertex_ai import (
    BlobType,
    ContentType,
    EmbedContentRequest,
    FileDataType,
    GeminiEmbeddingElement,
    GeminiEmbeddingInput,
    PartType,
    PromptTokensDetails,
    UsageMetadata,
    VertexAIBatchEmbeddingsRequestBody,
    VideoMetadataType,
)
from litellm.types.utils import (
    Embedding,
    EmbeddingResponse,
    PromptTokensDetailsWrapper,
    Usage,
)
from litellm.utils import token_counter

SUPPORTED_EMBEDDING_MIME_TYPES: Final = {
    "image/png",
    "image/jpeg",
    "audio/mpeg",
    "audio/wav",
    "video/mp4",
    "video/quicktime",
    "application/pdf",
}
VERTEX_AI_EMBEDDING_MIME_TYPES: Final = SUPPORTED_EMBEDDING_MIME_TYPES | {
    "image/webp",
    "image/bmp",
    "image/heic",
    "image/heif",
    "image/avif",
}
_EmbeddingProvider: TypeAlias = Literal["gemini", "vertex_ai"]
_WIDEST_ALLOWLIST_PROVIDER: Final[_EmbeddingProvider] = "vertex_ai"


def _supported_mime_types(custom_llm_provider: _EmbeddingProvider) -> Set[str]:
    return VERTEX_AI_EMBEDDING_MIME_TYPES if custom_llm_provider == "vertex_ai" else SUPPORTED_EMBEDDING_MIME_TYPES


_GEMINI_API_V1BETA: Final = GEMINI_FILES_API_URI_PREFIX.removesuffix("files/")

# Vertex answers 400 "The number of requests must be between 1 and 250" above this.
BATCH_EMBED_CONTENTS_MAX_REQUESTS: Final = 250
_Item = TypeVar("_Item")


def is_file_reference(s: str) -> bool:
    """A `files/...` name or the Files API URI that `/v1/files` returns as the file id."""
    return isinstance(s, str) and (s.startswith("files/") or s.startswith(GEMINI_FILES_API_URI_PREFIX))


def file_reference_name(reference: str) -> str:
    return reference.removeprefix(_GEMINI_API_V1BETA)


_is_file_reference = is_file_reference


def _is_gcs_url(s: str) -> bool:
    """Check if string is a GCS URL (gs://...)."""
    return isinstance(s, str) and s.startswith("gs://")


def _infer_mime_type_from_gcs_url(gcs_url: str, custom_llm_provider: _EmbeddingProvider = "gemini") -> str:
    """
    Infer MIME type from GCS URL file extension.

    Args:
        gcs_url: GCS URL like gs://bucket/path/to/file.png
        custom_llm_provider: The Google platform the request goes to, which decides the supported types

    Returns:
        str: Inferred MIME type

    Raises:
        ValueError: If file extension is not supported
    """
    extension_to_mime: Final = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".avif": "image/avif",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".pdf": "application/pdf",
    }

    supported_mime_types: Final = _supported_mime_types(custom_llm_provider)
    supported_extensions: Final = {
        ext: mime_type for ext, mime_type in extension_to_mime.items() if mime_type in supported_mime_types
    }
    gcs_url_lower: Final = gcs_url.lower()
    for ext, mime_type in supported_extensions.items():
        if gcs_url_lower.endswith(ext):
            return mime_type

    raise ValueError(
        f"Unable to infer MIME type from GCS URL: {gcs_url}. "
        f"Supported extensions: {', '.join(supported_extensions.keys())}"
    )


def _parse_data_url(
    data_url: str,
    mime_type_override: str | None = None,
    custom_llm_provider: _EmbeddingProvider = "gemini",
) -> tuple[str, str]:
    """
    Parse a data URL to extract the media type and base64 data.

    Args:
        data_url: Data URL in format: data:image/jpeg;base64,/9j/4AAQ...
        mime_type_override: An explicit media type that replaces the declared one, skipping the allowlist
        custom_llm_provider: The Google platform the request goes to, which decides the allowlist

    Returns:
        tuple: (media_type, base64_data)
            media_type: e.g., "image/jpeg", "video/mp4", "audio/mpeg"
            base64_data: The base64-encoded data without the prefix

    Raises:
        ValueError: If data URL format is invalid or MIME type is unsupported
    """
    if not data_url.startswith("data:"):
        raise ValueError(f"Invalid data URL format: {data_url[:50]}...")

    if "," not in data_url:
        raise ValueError(f"Invalid data URL format (missing comma): {data_url[:50]}...")

    metadata, base64_data = data_url.split(",", 1)
    declared_media_type: Final = metadata[5:].split(";")[0]

    if mime_type_override is not None:
        return mime_type_override, base64_data

    supported_mime_types: Final = _supported_mime_types(custom_llm_provider)
    if declared_media_type not in supported_mime_types:
        raise ValueError(
            f"Unsupported MIME type for embedding: {declared_media_type}. "
            f"Supported types: {', '.join(sorted(supported_mime_types))}"
        )

    return declared_media_type, base64_data


def _is_data_url(s: str) -> bool:
    return s.startswith("data:") and ";base64," in s


_DEFAULT_VIDEO_FPS: Final = 1.0
_HALF_FRAME: Final = Decimal("0.5")
_SHORTEST_AUDIO_ONLY_WINDOW_SECONDS: Final = Decimal(1)
_DURATION_SECONDS: Final = re.compile(r"\s*([+-]?[0-9]+(?:\.[0-9]*)?)s")


def _duration_seconds(duration: str) -> Decimal | None:
    parsed: Final = _DURATION_SECONDS.fullmatch(duration)
    return Decimal(parsed.group(1)) if parsed else None


def _window_seconds(start_offset: str | None, end_offset: str | None) -> tuple[Decimal, Decimal] | None:
    end: Final = _duration_seconds(end_offset) if end_offset is not None else None
    given_start: Final = _duration_seconds(start_offset if start_offset is not None else "0s")
    if end is None or given_start is None:
        return None
    return max(Decimal(0), given_start), end


class _EmbeddingVideoMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    fps: Annotated[float, Field(allow_inf_nan=False)] | None = None
    start_offset: str | None = None
    end_offset: str | None = None

    @model_validator(mode="after")
    def _window_ends_after_it_starts(self) -> Self:
        window: Final = _window_seconds(self.start_offset, self.end_offset)
        if window is not None and window[1] <= window[0]:
            raise PydanticCustomError(
                "window_ends_before_it_starts",
                "end_offset ({end_offset}) must be later than the window start ({start})",
                {"end_offset": self.end_offset, "start": f"{window[0]:g}s"},
            )
        return self


def _video_frame_error(video_metadata: _EmbeddingVideoMetadata, audio_track_extraction: bool) -> str | None:
    fps: Final = video_metadata.fps if video_metadata.fps is not None else _DEFAULT_VIDEO_FPS
    if fps <= 0:
        return f"file.video_metadata.fps: must be greater than 0, got {fps:g}"
    window: Final = _window_seconds(video_metadata.start_offset, video_metadata.end_offset)
    if window is None:
        return None
    start, end = window
    if (end - start) * Decimal(fps) >= _HALF_FRAME:
        return None
    if audio_track_extraction and end - start >= _SHORTEST_AUDIO_ONLY_WINDOW_SECONDS:
        return None
    return (
        f"file.video_metadata: end_offset - start_offset ({end - start:g}s) at {fps:g} fps rounds to 0 frames, "
        "so widen the window or raise fps"
    )


def _is_video_part(part: PartType) -> bool:
    media: Final = part.get("inline_data") or part.get("file_data")
    return media is not None and media["mime_type"].lower().startswith("video/")


class _EmbeddingFile(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid")

    file_id: str | None = None
    file_data: str | None = None
    filename: str | None = None
    format: Annotated[str, Field(min_length=1)] | None = None
    video_metadata: _EmbeddingVideoMetadata | None = None


class _EmbeddingTextBlock(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    type: Literal["text"]
    text: str


class _EmbeddingFileBlock(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["file"]
    file: _EmbeddingFile


_file_block_adapter: Final = TypeAdapter(_EmbeddingFileBlock)
_text_block_adapter: Final = TypeAdapter(_EmbeddingTextBlock)
_video_metadata_adapter: Final = TypeAdapter(VideoMetadataType)
_input_shape_adapter: Final[TypeAdapter[str | list[object]]] = TypeAdapter(str | list[object])
_mapping_adapter: Final = TypeAdapter(dict[str, object])
_BLOCK_FIELDS: Final = frozenset(_EmbeddingFileBlock.model_fields)
_TEXT_BLOCK_FIELDS: Final = frozenset(_EmbeddingTextBlock.model_fields)
_FILE_FIELDS: Final = frozenset(_EmbeddingFile.model_fields)
_VIDEO_METADATA_FIELDS: Final = frozenset(_EmbeddingVideoMetadata.model_fields)
_FILE_SOURCE_FORMS: Final = "a data: URI, a gs:// URL, a files/ reference, or a Gemini Files API URI"


def _invalid_input(message: str) -> BadRequestError:
    return BadRequestError(message=message, model=None, llm_provider="gemini")


def _validation_error_summary(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(loc) for loc in detail['loc'])}: {detail['msg']}" for detail in error.errors())


def _as_mapping(value: object) -> dict[str, object] | None:
    try:
        return _mapping_adapter.validate_python(value)
    except ValidationError:
        return None


def _only_fields(mapping: Mapping[str, object], fields: frozenset[str]) -> dict[str, object]:
    return {key: value for key, value in mapping.items() if key in fields}


def _dropping_unsupported_keys(block: Mapping[str, object]) -> dict[str, object]:
    """What `drop_params` keeps of a file content block: the keys this surface understands, at every level."""
    kept_block: Final = _only_fields(block, _BLOCK_FIELDS)
    file: Final = _as_mapping(block.get("file"))
    if file is None:
        return kept_block
    kept_file: Final = _only_fields(file, _FILE_FIELDS)
    video_metadata: Final = _as_mapping(file.get("video_metadata"))
    if video_metadata is None:
        return {**kept_block, "file": kept_file}
    return {
        **kept_block,
        "file": {**kept_file, "video_metadata": _only_fields(video_metadata, _VIDEO_METADATA_FIELDS)},
    }


def _is_text_block(element: object) -> bool:
    mapping: Final = _as_mapping(element)
    return mapping is not None and mapping.get("type") == "text"


def _parse_text_block(element: object, drop_params: bool) -> _EmbeddingTextBlock | None:
    """`element` as a validated text content block, or None when its type is not `text`."""
    mapping: Final = _as_mapping(element)
    if mapping is None or mapping.get("type") != "text":
        return None
    try:
        return _text_block_adapter.validate_python(
            _only_fields(mapping, _TEXT_BLOCK_FIELDS) if drop_params else mapping
        )
    except ValidationError as error:
        raise _invalid_input(
            f"Invalid text content block in embedding input: {_validation_error_summary(error)}"
        ) from error


def _parse_file_block(element: object, drop_params: bool) -> _EmbeddingFileBlock:
    if not isinstance(element, Mapping):
        raise _invalid_input(
            f"Embedding input elements must be strings or file content blocks, got {type(element).__name__}"
        )
    block: Final = cast(Mapping[str, object], element)  # cast-ok: isinstance leaves the key and value types unknown
    try:
        return _file_block_adapter.validate_python(_dropping_unsupported_keys(block) if drop_params else block)
    except ValidationError as error:
        raise _invalid_input(
            f"Invalid file content block in embedding input: {_validation_error_summary(error)}"
        ) from error


def _file_block_source(block: _EmbeddingFileBlock) -> str:
    match (block.file.file_id, block.file.file_data):
        case (str() as file_id, None):
            return file_id
        case (None, str() as file_data):
            return file_data
        case (None, None):
            raise _invalid_input("A file content block in embedding input needs file.file_id or file.file_data")
        case _:
            raise _invalid_input(
                "A file content block in embedding input takes file.file_id or file.file_data, not both"
            )


def _gemini_video_metadata(video_metadata: _EmbeddingVideoMetadata) -> VideoMetadataType:
    return _video_metadata_adapter.validate_python(
        gemini_video_metadata_from_openai(video_metadata.model_dump(exclude_none=True))
    )


def _source_mime_type(
    source: str,
    mime_type_override: str | None,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> str | None:
    if mime_type_override is not None:
        return mime_type_override
    if _is_data_url(source):
        try:
            return _parse_data_url(source, custom_llm_provider=_WIDEST_ALLOWLIST_PROVIDER)[0]
        except ValueError:
            return None
    if _is_gcs_url(source):
        try:
            return _infer_mime_type_from_gcs_url(source, _WIDEST_ALLOWLIST_PROVIDER)
        except ValueError:
            return None
    if is_file_reference(source):
        file_info: Final = resolved_files.get(source)
        return None if file_info is None else file_info.get("mime_type")
    return None


def _media_part(
    source: str,
    mime_type_override: str | None,
    resolved_files: Mapping[str, Mapping[str, str]],
    custom_llm_provider: _EmbeddingProvider,
) -> PartType:
    try:
        return _parsed_media_part(source, mime_type_override, resolved_files, custom_llm_provider)
    except ValueError as error:
        raise _invalid_input(str(error)) from error


def _parsed_media_part(
    source: str,
    mime_type_override: str | None,
    resolved_files: Mapping[str, Mapping[str, str]],
    custom_llm_provider: _EmbeddingProvider,
) -> PartType:
    if _is_data_url(source):
        mime_type, base64_data = _parse_data_url(source, mime_type_override, custom_llm_provider)
        return PartType(inline_data=BlobType(mime_type=mime_type, data=base64_data))
    if _is_gcs_url(source):
        gcs_mime_type: Final = mime_type_override or _infer_mime_type_from_gcs_url(source, custom_llm_provider)
        return PartType(file_data=FileDataType(mime_type=gcs_mime_type, file_uri=source))
    if is_file_reference(source):
        file_info: Final = resolved_files.get(source)
        if file_info is None:
            raise _invalid_input(
                f"File reference {source!r} could not be resolved: "
                "Gemini Files API references are only supported through the gemini/ provider"
            )
        return PartType(
            file_data=FileDataType(mime_type=mime_type_override or file_info["mime_type"], file_uri=file_info["uri"])
        )
    raise _invalid_input(f"A file content block source must be {_FILE_SOURCE_FORMS}, got {source[:50]!r}")


def _top_level_elements(
    input: GeminiEmbeddingInput,
) -> Sequence[GeminiEmbeddingElement | list[str] | list[GeminiEmbeddingElement]]:
    try:
        _input_shape_adapter.validate_python(input)
    except ValidationError as error:
        raise _invalid_input(
            f"Embedding input must be a string or a list of strings and file content blocks, got {type(input).__name__}"
        ) from error
    return [input] if isinstance(input, str) else input


def _elements(input: GeminiEmbeddingInput) -> Iterator[GeminiEmbeddingElement]:
    for element in _top_level_elements(input):
        if isinstance(element, list):
            yield from element
        else:
            yield element


def _element_source(element: GeminiEmbeddingElement) -> str | None:
    if isinstance(element, str):
        return element
    if _parse_text_block(element, drop_params=True) is not None:
        return None
    return _file_block_source(_parse_file_block(element, drop_params=True))


def flatten_media_sources(input: GeminiEmbeddingInput) -> tuple[str, ...]:
    """Every string element plus every file content block's source, in input order. Text blocks are never media."""
    return tuple(source for element in _elements(input) if (source := _element_source(element)) is not None)


def _element_text(element: GeminiEmbeddingElement) -> str | None:
    if isinstance(element, str):
        return None if _is_multimodal_element(element) else element
    text_block: Final = _parse_text_block(element, drop_params=True)
    return None if text_block is None else text_block.text


def _element_texts(input: GeminiEmbeddingInput) -> tuple[str, ...]:
    """The text of every plain-text string and text content block, in input order."""
    return tuple(text for element in _elements(input) if (text := _element_text(element)) is not None)


def _is_multimodal_input(input: GeminiEmbeddingInput) -> bool:
    """
    Check if the input contains multimodal data (data URIs, file references,
    GCS URLs, file content blocks, or nested lists for combined embeddings).

    Args:
        input: GeminiEmbeddingInput — str, List[element], or List[List[element]] for combined embeddings

    Returns:
        bool: True if any element is multimodal
    """
    return any(_is_multimodal_element(element) for element in _elements(input))


def _is_multimodal_element(element: GeminiEmbeddingElement) -> bool:
    """Check if a single element is multimodal."""
    if not isinstance(element, str):
        return not _is_text_block(element)
    if _is_data_url(element):
        return True
    if is_file_reference(element):
        return True
    if _is_gcs_url(element):
        return True
    return False


def _build_part_for_input(
    element: GeminiEmbeddingElement,
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
    drop_params: bool = False,
    audio_track_extraction: bool = False,
    custom_llm_provider: _EmbeddingProvider = "gemini",
) -> PartType:
    """
    Build a single PartType for an input element, handling text, data URIs,
    file references, GCS URLs, and file content blocks carrying a mime type
    and video_metadata.
    """
    files: Final = resolved_files or {}

    if isinstance(element, str):
        if not _is_multimodal_element(element):
            return PartType(text=element)
        return _media_part(element, None, files, custom_llm_provider)

    text_block: Final = _parse_text_block(element, drop_params)
    if text_block is not None:
        return PartType(text=text_block.text)
    block: Final = _parse_file_block(element, drop_params)
    part: Final = _media_part(_file_block_source(block), block.file.format, files, custom_llm_provider)
    if block.file.video_metadata is None:
        return part
    frame_error: Final = (
        _video_frame_error(block.file.video_metadata, audio_track_extraction) if _is_video_part(part) else None
    )
    if frame_error is not None:
        raise _invalid_input(f"Invalid file content block in embedding input: {frame_error}")
    video_metadata: Final = _gemini_video_metadata(block.file.video_metadata)
    if not video_metadata:
        return part
    part_with_metadata: Final[PartType] = {**part, "video_metadata": video_metadata}
    return part_with_metadata


_SUPPORTED_EMBED_PARAMS: Final = {"outputDimensionality", "taskType", "title"}
_GEMINI_PARAM_BY_OPENAI_PARAM: Final = (("dimensions", "outputDimensionality"), ("task_type", "taskType"))
_EMBED_CONTENT_CONFIG_FIELD: Final = "embedContentConfig"
_EMBED_CONTENT_CONFIG_SPELLINGS: Final = (_EMBED_CONTENT_CONFIG_FIELD, "embed_content_config")
_AUDIO_TRACK_EXTRACTION_FIELD: Final = "audioTrackExtraction"
_AUDIO_TRACK_EXTRACTION_SPELLINGS: Final = (_AUDIO_TRACK_EXTRACTION_FIELD, "audio_track_extraction")
_GOOGLE_TRUE_VALUES: Final = frozenset({"true", "t", "yes", "y", "1", "1.0"})
_STRING_KEYED_FIELDS: Final = TypeAdapter(Mapping[str, object])
_ANY_KEYED_FIELDS: Final = TypeAdapter(Mapping[object, object])
_KNOWN_EMBED_CONTENT_CONFIG_FIELDS: Final = frozenset(
    {"title", "taskType", "autoTruncate", "outputDimensionality", "documentOcr", "audioTrackExtraction"}
)
_EMBED_CONTENT_CONFIG_FIELD_BY_PARAM: Final = MappingProxyType(
    {
        "document_ocr": "documentOcr",
        "documentOcr": "documentOcr",
        "audio_track_extraction": "audioTrackExtraction",
        "audioTrackExtraction": "audioTrackExtraction",
        "auto_truncate": "autoTruncate",
        "autoTruncate": "autoTruncate",
    }
)


def embed_content_config_fields(request_body: Mapping[str, object]) -> Mapping[str, object]:
    """The `embedContentConfig` object of a Gemini embedding request body, empty when the body has none."""
    config: Final = request_body.get(_EMBED_CONTENT_CONFIG_FIELD)
    return _STRING_KEYED_FIELDS.validate_python(config) if isinstance(config, Mapping) else {}


def audio_track_extraction_enabled(optional_params: Mapping[str, object]) -> bool:
    request_fields: Final = _embed_content_request_fields(optional_params)
    return any(_turns_on_audio_track_extraction(request_fields.get(field)) for field in _EMBED_CONTENT_CONFIG_SPELLINGS)


def vertex_batch_row_audio_track_extraction_enabled(optional_params: Mapping[str, object]) -> bool:
    config: Final = embed_content_config_fields(_embed_content_request_fields(optional_params))
    return _is_google_true(config.get(_AUDIO_TRACK_EXTRACTION_FIELD))


def _embed_content_request_fields(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    config: Final = _embed_content_config(optional_params, drop_params=False)
    return {**_extra_body_beside_config(extra_body_fields(optional_params), bool(config)), **config}


def _turns_on_audio_track_extraction(config: object) -> bool:
    fields: Final[Mapping[object, object]] = (
        _ANY_KEYED_FIELDS.validate_python(config) if isinstance(config, Mapping) else {}
    )
    return any(_is_google_true(fields.get(field)) for field in _AUDIO_TRACK_EXTRACTION_SPELLINGS)


def _is_google_true(value: object) -> bool:
    return str(value).lower() in _GOOGLE_TRUE_VALUES


def _google_config_field(key: object) -> object:
    if not isinstance(key, str):
        return key
    words: Final = key.split("_")
    return words[0] + "".join(word[:1].upper() + word[1:] for word in words[1:])


def _spelled_embed_content_config(fields: Mapping[str, object]) -> Mapping[object, object]:
    configs: Final = tuple(
        _ANY_KEYED_FIELDS.validate_python(config)
        for config in (fields.get(spelling) for spelling in reversed(_EMBED_CONTENT_CONFIG_SPELLINGS))
        if isinstance(config, Mapping)
    )
    return {
        _google_config_field(key): value
        for key, value in itertools.chain.from_iterable(config.items() for config in configs)
    }


def _named_request_fields(params: Mapping[str, object]) -> Mapping[str, object]:
    gemini_params: Final = {
        **params,
        **{
            gemini_param: params[openai_param]
            for openai_param, gemini_param in _GEMINI_PARAM_BY_OPENAI_PARAM
            if openai_param in params
        },
    }
    return {k: v for k, v in gemini_params.items() if k in _SUPPORTED_EMBED_PARAMS}


def _embed_content_config(optional_params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    """The `embedContentConfig` a caller set as named params, over any config it sent in `extra_body`, over a top-level
    config object, so a top-level config only fills fields the other two leave unset. Google reads a config's
    `outputDimensionality`, `taskType`, and `title` over the request's own, so a named one replaces the top-level
    config's, while an `extra_body` config keeps its own as Google would."""
    named_config: Final = {
        field: optional_params[param]
        for param, field in _EMBED_CONTENT_CONFIG_FIELD_BY_PARAM.items()
        if optional_params.get(param) is not None
    }
    spelled_top_level_config: Final = _spelled_embed_content_config(optional_params)
    top_level_config: Final = (
        {k: v for k, v in spelled_top_level_config.items() if k in _KNOWN_EMBED_CONTENT_CONFIG_FIELDS}
        if drop_params
        else spelled_top_level_config
    )
    extra_body_config: Final = _spelled_embed_content_config(extra_body_fields(optional_params))
    if not named_config and not top_level_config and not extra_body_config:
        return {}
    return {
        _EMBED_CONTENT_CONFIG_FIELD: {
            **top_level_config,
            **{k: v for k, v in _named_request_fields(optional_params).items() if k in top_level_config},
            **extra_body_config,
            **named_config,
        }
    }


def _extra_body_beside_config(extra_body: Mapping[str, object], sends_config: bool) -> Mapping[str, object]:
    """The `extra_body` fields to send, without the config objects a request that `sends_config` already merged,
    since Google rejects a request that sets `embedContentConfig` in both spellings."""
    if not sends_config:
        return extra_body
    return {
        k: v for k, v in extra_body.items() if not (k in _EMBED_CONTENT_CONFIG_SPELLINGS and isinstance(v, Mapping))
    }


def _embed_content_config_error(optional_params: Mapping[str, object], drop_params: bool) -> str | None:
    malformed_spellings: Final = tuple(
        spelling
        for spelling in _EMBED_CONTENT_CONFIG_SPELLINGS
        if not isinstance(optional_params.get(spelling), (Mapping, type(None)))
    )
    if drop_params or not malformed_spellings:
        return None
    return f"{malformed_spellings[0]} must be a JSON object"


def _filter_embed_params(optional_params: Mapping[str, object], drop_params: bool) -> dict:
    """Map and filter optional_params to only include Gemini embedding fields."""
    params: Final = _STRING_KEYED_FIELDS.validate_python(optional_params)
    return {**_named_request_fields(params), **_embed_content_config(params, drop_params)}


def _embed_content_request(
    element: GeminiEmbeddingElement | list[str] | list[GeminiEmbeddingElement],
    *,
    model: str,
    input_params: Mapping[str, object],
    resolved_files: Mapping[str, Mapping[str, str]] | None,
    drop_params: bool,
    custom_llm_provider: _EmbeddingProvider,
) -> Mapping[str, object]:
    config_error: Final = _embed_content_config_error(input_params, drop_params)
    if config_error is not None:
        raise _invalid_input(config_error)
    audio_track_extraction: Final = audio_track_extraction_enabled(input_params)
    if isinstance(element, list) and not element:
        raise ValueError("Nested input list must not be empty")
    elements: Final[Sequence[GeminiEmbeddingElement]] = element if isinstance(element, list) else [element]
    parts: Final = [
        _build_part_for_input(
            sub,
            resolved_files=resolved_files,
            drop_params=drop_params,
            audio_track_extraction=audio_track_extraction,
            custom_llm_provider=custom_llm_provider,
        )
        for sub in elements
    ]
    request: Final = EmbedContentRequest(
        model=model,
        content=ContentType(parts=parts),
        **_filter_embed_params(input_params, drop_params),
    )
    return _STRING_KEYED_FIELDS.validate_python(request)


def transform_openai_input_gemini_content(
    input: GeminiEmbeddingInput,
    model: str,
    optional_params: Mapping[str, object],
    resolved_files: dict[str, dict[str, str]] | None = None,
    drop_params: bool = False,
) -> VertexAIBatchEmbeddingsRequestBody:
    """
    Transform OpenAI embedding input to Gemini batchEmbedContents format.

    Each input element becomes a separate EmbedContentRequest, supporting
    text, data URIs, file references, and GCS URLs.

    If an element is a list (nested input), all sub-elements are combined
    into a single content with multiple parts, producing one combined
    embedding for the group.

    Examples:
        input=["text", "image"]         → 2 separate embeddings
        input=[["text", "image"]]       → 1 combined embedding
        input=[["text", "image"], "x"]  → 2 embeddings (1 combined + 1 separate)
    """
    gemini_model_name: Final = f"models/{model}"

    extra_requests, extra_body = split_request_extra_body(extra_body_fields(optional_params), "requests")

    input_list: Final = _top_level_elements(input)
    input_extra_bodies: Final = over_extra_body_items(
        [extra_body] * len(input_list),
        [
            _STRING_KEYED_FIELDS.validate_python(item) if isinstance(item, Mapping) else {}
            for _, item in zip(input_list, itertools.chain(extra_requests, itertools.repeat(None)))
        ],
    )
    requests: Final = [
        _embed_content_request(
            element,
            model=gemini_model_name,
            input_params={**optional_params, "extra_body": input_extra_body},
            resolved_files=resolved_files,
            drop_params=drop_params,
            custom_llm_provider="gemini",
        )
        for element, input_extra_body in zip(input_list, input_extra_bodies)
    ]

    return VertexAIBatchEmbeddingsRequestBody(
        requests=cast(  # cast-ok: extra_body carries raw Gemini fields the TypedDict does not list
            list[EmbedContentRequest],
            over_extra_body_items(
                [
                    _extra_body_beside_config(extra, _EMBED_CONTENT_CONFIG_FIELD in request)
                    for request, extra in zip(requests, input_extra_bodies)
                ],
                requests,
            ),
        )
    )


def transform_openai_input_gemini_embed_content(
    input: GeminiEmbeddingInput,
    model: str,
    optional_params: Mapping[str, object],
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
    drop_params: bool = False,
    audio_track_extraction: bool | None = None,
) -> dict[str, object]:
    """
    Transform OpenAI embedding input to Gemini embedContent format (multimodal).

    Args:
        input: GeminiEmbeddingInput with text, data URIs, or file references
        model: Model name
        optional_params: Additional parameters (taskType, outputDimensionality, etc.)
        resolved_files: Dict mapping file names (files/abc) to {mime_type, uri}
        audio_track_extraction: Whether the request Google gets turns on audio track extraction,
            read from optional_params when None

    Returns:
        dict: Gemini embedContent request body with content.parts
    """
    config_error: Final = _embed_content_config_error(optional_params, drop_params)
    if config_error is not None:
        raise _invalid_input(config_error)
    resolved_files = resolved_files or {}

    gemini_params: Final = _filter_embed_params(optional_params, drop_params)

    input_list: Final = _top_level_elements(input)
    extracts_audio_track: Final = (
        audio_track_extraction_enabled(optional_params) if audio_track_extraction is None else audio_track_extraction
    )
    parts: Final[list[PartType]] = []

    for element in input_list:
        if isinstance(element, list):
            raise ValueError(
                "Nested (combined) embeddings are not supported on the embedContent path. "
                "Use the batchEmbedContents path or pass a flat list instead."
            )
        parts.append(
            _build_part_for_input(
                element,
                resolved_files=resolved_files,
                drop_params=drop_params,
                audio_track_extraction=extracts_audio_track,
                custom_llm_provider="vertex_ai",
            )
        )

    request_body: Final[dict[str, object]] = {
        **_extra_body_beside_config(extra_body_fields(optional_params), _EMBED_CONTENT_CONFIG_FIELD in gemini_params),
        "content": ContentType(parts=parts),
        **gemini_params,
    }

    return request_body


def _own_embedding_input(
    element: GeminiEmbeddingElement | list[str] | list[GeminiEmbeddingElement],
) -> GeminiEmbeddingInput:
    if isinstance(element, (str, list)):
        return element
    file_block_alone: Final[list[GeminiEmbeddingElement]] = [element]
    return file_block_alone


def inputs_per_embedding(embedding_input: GeminiEmbeddingInput) -> tuple[GeminiEmbeddingInput, ...]:
    """
    Split an OpenAI `input` into the elements that each get their own embedding.

    A string or a file content block is one embedding, a flat array is one embedding
    per element, and a nested array is one combined embedding per inner array,
    matching the online `batchEmbedContents` path.
    """
    if isinstance(embedding_input, list):
        return tuple(_own_embedding_input(element) for element in embedding_input)
    return (embedding_input,)


def batch_embed_contents_chunks(items: Sequence[_Item]) -> tuple[Sequence[_Item], ...]:
    """`items` cut into the chunks Vertex batchEmbedContents takes in one call."""
    return tuple(
        items[start : start + BATCH_EMBED_CONTENTS_MAX_REQUESTS]
        for start in range(0, len(items), BATCH_EMBED_CONTENTS_MAX_REQUESTS)
    )


def transform_openai_input_gemini_embed_content_requests(
    input: GeminiEmbeddingInput,
    model: str,
    optional_params: Mapping[str, object],
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
    drop_params: bool = False,
) -> tuple[Mapping[str, object], ...]:
    """One embedContent request body per embedding the caller asked for, as `inputs_per_embedding` splits them."""
    items: Final = inputs_per_embedding(input)
    if not items:
        raise _invalid_input("Embedding input must not be empty")
    return tuple(
        transform_openai_input_gemini_embed_content(
            input=item,
            model=model,
            optional_params=optional_params,
            resolved_files=resolved_files,
            drop_params=drop_params,
        )
        for item in items
    )


_Modality: TypeAlias = Literal["text", "image", "audio", "video", "other"]
_SOUND_MODALITIES: Final[frozenset[_Modality]] = frozenset(("audio", "video"))
_usage_metadata_adapter: Final = TypeAdapter(UsageMetadata)
_detail_entries_adapter: Final = TypeAdapter(tuple[object, ...])
_detail_adapter: Final = TypeAdapter(PromptTokensDetails)


def _validated_usage_metadata(fields: Mapping[str, object]) -> UsageMetadata | None:
    try:
        return _usage_metadata_adapter.validate_python(fields)
    except ValidationError:
        return None


def _valid_detail(entry: object) -> PromptTokensDetails | None:
    try:
        return _detail_adapter.validate_python(entry)
    except ValidationError:
        return None


def _valid_details(raw_details: object) -> tuple[PromptTokensDetails, ...]:
    try:
        entries: Final = _detail_entries_adapter.validate_python(raw_details)
    except ValidationError:
        return ()
    return tuple(detail for detail in map(_valid_detail, entries) if detail is not None)


def _parse_usage_metadata(raw_usage_metadata: object) -> UsageMetadata | None:
    fields: Final = _as_mapping(raw_usage_metadata)
    if fields is None or "promptTokenCount" not in fields:
        return None
    details: Final = _valid_details(fields.get("promptTokensDetails", fields.get("promptTokenDetails")))
    return _validated_usage_metadata({**fields, "promptTokensDetails": details})


def _flatten_input(input: GeminiEmbeddingInput) -> tuple[GeminiEmbeddingElement, ...]:
    return tuple(_elements(input))


def _element_mime_type(
    element: GeminiEmbeddingElement,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> str | None:
    if isinstance(element, str):
        return _source_mime_type(element, None, resolved_files)
    if _is_text_block(element):
        return None
    block: Final = _parse_file_block(element, drop_params=True)
    return _source_mime_type(_file_block_source(block), block.file.format, resolved_files)


def _is_image_only_input(
    input: GeminiEmbeddingInput,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> bool:
    elements: Final = _flatten_input(input)
    return bool(elements) and all(_modality(element, resolved_files) == "image" for element in elements)


def _tokens_for_modality(details: Sequence[PromptTokensDetails], modality: str) -> int:
    return sum(detail["tokenCount"] for detail in details if detail["modality"] == modality)


def _fallback_usage(input: GeminiEmbeddingInput, model: str) -> Usage:
    if _is_multimodal_input(input):
        return Usage(prompt_tokens=0, total_tokens=0)
    prompt_tokens: Final = token_counter(model=model, text="".join(_element_texts(input)))
    return Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens)


def _usage_from_embed_content_response(
    input: GeminiEmbeddingInput,
    model: str,
    raw_usage_metadata: object,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> Usage:
    usage_metadata: Final = _parse_usage_metadata(raw_usage_metadata)
    if usage_metadata is None:
        return _fallback_usage(input, model)
    return _usage_from_usage_metadata(input, usage_metadata, resolved_files)


def _usage_from_usage_metadata(
    input: GeminiEmbeddingInput,
    usage_metadata: UsageMetadata,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> Usage:
    prompt_tokens: Final = usage_metadata.get("promptTokenCount", 0)
    total_tokens: Final = usage_metadata.get("totalTokenCount") or prompt_tokens

    details: Final[Sequence[PromptTokensDetails]] = usage_metadata.get("promptTokensDetails") or ()
    if not details:
        return Usage(
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                text_tokens=0,
                image_tokens=prompt_tokens if _is_image_only_input(input, resolved_files) else 0,
            ),
        )

    audio_tokens: Final = _tokens_for_modality(details, "AUDIO")
    image_tokens: Final = _tokens_for_modality(details, "IMAGE") + _tokens_for_modality(details, "DOCUMENT")
    video_tokens: Final = _tokens_for_modality(details, "VIDEO")
    text_tokens: Final = sum(detail["tokenCount"] for detail in details) - audio_tokens - image_tokens - video_tokens

    return Usage(
        prompt_tokens=prompt_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=text_tokens,
            audio_tokens=audio_tokens,
            image_tokens=image_tokens,
            video_tokens=video_tokens,
        ),
    )


def process_embed_content_response(
    input: GeminiEmbeddingInput,
    model_response: EmbeddingResponse,
    model: str,
    response_json: object,
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
) -> EmbeddingResponse:
    """
    Process Gemini embedContent response (single embedding for multimodal input).

    Args:
        input: Original input
        model_response: EmbeddingResponse to populate
        model: Model name
        response_json: Raw JSON response from embedContent endpoint
        resolved_files: Mapping of file references to resolved metadata

    Returns:
        EmbeddingResponse with single embedding
    """
    if not json_contains(response_json, "embedding"):
        raise ValueError(f"embedContent response missing 'embedding' field: {response_json}")

    embedding_data: Final = subscript(response_json, "embedding")

    openai_embedding: Final = Embedding.model_validate(
        {
            "embedding": subscript(embedding_data, "values"),
            "index": 0,
            "object": "embedding",
        }
    )

    model_response.data = [openai_embedding]
    model_response.model = model
    model_response.usage = _usage_from_embed_content_response(
        input=input,
        model=model,
        raw_usage_metadata=require_get(response_json).get("usageMetadata"),
        resolved_files=resolved_files or {},
    )

    return model_response


def _locally_counted_usage(input: GeminiEmbeddingInput, model: str) -> Usage:
    texts: Final = _element_texts(input)
    prompt_tokens: Final = token_counter(model=model, text="".join(texts)) if texts else 0
    return Usage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens)


def _batch_embed_usage(
    input: GeminiEmbeddingInput,
    model: str,
    raw_usage_metadata: object,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> Usage:
    usage_metadata: Final = _parse_usage_metadata(raw_usage_metadata)
    if usage_metadata is None:
        return _locally_counted_usage(input, model)
    return _usage_from_usage_metadata(input, usage_metadata, resolved_files)


def _modality(
    element: GeminiEmbeddingElement,
    resolved_files: Mapping[str, Mapping[str, str]],
) -> _Modality:
    if not _is_multimodal_element(element):
        return "text"
    mime_type: Final = _element_mime_type(element, resolved_files) or ""
    if mime_type.startswith("image/") or mime_type == "application/pdf":
        return "image"
    if mime_type.startswith("audio/"):
        return "audio"
    if mime_type.startswith("video/"):
        return "video"
    return "other"


def _parts(item: GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]) -> Sequence[GeminiEmbeddingElement]:
    return (item,) if isinstance(item, str | Mapping) else item


def _item_modalities(
    item: GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement],
    resolved_files: Mapping[str, Mapping[str, str]],
) -> frozenset[_Modality]:
    return frozenset(_modality(part, resolved_files) for part in _parts(item))


def _sound_holders(item_modalities: Sequence[frozenset[_Modality]]) -> tuple[int, ...]:
    return tuple(index for index, modalities in enumerate(item_modalities) if modalities & _SOUND_MODALITIES)


def _holders(item_modalities: Sequence[frozenset[_Modality]], modality: _Modality) -> tuple[int, ...]:
    holders: Final = tuple(index for index, modalities in enumerate(item_modalities) if modality in modalities)
    sound_fallback: Final = _sound_holders(item_modalities) if modality == "audio" else ()
    return holders or sound_fallback or tuple(range(len(item_modalities)))


def _audio_holders(item_modalities: Sequence[frozenset[_Modality]], audio_track_extraction: bool) -> tuple[int, ...]:
    return (_sound_holders(item_modalities) if audio_track_extraction else ()) or _holders(item_modalities, "audio")


def _indicator(holders: tuple[int, ...], size: int) -> tuple[int, ...]:
    return tuple(1 if index in holders else 0 for index in range(size))


def _even_weights(item_modalities: Sequence[frozenset[_Modality]], modality: _Modality) -> tuple[int, ...]:
    return _indicator(_holders(item_modalities, modality), len(item_modalities))


def _item_texts(item: GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]) -> tuple[str, ...]:
    return tuple(text for part in _parts(item) if (text := _element_text(part)) is not None)


def _text_length(item: GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]) -> int:
    return sum(len(text.encode(errors="surrogatepass")) for text in _item_texts(item))


def _text_weights(
    items: Sequence[GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]],
    item_modalities: Sequence[frozenset[_Modality]],
) -> tuple[int, ...]:
    lengths: Final = tuple(_text_length(item) for item in items)
    return lengths if any(lengths) else _even_weights(item_modalities, "text")


def _local_text_tokens(item: GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement], model: str) -> int:
    texts: Final = _item_texts(item)
    return token_counter(model=model, text=" ".join(texts)) if texts else 0


def _text_shares(
    total: int,
    items: Sequence[GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]],
    item_modalities: Sequence[frozenset[_Modality]],
    model: str,
) -> tuple[int, ...]:
    sound_holders: Final = _sound_holders(item_modalities)
    if not sound_holders:
        return _weighted_shares(total, _text_weights(items, item_modalities))
    local_tokens: Final = tuple(_local_text_tokens(item, model) for item in items)
    claimed: Final = min(total, sum(local_tokens))
    return tuple(
        own + spill
        for own, spill in zip(
            _weighted_shares(claimed, local_tokens),
            _weighted_shares(total - claimed, _indicator(sound_holders, len(items))),
            strict=True,
        )
    )


def _weighted_shares(total: int, weights: tuple[int, ...]) -> tuple[int, ...]:
    if total == 0:
        return tuple(0 for _ in weights)
    weight_sum: Final = sum(weights)
    floors: Final = tuple(total * weight // weight_sum for weight in weights)
    by_remainder: Final = tuple(
        sorted(range(len(weights)), key=lambda index: (-(total * weights[index] % weight_sum), index))
    )
    rounded_up: Final = frozenset(by_remainder[: total - sum(floors)])
    return tuple(floor + (1 if index in rounded_up else 0) for index, floor in enumerate(floors))


def _item_usage(text: int, image: int, audio: int, video: int, unattributed: int) -> Usage:
    prompt_tokens: Final = text + image + audio + video + unattributed
    return Usage(
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=text,
            image_tokens=image,
            audio_tokens=audio,
            video_tokens=video,
        ),
    )


def _text_only_item_usage(
    items: Sequence[GeminiEmbeddingElement | Sequence[GeminiEmbeddingElement]],
    item_modalities: Sequence[frozenset[_Modality]],
    prompt_tokens: int,
) -> tuple[Usage, ...]:
    if any(modalities - {"text"} for modalities in item_modalities):
        return ()
    return tuple(
        Usage(prompt_tokens=share, total_tokens=share)
        for share in _weighted_shares(prompt_tokens, _text_weights(items, item_modalities))
    )


def _per_item_usage(
    input: GeminiEmbeddingInput,
    usage: Usage,
    resolved_files: Mapping[str, Mapping[str, str]],
    model: str,
    audio_track_extraction: bool,
) -> tuple[Usage, ...]:
    items: Final = _top_level_elements(input)
    if len(items) < 2:
        return ()
    modalities: Final = tuple(_item_modalities(item, resolved_files) for item in items)
    details: Final = usage.prompt_tokens_details or PromptTokensDetailsWrapper()
    text: Final = details.text_tokens or 0
    image: Final = details.image_tokens or 0
    audio: Final = details.audio_tokens or 0
    video: Final = details.video_tokens or 0
    if text + image + audio + video == 0:
        return _text_only_item_usage(items, modalities, usage.prompt_tokens)
    text_shares: Final = _text_shares(text, items, modalities, model)
    image_shares: Final = _weighted_shares(image, _even_weights(modalities, "image"))
    audio_shares: Final = _weighted_shares(
        audio, _indicator(_audio_holders(modalities, audio_track_extraction), len(items))
    )
    video_shares: Final = _weighted_shares(video, _even_weights(modalities, "video"))
    unattributed_shares: Final = _weighted_shares(
        max(0, usage.prompt_tokens - text - image - audio - video), tuple(1 for _ in items)
    )
    return tuple(
        _item_usage(
            text=text_shares[index],
            image=image_shares[index],
            audio=audio_shares[index],
            video=video_shares[index],
            unattributed=unattributed_shares[index],
        )
        for index in range(len(items))
    )


def _summed(counts: Sequence[int | None]) -> int | None:
    known: Final = tuple(count for count in counts if count is not None)
    return sum(known) if known else None


def _summed_usage(usages: Sequence[Usage]) -> Usage:
    details: Final = tuple(usage.prompt_tokens_details for usage in usages if usage.prompt_tokens_details is not None)
    return Usage(
        prompt_tokens=sum(usage.prompt_tokens for usage in usages),
        total_tokens=sum(usage.total_tokens for usage in usages),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=_summed(tuple(detail.text_tokens for detail in details)),
            audio_tokens=_summed(tuple(detail.audio_tokens for detail in details)),
            image_tokens=_summed(tuple(detail.image_tokens for detail in details)),
            video_tokens=_summed(tuple(detail.video_tokens for detail in details)),
        )
        if details
        else None,
    )


def _chunk_item_usage(chunk_input: GeminiEmbeddingInput, chunk: EmbeddingResponse) -> tuple[Usage, ...]:
    if isinstance(chunk_input, list) and len(chunk_input) > 1:
        return chunk.item_usage if len(chunk.item_usage) == len(chunk_input) else ()
    return () if chunk.usage is None else (chunk.usage,)


def _chunks_item_usage(
    chunk_inputs: Sequence[GeminiEmbeddingInput], chunks: Sequence[EmbeddingResponse]
) -> tuple[Usage, ...]:
    per_chunk: Final = tuple(
        _chunk_item_usage(chunk_input, chunk) for chunk_input, chunk in zip(chunk_inputs, chunks, strict=False)
    )
    return tuple(itertools.chain.from_iterable(per_chunk)) if all(per_chunk) else ()


def _chunk_inputs(input: GeminiEmbeddingInput) -> tuple[GeminiEmbeddingInput, ...]:
    if not isinstance(input, list):
        return (input,)
    return tuple(
        input[start : start + BATCH_EMBED_CONTENTS_MAX_REQUESTS]
        for start in range(0, len(input), BATCH_EMBED_CONTENTS_MAX_REQUESTS)
    )


def process_batch_embed_contents_responses(
    input: GeminiEmbeddingInput,
    model_response: EmbeddingResponse,
    model: str,
    response_jsons: Sequence[object],
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
    audio_track_extraction: bool = False,
) -> EmbeddingResponse:
    """
    Process the Vertex batchEmbedContents responses to the leading `batch_embed_contents_chunks` of the input, in order.

    Each chunk's usage is read against the inputs of that chunk, and the chunks' embeddings and usage add up.
    """
    chunk_inputs: Final = _chunk_inputs(input)
    chunks: Final = tuple(
        process_response(
            input=chunk_input,
            model_response=model_response,
            model=model,
            _predictions=response_json,
            resolved_files=resolved_files,
            audio_track_extraction=audio_track_extraction,
        )
        for chunk_input, response_json in zip(chunk_inputs, response_jsons, strict=False)
    )
    if len(chunks) == 1:
        return chunks[0]
    return EmbeddingResponse(
        model=model,
        data=[
            Embedding.model_validate({"embedding": subscript(embedding, "values"), "index": idx, "object": "embedding"})
            for idx, embedding in enumerate(
                itertools.chain.from_iterable(
                    iter_items(subscript(response, "embeddings")) for response in response_jsons[: len(chunks)]
                )
            )
        ],
        usage=_summed_usage(tuple(chunk.usage for chunk in chunks if chunk.usage is not None)),
        hidden_params={**(get_hidden_params(model_response) or {})},
        item_usage=_chunks_item_usage(chunk_inputs, chunks),
    )


def process_response(
    input: GeminiEmbeddingInput,
    model_response: EmbeddingResponse,
    model: str,
    _predictions: object,
    resolved_files: Mapping[str, Mapping[str, str]] | None = None,
    audio_track_extraction: bool = False,
) -> EmbeddingResponse:
    usage: Final = _batch_embed_usage(
        input, model, require_get(_predictions).get("usageMetadata"), resolved_files or {}
    )
    return EmbeddingResponse(
        model=model,
        data=[
            Embedding.model_validate({"embedding": subscript(embedding, "values"), "index": idx, "object": "embedding"})
            for idx, embedding in enumerate(iter_items(subscript(_predictions, "embeddings")))
        ],
        usage=usage,
        hidden_params={**(get_hidden_params(model_response) or {})},
        item_usage=_per_item_usage(input, usage, resolved_files or {}, model, audio_track_extraction),
    )
