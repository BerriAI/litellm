import base64
import io
import itertools
import json
import os
import re
import time
import unicodedata
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from functools import lru_cache, partial, reduce
from types import MappingProxyType
from typing import IO, Final, TypeAlias, TypedDict, TypeVar
from urllib.parse import quote, unquote

import httpx
from httpx import Headers, Response
from openai.types.file_deleted import FileDeleted
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, Required, assert_never

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import DEFAULT_CHAT_COMPLETION_PARAM_VALUES, RESPONSE_FORMAT_TOOL_NAME
from litellm.exceptions import UnsupportedParamsError
from litellm.files.types import FileContentStreamingResult
from litellm.files.utils import FilesAPIUtils
from litellm.litellm_core_utils.cloud_storage_security import (
    VERTEX_AI_MANAGED_GCS_PREFIX,
    build_managed_cloud_object_name,
    encode_gcs_object_name_for_url,
    sanitize_cloud_object_path,
    should_allow_legacy_cloud_file_ids,
    split_configured_cloud_bucket_name,
    validate_managed_cloud_file_id,
)
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    as_object_list,
    as_str_mapping,
    iter_items,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.prompt_templates.common_utils import JSON_SCHEMA_KEPT_REF_SIBLINGS, defs_unpacked
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    extract_file_data,
    extract_file_metadata,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import links_image_url_or_file_data_starting_with
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import string_field
from litellm.litellm_core_utils.tool_fields import hosted_mcp_batch_row_remedy, tool_params_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.chat.transformation import ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY
from litellm.llms.base_llm.base_utils import map_developer_role_to_system_role
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.files.batch_records import (
    responses_batch_body_to_chat_body,
    row_or_deployment_drop_params,
)
from litellm.llms.base_llm.files.transformation import (
    BaseFilesConfig,
    BaseFileUploadStream,
    LiteLLMLoggingObj,
)
from litellm.llms.vertex_ai.batches.transformation import (
    VERTEX_ANTHROPIC_VERSION,
    as_json_object,
    is_vertex_anthropic_batch_model,
    is_vertex_anthropic_batch_output_response,
    is_vertex_anthropic_batch_output_row,
    vertex_embedding_prompt_token_count,
)
from litellm.llms.vertex_ai.common_utils import (
    convert_vertex_datetime_to_openai_datetime,
    get_vertex_ai_fine_tuned_endpoint_id,
)
from litellm.llms.vertex_ai.files.batch_json_schema_branches import (
    UnloadableJsonSchema,
    json_schema_with_branch_keys_aligned,
)
from litellm.llms.vertex_ai.gemini.transformation import (
    openai_messages_may_need_sync_media_fetch,
    transform_request_body,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VERTEX_SHARED_REQUEST_TIERS,
    VertexGeminiConfig,
    malformed_without_output_message,
    requests_audio_mime_type,
)
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
    embed_content_config_fields,
    inputs_per_embedding,
    transform_openai_input_gemini_embed_content,
    vertex_batch_row_audio_track_extraction_enabled,
)
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig
from litellm.types.files import StreamingMediaUploadConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    BatchInputFormat,
    CreateFileRequest,
    FileContent,
    FileContentRequest,
    FileTypes,
    HttpxBinaryResponseContent,
    OpenAICreateFileRequestOptionalParams,
    OpenAIFileObject,
    OpenAIFilesPurpose,
    PathLike,
)
from litellm.types.llms.vertex_ai import GcsBucketResponse
from litellm.types.utils import (
    Embedding,
    EmbeddingResponse,
    LlmProviders,
    ModelResponse,
    Usage,
)
from litellm.utils import get_non_default_completion_params, get_optional_params

from ..common_utils import VertexAIError
from ..vertex_llm_base import VertexBase
from .batch_json_schema_merge import BatchJsonSchemaMerge

_GCP_LABEL_VALUE_MAX_LEN: Final = 63
_CUSTOM_ID_LABEL_PREFIX: Final = "id-"
_CUSTOM_ID_RAW_LABEL_PREFIX: Final = "b32_"
_VERTEX_BATCH_KEY_FIELD: Final = "key"
_MANAGED_GCS_MODEL_PATH_PATTERN: Final = re.compile(r"publishers/[^/]+/models/([^/?]+)")
_PUBLISHER_MODEL_PATH_PATTERN: Final = re.compile(r"publishers/[^/]+/models/")
_EMBED_REQUEST_FIELD_BY_GEMINI_PARAM: Final = (
    ("outputDimensionality", "output_dimensionality"),
    ("taskType", "task_type"),
    ("title", "title"),
)
_EMBED_CONTENT_CONFIG_REQUEST_FIELD_BY_GEMINI_PARAM: Final = (
    ("documentOcr", "document_ocr"),
    ("audioTrackExtraction", "audio_track_extraction"),
    ("autoTruncate", "auto_truncate"),
)
_VERTEX_BATCH_FANNED_OUT_KEY_PATTERN: Final = re.compile(r"(?P<custom_id>[^#]*)#(?P<index>\d+)/(?P<total>\d+)")
_JSONL_NEWLINE: Final = b"\n"
_BATCH_OUTPUT_FIRST_ROW_PEEK_LIMIT_BYTES: Final = 32 * 1024 * 1024
_PASSTHROUGH_MANAGED_GCS_PREFIX: Final = f"{VERTEX_AI_MANAGED_GCS_PREFIX}passthrough/"
_RAW_UPLOAD_CHUNK_BYTES: Final = 1024 * 1024
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_SCHEMA_ANNOTATIONS: Final = frozenset({"$schema", "$id", "$comment", "$anchor"})
_JSON_SCHEMA_LITERAL_KEYWORDS: Final = frozenset({"const", "default", "enum", "example", "examples"})
_JSON_SCHEMA_NAMED_SCHEMA_KEYWORDS: Final = frozenset(
    {"properties", "patternProperties", "dependentSchemas", "definitions", "$defs"}
)
_INLINABLE_JSON_SCHEMA_REF: Final = re.compile(r"#/(\$defs|definitions)/[^/]+")
_INLINED_REF_SIBLINGS: Final = JSON_SCHEMA_KEPT_REF_SIBLINGS | frozenset({"$ref", "$defs", "definitions"})
_JSON_SCHEMA_REF_KEYS: Final = frozenset({"$ref", "$defs"})
_JSON_SCHEMA_INLINING_KEYS: Final = _JSON_SCHEMA_REF_KEYS | frozenset({"definitions"})
_EMPTY_JSON_SCHEMA: Final[Mapping[str, object]] = MappingProxyType({})
_BIGQUERY_COLUMN_NAME_SYMBOLS: Final = frozenset("&%=+:'<>#|")
_BIGQUERY_COLUMN_NAME_CATEGORIES: Final = frozenset({"Pc", "Pd"})
_BIGQUERY_COLUMN_NAME_CATEGORY_GROUPS: Final = frozenset({"L", "M", "N"})
_BIGQUERY_COLUMN_NAME_MAX_LENGTH: Final = 300
_BIGQUERY_MAX_NESTED_LEVELS: Final = 15
_BIGQUERY_RESERVED_COLUMN_NAME_PREFIXES: Final = (
    "_PARTITION",
    "_TABLE_",
    "_FILE_",
    "_ROW_TIMESTAMP",
    "__ROOT__",
    "_COLIDENTIFIER",
    "__DREMEL_PK_MERGED_STRUCT_",
    "_CHANGE_TYPE",
    "_CHANGE_TIMESTAMP",
    "_ADJUSTED_CHANGE_TIMESTAMP",
    "_CHANGE_SEQUENCE_NUMBER",
)
_Node = TypeVar("_Node")
_ColumnPath: TypeAlias = tuple[str, ...]
_Columns: TypeAlias = Mapping[_ColumnPath, frozenset[str]]
_JSON_CONTAINER_TYPES: Final = (dict, list, MappingProxyType)
_VERTEX_REQUEST_COLUMN_PATH: Final = ("request",)
_JSON_SCHEMA_COLUMN_PATH: Final = (*_VERTEX_REQUEST_COLUMN_PATH, "generation_config", "response_json_schema")
_RESPONSE_FORMAT_SCHEMA_COLUMN_PATH: Final = (
    *_VERTEX_REQUEST_COLUMN_PATH,
    "generationConfig",
    "responseFormat",
    "text",
    "schema",
)
_MAX_TRACKED_BATCH_COLUMNS: Final = 10_000
_MAX_BATCH_LINE_PROBLEMS: Final = 10
_MAX_LISTED_LINES_PER_PROBLEM: Final = 10
_MAX_LISTED_KEYS: Final = 10


class _GcsObjectMetadataJson(TypedDict, total=False):
    purpose: ReadOnly[OpenAIFilesPurpose]


class _GcsObjectJson(TypedDict, total=False):
    id: ReadOnly[str]
    name: ReadOnly[str]
    size: ReadOnly[str]
    timeCreated: ReadOnly[str]
    metadata: ReadOnly[_GcsObjectMetadataJson]


class _VertexBatchRowRequest(TypedDict, total=False):
    labels: ReadOnly[Mapping[str, object]]


class _VertexBatchRowResponse(TypedDict, total=False):
    modelVersion: ReadOnly[str]


class _VertexBatchRow(TypedDict, total=False):
    request: ReadOnly[_VertexBatchRowRequest]
    response: ReadOnly[_VertexBatchRowResponse]
    status: ReadOnly[str]
    processed_time: ReadOnly[str]


class _VertexEmbeddingVector(TypedDict):
    values: ReadOnly[list[float]]


class _VertexEmbeddingUsageMetadata(TypedDict, total=False):
    promptTokenCount: ReadOnly[int]


class _VertexEmbeddingResponse(TypedDict, total=False):
    embedding: ReadOnly[Required[_VertexEmbeddingVector]]
    usageMetadata: ReadOnly[_VertexEmbeddingUsageMetadata]
    tokenCount: ReadOnly[int]


class _VertexEmbeddingBatchRow(TypedDict, total=False):
    key: ReadOnly[str]
    request: ReadOnly[Mapping[str, object]]
    status: ReadOnly[Required[str]]
    response: ReadOnly[Required[_VertexEmbeddingResponse]]


class _OpenAIBatchOutputError(TypedDict):
    code: ReadOnly[str]
    message: ReadOnly[str]


class _OpenAIBatchOutputResponse(TypedDict):
    status_code: ReadOnly[int]
    request_id: ReadOnly[object]
    body: ReadOnly[Mapping[str, object]]


class _OpenAIBatchOutputRow(TypedDict):
    id: ReadOnly[str]
    custom_id: ReadOnly[str]
    response: ReadOnly[_OpenAIBatchOutputResponse | None]
    error: ReadOnly[_OpenAIBatchOutputError | None]


def _sanitize_gcp_label_value(value: str) -> str:
    """
    Sanitize a string to meet GCP label value constraints.

    GCP label values must:
    - Be lowercase
    - Contain only letters, numbers, underscores, and hyphens
    - Be max 63 characters

    Args:
        value: The string to sanitize

    Returns:
        A sanitized string that meets GCP label constraints
    """
    sanitized: Final = re.sub(r"[^a-z0-9_-]", "_", value.lower())
    return sanitized[:_GCP_LABEL_VALUE_MAX_LEN]


def _encode_gcp_label_value_chunks(value: str) -> list[str]:
    """Encode arbitrary text across one or more GCP-label-safe values."""
    max_encoded_len: Final = _GCP_LABEL_VALUE_MAX_LEN - len(_CUSTOM_ID_RAW_LABEL_PREFIX)
    encoded: Final = base64.b32encode(value.encode("utf-8")).decode("ascii").rstrip("=").lower()
    return [
        f"{_CUSTOM_ID_RAW_LABEL_PREFIX}{encoded[i : i + max_encoded_len]}"
        for i in range(0, len(encoded), max_encoded_len)
    ] or [_CUSTOM_ID_RAW_LABEL_PREFIX]


def _decode_gcp_label_value_chunks(values: list[str]) -> str | None:
    """Decode values produced by _encode_gcp_label_value_chunks."""
    encoded_parts: Final[list[str]] = []
    for value in values:
        if not value.startswith(_CUSTOM_ID_RAW_LABEL_PREFIX):
            return None
        encoded_parts.append(value[len(_CUSTOM_ID_RAW_LABEL_PREFIX) :])
    encoded: Final = "".join(encoded_parts).upper()
    padding: Final = "=" * (-len(encoded) % 8)
    try:
        return base64.b32decode(encoded + padding).decode("utf-8")
    except Exception:
        return None


def _set_litellm_batch_custom_id_labels(labels: dict[str, str], custom_id: object) -> None:
    """
    Store OpenAI batch custom_id for Vertex batch correlation.

    ``litellm_custom_id`` is GCP-label-safe (may alter casing and characters).
    ``litellm_custom_id_raw`` encodes the original string for
    round-trip correlation in batch output transforms.

    Vertex loads the file through BigQuery, which types a quoted value such as "1", "true" or "2026-01-31" as a
    number, boolean or date, and a label map holding one fails the row, so the readable label keeps an ``id-`` prefix.
    """
    custom_id_str: Final = str(custom_id)
    labels["litellm_custom_id"] = _sanitize_gcp_label_value(f"{_CUSTOM_ID_LABEL_PREFIX}{custom_id_str}")
    raw_label_chunks: Final = _encode_gcp_label_value_chunks(custom_id_str)
    labels["litellm_custom_id_raw"] = raw_label_chunks[0]
    for index, raw_label_chunk in enumerate(raw_label_chunks[1:], start=1):
        labels[f"litellm_custom_id_raw_{index}"] = raw_label_chunk


def _get_litellm_batch_custom_id(vertex_output_row: Mapping[str, object]) -> str:
    """
    Resolve the OpenAI `custom_id` for a Vertex batch output row.

    Claude rows carry it in their own top-level `custom_id` field and embedding rows in
    the top-level `key` field that Vertex echoes back; `generateContent` rows have no
    such field, so it is smuggled through request labels instead (see
    `_set_litellm_batch_custom_id_labels`).
    """
    anthropic_custom_id: Final = vertex_output_row.get("custom_id")
    if anthropic_custom_id is not None:
        return str(anthropic_custom_id)
    key = vertex_output_row.get(_VERTEX_BATCH_KEY_FIELD)
    if key is not None:
        return unquote(str(key))
    request_data = vertex_output_row.get("request")
    labels = request_data.get("labels") if isinstance(request_data, Mapping) else None
    return _get_litellm_batch_custom_id_from_labels(labels)


def _get_litellm_batch_custom_id_from_labels(labels: Mapping[str, object] | None) -> str:
    """
    Prefer encoded custom_id when present (see _set_litellm_batch_custom_id_labels).

    Vertex echoes a null for every label key another row in the file set, so only string values count.
    """
    if not labels:
        return "unknown"
    raw: Final = labels.get("litellm_custom_id_raw")
    if isinstance(raw, str) and raw:
        chunk_prefix: Final = "litellm_custom_id_raw_"
        indexed_chunks: Final = sorted(
            (int(key[len(chunk_prefix) :]), value)
            for key, value in labels.items()
            if key.startswith(chunk_prefix) and key[len(chunk_prefix) :].isdigit() and isinstance(value, str)
        )
        decoded: Final = _decode_gcp_label_value_chunks(
            [raw, *(raw_label_chunk for _, raw_label_chunk in indexed_chunks)]
        )
        return raw if decoded is None else decoded
    readable: Final = labels.get("litellm_custom_id")
    return "unknown" if readable is None else str(readable)


def _is_vertex_embeddings_batch_output_row(vertex_output_row: Mapping[str, object]) -> bool:
    """
    Whether a Vertex batch output row came from an `EmbedContentRequest`.

    Successful rows hold the vector under `response.embedding.values`; failed rows only
    carry `status`, so they are recognized from the singular `content` that the
    embeddings request shape echoes back.
    """
    if "request" not in vertex_output_row:
        return False
    response = vertex_output_row.get("response")
    if isinstance(response, dict) and isinstance(response.get("embedding"), dict):
        return True
    request_data = vertex_output_row.get("request")
    return bool(vertex_output_row.get("status")) and isinstance(request_data, dict) and "content" in request_data


def _is_vertex_generate_content_batch_output_row(vertex_output_row: Mapping[str, object]) -> bool:
    """
    Whether a Vertex batch output row came from a `GenerateContentRequest`. Anything
    else (a plain JSON line, an OpenAI batch row) is not a Vertex batch output.
    """
    if not (
        "request" in vertex_output_row and "response" in vertex_output_row and "processed_time" in vertex_output_row
    ):
        return False
    response: Final = vertex_output_row.get("response")
    return (isinstance(response, dict) and ("candidates" in response or "promptFeedback" in response)) or bool(
        vertex_output_row.get("status")
    )


def _is_vertex_chat_batch_output_row(vertex_output_row: Mapping[str, object]) -> bool:
    return _is_vertex_generate_content_batch_output_row(vertex_output_row) or is_vertex_anthropic_batch_output_row(
        vertex_output_row
    )


def _try_parse_vertex_batch_output_row(line: bytes) -> _VertexBatchRow | None:
    try:
        row: Final = _parse_vertex_batch_output_row(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return row if isinstance(row, dict) else None


def _first_non_empty_jsonl_line(lines: Iterable[bytes]) -> bytes | None:
    return next((stripped for line in lines if (stripped := line.strip())), None)


async def _peek_first_jsonl_line(
    chunks: AsyncGenerator[bytes, None],
    *,
    peek_limit_bytes: int,
) -> tuple[bytes | None, bytes]:
    """
    Reads from `chunks` until the first non-empty line is complete, returning it with
    everything read so far so the caller can replay the bytes. Stops peeking once the
    buffered prefix exceeds `peek_limit_bytes` without a newline, so a large file that
    is not JSONL is never buffered in full.
    """
    buffered: bytes = b""  # rebind-ok: accumulates the prefix read while looking for the first newline
    async for chunk in chunks:
        buffered = buffered + chunk
        first_line = _first_non_empty_jsonl_line(buffered.split(_JSONL_NEWLINE)[:-1])
        if first_line is not None:
            return first_line, buffered
        if len(buffered) > peek_limit_bytes:
            return None, buffered
    return _first_non_empty_jsonl_line(buffered.split(_JSONL_NEWLINE)), buffered


async def _prepend_bytes(prefix: bytes, chunks: AsyncGenerator[bytes, None]) -> AsyncGenerator[bytes, None]:
    async with aclosing(chunks):
        if prefix:
            yield prefix
        async for chunk in chunks:
            yield chunk


async def _aiter_jsonl_lines(chunks: AsyncGenerator[bytes, None]) -> AsyncGenerator[bytes, None]:
    """Yields stripped, non-empty JSONL lines from a byte stream, holding at most one partial line."""
    pending: bytes = b""  # rebind-ok: carries the partial trailing line over to the next chunk
    async with aclosing(chunks):
        async for chunk in chunks:
            *complete_lines, pending = (pending + chunk).split(_JSONL_NEWLINE)
            for line in complete_lines:
                if stripped := line.strip():
                    yield stripped
    if tail := pending.strip():
        yield tail


async def _aiter_single_chunk(content: bytes) -> AsyncGenerator[bytes, None]:
    yield content


async def _aread_all(chunks: AsyncGenerator[bytes, None]) -> bytes:
    async with aclosing(chunks):
        return b"".join(tuple([chunk async for chunk in chunks]))


def _headers_without_content_length(headers: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType({key: value for key, value in headers.items() if key.lower() != "content-length"})


@dataclass(frozen=True, slots=True)
class _VertexBatchOutputRowTransformContext:
    vertex_gemini_config: VertexGeminiConfig
    logging_obj: Logging
    mock_httpx_response: httpx.Response


def _new_vertex_batch_output_row_transform_context() -> _VertexBatchOutputRowTransformContext:
    batch_transform_logging_obj: Final = Logging(
        model="",
        messages=[],
        stream=False,
        call_type="batch_transform",
        start_time=time.time(),
        litellm_call_id="",
        function_id="",
    )
    batch_transform_logging_obj.optional_params = {}
    return _VertexBatchOutputRowTransformContext(
        vertex_gemini_config=VertexGeminiConfig(),
        logging_obj=batch_transform_logging_obj,
        mock_httpx_response=httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            request=httpx.Request(method="POST", url="https://example.com"),
        ),
    )


def _openai_batch_output_row(
    custom_id: str,
    body: Mapping[str, object] | None = None,
    error_code: str | None = None,
    error_message: str = "",
) -> _OpenAIBatchOutputRow:
    """
    One row of an OpenAI batch output file. Per the OpenAI Batch spec, failed rows set
    `response` to null and populate `error` instead.
    """
    return {
        "id": f"batch_req_{uuid.uuid4()}",
        "custom_id": custom_id,
        "response": None
        if body is None
        else {
            "status_code": 200,
            "request_id": body.get("id", ""),
            "body": body,
        },
        "error": None if error_code is None else {"code": error_code, "message": error_message},
    }


def _openai_batch_http_error_row(
    custom_id: str, response: Mapping[str, object], error: _OpenAIBatchOutputError
) -> _OpenAIBatchOutputRow:
    """
    A row for a request the provider ran and billed but that failed, in OpenAI's shape for an HTTP error:
    `response.status_code` 500 with the error and the billed `usage` in `response.body`, and `error` null.
    """
    return {
        "id": f"batch_req_{uuid.uuid4()}",
        "custom_id": custom_id,
        "response": {
            "status_code": 500,
            "request_id": response.get("id", ""),
            "body": {"error": error, "model": response.get("model"), "usage": response.get("usage")},
        },
        "error": None,
    }


def _vertex_anthropic_batch_output_row_to_openai(
    custom_id: str,
    response: object,
    mock_httpx_response: httpx.Response,
) -> _OpenAIBatchOutputRow:
    """
    One OpenAI batch output row from a Vertex Claude row's Anthropic `message` response
    """
    anthropic_response: Final = as_json_object(response)
    if anthropic_response is None or not is_vertex_anthropic_batch_output_response(anthropic_response):
        return _openai_batch_output_row(
            custom_id=custom_id,
            error_code="vertex_ai_error",
            error_message="Claude batch row has no message response",
        )
    try:
        model_response: Final = VertexAIAnthropicConfig().transform_parsed_response(
            completion_response=dict(anthropic_response),
            raw_response=mock_httpx_response,
            model_response=ModelResponse(),
            json_mode=True,
        )
    except Exception as e:  # noqa: BLE001  # one malformed row must fail alone, not the whole output file
        return _openai_batch_output_row(
            custom_id=custom_id,
            error_code="transformation_error",
            error_message=f"Failed to transform response: {e}",
        )
    return _openai_batch_output_row(custom_id=custom_id, body=model_response.model_dump())


def _split_vertex_batch_key(vertex_output_row: Mapping[str, object]) -> tuple[str, int, int]:
    """
    Resolve `(custom_id, index within that custom_id, group size)` for a Vertex batch
    output row.

    A `/v1/embeddings` entry whose `input` is an array fans out into one Vertex row per
    element, tagged `<percent-encoded custom_id>#<index>/<total>` (see
    `_vertex_batch_embeddings_key`), so the rows can be reassembled into a single OpenAI
    response.
    """
    key = vertex_output_row.get(_VERTEX_BATCH_KEY_FIELD)
    if key is None:
        return _get_litellm_batch_custom_id(vertex_output_row), 0, 1
    match = _VERTEX_BATCH_FANNED_OUT_KEY_PATTERN.fullmatch(str(key))
    if match is None:
        return unquote(str(key)), 0, 1
    return unquote(match["custom_id"]), int(match["index"]), int(match["total"])


def vertex_batch_row_custom_id(vertex_row: Mapping[str, object]) -> str | None:
    """The OpenAI `custom_id` a Vertex batch input or output row was written for, or None when it carries none."""
    request_data: Final = vertex_row.get("request")
    has_labels: Final = isinstance(request_data, Mapping) and "labels" in request_data
    if vertex_row.get(_VERTEX_BATCH_KEY_FIELD) is None and not has_labels:
        return None
    return _split_vertex_batch_key(vertex_row)[0]


def _vertex_embeddings_rows_to_openai_batch_output_row(
    custom_id: str,
    vertex_output_rows: tuple[_VertexEmbeddingBatchRow, ...],
    element_indices: tuple[int, ...],
    element_count: int,
    model: str | None,
) -> _OpenAIBatchOutputRow:
    """
    Transforms the Vertex Gemini Embedding batch output rows belonging to one OpenAI
    batch entry into an OpenAI batch output row holding an `/v1/embeddings` response.

    Example Vertex jsonl
    {"key": "id_1", "request": {...}, "response": {"embedding": {"values": [-0.015, 0.024]}, "usageMetadata": {"promptTokenCount": 2}}}

    An entry that asked for several embeddings at once maps to several rows here, which
    become the indexed elements of a single `data` array. One failed or missing element
    fails the whole entry, since an OpenAI batch row is either a response or an error and
    a partial `data` array would silently shift the remaining embeddings onto the wrong
    input positions. Rows carry no `modelVersion`, so the model comes from the batch they
    belong to.
    """
    status = next((row["status"] for row in vertex_output_rows if row.get("status")), "")
    if status:
        return _openai_batch_output_row(
            custom_id=custom_id,
            error_code="vertex_ai_error",
            error_message=status,
        )

    if element_indices != tuple(range(element_count)):
        return _openai_batch_output_row(
            custom_id=custom_id,
            error_code="vertex_ai_error",
            error_message=(
                f"Vertex returned embeddings for input positions {list(element_indices)} "
                f"of the {element_count} requested"
            ),
        )

    responses = tuple(row["response"] for row in vertex_output_rows)
    token_count = sum(vertex_embedding_prompt_token_count(response) for response in responses)
    body = EmbeddingResponse(
        model=model or "",
        data=[
            Embedding(
                embedding=response["embedding"]["values"],
                index=index,
                object="embedding",
            )
            for index, response in enumerate(responses)
        ],
        usage=Usage(prompt_tokens=token_count, total_tokens=token_count),
    ).model_dump()
    return _openai_batch_output_row(custom_id=custom_id, body=body)


def _transform_vertex_embeddings_batch_output_to_openai(
    vertex_output_rows: Iterable[_VertexEmbeddingBatchRow],
    model: str | None,
) -> tuple[_OpenAIBatchOutputRow, ...]:
    """
    Transforms a whole Vertex Gemini Embedding batch output into OpenAI batch output
    rows, one per OpenAI batch entry, in the order the entries first appear.

    Rows are grouped rather than mapped one to one because a single entry can fan out
    into several Vertex rows, and Vertex returns them in arbitrary order.
    """
    keyed_rows = tuple((_split_vertex_batch_key(row), row) for row in vertex_output_rows)
    grouped_rows = {
        custom_id: tuple(group)
        for custom_id, group in itertools.groupby(sorted(keyed_rows, key=lambda kr: kr[0]), key=lambda kr: kr[0][0])
    }
    return tuple(
        _vertex_embeddings_rows_to_openai_batch_output_row(
            custom_id=custom_id,
            vertex_output_rows=tuple(row for _, row in grouped_rows[custom_id]),
            element_indices=tuple(index for (_, index, _), _ in grouped_rows[custom_id]),
            element_count=max(total for (_, _, total), _ in grouped_rows[custom_id]),
            model=model,
        )
        for custom_id in dict.fromkeys(custom_id for (custom_id, _, _), _ in keyed_rows)
    )


def _model_from_managed_gcs_url(url: str) -> str | None:
    """
    Extracts the model from a LiteLLM-managed Vertex batch GCS url.

    Batch inputs and their sibling outputs are stored under
    `.../publishers/google/models/<model>/...`, which is the only place the model of an
    embeddings batch output row can be recovered from; unlike `generateContent`
    responses, embedding rows carry no `modelVersion`.
    """
    match = _MANAGED_GCS_MODEL_PATH_PATTERN.search(unquote(url))
    return match.group(1) if match else None


def is_passthrough_managed_gcs_url(url: str) -> bool:
    decoded_url: Final = unquote(url)
    managed_prefix_start: Final = decoded_url.find(VERTEX_AI_MANAGED_GCS_PREFIX)
    return managed_prefix_start >= 0 and decoded_url.startswith(_PASSTHROUGH_MANAGED_GCS_PREFIX, managed_prefix_start)


def is_passthrough_batch_upload(create_file_data: Mapping[str, object], litellm_params: Mapping[str, object]) -> bool:
    return create_file_data.get("purpose") == "batch" and litellm_params.get("passthrough") is True


def _batch_entry_route_path(openai_entry: Mapping[str, object]) -> str:
    """
    The route an OpenAI batch JSONL line targets, without query string or trailing slash.

    OpenAI puts the target route on each line's `url` (e.g. `/v1/embeddings`); Vertex
    has no equivalent per-line field, so the route decides which Vertex request shape
    the line has to be translated into.
    """
    url: Final = openai_entry.get("url")
    if not isinstance(url, str):
        return ""
    return url.split("?")[0].rstrip("/")


def _is_embeddings_batch_entry(openai_entry: Mapping[str, object]) -> bool:
    path: Final = _batch_entry_route_path(openai_entry)
    return path == "embeddings" or path.endswith("/embeddings")


def _is_responses_batch_entry(openai_entry: Mapping[str, object]) -> bool:
    path: Final = _batch_entry_route_path(openai_entry)
    return path == "responses" or path.endswith("/responses")


def _vertex_batch_embeddings_key(custom_id: str, index: int, total: int) -> str:
    """
    The top-level `key` Vertex echoes back on an embeddings row.

    An entry asking for several embeddings needs several Vertex rows, so its key also
    carries the element index and the group size; `_split_vertex_batch_key` reads them
    back out. The `custom_id` is percent-encoded so that a customer one ending in
    `#<index>/<total>` cannot be mistaken for that tag, which would merge two entries.
    A single row carries the tag too, since Vertex loads the file through BigQuery, which
    types a key column of values such as "007" as numbers and drops the leading zeros.
    """
    return f"{quote(custom_id, safe='')}#{index}/{total}"


def _vertex_embed_content_config(embed_content_request: Mapping[str, object]) -> Mapping[str, object]:
    embed_content_config: Final = embed_content_config_fields(embed_content_request)
    config_fields: Final = {
        request_field: embed_content_config[gemini_param]
        for gemini_param, request_field in _EMBED_CONTENT_CONFIG_REQUEST_FIELD_BY_GEMINI_PARAM
        if gemini_param in embed_content_config
    }
    return {"embed_content_config": config_fields} if config_fields else {}


def _vertex_embeddings_row(key: str | None, embed_content_request: Mapping[str, object]) -> Mapping[str, object]:
    """
    One Vertex Gemini Embedding batch input row.

    The config fields live inside the `EmbedContentRequest` under their snake_case batch
    names, and the OpenAI `custom_id` rides along in the top-level `key` that Vertex
    echoes back.
    """
    request = {
        "content": embed_content_request["content"],
        **{
            request_field: embed_content_request[gemini_param]
            for gemini_param, request_field in _EMBED_REQUEST_FIELD_BY_GEMINI_PARAM
            if gemini_param in embed_content_request
        },
        **_vertex_embed_content_config(embed_content_request),
    }
    if key is None:
        return {"request": request}
    return {_VERTEX_BATCH_KEY_FIELD: key, "request": request}


def _openai_batch_jsonl_entry_to_vertex_embeddings_rows(
    openai_entry: Mapping[str, object],
) -> tuple[Mapping[str, object], ...]:
    """
    Transforms a single OpenAI `/v1/embeddings` batch entry into Vertex Gemini Embedding
    batch rows, one per requested embedding.

    Example Vertex jsonl
    {"key": "id_1", "request": {"content": {"parts": [{"text": "Hello World"}]}, "output_dimensionality": 768, "task_type": "RETRIEVAL_DOCUMENT"}}

    Note that `content` is singular (an `EmbedContentRequest`, not a
    `GenerateContentRequest`) and that the `custom_id` round-trips through the top-level
    `key`. An `EmbedContentRequest` returns exactly one vector, so an entry whose `input`
    is an array fans out into one row per element and is reassembled on the way back.
    An `embed_content_config` sibling of `request` is rejected outright and fails the whole
    batch job, so the config fields go inside the `EmbedContentRequest` itself. The fields
    that only exist on its `embed_content_config` (`document_ocr`, `audio_track_extraction`)
    go in an `embed_content_config` inside `request`, alongside `auto_truncate`.

    API Ref: https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/batch-prediction-genai-embeddings
    """
    openai_request_body = openai_entry.get("body")
    if not isinstance(openai_request_body, dict):
        raise TypeError(
            "`body` on /v1/embeddings batch requests must be a JSON object, but was missing or not an object"
        )
    embedding_input = openai_request_body.get("input")
    if embedding_input is None:
        raise ValueError("`input` is required on /v1/embeddings batch requests, but was not provided")

    elements = inputs_per_embedding(embedding_input)
    if not elements:
        raise ValueError("`input` on /v1/embeddings batch requests must not be empty")

    audio_track_extraction: Final = vertex_batch_row_audio_track_extraction_enabled(
        _JSON_OBJECT.validate_python(openai_request_body)
    )
    embed_content_requests = tuple(
        transform_openai_input_gemini_embed_content(
            input=element,
            model=openai_request_body.get("model", ""),
            optional_params=openai_request_body,
            audio_track_extraction=audio_track_extraction,
        )
        for element in elements
    )
    custom_id = openai_entry.get("custom_id")
    return tuple(
        _vertex_embeddings_row(
            key=None
            if custom_id is None
            else _vertex_batch_embeddings_key(
                custom_id=str(custom_id),
                index=index,
                total=len(embed_content_requests),
            ),
            embed_content_request=embed_content_request,
        )
        for index, embed_content_request in enumerate(embed_content_requests)
    )


_CLAUDE_BATCH_ROW_FIXED_PARAMS: Final = frozenset(
    ("model", "messages", "custom_llm_provider", "drop_params", "stream", "stream_options")
)
_CLAUDE_BATCH_OPENAI_PARAMS: Final = frozenset(DEFAULT_CHAT_COMPLETION_PARAM_VALUES) - {"metadata"}
_CLAUDE_BATCH_DEPLOYMENT_PARAMS: Final = (
    _CLAUDE_BATCH_OPENAI_PARAMS - _CLAUDE_BATCH_ROW_FIXED_PARAMS - {"extra_headers"}
) | {"drop_params"}


def _claude_batch_deployment_params(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {key: value for key, value in litellm_params.items() if key in _CLAUDE_BATCH_DEPLOYMENT_PARAMS}
    )


def _names_the_response_format_tool(tool: object) -> bool:
    match tool:
        case {"function": {"name": str(name)}}:
            return name == RESPONSE_FORMAT_TOOL_NAME
        case _:
            return False


_CLAUDE_MEDIA_DOWNLOADING_ROLES: Final = frozenset(("user", "tool", "function"))
_CLAUDE_DOWNLOADED_LINK_PREFIX: Final = "http"


def _claude_conversion_downloads_media(messages: Iterable[AllMessageValues]) -> bool:
    return links_image_url_or_file_data_starting_with(
        (message for message in messages if string_field(message, "role") in _CLAUDE_MEDIA_DOWNLOADING_ROLES),
        _CLAUDE_DOWNLOADED_LINK_PREFIX,
    )


def _openai_batch_jsonl_entry_to_vertex_anthropic_row(
    custom_id: object,
    messages: list[AllMessageValues],
    request_params: Mapping[str, object],
    model: str,
    deployment_params: Mapping[str, object],
    fetch_media: bool = True,
) -> "Mapping[str, object] | _UnconvertedMediaBatchLine":
    """
    Transforms an OpenAI chat batch entry into the Anthropic Messages row Vertex batches Claude with,
    `{"custom_id": ..., "request": {"messages": [...], "anthropic_version": "vertex-2023-10-16", "max_tokens": ...}}`
    """
    if custom_id is None:
        raise ValueError("custom_id is required on Claude lines, since Claude output rows are matched back only by it")
    config: Final = VertexAIAnthropicConfig()
    bare_model: Final = model.rsplit("/", 1)[-1]
    params: Final = {**deployment_params, **request_params}
    drop_params: Final = row_or_deployment_drop_params(request_params, deployment_params.get("drop_params"))
    chat_params: Final = tool_params_without_hosted_mcp(
        {
            **get_non_default_completion_params(params),
            **{key: value for key, value in params.items() if key in _CLAUDE_BATCH_OPENAI_PARAMS},
        },
        model=bare_model,
        route="vertex_ai",
        drop_params=drop_params,
        remedy=hosted_mcp_batch_row_remedy(request_params.get("drop_params")),
        handling="drops",
    )
    if any(map(_names_the_response_format_tool, iter_items(chat_params.get("tools") or ()))):
        raise ValueError(
            f"tool name {RESPONSE_FORMAT_TOOL_NAME!r} is reserved for response_format on Claude, "
            "and batch output cannot tell a user tool by that name apart, so rename it"
        )
    optional_params: Final[Mapping[str, object]] = get_optional_params(
        model=bare_model,
        custom_llm_provider="vertex_ai",
        drop_params=drop_params,
        messages=messages,
        **{  # pyright: ignore[reportArgumentType]  # batch JSONL bodies are untyped; get_optional_params checks each param as chat does
            key: value for key, value in chat_params.items() if key not in _CLAUDE_BATCH_ROW_FIXED_PARAMS
        },
    )
    if not fetch_media and _claude_conversion_downloads_media(messages):
        return _UnconvertedMediaBatchLine()
    request_state: Final[dict[str, object]] = {"drop_params": drop_params}
    anthropic_request: Final[Mapping[str, object]] = config.transform_request(
        model=bare_model,
        messages=messages,
        optional_params={
            **{key: value for key, value in optional_params.items() if key not in ("json_mode", "extra_body")},
            "anthropic_version": VERTEX_ANTHROPIC_VERSION,
        },
        litellm_params=request_state,
        headers={},
    )
    renamed_tools: Final = as_str_mapping(request_state.get(ANTHROPIC_TOOL_NAME_REVERSE_MAP_KEY))
    if renamed_tools:
        raise ValueError(
            f"tool names {sorted(map(str, renamed_tools.values()))} must match ^[a-zA-Z0-9_-]{{1,128}}$ for Claude on Vertex, "
            "and batch output cannot map a renamed tool back, so rename these tools"
        )
    extra_body: Final = as_json_object(optional_params.get("extra_body"))
    request: Final[Mapping[str, object]] = (
        anthropic_request
        if extra_body is None
        else config.merge_extra_body(
            extra_body=extra_body, request=anthropic_request, model=bare_model, litellm_params=request_state
        )
    )
    return {"custom_id": str(custom_id), "request": request}


@dataclass(frozen=True, slots=True)
class _SchemaObject:
    pairs: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class _SchemaLiteral:
    value: object


@dataclass(frozen=True, slots=True)
class _NamedSchemas:
    value: object


def _schema_object(pairs: Sequence[tuple[str, object]]) -> _SchemaObject:
    return _SchemaObject(tuple(pairs))


def _bigquery_loadable_literal(value: object) -> object:
    items: Final = as_object_list(value)
    if items is not None:
        return tuple(_SchemaLiteral(item) for item in items)
    if not isinstance(value, _SchemaObject):
        return value
    return {key: _SchemaLiteral(child) for key, child in value.pairs}


def _bigquery_loadable_named_schemas(value: object) -> object:
    return dict(value.pairs) if isinstance(value, _SchemaObject) else value


def _schema_child(key: str, value: object) -> object:
    if key in _JSON_SCHEMA_LITERAL_KEYWORDS:
        return _SchemaLiteral(value)
    if key in _JSON_SCHEMA_NAMED_SCHEMA_KEYWORDS:
        return _NamedSchemas(value)
    return value


def _is_inlinable_json_schema_ref(ref: object) -> bool:
    return isinstance(ref, str) and _INLINABLE_JSON_SCHEMA_REF.fullmatch(ref) is not None


def _inlinable_schema_object(pairs: tuple[tuple[str, object], ...]) -> Mapping[str, object]:
    return {
        key: _schema_child(key, value) for key, value in pairs if key != "$ref" or _is_inlinable_json_schema_ref(value)
    }


def _bigquery_loadable_schema_object(pairs: tuple[tuple[str, object], ...], drop_params: bool) -> Mapping[str, object]:
    return {
        key: _schema_child(key, value)
        for key, value in pairs
        if not (drop_params and key in _JSON_SCHEMA_ANNOTATIONS and isinstance(value, str))
    }


def _walked_schema_node(
    node: _SchemaObject | _SchemaLiteral | _NamedSchemas,
    schema_object: Callable[[tuple[tuple[str, object], ...]], Mapping[str, object]],
) -> object:
    if isinstance(node, _SchemaLiteral):
        return _bigquery_loadable_literal(node.value)
    if isinstance(node, _NamedSchemas):
        return _bigquery_loadable_named_schemas(node.value)
    return schema_object(node.pairs)


def _walked_schema(
    schema_json: str, schema_object: Callable[[tuple[tuple[str, object], ...]], Mapping[str, object]]
) -> Mapping[str, object]:
    schema_tree: Final = _DECODED_JSON.validate_python(json.loads(schema_json, object_pairs_hook=_schema_object))
    return _JSON_OBJECT.validate_python(
        json.loads(json.dumps(schema_tree, default=partial(_walked_schema_node, schema_object=schema_object)))
    )


def _is_bigquery_column_name_character(character: str) -> bool:
    category: Final = unicodedata.category(character)
    return (
        character == " "
        or character in _BIGQUERY_COLUMN_NAME_SYMBOLS
        or category in _BIGQUERY_COLUMN_NAME_CATEGORIES
        or category[0] in _BIGQUERY_COLUMN_NAME_CATEGORY_GROUPS
    )


def _is_bigquery_column_name(name: str) -> bool:
    return 0 < len(name) <= _BIGQUERY_COLUMN_NAME_MAX_LENGTH and _is_bigquery_column_name_spelling(name)


@lru_cache(maxsize=4096)
def _is_bigquery_column_name_spelling(name: str) -> bool:
    return all(map(_is_bigquery_column_name_character, name)) and not name.upper().startswith(
        _BIGQUERY_RESERVED_COLUMN_NAME_PREFIXES
    )


def _next_level(level: tuple[_Node, ...], _: None, children: Callable[[_Node], Sequence[_Node]]) -> tuple[_Node, ...]:
    return tuple(itertools.chain.from_iterable(map(children, level)))


def _breadth_first(root: _Node, children: Callable[[_Node], Sequence[_Node]]) -> Iterator[_Node]:
    levels: Final = itertools.accumulate(
        itertools.repeat(None), partial(_next_level, children=children), initial=(root,)
    )
    return itertools.chain.from_iterable(itertools.takewhile(bool, levels))


def _json_containers_in(entries: Iterable[_Node], values: Iterable[object]) -> Iterator[_Node]:
    return itertools.compress(entries, map(isinstance, values, itertools.repeat(_JSON_CONTAINER_TYPES)))


@dataclass(frozen=True, slots=True)
class _RefusedKeys:
    unnamable: frozenset[str]
    case_duplicates: frozenset[str]


def _case_duplicates_among(keys: frozenset[str]) -> Iterable[str]:
    if len(frozenset(map(str.lower, keys))) == len(keys):
        return ()
    groups: Final = (tuple(group) for _, group in itertools.groupby(sorted(keys, key=str.lower), key=str.lower))
    return itertools.chain.from_iterable(group for group in groups if len(group) > 1)


def _column_keys(node: object, path: _ColumnPath = ()) -> _Columns:
    keys_by_path: Final[dict[_ColumnPath, set[str]]] = {}  # mutable-ok: one set per path, per-key tuples ran 2x slower
    pending: Final[list[tuple[_ColumnPath, object]]] = [(path, node)]  # mutable-ok: same
    while pending:
        at, value = pending.pop()
        mapping = as_str_mapping(value)
        if mapping is None:
            items = as_object_list(value) or ()
            pending.extend(zip(itertools.repeat(at), _json_containers_in(items, items)))
            continue
        keys_by_path.setdefault(at, set()).update(mapping)
        pending.extend(((*at, key), child) for key, child in _json_containers_in(mapping.items(), mapping.values()))
    return MappingProxyType({at: frozenset(keys) for at, keys in keys_by_path.items()})


def _refused_keys(columns: _Columns) -> _RefusedKeys:
    names: Final = frozenset(itertools.chain.from_iterable(columns.values()))
    case_duplicates: Final = (
        ()
        if len(frozenset(map(str.lower, names))) == len(names)
        else itertools.chain.from_iterable(map(_case_duplicates_among, columns.values()))
    )
    return _RefusedKeys(
        unnamable=frozenset(itertools.filterfalse(_is_bigquery_column_name, names)),
        case_duplicates=frozenset(case_duplicates),
    )


def _bigquery_refused_keys(node: object) -> _RefusedKeys:
    return _refused_keys(_column_keys(node))


def _schema_keyword_children(key: str, value: object) -> Sequence[object]:
    if key in _JSON_SCHEMA_LITERAL_KEYWORDS:
        return ()
    named: Final = as_str_mapping(value) if key in _JSON_SCHEMA_NAMED_SCHEMA_KEYWORDS else None
    return (value,) if named is None else tuple(named.values())


def _schema_position_children(node: object) -> Sequence[object]:
    mapping: Final = as_str_mapping(node)
    if mapping is None:
        return as_object_list(node) or ()
    return tuple(itertools.chain.from_iterable(itertools.starmap(_schema_keyword_children, mapping.items())))


def _schema_objects(json_schema: object) -> tuple[Mapping[str, object], ...]:
    nodes: Final = _breadth_first(json_schema, _schema_position_children)
    return tuple(mapping for mapping in map(as_str_mapping, nodes) if mapping is not None)


def _literal_values(schema_object: Mapping[str, object]) -> Iterator[object]:
    return (value for key, value in schema_object.items() if key in _JSON_SCHEMA_LITERAL_KEYWORDS)


def _shown_ref(ref: object) -> str:
    return ref if isinstance(ref, str) else json.dumps(ref)


def _keys_dropped_beside_a_ref(schema_object: Mapping[str, object]) -> Iterator[str]:
    return (key for key in schema_object if key not in _INLINED_REF_SIBLINGS)


def _json_schema_ref_problems(schema_objects: Sequence[Mapping[str, object]], drop_params: bool) -> tuple[str, ...]:
    with_refs: Final = tuple(schema_object for schema_object in schema_objects if "$ref" in schema_object)
    refused_refs: Final = sorted(
        frozenset(_shown_ref(node["$ref"]) for node in with_refs if not _is_inlinable_json_schema_ref(node["$ref"]))
    )
    inlined: Final = (node for node in with_refs if _is_inlinable_json_schema_ref(node["$ref"]))
    dropped: Final = (
        ()
        if drop_params
        else sorted(frozenset(itertools.chain.from_iterable(map(_keys_dropped_beside_a_ref, inlined))))
    )
    problems: Final = (
        (
            f"json_schema refs {_listed_keys(refused_refs)} cannot go in a Vertex AI batch, "
            "because only refs of the form #/$defs/<name> are inlined and BigQuery column names cannot hold '$'"
            if refused_refs
            else ""
        ),
        (
            f"json_schema keys {_listed_keys(dropped)} next to a $ref cannot go in a Vertex AI batch, "
            "because the ref is inlined and only annotations and required carry over to its target. "
            "Remove them, or set drop_params to drop them"
            if dropped
            else ""
        ),
    )
    return tuple(problem for problem in problems if problem)


@dataclass(frozen=True, slots=True)
class _LoadableJsonSchema:
    schema: Mapping[str, object]
    columns: _Columns
    refused: _RefusedKeys
    droppable: frozenset[str]
    problems: tuple[str, ...]
    inlined_refs: bool = False


@dataclass(frozen=True, slots=True)
class _RowJsonSchema:
    schema: Mapping[str, object]
    column_path: _ColumnPath


@dataclass(frozen=True, slots=True)
class _UploadedJsonSchema:
    schema: Mapping[str, object]
    column_path: _ColumnPath
    source_json: str


@dataclass(frozen=True, slots=True)
class _SchemalessJsonOutput:
    column_path: _ColumnPath


_JsonOutput: TypeAlias = _UploadedJsonSchema | _SchemalessJsonOutput | None


@dataclass(frozen=True, slots=True)
class _VertexBatchLine:
    rows: tuple[Mapping[str, object], ...]
    columns: tuple[_Columns, ...] = ()
    json_schema: _JsonOutput = None


@dataclass(frozen=True, slots=True)
class _UnloadableVertexBatchLine:
    problem: str
    columns: tuple[_Columns, ...]
    json_schema: _JsonOutput = None


@dataclass(frozen=True, slots=True)
class _UnconvertedMediaBatchLine:
    pass


_NO_JSON_SCHEMA: Final = _LoadableJsonSchema(
    schema=_EMPTY_JSON_SCHEMA,
    columns=MappingProxyType({}),
    refused=_RefusedKeys(frozenset(), frozenset()),
    droppable=frozenset(),
    problems=(),
)


def _bigquery_loadable_schema_tree(schema_json: str, drop_params: bool, inlines_refs: bool) -> Mapping[str, object]:
    inlined_json: Final = (
        json.dumps(defs_unpacked(_walked_schema(schema_json, _inlinable_schema_object), keep_ref_siblings=True))
        if inlines_refs
        else schema_json
    )
    return _walked_schema(inlined_json, partial(_bigquery_loadable_schema_object, drop_params=drop_params))


def _with_branch_keys_aligned(loadable: Mapping[str, object]) -> Mapping[str, object]:
    match json_schema_with_branch_keys_aligned(loadable):
        case UnloadableJsonSchema(reason=reason):
            verbose_logger.debug("Vertex AI batch: sending json_schema as is, so its row fails: %s", reason)
            return loadable
        case aligned:
            return aligned


def _loadable_json_schema(schema_json: str, drop_params: bool, column_path: _ColumnPath) -> _LoadableJsonSchema:
    schema_objects: Final = _schema_objects(_DECODED_JSON.validate_python(json.loads(schema_json)))
    literals: Final = itertools.chain.from_iterable(map(_literal_values, schema_objects))
    literal_keys: Final = frozenset(
        itertools.chain.from_iterable(_bigquery_refused_keys(literal).unnamable for literal in literals)
    )
    inlines_refs: Final = any(not _JSON_SCHEMA_INLINING_KEYS.isdisjoint(node) for node in schema_objects)
    loadable: Final = _with_branch_keys_aligned(_bigquery_loadable_schema_tree(schema_json, drop_params, inlines_refs))
    columns: Final = _column_keys(loadable, column_path)
    refused: Final = _refused_keys(columns)
    unnamable: Final = refused.unnamable | literal_keys
    droppable: Final[frozenset[str]] = (
        frozenset()
        if drop_params or not unnamable
        else unnamable
        - literal_keys
        - _bigquery_refused_keys(_bigquery_loadable_schema_tree(schema_json, True, inlines_refs)).unnamable
    )
    return _LoadableJsonSchema(
        schema=loadable,
        columns=columns,
        refused=_RefusedKeys(unnamable=unnamable, case_duplicates=refused.case_duplicates),
        droppable=droppable,
        problems=_json_schema_ref_problems(schema_objects, drop_params),
        inlined_refs=inlines_refs,
    )


def _shown_key(key: str, written: Callable[[str], str]) -> str:
    if len(key) <= _BIGQUERY_COLUMN_NAME_MAX_LENGTH:
        return written(key)
    shown: Final = key[:_BIGQUERY_COLUMN_NAME_MAX_LENGTH]
    return f"{written(shown)} (first {len(shown)} of {len(key)} characters)"


def _listed_key(key: str) -> str:
    return _shown_key(key, repr)


def _listed_in_order(ordered: Sequence[str]) -> str:
    shown: Final = f"[{', '.join(map(_listed_key, ordered[:_MAX_LISTED_KEYS]))}]"
    unlisted: Final = len(ordered) - _MAX_LISTED_KEYS
    return f"{shown} and {unlisted} more" if unlisted > 0 else shown


def _listed_keys(keys: Iterable[str]) -> str:
    return _listed_in_order(sorted(keys))


def _bigquery_refused_keys_message(row: _RefusedKeys, json_schema: _LoadableJsonSchema) -> str:
    unnamable: Final = row.unnamable | json_schema.refused.unnamable
    case_duplicates: Final = row.case_duplicates | json_schema.refused.case_duplicates
    refs_hint: Final = (
        ". Refs into $defs are inlined, so a $ref or $defs left in a json_schema is a recursive ref, a ref to a name "
        "no $defs block defines, a nested $defs block, or a key inside a const, default, enum, or example value"
        if not _JSON_SCHEMA_REF_KEYS.isdisjoint(json_schema.refused.unnamable)
        else ""
    )
    drop_params_hint: Final = (
        f". Remove {_listed_keys(json_schema.droppable)}, or set drop_params to drop them"
        if json_schema.droppable
        else ""
    )
    reasons: Final = (
        *json_schema.problems,
        (
            f"keys {_listed_keys(unnamable)} cannot go in a Vertex AI batch, because BigQuery column names take only "
            "letters, marks, numbers, underscores, dashes, spaces and & % = + : ' < > # |, 1 to "
            f"{_BIGQUERY_COLUMN_NAME_MAX_LENGTH} of them, and no prefix in "
            f"{list(_BIGQUERY_RESERVED_COLUMN_NAME_PREFIXES)} in any case "
            f"(https://cloud.google.com/bigquery/docs/schemas#column_names){refs_hint}{drop_params_hint}"
            if unnamable
            else ""
        ),
        (
            f"keys {_listed_keys(case_duplicates)} cannot go in a Vertex AI batch, because BigQuery column names in "
            "one object, or across the objects of one array, must differ by more than case"
            if case_duplicates
            else ""
        ),
    )
    return ". ".join(reason for reason in reasons if reason)


def _deepest_key_path(columns: Iterable[_Columns]) -> _ColumnPath:
    key_paths: Final = itertools.chain.from_iterable(
        ((*path, min(keys)) for path, keys in row_columns.items() if keys) for row_columns in columns
    )
    return max(key_paths, key=len, default=())


def _bigquery_nesting_message(columns: Iterable[_Columns], json_schema: _LoadableJsonSchema) -> str:
    deepest: Final = _deepest_key_path(columns)
    if len(deepest) <= _BIGQUERY_MAX_NESTED_LEVELS:
        return ""
    refs_hint: Final = (
        ", and a json_schema $ref counts as the $defs entry it points to" if json_schema.inlined_refs else ""
    )
    shown_path: Final = ".".join(_shown_key(key, str) for key in deepest[:_BIGQUERY_MAX_NESTED_LEVELS])
    return (
        f"keys nest {len(deepest)} levels deep under {shown_path}, which cannot "
        f"go in a Vertex AI batch, because BigQuery takes at most {_BIGQUERY_MAX_NESTED_LEVELS} levels of nested "
        f"columns{refs_hint} (https://cloud.google.com/bigquery/docs/nested-repeated)"
    )


def _response_format_text(generation_config: Mapping[str, object]) -> Mapping[str, object] | None:
    response_format: Final = as_str_mapping(generation_config.get("responseFormat"))
    return None if response_format is None else as_str_mapping(response_format.get("text"))


def _response_json_schema(vertex_request_body: Mapping[str, object]) -> _RowJsonSchema | None:
    generation_config: Final = as_str_mapping(vertex_request_body.get("generationConfig"))
    if generation_config is None:
        return None
    if "response_json_schema" in generation_config:
        schema: Final = as_str_mapping(generation_config["response_json_schema"])
        return None if schema is None else _RowJsonSchema(schema, _JSON_SCHEMA_COLUMN_PATH)
    text: Final = _response_format_text(generation_config)
    format_schema: Final = None if text is None else as_str_mapping(text.get("schema"))
    return None if format_schema is None else _RowJsonSchema(format_schema, _RESPONSE_FORMAT_SCHEMA_COLUMN_PATH)


def _with_response_format_schema(
    generation_config: Mapping[str, object], json_schema: Mapping[str, object]
) -> Mapping[str, object]:
    response_format: Final = _JSON_OBJECT.validate_python(generation_config["responseFormat"])
    text: Final = _JSON_OBJECT.validate_python(response_format["text"])
    return {**generation_config, "responseFormat": {**response_format, "text": {**text, "schema": json_schema}}}


def _with_json_schema(
    vertex_request_body: Mapping[str, object], json_schema: Mapping[str, object] | None
) -> Mapping[str, object]:
    generation_config: Final = as_str_mapping(vertex_request_body.get("generationConfig"))
    if generation_config is None:
        return vertex_request_body
    if "response_json_schema" in generation_config:
        return _with_json_schema_config_in_its_own_column(vertex_request_body, generation_config, json_schema)
    if json_schema is None:
        return vertex_request_body
    return {**vertex_request_body, "generationConfig": _with_response_format_schema(generation_config, json_schema)}


def _with_json_schema_config_in_its_own_column(
    vertex_request_body: Mapping[str, object],
    generation_config: Mapping[str, object],
    json_schema: Mapping[str, object] | None,
) -> Mapping[str, object]:
    schema_config: Final = _JSON_OBJECT.validate_python(generation_config)
    return {
        **{key: value for key, value in vertex_request_body.items() if key != "generationConfig"},
        "generation_config": {
            **schema_config,
            "response_json_schema": schema_config["response_json_schema"] if json_schema is None else json_schema,
        },
    }


def _uploaded_json_output(
    vertex_request_body: Mapping[str, object],
    json_schema: _RowJsonSchema | None,
    schema_json: str,
    loadable: _LoadableJsonSchema,
) -> _JsonOutput:
    if json_schema is not None:
        return _UploadedJsonSchema(loadable.schema, json_schema.column_path, schema_json)
    generation_config: Final = as_str_mapping(vertex_request_body.get("generationConfig"))
    text: Final = None if generation_config is None else _response_format_text(generation_config)
    return None if text is None else _SchemalessJsonOutput(_RESPONSE_FORMAT_SCHEMA_COLUMN_PATH)


def _bigquery_loadable_gemini_line(
    vertex_request_body: Mapping[str, object],
    drop_params: bool,
    loadable_json_schema: Callable[[str, bool, _ColumnPath], _LoadableJsonSchema],
) -> _VertexBatchLine | _UnloadableVertexBatchLine:
    """
    Vertex loads a batch file into one BigQuery table where every key of every row is a column, so one key BigQuery
    cannot name fails the whole batch with no error, and the row answers 400 naming every such key instead. Each
    row's `generationConfig` also gains a null for every key another row sets, and `response_json_schema` is a
    `google.protobuf.Value` whose null counts as set and fails the row, so a row with a schema uses the field's
    other proto JSON spelling. The schema's `$defs` are inlined first and its `$` annotations, and keys next to a
    `$ref` that do not carry over to its target, are dropped under drop_params. BigQuery also merges the keys of every
    schema in one `anyOf` (or `oneOf`, `allOf`, `prefixItems`), so a schema missing a key a sibling sets gets an empty
    title, description, readOnly, or nullable, or a copy of a key that does not apply to its type, and otherwise the
    schema goes as is, so only its row fails. A row whose keys nest past BigQuery's 15 levels fails the whole batch
    too, counting `request` as the first level and a json_schema with its `$defs` inlined, so it answers 400 as well.
    """
    json_schema: Final = _response_json_schema(vertex_request_body)
    schema_json: Final = "" if json_schema is None else json.dumps(json_schema.schema)
    loadable: Final = (
        _NO_JSON_SCHEMA
        if json_schema is None
        else loadable_json_schema(schema_json, drop_params, json_schema.column_path)
    )
    without_json_schema: Final = _with_json_schema(
        vertex_request_body, None if json_schema is None else _EMPTY_JSON_SCHEMA
    )
    request_columns: Final = _column_keys(without_json_schema, _VERTEX_REQUEST_COLUMN_PATH)
    columns: Final = (request_columns, loadable.columns)
    messages: Final = (
        _bigquery_refused_keys_message(_refused_keys(request_columns), loadable),
        _bigquery_nesting_message(columns, loadable),
    )
    message: Final = ". ".join(part for part in messages if part)
    uploaded_json_schema: Final = _uploaded_json_output(vertex_request_body, json_schema, schema_json, loadable)
    if message:
        return _UnloadableVertexBatchLine(problem=message, columns=columns, json_schema=uploaded_json_schema)
    request: Final = _with_json_schema(vertex_request_body, None if json_schema is None else loadable.schema)
    return _VertexBatchLine(rows=({"request": request},), columns=columns, json_schema=uploaded_json_schema)


def _openai_batch_jsonl_entry_to_vertex_line(
    openai_entry: Mapping[str, object],
    map_openai_to_vertex_params: Callable[[dict[str, object]], dict[str, object]],
    batch_model: str | None = None,
    deployment_params: Mapping[str, object] = MappingProxyType({}),
    loadable_json_schema: Callable[[str, bool, _ColumnPath], _LoadableJsonSchema] = _loadable_json_schema,
    fetch_media: bool = True,
) -> _VertexBatchLine | _UnloadableVertexBatchLine | _UnconvertedMediaBatchLine:
    """
    Transforms a single OpenAI JSONL batch entry into the Vertex rows it maps to, with the BigQuery columns of a
    Gemini row.

    `batch_model` is the deployment model the batch runs against and wins over the entry's own `body.model`,
    which picks the row shape: Anthropic Messages for Claude, `GenerateContentRequest` otherwise.

    With `fetch_media` off, a line whose conversion would download media or read GCS metadata is not converted.

    jsonl body for vertex is {"request": <request_body>}
    Example Vertex jsonl
    {"request":{"contents": [{"role": "user", "parts": [{"text": "What is the relation between the following video and image samples?"}, {"fileData": {"fileUri": "gs://cloud-samples-data/generative-ai/video/animals.mp4", "mimeType": "video/mp4"}}, {"fileData": {"fileUri": "gs://cloud-samples-data/generative-ai/image/cricket.jpeg", "mimeType": "image/jpeg"}}]}]}}
    """
    entry_body: Final = as_str_mapping(openai_entry.get("body"))
    model: Final = batch_model or (str(entry_body.get("model") or "") if isinstance(entry_body, dict) else "")
    is_anthropic_model: Final = is_vertex_anthropic_batch_model(model)
    if _is_embeddings_batch_entry(openai_entry):
        if is_anthropic_model:
            raise VertexAIError(
                status_code=400,
                message=f"Vertex AI batch embeddings are not supported for Claude models ('{model}')",
            )
        return _VertexBatchLine(rows=_openai_batch_jsonl_entry_to_vertex_embeddings_rows(openai_entry))

    if not isinstance(entry_body, dict):
        raise TypeError("`body` on batch requests must be a JSON object, but was missing or not an object")
    chat_request_body: Final = (
        {
            **responses_batch_body_to_chat_body(
                entry_body,
                custom_llm_provider="vertex_ai",
                drop_params=row_or_deployment_drop_params(entry_body, deployment_params.get("drop_params")),
            ),
            **{key: value for key, value in entry_body.items() if key == "drop_params" and value is not None},
        }
        if _is_responses_batch_entry(openai_entry)
        else entry_body
    )
    chat_messages: Final = map_developer_role_to_system_role(chat_request_body.get("messages", []))
    if not fetch_media and openai_messages_may_need_sync_media_fetch(chat_messages, "vertex_ai", model):
        return _UnconvertedMediaBatchLine()
    if is_anthropic_model:
        claude_row: Final = _openai_batch_jsonl_entry_to_vertex_anthropic_row(
            custom_id=openai_entry.get("custom_id"),
            messages=chat_messages,
            request_params={key: value for key, value in chat_request_body.items() if key not in ("model", "messages")},
            model=model,
            deployment_params=deployment_params,
            fetch_media=fetch_media,
        )
        return (
            claude_row if isinstance(claude_row, _UnconvertedMediaBatchLine) else _VertexBatchLine(rows=(claude_row,))
        )
    drop_params: Final = row_or_deployment_drop_params(entry_body, deployment_params.get("drop_params"))
    vertex_request_body: Final = transform_request_body(
        messages=chat_messages,
        model=chat_request_body.get("model", ""),
        optional_params=map_openai_to_vertex_params(chat_request_body),
        custom_llm_provider="vertex_ai",
        litellm_params={"drop_params": drop_params},
        cached_content=None,
    )

    custom_id: Final[object] = openai_entry.get("custom_id")
    if custom_id is not None:
        if "labels" not in vertex_request_body:
            vertex_request_body["labels"] = {}
        _set_litellm_batch_custom_id_labels(vertex_request_body["labels"], custom_id)

    return _bigquery_loadable_gemini_line(vertex_request_body, drop_params, loadable_json_schema)


def _decode_batch_input_line(lineno: int, raw: str | bytes | bytearray) -> str:
    if isinstance(raw, str):
        return raw.removeprefix("\ufeff")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise VertexAIError(
            status_code=400,
            message=f"Batch input file line {lineno} is not valid UTF-8: {e.reason}",
        ) from e


def _describe_batch_row_error(error: Exception) -> str:
    match error:
        case KeyError():
            return f"missing field {error}"
        case _:
            return str(error)


def _iter_numbered_stripped_lines(raw_lines: Iterable[str | bytes]) -> Iterator[tuple[int, str]]:
    """Decode (when needed), strip trailing whitespace, and drop blank lines from an iterable of lines."""
    for lineno, raw in enumerate(raw_lines, start=1):
        line = _decode_batch_input_line(lineno, raw).rstrip()
        if line:
            yield lineno, line


def _iter_numbered_openai_jsonl_lines(openai_file_content: FileTypes) -> Iterator[tuple[int, str]]:
    """
    Yield non-empty JSONL lines one at a time without materializing the whole
    payload, so peak memory stays bounded regardless of payload size. Mirrors
    ``str.splitlines()`` + ``line.rstrip()`` for ``\\n`` / ``\\r\\n`` delimited
    JSONL, keeping leading whitespace so JSON error columns match the file.
    """
    content: FileTypes | str = openai_file_content
    if isinstance(content, tuple):
        content = content[1]

    if isinstance(content, (bytes, bytearray)):
        # Scan for newlines in place so a large in-memory payload is not copied
        # into a BytesIO just to iterate it line by line.
        newline: Final = ord("\n")
        start, length = 0, len(content)
        lineno: int = 0  # rebind-ok: line counter advances for each streamed chunk
        while start < length:
            idx = content.find(newline, start)
            if idx == -1:
                chunk, start = content[start:], length
            else:
                chunk, start = content[start:idx], idx + 1
            lineno += 1
            line = _decode_batch_input_line(lineno, chunk).rstrip()
            if line:
                yield lineno, line
        return

    if isinstance(content, str):
        yield from _iter_numbered_stripped_lines(io.StringIO(content))
        return

    if isinstance(content, PathLike):
        with open(str(content), "rb") as handle:
            yield from _iter_numbered_stripped_lines(handle)
        return

    if hasattr(content, "read"):
        # The handle is read twice per upload (first-row probe for the GCS
        # object name, then the body stream), so it must rewind to 0. A
        # non-seekable handle would silently resume mid-stream and drop the
        # already-consumed first row, so reject it loudly instead.
        seek: Final = getattr(content, "seek", None)
        if seek is None:
            raise ValueError(
                "Batch upload file handle must be seekable; got a non-seekable "
                "stream. Pass bytes, a path, or a seekable handle."
            )
        try:
            seek(0)
        except (OSError, ValueError) as e:
            raise ValueError(
                "Batch upload file handle must be seekable so it can be re-read "
                "for the GCS object name and the upload body."
            ) from e
        yield from _iter_numbered_stripped_lines(content)
        return

    raise ValueError("Unsupported file content type")


def _iter_openai_jsonl_entries(
    openai_file_content: FileTypes,
) -> Iterator[tuple[int, dict[str, object]]]:
    for lineno, line in _iter_numbered_openai_jsonl_lines(openai_file_content):
        entry = _load_openai_jsonl_row(lineno, line)
        if not isinstance(entry, dict):
            raise VertexAIError(
                status_code=400,
                message=f"Batch input file line {lineno} is not a JSON object",
            )
        yield lineno, entry


def _load_openai_jsonl_row(lineno: int, line: str) -> object:
    try:
        return _DECODED_JSON.validate_python(json.loads(line))
    except json.JSONDecodeError as e:
        raise VertexAIError(
            status_code=400,
            message=f"Batch input file line {lineno} is not valid JSON: {e.msg} at column {e.colno}",
        ) from e
    except (ValueError, RecursionError) as e:
        raise VertexAIError(
            status_code=400,
            message=f"Batch input file line {lineno} could not be parsed: {e}",
        ) from e


def _parse_vertex_batch_output_row(line: str) -> _VertexBatchRow:
    row: Final[_VertexBatchRow] = json.loads(line)
    return row


@dataclass(frozen=True, slots=True)
class _RefusedBatchLine:
    lineno: int
    problem: str
    columns: tuple[_Columns, ...] = ()
    json_schema: _JsonOutput = None


@dataclass(frozen=True, slots=True)
class _StoppedBatchCheck:
    message: str


@dataclass(frozen=True, slots=True)
class _RefusedBatchLines:
    linenos_by_problem: Mapping[str, tuple[int, ...]]
    unlisted: int = 0
    stopped_by: tuple[str, ...] = ()


def _with_refusal(refused: _RefusedBatchLines, refusal: _RefusedBatchLine | _StoppedBatchCheck) -> _RefusedBatchLines:
    match refusal:
        case _StoppedBatchCheck(message=message):
            return replace(refused, stopped_by=(message,))
        case _RefusedBatchLine(lineno=lineno, problem=problem):
            linenos: Final = refused.linenos_by_problem.get(problem, ())
            listed: Final = (
                len(linenos) < _MAX_LISTED_LINES_PER_PROBLEM
                if linenos
                else len(refused.linenos_by_problem) < _MAX_BATCH_LINE_PROBLEMS
            )
            if not listed:
                return replace(refused, unlisted=refused.unlisted + 1)
            return replace(
                refused,
                linenos_by_problem=MappingProxyType({**refused.linenos_by_problem, problem: (*linenos, lineno)}),
            )
        case _:
            assert_never(refusal)


def _refusals_until_the_check_stops(
    lines: Iterator[_VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck],
) -> Iterator[_RefusedBatchLine | _StoppedBatchCheck]:
    try:
        yield from (line for line in lines if not isinstance(line, _VertexBatchLine))
    except VertexAIError as e:
        yield _StoppedBatchCheck(e.message)


def _numbered_lines(linenos: tuple[int, ...]) -> str:
    return f"line {linenos[0]}" if len(linenos) == 1 else f"lines {', '.join(map(str, linenos))}"


def _refused_batch_lines_message(
    first: _RefusedBatchLine | _StoppedBatchCheck,
    rest: Iterator[_VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck],
) -> str:
    refused: Final = reduce(
        _with_refusal,
        itertools.chain((first,), _refusals_until_the_check_stops(rest)),
        _RefusedBatchLines(linenos_by_problem=MappingProxyType({})),
    )
    problems: Final = (
        f"Batch input file {_numbered_lines(linenos)} could not be converted to a Vertex AI request: {problem}"
        for problem, linenos in refused.linenos_by_problem.items()
    )
    unlisted: Final = (
        (f"Batch input file has {refused.unlisted} more lines that could not be converted to a Vertex AI request",)
        if refused.unlisted
        else ()
    )
    return "\n".join((*problems, *unlisted, *refused.stopped_by))


@dataclass(frozen=True, slots=True)
class _FirstSpelling:
    key: str
    lineno: int


@dataclass(frozen=True, slots=True)
class _CaseClash:
    first: _FirstSpelling
    key: str


class _BatchColumnSpellings:
    def __init__(self) -> None:
        self._seen: dict[_ColumnPath, set[str]] = {}  # mutable-ok: one entry per new column, copies would be quadratic
        self._first_spellings: dict[tuple[_ColumnPath, str], _FirstSpelling] = {}  # mutable-ok: same

    def _unseen_at(self, column: tuple[_ColumnPath, frozenset[str]]) -> Iterator[tuple[tuple[_ColumnPath, str], str]]:
        path, keys = column
        unseen: Final = filter(_is_bigquery_column_name, keys.difference(self._seen.get(path, ())))
        return (((path, key.lower()), key) for key in unseen)

    def _is_first_spelling(self, folded: tuple[_ColumnPath, str], key: str) -> bool:
        first: Final = self._first_spellings.get(folded)
        return first is None or first.key == key

    def clashes(self, columns: Iterable[_Columns], lineno: int) -> frozenset[_CaseClash]:
        column_items: Final = itertools.chain.from_iterable(column.items() for column in columns)
        unseen: Final = tuple(itertools.chain.from_iterable(map(self._unseen_at, column_items)))
        clashes: Final = frozenset(
            _CaseClash(self._first_spellings[folded], key)
            for folded, key in unseen
            if not self._is_first_spelling(folded, key)
        )
        spelled_first: Final = (
            (folded, _FirstSpelling(key, lineno)) for folded, key in unseen if self._is_first_spelling(folded, key)
        )
        recorded: Final = tuple(
            itertools.islice(spelled_first, max(0, _MAX_TRACKED_BATCH_COLUMNS - len(self._first_spellings)))
        )
        self._first_spellings.update(recorded)
        for (path, _), first in recorded:
            self._seen.setdefault(path, set()).add(first.key)
        return clashes


@dataclass(frozen=True, slots=True)
class _AcrossBatchLines:
    spellings: _BatchColumnSpellings
    json_schemas: BatchJsonSchemaMerge


def _json_output_clash(json_schemas: BatchJsonSchemaMerge, json_output: _JsonOutput, lineno: int) -> str | None:
    match json_output:
        case None:
            return None
        case _UploadedJsonSchema(schema=schema, column_path=column_path, source_json=source_json):
            return json_schemas.clash_problem(column_path, schema, source_json, lineno)
        case _SchemalessJsonOutput(column_path=column_path):
            return json_schemas.schemaless_problem(column_path, lineno)
        case _:
            assert_never(json_output)


def _case_clash_order(clash: _CaseClash) -> tuple[str, str, str]:
    return (clash.key.casefold(), clash.key, clash.first.key)


def _cross_line_case_clash_problem(clashes: frozenset[_CaseClash]) -> str:
    ordered: Final = sorted(clashes, key=_case_clash_order)
    first_linenos: Final = sorted(frozenset(clash.first.lineno for clash in clashes))
    unlisted: Final = len(first_linenos) - _MAX_LISTED_LINES_PER_PROBLEM
    spelled_on: Final = _numbered_lines(tuple(first_linenos[:_MAX_LISTED_LINES_PER_PROBLEM])) + (
        f" and {unlisted} more" if unlisted > 0 else ""
    )
    return (
        f"keys {_listed_in_order(tuple(clash.key for clash in ordered))} cannot go in a Vertex AI batch, because "
        f"{spelled_on} spelled the same columns {_listed_in_order(tuple(clash.first.key for clash in ordered))}, and "
        "BigQuery column names across the rows of one batch file must differ by more than case"
    )


def _with_cross_line_problems(
    line: _VertexBatchLine | _RefusedBatchLine, lineno: int, problems: tuple[str, ...]
) -> _VertexBatchLine | _RefusedBatchLine:
    if not problems:
        return line
    added: Final = ". ".join(problems)
    match line:
        case _VertexBatchLine():
            return _RefusedBatchLine(lineno, added)
        case _RefusedBatchLine(problem=problem):
            return _RefusedBatchLine(lineno, f"{problem}. {added}")
        case _:
            assert_never(line)


class _OpenAIToVertexBatchUploadStream(BaseFileUploadStream):
    """Streams an OpenAI batch JSONL upload as Vertex-wrapped JSONL one row at a
    time, so the transformed payload is never held in full.

    The transform runs lazily as the HTTP client pulls each chunk, which keeps
    peak memory at one row regardless of how large the batch file is.
    """

    def __init__(
        self,
        openai_file_content: FileTypes,
        map_openai_to_vertex_params: Callable[[dict[str, object]], dict[str, object]],
        batch_model: str | None = None,
        deployment_params: Mapping[str, object] = MappingProxyType({}),
    ) -> None:
        self._openai_file_content = openai_file_content
        self._map_openai_to_vertex_params = map_openai_to_vertex_params
        self._batch_model = batch_model
        self._deployment_params = deployment_params
        self._loadable_json_schema = lru_cache(maxsize=16)(_loadable_json_schema)

    def _vertex_batch_line(
        self, lineno: int, entry: Mapping[str, object], fetch_media: bool
    ) -> _VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck:
        try:
            line: Final = _openai_batch_jsonl_entry_to_vertex_line(
                entry,
                self._map_openai_to_vertex_params,
                batch_model=self._batch_model,
                deployment_params=self._deployment_params,
                loadable_json_schema=self._loadable_json_schema,
                fetch_media=fetch_media,
            )
        except Exception as e:
            raise VertexAIError(
                status_code=400,
                message=f"Batch input file line {lineno} could not be converted to a Vertex AI request: "
                f"{_describe_batch_row_error(e)}",
            ) from e
        match line:
            case _VertexBatchLine():
                return line
            case _UnloadableVertexBatchLine(problem=problem, columns=columns, json_schema=json_schema):
                return _RefusedBatchLine(lineno, problem, columns, json_schema)
            case _UnconvertedMediaBatchLine():
                return _StoppedBatchCheck(
                    f"Batch input file line {lineno} and the lines after it were not checked, "
                    f"because checking line {lineno} would fetch its media"
                )
            case _:
                assert_never(line)

    def _checked_vertex_batch_line(
        self, across_lines: _AcrossBatchLines, lineno: int, entry: Mapping[str, object], fetch_media: bool
    ) -> _VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck:
        line: Final = self._vertex_batch_line(lineno, entry, fetch_media)
        if isinstance(line, _StoppedBatchCheck):
            return line
        case_clashes: Final = across_lines.spellings.clashes(line.columns, lineno)
        merge_clash: Final = _json_output_clash(across_lines.json_schemas, line.json_schema, lineno)
        problems: Final = (
            *((_cross_line_case_clash_problem(case_clashes),) if case_clashes else ()),
            *((merge_clash,) if merge_clash is not None else ()),
        )
        return _with_cross_line_problems(line, lineno, problems)

    def _iter_lines_after_a_refused_line(
        self, across_lines: _AcrossBatchLines, entries: Iterator[tuple[int, Mapping[str, object]]]
    ) -> Iterator[_VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck]:
        checked: Final = (
            self._checked_vertex_batch_line(across_lines, lineno, entry, fetch_media=False) for lineno, entry in entries
        )
        for line in checked:
            yield line
            if isinstance(line, _StoppedBatchCheck):
                return

    def _iter_vertex_batch_lines(self) -> Iterator[_VertexBatchLine | _RefusedBatchLine | _StoppedBatchCheck]:
        across_lines: Final = _AcrossBatchLines(
            spellings=_BatchColumnSpellings(), json_schemas=BatchJsonSchemaMerge(_MAX_TRACKED_BATCH_COLUMNS)
        )
        entries: Final = _iter_openai_jsonl_entries(self._openai_file_content)
        checked: Final = (
            self._checked_vertex_batch_line(across_lines, lineno, entry, fetch_media=True) for lineno, entry in entries
        )
        for line in checked:
            yield line
            if isinstance(line, _RefusedBatchLine):
                yield from self._iter_lines_after_a_refused_line(across_lines, entries)
                return

    def _iter_vertex_rows(self) -> Iterator[Mapping[str, object]]:
        lines: Final = self._iter_vertex_batch_lines()
        for line in lines:
            if not isinstance(line, _VertexBatchLine):
                raise VertexAIError(status_code=400, message=_refused_batch_lines_message(line, lines))
            yield from line.rows

    def _iter_vertex_jsonl_chunks(self) -> Iterator[bytes]:
        rows: Final = (json.dumps(row).encode("utf-8") for row in self._iter_vertex_rows())
        first: Final = next(rows, None)
        if first is None:
            return
        yield first
        yield from (b"\n" + row for row in rows)

    def iter_bytes(self) -> Iterator[bytes]:
        return self._iter_vertex_jsonl_chunks()


def _read_chunk_as_bytes(handle: IO[bytes]) -> bytes:
    chunk: Final[bytes | str] = handle.read(_RAW_UPLOAD_CHUNK_BYTES)
    return chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)


def _iter_raw_file_chunks(file_content: FileTypes) -> Iterator[bytes]:
    content: Final[FileContent | str] = file_content[1] if isinstance(file_content, tuple) else file_content
    if isinstance(content, (bytes, bytearray)):
        yield from (
            bytes(content[offset : offset + _RAW_UPLOAD_CHUNK_BYTES])
            for offset in range(0, len(content), _RAW_UPLOAD_CHUNK_BYTES)
        )
        return
    if isinstance(content, str):
        yield content.encode("utf-8")
        return
    if isinstance(content, PathLike):
        with open(str(content), "rb") as handle:
            yield from iter(lambda: handle.read(_RAW_UPLOAD_CHUNK_BYTES), b"")
        return
    if not hasattr(content, "read"):
        raise ValueError("Unsupported file content type")
    seek: Final = getattr(content, "seek", None)
    if seek is None:
        raise ValueError(
            "Batch upload file handle must be seekable; got a non-seekable "
            "stream. Pass bytes, a path, or a seekable handle."
        )
    seek(0)
    yield from iter(lambda: _read_chunk_as_bytes(content), b"")


class _RawFileUploadStream(BaseFileUploadStream):
    def __init__(self, file_content: FileTypes) -> None:
        self._file_content = file_content

    def iter_bytes(self) -> Iterator[bytes]:
        return _iter_raw_file_chunks(self._file_content)


def _deployment_batch_model(litellm_params: Mapping[str, object]) -> str | None:
    model: Final = litellm_params.get("model")
    return model.removeprefix("vertex_ai/") if isinstance(model, str) and model else None


def _publisher_model_path(raw_model: str) -> str:
    if _PUBLISHER_MODEL_PATH_PATTERN.search(raw_model):
        return raw_model
    publisher: Final = "anthropic" if is_vertex_anthropic_batch_model(raw_model) else "google"
    return f"publishers/{publisher}/models/{raw_model}"


def _managed_batch_object_name(raw_model: str, *, passthrough: bool) -> str:
    endpoint_id: Final = get_vertex_ai_fine_tuned_endpoint_id(raw_model)
    model_path: Final = f"endpoints/{endpoint_id}" if endpoint_id is not None else _publisher_model_path(raw_model)
    prefix: Final = _PASSTHROUGH_MANAGED_GCS_PREFIX if passthrough else VERTEX_AI_MANAGED_GCS_PREFIX
    return f"{prefix}{_safe_managed_model_path(model_path)}/{uuid.uuid4()}"


def _safe_managed_model_path(model_path: str) -> str:
    if not is_vertex_anthropic_batch_model(model_path):
        return sanitize_cloud_object_path(model_path, fallback="model")
    return "@".join(
        sanitize_cloud_object_path(version_part, fallback="model") for version_part in model_path.split("@")
    )


class VertexAIFilesConfig(VertexBase, BaseFilesConfig):
    """
    Config for VertexAI Files
    """

    def __init__(self):
        super().__init__()

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.VERTEX_AI

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        if not api_key:
            api_key, _ = self.get_access_token(
                credentials=litellm_params.get("vertex_credentials"),
                project_id=litellm_params.get("vertex_project"),
            )
            if not api_key:
                raise ValueError("api_key is required")
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _get_gcs_object_name_from_batch_jsonl(
        self,
        openai_jsonl_content: Sequence[Mapping[str, object]],
        deployment_model: str | None = None,
    ) -> str:
        """
        Gets a unique GCS object name for the VertexAI batch prediction job

        named as: litellm-vertex-{model}-{uuid}

        The stored model path decides which Vertex model the batch job later executes against, so
        `deployment_model` (the deployment's own configured model) wins over the user-supplied
        JSONL `body.model`; the JSONL value is only a fallback for direct SDK calls that carry no
        deployment config.

        Fine-tuned Gemini deployments (numeric endpoint ids) are stored under
        `endpoints/<id>` so the batch transformation can round-trip them into a
        `projects/../locations/../endpoints/<id>` batch job model instead of a
        nonexistent publisher model.
        """
        body: Final = openai_jsonl_content[0].get("body")
        body_fields: Final = as_str_mapping(body)
        body_model: Final = body_fields.get("model") if body_fields is not None and isinstance(body, dict) else None
        jsonl_model: Final = body_model if isinstance(body_model, str) else ""
        raw_model: Final = deployment_model.removeprefix("vertex_ai/") if deployment_model else jsonl_model
        return _managed_batch_object_name(raw_model, passthrough=False)

    def _get_passthrough_gcs_object_name(self, deployment_model: str | None) -> str:
        if not deployment_model:
            raise VertexAIError(
                status_code=400,
                message=(
                    "Native Vertex batch passthrough uploads need the deployment model to name the GCS object, "
                    "since native rows carry no model: pass `target_model_names` (proxy) or `model` (SDK)."
                ),
            )
        return _managed_batch_object_name(deployment_model.removeprefix("vertex_ai/"), passthrough=True)

    def get_object_name(
        self,
        file_data: FileTypes,
        purpose: str,
        deployment_model: str | None = None,
        passthrough: bool = False,
    ) -> str:
        """
        Get the object name for the request.

        Reads only the first JSONL entry (streamed) for batch files, so a large
        upload is never materialized just to derive the GCS object name.
        """
        if purpose == "batch" and passthrough:
            return self._get_passthrough_gcs_object_name(deployment_model)
        if purpose == "batch":
            ## 1. If jsonl, derive the object name from the deployment model (or the first entry's)
            first_numbered_entry: Final = next(_iter_openai_jsonl_entries(file_data), None)
            if first_numbered_entry is not None:
                return self._get_gcs_object_name_from_batch_jsonl(
                    [first_numbered_entry[1]], deployment_model=deployment_model
                )

        ## 2. If not jsonl, store under a server-generated managed object name
        filename, _ = extract_file_metadata(file_data)
        return build_managed_cloud_object_name(
            prefix=f"{VERTEX_AI_MANAGED_GCS_PREFIX}uploads/",
            filename=filename,
            fallback_filename="file",
        )

    def _get_configured_bucket_name(self, litellm_params: Mapping[str, object]) -> str:
        configured_bucket_name: Final = litellm_params.get("gcs_bucket_name") or litellm_params.get("bucket_name")
        bucket_name: Final = (
            (configured_bucket_name if isinstance(configured_bucket_name, str) else None)
            or os.getenv("GCS_BATCH_BUCKET_NAME")
            or os.getenv("GCS_BUCKET_NAME")
        )
        if not bucket_name:
            raise ValueError("GCS bucket_name is required")
        return bucket_name

    def get_complete_file_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        data: CreateFileRequest,
    ) -> str:
        """
        Get the complete url for the request
        """
        if data.get("purpose") == "batch" and litellm_params.get("custom_endpoint"):
            raise VertexAIError(
                status_code=400,
                message=(
                    "Vertex AI batch prediction is not supported for `custom_endpoint` deployments. "
                    "The OpenAI-compatible custom endpoint path has no batch surface in LiteLLM; "
                    "remove this deployment from the batch request (e.g. `target_model_names`) or "
                    "use a publisher model / fine-tuned Gemini endpoint instead."
                ),
            )
        bucket_name = self._get_configured_bucket_name(litellm_params)
        bucket_name, object_prefix = split_configured_cloud_bucket_name(bucket_name)
        file_data: Final = data.get("file")
        purpose: Final = data.get("purpose")
        if file_data is None:
            raise ValueError("file is required")
        if purpose is None:
            raise ValueError("purpose is required")
        object_name = self.get_object_name(
            file_data,
            purpose,
            deployment_model=_deployment_batch_model(litellm_params),
            passthrough=is_passthrough_batch_upload(data, litellm_params),
        )
        if object_prefix:
            object_name = f"{object_prefix}/{object_name}"
        encoded_object_name: Final = encode_gcs_object_name_for_url(object_name)
        upload_path: Final = f"upload/storage/v1/b/{bucket_name}/o"
        api_base = api_base or "https://storage.googleapis.com"
        if not api_base:
            raise ValueError("api_base is required")

        return f"{join_api_base(api_base, upload_path)}?uploadType=media&name={encoded_object_name}"

    def get_supported_openai_params(self, model: str) -> list[OpenAICreateFileRequestOptionalParams]:
        return []

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return optional_params

    def _map_openai_to_vertex_params(
        self,
        openai_request_body: dict[str, object],
        deployment_drop_params: object = None,
    ) -> dict[str, object]:
        """
        wrapper to call VertexGeminiConfig.map_openai_params
        """
        config: Final = VertexGeminiConfig()
        raw_model: Final = openai_request_body.get("model", "")
        model: Final = raw_model if isinstance(raw_model, str) else ""
        drop_params: Final = row_or_deployment_drop_params(openai_request_body, deployment_drop_params)
        sampling_params: Final = tuple(
            p for p in ("temperature", "top_p", "top_k") if openai_request_body.get(p) is not None
        )
        if sampling_params and not VertexGeminiConfig.supports_sampling_params(model):
            VertexGeminiConfig.reject_unsupported_sampling_param(
                model=model, param=", ".join(sampling_params), drop_params=drop_params
            )
        vertex_params: Final = config.map_openai_params(
            model=model,
            non_default_params=tool_params_without_hosted_mcp(
                openai_request_body,
                model=model,
                route="vertex_ai",
                drop_params=drop_params,
                remedy=hosted_mcp_batch_row_remedy(openai_request_body.get("drop_params")),
                handling="drops",
            ),
            optional_params={},
            drop_params=drop_params,
            allow_integer_enums=False,
            allow_parameters_json_schema=False,
            allowed_openai_params=allowed_openai_param_names(openai_request_body.get("allowed_openai_params")),
            allow_unsupported_n=True,
            copy_branch_names=False,
        )
        if (
            "service_tier" in vertex_params
            and vertex_params["service_tier"] in VERTEX_SHARED_REQUEST_TIERS
            and not drop_params
        ):
            raise UnsupportedParamsError(
                message=(
                    "Vertex AI batch requests do not support `service_tier`, since batch jobs run on the batch tier. "
                    "To drop this param, set `litellm.drop_params = True` or pass in `(.., drop_params=True)` "
                    "in the request - https://docs.litellm.ai/docs/completion/drop_params"
                ),
                status_code=400,
            )
        return vertex_params

    def transform_create_file_request(
        self,
        model: str,
        create_file_data: CreateFileRequest,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> bytes | str | dict[str, object]:
        """
        2 Cases:
        1. Handle basic file upload
        2. Handle batch file upload (.jsonl), staged to a temp file and uploaded
           in a single media request so large uploads stay memory-bounded without
           the per-chunk round-trips of a resumable session.
        """
        file_data: Final = create_file_data.get("file")
        if file_data is None:
            raise ValueError("file is required")

        if is_passthrough_batch_upload(create_file_data, litellm_params):
            return {
                "streaming_media_upload": StreamingMediaUploadConfig(
                    body_stream=_RawFileUploadStream(file_data),
                    content_type="application/json",
                )
            }

        _, content_type = extract_file_metadata(file_data)
        if FilesAPIUtils.is_batch_jsonl_request(
            create_file_data=create_file_data,
            content_type=content_type,
        ):
            deployment_drop_params: Final[object] = litellm_params.get("drop_params")
            return {
                "streaming_media_upload": StreamingMediaUploadConfig(
                    body_stream=_OpenAIToVertexBatchUploadStream(
                        file_data,
                        partial(self._map_openai_to_vertex_params, deployment_drop_params=deployment_drop_params),
                        batch_model=_deployment_batch_model(litellm_params),
                        deployment_params=_claude_batch_deployment_params(litellm_params),
                    ),
                    content_type="application/json",
                )
            }

        extracted_file_data_content: Final = extract_file_data(file_data).get("content")
        if isinstance(extracted_file_data_content, bytes):
            return extracted_file_data_content
        raise ValueError("Unsupported file content type")

    def transform_create_file_response(
        self,
        model: str | None,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> OpenAIFileObject:
        """
        Transform VertexAI File upload response into OpenAI-style FileObject
        """
        response_json: Final[GcsBucketResponse] = raw_response.json()

        try:
            response_object: Final = GcsBucketResponse(**response_json)
        except Exception as e:
            raise VertexAIError(
                status_code=raw_response.status_code,
                message=f"Error reading GCS bucket response: {e}",
                headers=raw_response.headers,
            )

        gcs_id = response_object.get("id", "")
        # Remove the last numeric ID from the path
        gcs_id = "/".join(gcs_id.split("/")[:-1]) if gcs_id else ""

        return OpenAIFileObject(
            purpose=response_object.get("purpose", "batch"),
            id=f"gs://{gcs_id}",
            filename=response_object.get("name", ""),
            created_at=convert_vertex_datetime_to_openai_datetime(
                vertex_datetime=response_object.get("timeCreated", "")
            ),
            status="uploaded",
            bytes=int(response_object.get("size", 0)),
            object="file",
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return VertexAIError(status_code=status_code, message=error_message, headers=headers)

    def _parse_gcs_uri(self, file_id: str, litellm_params: Mapping[str, object] | None = None) -> tuple[str, str]:
        """
        Validate a managed GCS file_id and return (bucket, url-encoded-object-path).
        """
        configured_bucket_name: Final = self._get_configured_bucket_name(litellm_params or {})
        bucket_name, object_path = validate_managed_cloud_file_id(
            file_id=file_id,
            scheme="gs://",
            configured_bucket_name=configured_bucket_name,
            allowed_object_prefixes=(VERTEX_AI_MANAGED_GCS_PREFIX,),
            allow_legacy_cloud_file_ids=should_allow_legacy_cloud_file_ids(litellm_params),
        )
        return bucket_name, encode_gcs_object_name_for_url(object_path)

    def transform_retrieve_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        bucket, encoded_object = self._parse_gcs_uri(file_id, litellm_params)
        url: Final = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_object}"
        return url, {}

    def transform_retrieve_file_response(
        self,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> OpenAIFileObject:
        response_json: Final[_GcsObjectJson] = raw_response.json()
        gcs_id = response_json.get("id", "")
        gcs_id = "/".join(gcs_id.split("/")[:-1]) if gcs_id else ""
        return OpenAIFileObject(
            id=f"gs://{gcs_id}",
            bytes=int(response_json.get("size", 0)),
            created_at=convert_vertex_datetime_to_openai_datetime(vertex_datetime=response_json.get("timeCreated", "")),
            filename=response_json.get("name", ""),
            object="file",
            purpose=response_json.get("metadata", {}).get("purpose", "batch"),
            status="processed",
            status_details=None,
        )

    def transform_delete_file_request(
        self,
        file_id: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        bucket, encoded_object = self._parse_gcs_uri(file_id, litellm_params)
        url: Final = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_object}"
        return url, {}

    def transform_delete_file_response(
        self,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> FileDeleted:
        file_id = "deleted"
        if hasattr(raw_response, "request") and raw_response.request:
            url: Final = str(raw_response.request.url)
            if "/b/" in url and "/o/" in url:
                import urllib.parse

                bucket_part: Final = url.split("/b/")[-1].split("/o/")[0]
                encoded_name: Final = url.split("/o/")[-1].split("?")[0]
                file_id = f"gs://{bucket_part}/{urllib.parse.unquote(encoded_name)}"
        return FileDeleted(id=file_id, deleted=True, object="file")

    def transform_list_files_request(
        self,
        purpose: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        raise NotImplementedError("VertexAIFilesConfig does not support file listing")

    def transform_list_files_response(
        self,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> list[OpenAIFileObject]:
        raise NotImplementedError("VertexAIFilesConfig does not support file listing")

    def transform_file_content_request(
        self,
        file_content_request: FileContentRequest,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        file_id: Final = file_content_request.get("file_id", "")
        bucket, encoded_object = self._parse_gcs_uri(file_id, litellm_params)
        url: Final = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_object}?alt=media"
        return url, {}

    def transform_file_content_response(
        self,
        raw_response: Response,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> HttpxBinaryResponseContent:
        """
        Transform file content response, converting Vertex AI batch output to OpenAI format if applicable.

        This method automatically detects and transforms Vertex AI batch prediction outputs
        (predictions.jsonl files) into OpenAI-compatible batch response format.

        If the file is not a batch output or transformation fails, the original content
        is returned as-is to maintain backward compatibility.
        """
        try:
            # Allow users to opt out of automatic Vertex batch output -> OpenAI
            # transformation, e.g. if they consume raw `predictions.jsonl` directly.
            if getattr(litellm, "disable_vertex_batch_output_transformation", False):
                return HttpxBinaryResponseContent(response=raw_response, batch_input_format=BatchInputFormat.VERTEX)
            if is_passthrough_managed_gcs_url(str(raw_response.request.url)):
                return HttpxBinaryResponseContent(response=raw_response, batch_input_format=BatchInputFormat.VERTEX)

            # Try to transform batch output if it's a JSONL file
            content: Final = raw_response.content
            if content:
                transformed_content: Final = self._try_transform_vertex_batch_output_to_openai(
                    content=content,
                    logging_obj=logging_obj,
                    model=_model_from_managed_gcs_url(str(raw_response.request.url)),
                )
                if transformed_content != content:
                    # Create a new response with transformed content and updated Content-Length
                    # Update headers with correct Content-Length
                    new_headers: Final = dict(raw_response.headers)
                    new_headers["content-length"] = str(len(transformed_content))

                    mock_response: Final = httpx.Response(
                        status_code=raw_response.status_code,
                        content=transformed_content,
                        headers=new_headers,
                        request=raw_response.request,
                    )
                    return HttpxBinaryResponseContent(response=mock_response)
        except Exception:
            # If transformation fails, return as-is
            pass

        return HttpxBinaryResponseContent(response=raw_response, batch_input_format=BatchInputFormat.VERTEX)

    async def transform_file_content_stream(
        self,
        *,
        stream_iterator: AsyncGenerator[bytes, None],
        headers: Mapping[str, str],
        request_url: str,
        logging_obj: LiteLLMLoggingObj,
        litellm_params: Mapping[str, object],
    ) -> FileContentStreamingResult:
        """
        Streams file content, converting a Vertex AI batch output to OpenAI format row by
        row when the first row identifies one, so peak memory stays at about one row.

        Embeddings batch outputs are grouped by entry and so are transformed in full.
        Everything else is passed through unchanged, including a row that fails to
        transform mid-stream.
        """
        if litellm.disable_vertex_batch_output_transformation or is_passthrough_managed_gcs_url(request_url):
            return FileContentStreamingResult(stream_iterator=stream_iterator, headers=headers)

        first_line, buffered = await _peek_first_jsonl_line(
            stream_iterator,
            peek_limit_bytes=_BATCH_OUTPUT_FIRST_ROW_PEEK_LIMIT_BYTES,
        )
        replayed_stream: Final = _prepend_bytes(buffered, stream_iterator)
        first_row: Final = None if first_line is None else _try_parse_vertex_batch_output_row(first_line)
        if first_row is None:
            return FileContentStreamingResult(stream_iterator=replayed_stream, headers=headers)

        if _is_vertex_embeddings_batch_output_row(first_row):
            transformed_content: Final = self._try_transform_vertex_batch_output_to_openai(
                content=await _aread_all(replayed_stream),
                logging_obj=logging_obj,
                model=_model_from_managed_gcs_url(request_url),
            )
            return FileContentStreamingResult(
                stream_iterator=_aiter_single_chunk(transformed_content),
                headers=MappingProxyType({**headers, "content-length": str(len(transformed_content))}),
            )

        if not _is_vertex_chat_batch_output_row(first_row):
            return FileContentStreamingResult(stream_iterator=replayed_stream, headers=headers)

        return FileContentStreamingResult(
            stream_iterator=self._aiter_openai_batch_output_rows(_aiter_jsonl_lines(replayed_stream)),
            headers=_headers_without_content_length(headers),
        )

    async def _aiter_openai_batch_output_rows(self, lines: AsyncGenerator[bytes, None]) -> AsyncGenerator[bytes, None]:
        context: Final = _new_vertex_batch_output_row_transform_context()
        async with aclosing(lines):
            first_line: Final = await anext(lines, None)
            if first_line is None:
                return
            yield self._transform_vertex_batch_output_line(first_line, context=context)
            async for line in lines:
                yield _JSONL_NEWLINE + self._transform_vertex_batch_output_line(line, context=context)

    def _transform_vertex_batch_output_line(
        self,
        line: bytes,
        *,
        context: _VertexBatchOutputRowTransformContext,
    ) -> bytes:
        vertex_output: Final = _try_parse_vertex_batch_output_row(line)
        if vertex_output is None:
            return line
        try:
            openai_output: Final = self._transform_single_vertex_batch_output_to_openai(
                vertex_output=vertex_output,
                vertex_gemini_config=context.vertex_gemini_config,
                logging_obj=context.logging_obj,
                mock_httpx_response=context.mock_httpx_response,
            )
        except Exception:  # noqa: BLE001  # a row that fails to transform is passed through raw, like the buffered path
            return line
        return json.dumps(openai_output).encode("utf-8")

    def _try_transform_vertex_batch_output_to_openai(
        self,
        content: bytes,
        logging_obj: LiteLLMLoggingObj | None = None,
        model: str | None = None,
    ) -> bytes:
        """
        Try to transform Vertex AI batch output to OpenAI format.
        If conversion fails at any point, return the original content as-is.

        Vertex AI batch output format (predictions.jsonl):
        {
          "request": {"contents": [...], "labels": {"litellm_custom_id": "id-request-1", "litellm_custom_id_raw": "..."}},
          "status": "",
          "response": {"candidates": [...], "modelVersion": "gemini-2.5-flash", ...},
          "processed_time": "2026-04-13T10:18:18.102004+00:00"
        }

        OpenAI batch output format:
        {
          "id": "batch_req_...",
          "custom_id": "request-1",
          "response": {
            "status_code": 200,
            "request_id": "chatcmpl-...",
            "body": {<OpenAI chat completion response>}
          },
          "error": null
        }
        """
        try:
            # Read the result file one row at a time. Batch output files can be
            # as large as the (multi-GB) input, so splitting into a list of rows
            # and building a second list of transformed rows peaks at several full
            # copies and OOMs on retrieval.
            lines: Final = (line for _, line in _iter_numbered_openai_jsonl_lines(content))
            try:
                first_line: Final = next(lines)
            except StopIteration:
                return content

            # Identify a Vertex AI batch output from the first row's
            # discriminating fields. Anything else (e.g. a binary file whose
            # first line is not valid UTF-8/JSON) raises and falls through to the
            # passthrough below, leaving the content untouched.
            first_row: Final = _parse_vertex_batch_output_row(first_line)
            if not (_is_vertex_embeddings_batch_output_row(first_row) or _is_vertex_chat_batch_output_row(first_row)):
                return content

            context: Final = _new_vertex_batch_output_row_transform_context()

            all_lines = itertools.chain((first_line,), lines)

            # Embedding rows are grouped by `custom_id` rather than transformed one at a
            # time, since an entry that asked for several embeddings comes back as
            # several rows, in arbitrary order.
            if _is_vertex_embeddings_batch_output_row(first_row):
                openai_outputs = _transform_vertex_embeddings_batch_output_to_openai(
                    vertex_output_rows=(json.loads(line) for line in all_lines),
                    model=model,
                )
                return b"\n".join(json.dumps(openai_output).encode("utf-8") for openai_output in openai_outputs)

            # Transform each row straight into the output buffer, so peak memory
            # stays at ~one row plus the output. If any row fails, return the
            # original content unchanged.
            output = bytearray()
            for line in all_lines:
                try:
                    openai_output = self._transform_single_vertex_batch_output_to_openai(
                        vertex_output=_parse_vertex_batch_output_row(line),
                        vertex_gemini_config=context.vertex_gemini_config,
                        logging_obj=context.logging_obj,
                        mock_httpx_response=context.mock_httpx_response,
                    )
                except Exception:
                    return content
                if output:
                    output += b"\n"
                output += json.dumps(openai_output).encode("utf-8")

            return bytes(output)

        except Exception:
            # If anything fails, return original content
            return content

    def _transform_single_vertex_batch_output_to_openai(
        self,
        vertex_output: _VertexBatchRow,
        vertex_gemini_config: VertexGeminiConfig,
        logging_obj: Logging,
        mock_httpx_response: httpx.Response,
    ) -> _OpenAIBatchOutputRow:
        """
        Transform a single Vertex AI batch output line to OpenAI format.
        Uses the existing VertexGeminiConfig transformation for the response.
        """
        custom_id: Final = _get_litellm_batch_custom_id(vertex_output)

        # Check if there's an error
        status: Final = vertex_output.get("status", "")
        has_error: Final = bool(status)

        if has_error:
            return _openai_batch_output_row(
                custom_id=custom_id,
                error_code="vertex_ai_error",
                error_message=status,
            )

        if is_vertex_anthropic_batch_output_row(vertex_output):
            return _vertex_anthropic_batch_output_row_to_openai(
                custom_id=custom_id,
                response=vertex_output.get("response"),
                mock_httpx_response=mock_httpx_response,
            )

        # Transform successful response using existing transformation
        vertex_response: Final = vertex_output.get("response", {})
        vertex_request: Final = vertex_output.get("request")

        # Extract model from response
        model = vertex_response.get("modelVersion", "gemini-1.5-flash-001")
        if "@" in model:
            model = model.split("@")[0]

        try:
            # Use existing VertexGeminiConfig transformation
            model_response: Final = ModelResponse()

            transformed_response = vertex_gemini_config.transform_google_generate_content_to_openai_model_response(
                completion_response=dict(vertex_response),
                model_response=model_response,
                model=model,
                logging_obj=logging_obj,
                raw_response=mock_httpx_response,
                keeps_requested_audio_format=isinstance(vertex_request, Mapping)
                and requests_audio_mime_type(vertex_request),
            )

            malformed: Final = malformed_without_output_message(transformed_response)
            response_dict: Final = transformed_response.model_dump()
            if malformed is not None:
                return _openai_batch_http_error_row(
                    custom_id=custom_id,
                    response=response_dict,
                    error={"code": "vertex_ai_error", "message": malformed},
                )
            return _openai_batch_output_row(custom_id=custom_id, body=response_dict)

        except Exception as e:
            return _openai_batch_output_row(
                custom_id=custom_id,
                error_code="transformation_error",
                error_message=f"Failed to transform response: {e}",
            )
