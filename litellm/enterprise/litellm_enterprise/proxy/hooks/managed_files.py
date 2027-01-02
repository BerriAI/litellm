# What is this?
## This hook is used to check for LiteLLM managed files in the request body, and replace them with model-specific file id

import asyncio
import base64
import copy
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial, reduce
from itertools import accumulate, chain, repeat, takewhile
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Final,
    List,
    Literal,
    Optional,
    Protocol,
    TypedDict,
    Union,
    cast,
    runtime_checkable,
)
from uuid import NAMESPACE_URL, uuid5

import httpx
from fastapi import HTTPException
from litellm_enterprise.proxy.common_utils.check_batch_cost import UNPOLLED_BATCH_STATUSES
from litellm_enterprise.proxy.common_utils.managed_object_attribution import creator_billing_context
from openai import APIConnectionError, AsyncOpenAI
from openai.types.file_deleted import FileDeleted
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypeIs, Unpack, assert_never

import litellm
from litellm import Router, verbose_logger
from litellm._internal_context import internal_sub_call, post_response_phase, with_service_target
from litellm._uuid import uuid
from litellm.batches.main import acancel_batch
from litellm.caching.caching import DualCache
from litellm.constants import (
    BATCH_OUTPUT_FILE_FALLBACK_RETRY_AFTER_SECONDS,
    BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    MANAGED_OBJECT_STALENESS_CUTOFF_DAYS,
    MAX_FILE_LIST_LIMIT,
    PENDING_RESPONSE_STATUSES,
    UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY,
)
from litellm.files.types import FileRetrieveCallOptions, FileRetrieveProvider
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.cloud_storage_security import stored_s3_bucket_kwargs
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, require_attributes
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.internal_call_metadata import requests_background
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    extract_file_metadata,
)
from litellm.litellm_core_utils.prompt_templates.factory import gemini_media_source
from litellm.litellm_core_utils.prompt_templates.file_id_utils import configuration_update_tool_definitions
from litellm.llms.base_llm.files.storage_backend_factory import get_storage_backend
from litellm.llms.base_llm.files.transformation import BaseFileEndpoints, FileListModelScope
from litellm.llms.base_llm.managed_resources.isolation import (
    build_list_page,
    build_owner_filter,
    can_access_resource,
    resolve_resource_owner_id,
)
from litellm.llms.openai.common_utils import CreatedButNotRecorded
from litellm.llms.vertex_ai.common_utils import GEMINI_FILES_API_URI_PREFIXES
from litellm.llms.xai.batches.transformation import is_xai_batch_results_id
from litellm.proxy._types import (
    CallTypes,
    LiteLLM_ManagedFileTable,
    LiteLLM_ManagedObjectTable,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    sanitize_for_log,
)
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE, find_many_in
from litellm.proxy.openai_files_endpoints.common_utils import (
    BATCH_CREATE_HIDDEN_PARAM,
    BATCH_CREATE_MODEL_HIDDEN_PARAM,
    BATCH_CREATE_PROVIDER_HIDDEN_PARAM,
    FILE_LIST_CONTINUATION_CHUNK_SIZE,
    TeamProviderDeployment,
    _is_base64_encoded_unified_file_id,
    apply_unified_file_ids,
    canonical_provider_file_id,
    decode_model_from_file_id,
    ensure_batch_response_managed_file_ids,
    explicit_request_credentials,
    get_batch_id_from_unified_batch_id,
    get_content_type_from_file_object,
    get_model_id_from_unified_batch_id,
    get_original_file_id,
    is_litellm_executed_batch,
    map_raw_file_ids_to_unified,
    model_less_provider_credentials,
    normalize_mime_type_for_provider,
    provider_file_id_spellings,
    resolve_managed_output_file_model_name,
    validate_file_list_limit,
    validate_file_list_purpose,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
    request_tags_from_metadata,
)
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (  # pyright: ignore[reportAttributeAccessIssue]
    AllMessageValues,
    AsyncCursorPage,
    BatchInputFormat,
    ChatCompletionFileObject,
    CreateFileRequest,
    FileListPage,
    FileObject,
    HttpxBinaryResponseContent,
    OpenAIFileObject,
    ResponsesAPIResponse,
)
from litellm.types.router import CredentialLiteLLMParams
from litellm.types.utils import (
    ADDRESSED_RESPONSE_ID_FIELD,
    CallTypesLiteral,
    LiteLLMBatch,
    LiteLLMFineTuningJob,
    LlmProviders,
    LLMResponseTypes,
    SpecialEnums,
)
from litellm.utils import get_utc_datetime


class _ManagedFileRetrieve(Protocol):
    async def __call__(
        self,
        *,
        file_id: str,
        **kwargs: Unpack[FileRetrieveCallOptions],
    ) -> OpenAIFileObject: ...


if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span
    from prisma.models import (
        LiteLLM_ManagedObjectTable as PrismaManagedObjectRow,
    )

    from litellm.proxy.utils import InternalUsageCache as _InternalUsageCache
    from litellm.proxy.utils import PrismaClient as _PrismaClient

    Span = _Span
    InternalUsageCache = _InternalUsageCache
    PrismaClient = _PrismaClient
else:
    Span = Any
    InternalUsageCache = Any
    PrismaClient = Any


def _status_would_hide_batch_from_cost_poller(request_metadata: object, batch: LiteLLMBatch) -> bool:
    metadata: Final = as_str_mapping(request_metadata)
    if metadata is None or batch.status not in UNPOLLED_BATCH_STATUSES:
        return False
    if metadata.get(UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY) is True:
        return True
    return bool(_is_base64_encoded_unified_file_id(batch.id)) and metadata.get("batch_ignore_default_logging") is True


def _sanitized_parse_error(e: Exception) -> str:
    return (
        str(e.errors(include_input=False, include_url=False, include_context=False))
        if isinstance(e, ValidationError)
        else type(e).__name__
    )


def _decode_json_blob(blob: object) -> object:
    return json.loads(blob) if isinstance(blob, str) else blob


def _parse_managed_batch_row(row: "PrismaManagedObjectRow") -> Optional[LiteLLMBatch]:
    try:
        batch_obj: Final = LiteLLMBatch.model_validate(_decode_json_blob(row.file_object))
    except Exception as e:
        verbose_logger.warning(f"Failed to parse batch object {row.unified_object_id}: {_sanitized_parse_error(e)}")
        return None
    batch_obj.id = row.unified_object_id
    return batch_obj


def _parse_managed_file_object(raw_file_object: object, unified_file_id: str) -> Optional[OpenAIFileObject]:
    if raw_file_object is None:
        return None
    try:
        return OpenAIFileObject.model_validate(raw_file_object)
    except Exception as e:
        verbose_logger.warning(f"Failed to parse managed file object {unified_file_id}: {_sanitized_parse_error(e)}")
        return None


def _batch_output_file_object(
    unified_file_id: str, raw_file_id: str, size_bytes: int, *, fallback: bool
) -> OpenAIFileObject:
    filename: Final = raw_file_id.rsplit("/", 1)[-1] or raw_file_id
    return OpenAIFileObject(
        id=unified_file_id,
        object="file",
        purpose="batch_output",
        filename=filename,
        created_at=int(time.time()),
        bytes=size_bytes,
        status="processed",
        litellm_details_fallback=True if fallback else None,
    )


def _public_file_object(file_object: OpenAIFileObject, unified_file_id: str) -> OpenAIFileObject:
    return file_object.model_copy(update={"id": unified_file_id, "litellm_details_fallback": None})


def _chat_message_file_id(part: object, role: str) -> str | None:
    fields: Final = as_str_mapping(part)
    if fields is None:
        return None
    if role == "user" and fields.get("type") == "file":
        file: Final = as_str_mapping(fields.get("file")) or {}
        file_id: Final = file.get("file_id")
        if isinstance(file_id, str) and file_id:
            return file_id
    source: Final = gemini_media_source(fields, prefer_file_id=role == "user")
    if source is None or not source.url.startswith(GEMINI_FILES_API_URI_PREFIXES):
        return None
    return source.url


_FILE_ACCESS_PART_ROLES: Final = {"system": "user", "developer": "user"}


def _gemini_assistant_image_file_id(image: object) -> str | None:
    fields: Final = as_str_mapping(image)
    if fields is None:
        return None
    raw_image_url: Final = fields.get("image_url")
    url: Final = raw_image_url if isinstance(raw_image_url, str) else (as_str_mapping(raw_image_url) or {}).get("url")
    return url if isinstance(url, str) and url.startswith(GEMINI_FILES_API_URI_PREFIXES) else None


def _gemini_assistant_image_file_ids(value: object) -> Iterator[str]:
    images: Final = as_object_list(value)
    if images is None:
        return
    for image in images:
        if (url := _gemini_assistant_image_file_id(image)) is not None:
            yield url


def _responses_input_media_file_id(fields: Mapping[str, object]) -> str | None:
    from litellm.responses.litellm_completion_transformation.transformation import decode_responses_media

    if fields.get("type") == "input_file" and isinstance(fields.get("file_id"), str) and fields.get("file_id"):
        return None  # The standard Responses file ID lookup already covers explicit IDs.
    try:
        part: Final = decode_responses_media(fields)
    except ValidationError:
        return None
    return _chat_message_file_id(part, "user")


def _media_file_ids_from_responses_input(input_data: object) -> Iterator[str]:
    from litellm.responses.litellm_completion_transformation.transformation import (
        TOOL_CALL_OUTPUT_ITEM_TYPES,
        tool_output_to_chat_content,
    )

    items: Final = as_object_list(input_data)
    if items is None:
        return
    for item in items:
        if (fields := as_str_mapping(item)) is None:
            continue
        if (file_id := _responses_input_media_file_id(fields)) is not None:
            yield file_id
        if (content := as_object_list(fields.get("content"))) is not None:
            for content_part in content:
                if (part_fields := as_str_mapping(content_part)) is not None and (
                    file_id := _responses_input_media_file_id(part_fields)
                ) is not None:
                    yield file_id
        if (
            not isinstance((item_type := fields.get("type")), str)
            or item_type not in TOOL_CALL_OUTPUT_ITEM_TYPES
            or not fields.get("call_id")
        ):
            continue
        try:
            output = tool_output_to_chat_content(fields.get("output"))
        except ValidationError:
            # The Responses adapter reports invalid output on its normal path.
            continue
        if isinstance(output, list):
            for part in output:
                file_id = _chat_message_file_id(part, "tool")
                if file_id is not None:
                    yield file_id


_GENERATE_CONTENT_CALL_TYPES: Final = (CallTypes.agenerate_content.value, CallTypes.agenerate_content_stream.value)
_GENERATE_CONTENT_FIELDS: Final = ("contents", "systemInstruction", "system_instruction")
_GENAI_FILE_DATA_FIELDS: Final = ("fileData", "file_data")
_GENAI_FILE_URI_FIELDS: Final = ("fileUri", "file_uri")
_GENAI_FUNCTION_RESPONSE_FIELDS: Final = ("functionResponse", "function_response")
_ANTHROPIC_SOURCE_BLOCK_TYPES: Final = ("image", "document")
_INTERACTION_MEDIA_TYPES: Final = ("image", "audio", "document", "video")


def _one_or_many(value: object) -> Sequence[object]:
    single: Final = as_str_mapping(value)
    return (single,) if single is not None else as_object_list(value) or ()


def _child_items(value: object, field: str) -> Sequence[object]:
    return _one_or_many((as_str_mapping(value) or {}).get(field))


def _genai_file_data_uris(part: Mapping[str, object]) -> Iterator[str]:
    file_data: Final = tuple(map(as_str_mapping, map(part.get, _GENAI_FILE_DATA_FIELDS)))
    uris: Final = chain.from_iterable(map((data or {}).get, _GENAI_FILE_URI_FIELDS) for data in file_data)
    return (uri for uri in uris if isinstance(uri, str) and uri)


def _genai_part_file_uris(part: object) -> Iterator[str]:
    fields: Final = as_str_mapping(part) or {}
    response_parts: Final = chain.from_iterable(
        _child_items(fields.get(field), "parts") for field in _GENAI_FUNCTION_RESPONSE_FIELDS
    )
    return chain.from_iterable(map(_genai_file_data_uris, (fields, *filter(None, map(as_str_mapping, response_parts)))))


def _generate_content_file_ids(request: Mapping[str, object]) -> tuple[str, ...]:
    contents: Final = chain.from_iterable(_one_or_many(request.get(field)) for field in _GENERATE_CONTENT_FIELDS)
    parts: Final = chain.from_iterable(_child_items(content, "parts") for content in contents)
    return tuple(chain.from_iterable(map(_genai_part_file_uris, parts)))


def _interaction_parts(interaction_input: object) -> tuple[object, ...]:
    items: Final = _one_or_many(interaction_input)
    return (*items, *chain.from_iterable(_child_items(item, "content") for item in items))


def _interaction_media_uri(node: object) -> str | None:
    fields: Final = as_str_mapping(node) or {}
    uri: Final = fields.get("uri") if fields.get("type") in _INTERACTION_MEDIA_TYPES else None
    return uri if isinstance(uri, str) and uri else None


def _interaction_media_uris(interaction_input: object) -> tuple[str, ...]:
    nodes: Final = chain.from_iterable(_body_levels({"input": interaction_input}))
    return tuple(filter(None, map(_interaction_media_uri, nodes)))


def _anthropic_source_url(block: Mapping[str, object]) -> str | None:
    source: Final = as_str_mapping(block.get("source")) if block.get("type") in _ANTHROPIC_SOURCE_BLOCK_TYPES else None
    url: Final = source.get("url") if source is not None and source.get("type") == "url" else None
    return url if isinstance(url, str) and url else None


def _anthropic_message_blocks(message: object) -> Iterator[Mapping[str, object]]:
    blocks: Final = tuple(filter(None, map(as_str_mapping, _child_items(message, "content"))))
    tool_result_blocks: Final = chain.from_iterable(
        _child_items(block, "content") for block in blocks if block.get("type") == "tool_result"
    )
    return chain(blocks, filter(None, map(as_str_mapping, tool_result_blocks)))


def _anthropic_messages_file_ids(messages: object) -> tuple[str, ...]:
    blocks: Final = chain.from_iterable(map(_anthropic_message_blocks, as_object_list(messages) or ()))
    return tuple(filter(None, map(_anthropic_source_url, blocks)))


_MAX_IMAGE_EDIT_FILE_IDS: Final = 64
_PROXY_ADDED_REQUEST_FIELDS: Final = frozenset(
    {"metadata", "litellm_metadata", "proxy_server_request", "secret_fields"}
)


@dataclass(frozen=True, slots=True)
class _StoredFile:
    data_uri: str
    content_type: str
    filename: str | None


def _inlined_responses_part(part: object, stored_files: Mapping[str, _StoredFile]) -> object:
    fields: Final = as_str_mapping(part)
    file_id: Final = _own_file_id(part)
    stored: Final = stored_files.get(file_id) if file_id is not None else None
    if fields is None or stored is None:
        return part
    other_fields: Final = {key: value for key, value in fields.items() if key != "file_id"}
    if fields.get("type") == "input_file":
        filename: Final = fields.get("filename") or stored.filename
        return {**other_fields, "file_data": stored.data_uri, **({"filename": filename} if filename else {})}
    if fields.get("type") == "input_image":
        return {**other_fields, "image_url": stored.data_uri}
    return part


def _inlined_responses_item(item: object, stored_files: Mapping[str, _StoredFile]) -> object:
    fields: Final = as_str_mapping(_inlined_responses_part(item, stored_files))
    if fields is None:
        return item
    return {
        key: [_inlined_responses_part(part, stored_files) for part in parts]
        if key in ("content", "output") and (parts := as_object_list(value)) is not None
        else value
        for key, value in fields.items()
    }


def _child_values(value: object) -> Sequence[object]:
    fields: Final = as_str_mapping(value)
    if fields is not None:
        return tuple(fields.values())
    return as_object_list(value) or ()


def _next_body_level(level: tuple[object, ...], _: None) -> tuple[object, ...]:
    return tuple(chain.from_iterable(map(_child_values, level)))


def _body_levels(request_body: Mapping[str, object]) -> tuple[tuple[object, ...], ...]:
    caller_fields: Final = tuple(value for key, value in request_body.items() if key not in _PROXY_ADDED_REQUEST_FIELDS)
    return tuple(takewhile(bool, accumulate(repeat(None), _next_body_level, initial=caller_fields)))


def _own_file_id(value: object) -> str | None:
    fields: Final = as_str_mapping(value)
    file_id: Final = fields.get("file_id") if fields is not None else None
    return file_id if isinstance(file_id, str) and file_id else None


def _nested_file_ids(request_body: Mapping[str, object]) -> tuple[str, ...]:
    nodes: Final = chain.from_iterable(_body_levels(request_body))
    return tuple(dict.fromkeys(filter(None, map(_own_file_id, nodes))))


def _swapped_file_id(node: object, provider_file_ids: Mapping[str, str]) -> str | None:
    file_id: Final = _own_file_id(node)
    return provider_file_ids.get(file_id) if file_id is not None else None


def _with_rebuilt_children(
    node: object, rebuilt_below: Mapping[int, object], provider_file_ids: Mapping[str, str]
) -> object:
    fields: Final = as_str_mapping(node)
    if fields is None:
        return [rebuilt_below.get(id(item), item) for item in as_object_list(node) or ()]
    children: Final = {key: rebuilt_below.get(id(child), child) for key, child in fields.items()}
    provider_file_id: Final = _swapped_file_id(node, provider_file_ids)
    return children if provider_file_id is None else {**children, "file_id": provider_file_id}


def _changes_below(node: object, rebuilt_below: Mapping[int, object], provider_file_ids: Mapping[str, str]) -> bool:
    return _swapped_file_id(node, provider_file_ids) is not None or any(
        id(child) in rebuilt_below for child in _child_values(node)
    )


def _rebuilt_level(
    rebuilt_below: Mapping[int, object], level: tuple[object, ...], provider_file_ids: Mapping[str, str]
) -> Mapping[int, object]:
    return MappingProxyType(
        {
            id(node): _with_rebuilt_children(node, rebuilt_below, provider_file_ids)
            for node in level
            if _changes_below(node, rebuilt_below, provider_file_ids)
        }
    )


def _deployment_model_id(kwargs: Mapping[str, object]) -> str | None:
    top_level_id: Final = _keyed_get(kwargs.get("model_info", {}), "id")
    model_id: Final = (
        _keyed_get(_keyed_get(kwargs.get("litellm_metadata", {}), "model_info", {}), "id")
        if top_level_id is None
        else top_level_id
    )
    return model_id if isinstance(model_id, str) else None


def _with_deployment_file_ids(kwargs: dict[str, object]) -> dict[str, object]:
    model_id: Final = _deployment_model_id(kwargs)
    if model_id is None:
        return kwargs
    model_file_id_mapping: Final = _MODEL_FILE_ID_MAPPINGS.validate_python(kwargs.get("model_file_id_mapping") or {})
    provider_file_ids: Final = {
        file_id: file_id_by_model[model_id]
        for file_id, file_id_by_model in model_file_id_mapping.items()
        if model_id in file_id_by_model
    }
    if not provider_file_ids:
        return kwargs
    no_rebuilds: Final[Mapping[int, object]] = MappingProxyType({})
    rebuilt_fields: Final = reduce(
        partial(_rebuilt_level, provider_file_ids=provider_file_ids), reversed(_body_levels(kwargs)), no_rebuilds
    )
    return {
        key: value if key in _PROXY_ADDED_REQUEST_FIELDS else rebuilt_fields.get(id(value), value)
        for key, value in kwargs.items()
    }


def _is_object_iterable(value: object) -> TypeIs[Iterable[object]]:
    return isinstance(value, Iterable)


def _is_transient_file_retrieve_error(error: Exception) -> bool:
    status_code: Final = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        return status_code in {408, 429} or status_code >= 500
    return isinstance(error, (httpx.TransportError, APIConnectionError, asyncio.TimeoutError))


_MEASURED_SIZE_SAVE_ATTEMPTS: Final = 3


def _stored_json_text(raw_file_object: object) -> str:
    """JSON text of a stored file object exactly as read, for a write that must not race a newer one."""
    if isinstance(raw_file_object, BaseModel):
        return raw_file_object.model_dump_json()
    return json.dumps(raw_file_object)


def _with_measured_size(file_object: OpenAIFileObject, size_bytes: int | None) -> OpenAIFileObject:
    """Fill a file object whose provider reported no size (0 bytes) with a size measured elsewhere."""
    if not size_bytes or file_object.bytes:
        return file_object
    return file_object.model_copy(update={"bytes": size_bytes})


def _over_stored_object(file_object: OpenAIFileObject, stored_object: OpenAIFileObject | None) -> OpenAIFileObject:
    """Refreshed details for a stored row, keeping its size when none is reported and its stored created_at."""
    if stored_object is None:
        return file_object
    return _with_measured_size(file_object, stored_object.bytes).model_copy(
        update={"created_at": stored_object.created_at}
    )


def _proxy_llm_router() -> Router | None:
    import litellm.proxy.proxy_server as proxy_server_module

    return cast(Router | None, getattr(proxy_server_module, "llm_router", None))


_UNSAVED_BATCH_CANCELLED_MESSAGE: Final = (
    "LiteLLM could not save the batch, so it cancelled it at the provider. Retry the request."
)
_UNSAVED_BATCH_NOT_CANCELLED_MESSAGE: Final = (
    "LiteLLM could not save the batch and could not cancel it at the provider, so it may still run and bill."
)


_CANCEL_RETRY_STATUSES: Final = frozenset({408, 409, 429})
_FIRST_SERVER_ERROR_STATUS: Final = 500
_AWS_CONFLICT_CODE: Final = "ConflictException"
_CANCEL_RETRY_SECONDS: Final = 1.0


class _UnsavedBatchError(Exception):
    status_code: Final = 500

    def __init__(self, message: str, litellm_debug_info: str, *, may_still_run: bool) -> None:
        super().__init__(message)
        self.litellm_debug_info: Final = litellm_debug_info
        self.may_still_run: Final = may_still_run


@dataclass(frozen=True, slots=True)
class _DeploymentBatch:
    llm_router: Router
    deployment_id: str
    provider_batch_id: str


@dataclass(frozen=True, slots=True)
class _ModelBatch:
    llm_router: Router
    model: str
    provider_batch_id: str


@dataclass(frozen=True, slots=True)
class _ProviderBatch:
    custom_llm_provider: str
    provider_batch_id: str


@dataclass(frozen=True, slots=True)
class _UnroutableBatch:
    provider_batch_id: str


_UnsavedBatch = _DeploymentBatch | _ModelBatch | _ProviderBatch | _UnroutableBatch

_CANCEL_SETTINGS: Final = frozenset(CredentialLiteLLMParams.model_fields) | {"organization", "litellm_credential_name"}
_CANCEL_REQUEST_SETTINGS: Final = frozenset({"organization", "extra_headers"})
_CANCEL_EXTRA_HEADERS: Final[TypeAdapter[dict[str, str] | None]] = TypeAdapter(dict[str, str] | None)


def _hidden_string(hidden_params: Mapping[str, object], key: str) -> str | None:
    value: Final = hidden_params.get(key)
    return value if isinstance(value, str) else None


def _unsaved_batch(llm_router: Router | None, batch_id: str, hidden_params: Mapping[str, object]) -> _UnsavedBatch:
    created_with_model: Final = _hidden_string(hidden_params, BATCH_CREATE_MODEL_HIDDEN_PARAM)
    if created_with_model is not None:
        return (
            _UnroutableBatch(batch_id)
            if llm_router is None
            else _ModelBatch(llm_router, created_with_model, get_original_file_id(batch_id))
        )
    custom_llm_provider: Final = _hidden_string(hidden_params, BATCH_CREATE_PROVIDER_HIDDEN_PARAM)
    if custom_llm_provider is not None:
        return _ProviderBatch(custom_llm_provider, batch_id)
    model_id: Final = _hidden_string(hidden_params, "model_id")
    return (
        _UnroutableBatch(batch_id)
        if llm_router is None or model_id is None
        else _DeploymentBatch(llm_router, model_id, batch_id)
    )


def _unsaved_batch_owner(batch: _UnsavedBatch) -> str:
    match batch:
        case _DeploymentBatch():
            return f"deployment {sanitize_for_log(batch.deployment_id)}"
        case _ModelBatch():
            return f"model {sanitize_for_log(batch.model)}"
        case _ProviderBatch():
            return f"provider {sanitize_for_log(batch.custom_llm_provider)}"
        case _UnroutableBatch():
            return "an unknown deployment"
        case _:
            assert_never(batch)


async def _provider_credentials(
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
    data: Mapping[str, object],
) -> Mapping[str, object]:
    team_credentials: Final = (
        await model_less_provider_credentials(llm_router, user_api_key_dict, custom_llm_provider) or {}
    )
    return MappingProxyType({**data, **team_credentials, **explicit_request_credentials(data)})


def _request_settings(data: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in data.items() if key in _CANCEL_REQUEST_SETTINGS})


def _creator_team_routing(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
    team_id: Final = user_api_key_dict.team_id
    return MappingProxyType({} if team_id is None else {"litellm_metadata": {"user_api_key_team_id": team_id}})


_FINISHED_BATCH_STATUSES: Final = frozenset({"completed", "finalizing"})


def _finished_before_the_cancel(answer: object) -> str | None:
    status: Final[object] = getattr(answer, "status", None)
    return f"the provider already finished the batch ({status})" if status in _FINISHED_BATCH_STATUSES else None


async def _cancel_at_provider(
    provider_batch_id: str, custom_llm_provider: str, settings: Mapping[str, object]
) -> LiteLLMBatch:
    return await acancel_batch(
        batch_id=provider_batch_id,
        model=None,
        custom_llm_provider=custom_llm_provider,
        metadata=None,
        extra_headers=_CANCEL_EXTRA_HEADERS.validate_python(settings.get("extra_headers")),
        extra_body=None,
        max_retries=0,
        **{key: value for key, value in settings.items() if key in _CANCEL_SETTINGS},
    )


async def _cancel_model_batch(batch: _ModelBatch, data: Mapping[str, object]) -> str | None:
    credentials: Final[Mapping[str, object] | None] = batch.llm_router.registry().credentials(
        batch.model, form="with_provider"
    )
    custom_llm_provider: Final = None if credentials is None else credentials.get("custom_llm_provider")
    if credentials is None or not isinstance(custom_llm_provider, str):
        return f"no deployment for model {batch.model}"
    return _finished_before_the_cancel(
        await _cancel_at_provider(batch.provider_batch_id, custom_llm_provider, {**data, **credentials})
    )


async def _send_cancel(
    batch: _UnsavedBatch, llm_router: Router | None, user_api_key_dict: UserAPIKeyAuth, data: Mapping[str, object]
) -> str | None:
    match batch:
        case _DeploymentBatch():
            return _finished_before_the_cancel(
                await batch.llm_router.acancel_batch(
                    model=batch.deployment_id,
                    batch_id=batch.provider_batch_id,
                    **_request_settings(data),
                    **_creator_team_routing(user_api_key_dict),
                )
            )
        case _ModelBatch():
            return await _cancel_model_batch(batch, data)
        case _ProviderBatch():
            return _finished_before_the_cancel(
                await _cancel_at_provider(
                    batch.provider_batch_id,
                    batch.custom_llm_provider,
                    await _provider_credentials(llm_router, user_api_key_dict, batch.custom_llm_provider, data),
                )
            )
        case _UnroutableBatch():
            return "no deployment or provider to send the cancel to"
        case _:
            assert_never(batch)


def _aws_response_field(error: Exception, section: str, field: str) -> object:
    response: Final = as_str_mapping(getattr(error, "response", None))
    fields: Final = None if response is None else as_str_mapping(response.get(section))
    return None if fields is None else fields.get(field)


def _provider_asks_for_a_retry(error: Exception) -> bool:
    if isinstance(error, (httpx.TransportError, APIConnectionError)):
        return True
    if _aws_response_field(error, "Error", "Code") == _AWS_CONFLICT_CODE:
        return True
    status_code: Final[object] = getattr(error, "status_code", None)
    answered: Final = (
        status_code
        if isinstance(status_code, int)
        else _aws_response_field(error, "ResponseMetadata", "HTTPStatusCode")
    )
    return isinstance(answered, int) and (answered in _CANCEL_RETRY_STATUSES or answered >= _FIRST_SERVER_ERROR_STATUS)


async def _cancel_unsaved_batch(
    batch: _UnsavedBatch,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    data: Mapping[str, object],
    sleep: Callable[[float], Awaitable[None]],
) -> str | None:
    try:
        return await _send_cancel(batch, llm_router, user_api_key_dict, data)
    except Exception as error:  # noqa: BLE001  # the 500 reports a failed cancel, never raises it over the save error
        if not _provider_asks_for_a_retry(error):
            return str(error)
    await sleep(_CANCEL_RETRY_SECONDS)
    try:
        return await _send_cancel(batch, llm_router, user_api_key_dict, data)
    except Exception as error:  # noqa: BLE001  # the 500 reports a failed cancel, never raises it over the save error
        return str(error)


async def _unsaved_batch_error(
    provider_batch_id: str,
    response_hidden_params: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    data: Mapping[str, object],
    error: Exception,
    prisma_client: "PrismaClient | None",
    sleep: Callable[[float], Awaitable[None]],
) -> _UnsavedBatchError:
    from litellm.proxy.utils import recreate_writer_on_read_only_transaction

    if PrismaDBExceptionHandler.is_read_only_transaction_error(error):
        recreate_writer_on_read_only_transaction(prisma_client)
    llm_router: Final = _proxy_llm_router()
    batch: Final = _unsaved_batch(llm_router, provider_batch_id, response_hidden_params)
    cancel_failure: Final = await _cancel_unsaved_batch(batch, llm_router, user_api_key_dict, data, sleep)
    admin_detail: Final = (
        f"LiteLLM could not save batch {sanitize_for_log(batch.provider_batch_id)} of {_unsaved_batch_owner(batch)} "
        f"after the provider created it: {sanitize_for_log(error)}. "
        + (
            "It cancelled the batch at the provider."
            if cancel_failure is None
            else f"It could not cancel the batch at the provider, so cancel it there: {sanitize_for_log(cancel_failure)}"
        )
    )
    verbose_logger.error(admin_detail)
    return _UnsavedBatchError(
        _UNSAVED_BATCH_CANCELLED_MESSAGE if cancel_failure is None else _UNSAVED_BATCH_NOT_CANCELLED_MESSAGE,
        f"\n{admin_detail}",
        may_still_run=cancel_failure is not None,
    )


def _provider_file_retrieve_credentials(
    *,
    llm_router: Router | None,
    model_id: str | None,
) -> Mapping[str, object] | None:
    if llm_router is None or model_id is None:
        return None
    try:
        credentials: Final = llm_router.registry().credentials(model_id, form="with_provider")
    except Exception as error:
        verbose_logger.warning(
            "Failed to retrieve credentials for provider file "
            f"model_id={sanitize_for_log(model_id)}: {sanitize_for_log(error)}"
        )
        return None
    return cast(Mapping[str, object], credentials) if credentials else None


_PROVIDER_FILE_RETRIEVE_PROVIDERS: Final[frozenset[str]] = frozenset(
    {
        "openai",
        "azure",
        "gemini",
        "vertex_ai",
        "bedrock",
        "hosted_vllm",
        "litellm_proxy",
        "manus",
        "anthropic",
        "mistral",
        "xai",
    }
)


def _model_name_file_retrieve_provider(model_name: str | None) -> FileRetrieveProvider | None:
    if model_name is None:
        return None
    provider, separator, _ = model_name.partition("/")
    if not separator or provider not in _PROVIDER_FILE_RETRIEVE_PROVIDERS:
        return None
    return cast(FileRetrieveProvider, provider)


def _has_provider_file_retrieve_route(
    *,
    router_credentials: Mapping[str, object] | None,
    model_name: str | None,
) -> bool:
    return bool(router_credentials) or _model_name_file_retrieve_provider(model_name) is not None


def _is_xai_batch_output(
    *,
    llm_router: Router | None,
    model_id: str | None,
    model_name: str | None,
    provider_file_id: str,
) -> bool:
    """Whether a batch output row holds an xAI batch's results, from its batch id and its deployment's provider."""
    if not is_xai_batch_results_id(provider_file_id):
        return False
    router_credentials: Final = _provider_file_retrieve_credentials(llm_router=llm_router, model_id=model_id)
    provider: Final = (router_credentials or {}).get("custom_llm_provider") or _model_name_file_retrieve_provider(
        model_name
    )
    return provider == LlmProviders.XAI.value


class _ManagedFileRow(Protocol):
    unified_file_id: str
    file_object: OpenAIFileObject
    model_mappings: Mapping[str, str]
    flat_model_file_ids: Sequence[str]
    storage_backend: Optional[str]
    storage_url: Optional[str]
    created_by: Optional[str]
    team_id: Optional[str]

    def model_dump(self) -> Mapping[str, object]: ...


class _ManagedFileTableActions(Protocol):
    async def find_first(self, where: Mapping[str, object]) -> Optional[_ManagedFileRow]: ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

    async def find_many(
        self,
        where: Mapping[str, object],
        take: int = ...,
        order: Union[Mapping[str, str], Sequence[Mapping[str, str]]] = ...,
        cursor: Mapping[str, str] = ...,
        skip: int = ...,
    ) -> Sequence[_ManagedFileRow]: ...

    async def upsert(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, object]]) -> _ManagedFileRow: ...

    async def delete(self, where: Mapping[str, str]) -> Optional[_ManagedFileRow]: ...

    async def delete_many(self, where: Mapping[str, object]) -> int: ...


class _ManagedObjectTableActions(Protocol):
    async def find_first(self, where: Mapping[str, object]) -> "Optional[PrismaManagedObjectRow]": ...

    async def find_many(
        self,
        where: Mapping[str, object],
        take: int,
        order: Union[Mapping[str, str], Sequence[Mapping[str, str]]],
        cursor: Mapping[str, str] = ...,
        skip: int = ...,
    ) -> "Sequence[PrismaManagedObjectRow]": ...

    async def upsert(
        self, where: Mapping[str, str], data: Mapping[str, Mapping[str, object]]
    ) -> "PrismaManagedObjectRow": ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

    async def create(self, data: Mapping[str, object]) -> "PrismaManagedObjectRow": ...


class _ManagedResourceDatabase(Protocol):
    @property
    def litellm_managedfiletable(self) -> _ManagedFileTableActions: ...

    async def query_raw(self, query: str, *args: object) -> object: ...

    @property
    def litellm_managedobjecttable(self) -> _ManagedObjectTableActions: ...


class _ManagedResourcePrismaClient(Protocol):
    @property
    def db(self) -> _ManagedResourceDatabase: ...


@runtime_checkable
class _WriterRoutedDatabase(Protocol):
    @property
    def writer(self) -> _ManagedResourceDatabase: ...


@runtime_checkable
class _UnifiedVectorStoreAccessChecker(Protocol):
    async def can_user_access_unified_resource_id(
        self, unified_resource_id: str, user_api_key_dict: UserAPIKeyAuth
    ) -> bool: ...


class _SchedulerWithJobLookup(Protocol):
    def get_job(self, job_id: str) -> object: ...


class _CursorPageArgs(TypedDict, total=False):
    cursor: Mapping[str, str]
    skip: int


class _RouterFileCallKwargs(TypedDict, total=False):
    client: ReadOnly[AsyncOpenAI | None]
    custom_llm_provider: ReadOnly[str | None]
    stored_s3_bucket_name: ReadOnly[str]


_MODEL_FILE_ID_MAPPING: Final = TypeAdapter(dict[str, str])
_MODEL_FILE_ID_MAPPINGS: Final = TypeAdapter(dict[str, dict[str, str]])
_COVERED_TARGET_MODEL_NAMES: Final = TypeAdapter(tuple[str, ...])
_TARGET_MODEL_NAMES_BY_DEPLOYMENT: Final = TypeAdapter(dict[str, tuple[str, ...]])
_FILE_UPLOAD_ONLY_FIELDS: Final = frozenset({"file", "purpose", "expires_after", "extra_body"})
_FILE_DELETE_RESERVED_FIELDS: Final = frozenset({"model", "file_id"})


@dataclass(frozen=True, slots=True)
class _ProviderUpload:
    model_id: str
    provider_file_id: str
    upload_call_id: str | None = None
    served_targets: frozenset[str] = frozenset()


def _file_hidden_params(file_object: OpenAIFileObject) -> dict[str, object]:
    return cast(  # cast-ok: preserve mapping operations on dynamic file metadata
        dict[str, object], getattr(file_object, HIDDEN_PARAMS_ATTR)
    )


def _targets_covered_by(file_objects: Sequence[OpenAIFileObject]) -> frozenset[str]:
    return frozenset(
        chain.from_iterable(
            _COVERED_TARGET_MODEL_NAMES.validate_python(
                _file_hidden_params(file_object).get("covered_target_model_names") or ()
            )
            for file_object in file_objects
        )
    )


def _provider_uploads(file_object: OpenAIFileObject) -> tuple[_ProviderUpload, ...]:
    file_hidden_params: Final = _file_hidden_params(file_object)
    model_file_id_mapping: Final = _MODEL_FILE_ID_MAPPING.validate_python(
        file_hidden_params.get("model_file_id_mapping") or {}
    )
    served_targets: Final = _TARGET_MODEL_NAMES_BY_DEPLOYMENT.validate_python(
        file_hidden_params.get("target_model_names_by_deployment") or {}
    )
    upload_call_id: Final = file_hidden_params.get("litellm_call_id")
    return tuple(
        _ProviderUpload(
            model_id=model_id,
            provider_file_id=provider_file_id,
            upload_call_id=upload_call_id if isinstance(upload_call_id, str) else None,
            served_targets=frozenset(served_targets.get(model_id, ())),
        )
        for model_id, provider_file_id in model_file_id_mapping.items()
    )


def _keep_rank(uploads: Sequence[_ProviderUpload], index: int) -> tuple[int, int]:
    served_target_count: Final = len(uploads[index].served_targets)
    return served_target_count, index if served_target_count else -index


def _repeats_an_earlier_upload(uploads: Sequence[_ProviderUpload], index: int) -> bool:
    upload: Final = uploads[index]
    return bool(upload.served_targets) and any(
        earlier.model_id == upload.model_id and upload.served_targets <= earlier.served_targets
        for earlier in uploads[:index]
    )


def _is_kept_upload(uploads: Sequence[_ProviderUpload], index: int) -> bool:
    if _repeats_an_earlier_upload(uploads, index):
        return False
    candidates: Final = tuple(
        i
        for i, upload in enumerate(uploads)
        if upload.model_id == uploads[index].model_id and not _repeats_an_earlier_upload(uploads, i)
    )
    return max(candidates, key=lambda i: _keep_rank(uploads, i)) == index


def _upload_from_trailing_id_fields(decoded_unified_file_id: str) -> _ProviderUpload:
    trailing_fields: Final = decoded_unified_file_id.rpartition(";llm_output_file_id,")[2]
    provider_file_id, _, model_id = trailing_fields.partition(";llm_output_file_model_id,")
    return _ProviderUpload(model_id=model_id, provider_file_id=provider_file_id)


def _carried_upload_missing_from(unified_file_id: str, model_file_ids: Mapping[str, str]) -> _ProviderUpload | None:
    decoded: Final = _is_base64_encoded_unified_file_id(unified_file_id)
    carried: Final = _upload_from_trailing_id_fields(decoded) if decoded else None
    if carried is None or model_file_ids.get(carried.model_id) in (None, carried.provider_file_id):
        return None
    return carried


async def _delete_provider_file(
    llm_router: Router,
    model_id: str,
    provider_file_id: str,
    request_data: Mapping[str, object],
) -> None:
    delete_data: Final = {k: v for k, v in request_data.items() if k not in _FILE_DELETE_RESERVED_FIELDS}
    await llm_router.afile_delete(
        model=model_id,
        file_id=provider_file_id,
        **cast(_RouterFileCallKwargs, {**delete_data, **stored_s3_bucket_kwargs(provider_file_id)}),
    )


def _with_own_nested_dicts(request_data: Mapping[str, object]) -> MappingProxyType[str, object]:
    return MappingProxyType({k: copy.copy(v) if isinstance(v, dict) else v for k, v in request_data.items()})


async def _delete_redundant_upload(
    llm_router: Router,
    upload: _ProviderUpload,
    delete_request: Mapping[str, object],
    parent_call_id: str | None,
) -> None:
    try:
        with internal_sub_call(parent_call_id):
            await _delete_provider_file(
                llm_router, upload.model_id, upload.provider_file_id, _with_own_nested_dicts(delete_request)
            )
    except Exception as error:
        verbose_logger.warning(
            f"Could not delete the redundant upload provider_file_id={sanitize_for_log(upload.provider_file_id)} "
            f"at deployment model_id={sanitize_for_log(upload.model_id)}: "
            f"{type(error).__name__} {sanitize_for_log(error)}"
        )


async def _delete_redundant_uploads(
    llm_router: Router,
    uploads: Sequence[_ProviderUpload],
    delete_request: Mapping[str, object],
) -> None:
    await asyncio.gather(
        *(_delete_redundant_upload(llm_router, upload, delete_request, upload.upload_call_id) for upload in uploads)
    )


def _start_deleting_redundant_uploads(
    llm_router: Router,
    uploads: Sequence[_ProviderUpload],
    create_file_request: CreateFileRequest,
) -> None:
    if not uploads:
        return
    delete_request: Final = MappingProxyType(
        {k: v for k, v in create_file_request.items() if k not in _FILE_UPLOAD_ONLY_FIELDS}
    )
    with post_response_phase():
        spawn_logging_task(
            asyncio.get_running_loop(),
            _delete_redundant_uploads(llm_router, uploads, delete_request),
            task_name="managed file repeat upload cleanup",
        )


def _managed_database(prisma_client: _ManagedResourcePrismaClient) -> _ManagedResourceDatabase:
    return prisma_client.db


def _managed_file_table(prisma_client: _ManagedResourcePrismaClient) -> _ManagedFileTableActions:
    return prisma_client.db.litellm_managedfiletable


class _ListedFileRow(Protocol):
    @property
    def unified_file_id(self) -> str: ...

    @property
    def file_object(self) -> object: ...

    @property
    def model_mappings(self) -> Mapping[str, object]: ...

    @property
    def storage_backend(self) -> str | None: ...


class _ScopedFileRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    unified_file_id: str
    file_object: JsonValue = None
    model_mappings: Mapping[str, JsonValue]
    storage_backend: str | None = None


_SCOPED_FILE_ROWS: Final = TypeAdapter(tuple[_ScopedFileRow, ...])


def _file_in_scope(row: _ListedFileRow, scope: FileListModelScope | None) -> bool:
    if scope is None or scope.holds(row.model_mappings, stored=row.storage_backend is not None):
        return True
    if scope.routes_uploaded_model_name is None:
        return False
    model: Final = decode_model_from_file_id(row.unified_file_id)
    return model is not None and scope.routes_uploaded_model_name(model)


def _owner_condition(owner_filter: Mapping[str, object]) -> tuple[str, tuple[str, ...]]:
    match owner_filter:
        case {"OR": [{"created_by": str() as user_id}, {"team_id": str() as team_id}]}:
            return '("created_by" = $1 OR "team_id" = $2)', (user_id, team_id)
        case {"created_by": str() as user_id}:
            return '"created_by" = $1', (user_id,)
        case {"team_id": str() as team_id}:
            return '"team_id" = $1', (team_id,)
        case _:
            return ("FALSE", ()) if owner_filter else ("TRUE", ())


async def _scoped_file_rows(
    database: _ManagedResourceDatabase,
    owner_filter: Mapping[str, object],
    model_mapping_keys: frozenset[str],
    cursor_id: str | None,
    direction: Literal["asc", "desc"],
    take: int,
) -> tuple[_ScopedFileRow, ...]:
    owner_condition, owner_params = _owner_condition(owner_filter)
    keys_param: Final = len(owner_params) + 1
    comparison: Final = "<" if direction == "desc" else ">"
    cursor_condition: Final = (
        f'AND ("created_at", "unified_file_id") {comparison} (SELECT "created_at", "unified_file_id" '
        f'FROM "LiteLLM_ManagedFileTable" WHERE "unified_file_id" = ${keys_param + 1}) '
        if cursor_id
        else ""
    )
    order: Final = direction.upper()
    rows: Final = await database.query_raw(
        'SELECT "unified_file_id", "file_object", "model_mappings", "storage_backend" FROM "LiteLLM_ManagedFileTable" '
        f'WHERE {owner_condition} AND ("model_mappings" ?| ${keys_param}::text[] OR "storage_backend" IS NOT NULL) '
        f'{cursor_condition}ORDER BY "created_at" {order}, "unified_file_id" {order} '
        f"LIMIT ${keys_param + (2 if cursor_id else 1)}",
        *owner_params,
        sorted(model_mapping_keys),
        *((cursor_id,) if cursor_id else ()),
        take,
    )
    return _SCOPED_FILE_ROWS.validate_python(rows)


def _iter_canonical_provider_file_ids(rows: Sequence[_ManagedFileRow]) -> Iterator[tuple[str, str]]:
    for row in rows:
        for provider_file_id in row.flat_model_file_ids:
            yield canonical_provider_file_id(provider_file_id), row.unified_file_id


def _iter_requested_provider_file_id_spellings(provider_file_ids: Sequence[str]) -> Iterator[str]:
    for provider_file_id in provider_file_ids:
        yield from provider_file_id_spellings(provider_file_id)


def _iter_provider_file_id_pairs(
    rows: Sequence[_ManagedFileRow],
    requested_provider_file_ids: Sequence[str],
) -> Iterator[tuple[str, str]]:
    unified_by_canonical_id: Final = dict(_iter_canonical_provider_file_ids(rows))
    for requested_provider_file_id in requested_provider_file_ids:
        if (
            unified_file_id := unified_by_canonical_id.get(canonical_provider_file_id(requested_provider_file_id))
        ) is not None:
            yield requested_provider_file_id, unified_file_id


def _managed_object_table(prisma_client: _ManagedResourcePrismaClient) -> _ManagedObjectTableActions:
    return prisma_client.db.litellm_managedobjecttable


def _writer_database(db: _ManagedResourceDatabase) -> _ManagedResourceDatabase:
    """Reads that feed a write must see the create that just happened; a lagging read replica may not"""
    return db.writer if isinstance(db, _WriterRoutedDatabase) else db


_JSON_VALUE_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_POSTGRES_UNSTORABLE_CHARACTER: Final = "\x00"


def _storable_text(text: str) -> str:
    return text.replace(_POSTGRES_UNSTORABLE_CHARACTER, "")


def _storable_end_user_id(end_user_id: str | None) -> str | None:
    """An id Postgres cannot store names no customer row, and stripping it could name someone else's."""
    return None if end_user_id is None or _POSTGRES_UNSTORABLE_CHARACTER in end_user_id else end_user_id


def _storable_json_value(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return _storable_text(value)
    if isinstance(value, list):
        return [_storable_json_value(item) for item in value]
    if isinstance(value, dict):
        return {_storable_text(key): _storable_json_value(item) for key, item in value.items()}
    return value


def postgres_storable_json(file_object: BaseModel) -> str:
    dumped: Final = file_object.model_dump_json()
    if "\\u0000" not in dumped:
        return dumped
    return _JSON_VALUE_ADAPTER.dump_json(_storable_json_value(_JSON_VALUE_ADAPTER.validate_json(dumped))).decode()


def _without_model_output(
    file_object: LiteLLMBatch | LiteLLMFineTuningJob | ResponsesAPIResponse,
) -> LiteLLMBatch | LiteLLMFineTuningJob | ResponsesAPIResponse:
    return (
        file_object.model_copy(update={"output": []}) if isinstance(file_object, ResponsesAPIResponse) else file_object
    )


def _with_model_id(
    file_object: LiteLLMBatch | LiteLLMFineTuningJob | ResponsesAPIResponse,
    model_id: str | None,
) -> LiteLLMBatch | LiteLLMFineTuningJob | ResponsesAPIResponse:
    return file_object if model_id is None else file_object.model_copy(update={"model_id": model_id})


async def _stored_model_id(managed_object_table: _ManagedObjectTableActions, unified_object_id: str) -> str | None:
    row: Final = await managed_object_table.find_first(where={"unified_object_id": unified_object_id})
    if row is None:
        return None
    try:
        parsed: Final = _JSON_VALUE_ADAPTER.validate_python(_decode_json_blob(row.file_object))
    except (json.JSONDecodeError, ValidationError):
        return None
    model_id: Final = parsed.get("model_id") if isinstance(parsed, dict) else None
    return model_id if isinstance(model_id, str) and model_id else None


def _storage_metadata_of(file_object: OpenAIFileObject | None) -> Mapping[str, str]:
    hidden_params: Final = cast(  # cast-ok: _hidden_params is an untyped attribute the upload path sets
        "Mapping[str, object]", getattr(file_object, "_hidden_params", None) or {}
    )
    return MappingProxyType(
        {key: value for key in ("storage_backend", "storage_url") if isinstance(value := hidden_params.get(key), str)}
    )


_MANAGED_RESPONSE_READ_CALL_TYPES: Final = frozenset({"aget_responses", "acancel_responses"})
_REQUEST_FIELDS: Final = TypeAdapter(dict[str, object])


def _addresses_a_proxy_issued_response(data: Mapping[str, object]) -> bool:
    from litellm.proxy.hooks.responses_id_security import decrypted_response_id

    addressed_id: Final = data.get(ADDRESSED_RESPONSE_ID_FIELD) or data.get("response_id")
    return (
        isinstance(addressed_id, str)
        and ResponsesAPIRequestUtils.get_model_id_from_response_id(decrypted_response_id(addressed_id)) is not None
    )


def _is_streamed_background_create(request: Mapping[str, object]) -> bool:
    return (
        request.get("stream") is True
        and isinstance(request.get("litellm_metadata"), dict)
        and requests_background(request)
    )


def _with_managed_background_marker(request: Mapping[str, object]) -> dict[str, object]:
    metadata_field: Final = "litellm_metadata" if isinstance(request.get("litellm_metadata"), dict) else "metadata"
    existing_metadata: Final = request.get(metadata_field)
    return {
        **request,
        metadata_field: {
            **(_REQUEST_FIELDS.validate_python(existing_metadata) if isinstance(existing_metadata, dict) else {}),
            MANAGED_BACKGROUND_RESPONSE_METADATA_KEY: True,
        },
    }


_MANAGED_FILES_TARGET: Final = "managed_files"
_PROVIDER_FILE_ID_KWARGS: Final = MappingProxyType(
    {
        CallTypes.acreate_batch: ("input_file_id",),
        CallTypes.acreate_fine_tuning_job: ("training_file", "validation_file"),
    }
)
_PROVIDER_FILE_ID_KEYS: Final = tuple(dict.fromkeys(chain.from_iterable(_PROVIDER_FILE_ID_KWARGS.values())))
_PROVIDER_FILE_RETRIEVE_RETRY_DELAYS_SECONDS: Final = (0.5, 1.0, 2.0)


class _SupportsKeyedGet(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


def _keyed_get(source: object, key: str, default: object = None) -> object:
    return require_attributes(source, _SupportsKeyedGet, "get").get(key, default)


class _PROXY_LiteLLMManagedFiles(CustomLogger, BaseFileEndpoints):
    # Class variables or attributes
    def __init__(
        self,
        internal_usage_cache: InternalUsageCache,
        prisma_client: PrismaClient,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], datetime] = get_utc_datetime,
    ):
        self.internal_usage_cache = internal_usage_cache
        self.prisma_client = prisma_client
        self._sleep = sleep
        self._clock = clock

    @staticmethod
    def _get_prometheus_logger():
        """Find PrometheusLogger from litellm.callbacks, if registered."""
        from litellm.integrations.prometheus import PrometheusLogger

        return PrometheusLogger.get_instance()

    @with_service_target(_MANAGED_FILES_TARGET)
    async def store_unified_file_id(
        self,
        file_id: str,
        file_object: Optional[OpenAIFileObject],
        litellm_parent_otel_span: Optional[Span],
        model_mappings: Dict[str, str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        verbose_logger.info(f"Storing LiteLLM Managed File object with id={file_id} in cache")
        storage_metadata: Final = _storage_metadata_of(file_object)
        flat_model_file_ids: Final = [
            canonical_provider_file_id(provider_file_id) for provider_file_id in model_mappings.values()
        ]
        if file_object is not None:
            litellm_managed_file_object = LiteLLM_ManagedFileTable(
                unified_file_id=file_id,
                file_object=file_object,
                model_mappings=model_mappings,
                flat_model_file_ids=flat_model_file_ids,
                created_by=resolve_resource_owner_id(user_api_key_dict),
                team_id=user_api_key_dict.team_id,
                updated_by=user_api_key_dict.user_id,
                storage_backend=storage_metadata.get("storage_backend"),
                storage_url=storage_metadata.get("storage_url"),
            )
            await self.internal_usage_cache.async_set_cache(
                key=file_id,
                value=litellm_managed_file_object.model_dump(),
                litellm_parent_otel_span=litellm_parent_otel_span,
            )

        ## STORE MODEL MAPPINGS IN DB

        db_data = {
            "unified_file_id": file_id,
            "model_mappings": json.dumps(model_mappings),
            "flat_model_file_ids": flat_model_file_ids,
            "created_by": resolve_resource_owner_id(user_api_key_dict),
            "team_id": user_api_key_dict.team_id,
            "updated_by": user_api_key_dict.user_id,
        }
        update_data = {
            "model_mappings": json.dumps(model_mappings),
            "flat_model_file_ids": flat_model_file_ids,
            "updated_by": user_api_key_dict.user_id,
        }

        if file_object is not None:
            file_object_json = file_object.model_dump_json()
            db_data["file_object"] = file_object_json
            update_data["file_object"] = file_object_json
            db_data.update(storage_metadata)
            update_data.update(storage_metadata)

            verbose_logger.debug(
                f"Storage metadata: storage_backend={db_data.get('storage_backend')}, "
                f"storage_url={db_data.get('storage_url')}"
            )

        result = await _managed_file_table(self.prisma_client).upsert(
            where={"unified_file_id": file_id},
            data={"create": db_data, "update": update_data},
        )
        verbose_logger.debug(f"LiteLLM Managed File object with id={file_id} stored in db: {result}")

    async def _resolve_creator_org_id(self, user_api_key_dict: UserAPIKeyAuth) -> Optional[str]:
        if user_api_key_dict.org_id:
            return user_api_key_dict.org_id
        if not user_api_key_dict.team_id:
            return None
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

        try:
            team: Final = await get_team_object(
                team_id=user_api_key_dict.team_id,
                prisma_client=self.prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_dict.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
            )
            return team.organization_id
        except Exception as e:
            verbose_logger.warning(f"could not resolve org for managed object attribution: {e}")
            return None

    @with_service_target(_MANAGED_FILES_TARGET)
    async def store_unified_object_id(
        self,
        unified_object_id: str,
        file_object: Union[LiteLLMBatch, LiteLLMFineTuningJob, "ResponsesAPIResponse"],
        litellm_parent_otel_span: Optional[Span],
        model_object_id: str,
        file_purpose: Literal["batch", "fine-tune", "response"],
        user_api_key_dict: UserAPIKeyAuth,
        request_tags: Sequence[str] | None = None,
        persist_attribution: bool = False,
        create_if_missing: bool = True,
        batch_processed: bool = False,
        creating_model_id: str | None = None,
        keep_stored_status: bool = False,
    ) -> None:
        """Persist a managed object row, caching it and upserting it in the DB.

        creating_model_id is the router deployment that created the object. It is kept
        inside the stored file_object JSON as `model_id`, because the raw provider id an
        unmanaged batch stores as unified_object_id says nothing about which deployment
        made it, and the cost poller needs that deployment to read the result back. A
        later observe of the row (create_if_missing=False) keeps the stored value rather
        than overwriting it with whichever deployment served the retrieve.

        persist_attribution is set only by the batch and background response creates,
        the callers that can speak for the creator; it gates the api_key, request_tags, and
        end_user_id columns that the cost poll jobs bill against, so a later poll or
        retrieve of the same object cannot record itself as the paying key. Like created_by and team_id,
        they are written only in the upsert create branch, never on update.

        A stored response keeps no model output: billing reads only its status and model from
        the row, so the row never holds generated content.

        create_if_missing is cleared by callers that observe a batch they did not
        create, such as a poll. They still refresh status and file_object, but a
        row absent from the table is left absent rather than created with the
        observer as its creator, because created_by and team_id are written from
        whoever calls the create branch.

        batch_processed is set by callers that have already billed the batch
        themselves, so CheckBatchCost skips the row instead of billing it twice.
        It is written only in the upsert create branch.

        keep_stored_status leaves the status column alone on update while file_object
        still takes the new status, for an ended batch the cost poller has yet to bill,
        since the poll query skips rows whose status column says the batch ended.
        """
        verbose_logger.info(f"Storing LiteLLM Managed {file_purpose} object with id={unified_object_id} in cache")
        managed_database: Final = _managed_database(self.prisma_client)
        managed_object_table: Final = managed_database.litellm_managedobjecttable
        preserved_model_id: Final = (
            creating_model_id
            if creating_model_id is not None or create_if_missing
            else await _stored_model_id(
                _writer_database(managed_database).litellm_managedobjecttable, unified_object_id
            )
        )
        stored_object: Final = _with_model_id(_without_model_output(file_object), preserved_model_id)
        litellm_managed_object = LiteLLM_ManagedObjectTable(
            unified_object_id=unified_object_id,
            model_object_id=model_object_id,
            file_purpose=file_purpose,
            file_object=stored_object,
        )
        await self.internal_usage_cache.async_set_cache(
            key=unified_object_id,
            value=litellm_managed_object.model_dump(),
            litellm_parent_otel_span=litellm_parent_otel_span,
        )

        from prisma import Json

        api_key = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict) or None
        end_user_id: Final = _storable_end_user_id(user_api_key_dict.end_user_id)
        billing_context: Final = creator_billing_context(user_api_key_dict) if persist_attribution else None
        attribution_columns = (
            {
                **({"api_key": api_key} if api_key is not None else {}),
                **({"request_tags": Json([_storable_text(tag) for tag in request_tags])} if request_tags else {}),
                **({"end_user_id": end_user_id} if end_user_id else {}),
                **({"creator_billing_context": Json(dict(billing_context))} if billing_context is not None else {}),
            }
            if persist_attribution
            else {}
        )
        # FIX: Update status and file_object on every operation to keep state in sync
        update_columns: Final = {
            "file_object": postgres_storable_json(stored_object),
            **({} if keep_stored_status else {"status": file_object.status}),
            "updated_by": user_api_key_dict.user_id,
        }
        if not create_if_missing:
            await managed_object_table.update_many(
                where={"unified_object_id": unified_object_id},
                data=update_columns,
            )
            return
        await managed_object_table.upsert(
            where={"unified_object_id": unified_object_id},
            data={
                "create": {
                    "unified_object_id": unified_object_id,
                    "file_object": postgres_storable_json(stored_object),
                    "model_object_id": model_object_id,
                    "file_purpose": file_purpose,
                    "created_by": resolve_resource_owner_id(user_api_key_dict),
                    "team_id": user_api_key_dict.team_id,
                    "org_id": await self._resolve_creator_org_id(user_api_key_dict),
                    "updated_by": user_api_key_dict.user_id,
                    "status": file_object.status,
                    **attribution_columns,
                    "batch_processed": batch_processed,
                },
                "update": update_columns,
            },
        )

    async def track_untracked_background_response(
        self,
        response_id: str,
        response: ResponsesAPIResponse,
        user_api_key_dict: UserAPIKeyAuth,
        request_tags: Sequence[str] | None = None,
    ) -> bool:
        if not _addresses_a_proxy_issued_response({"response_id": response_id}):
            return False
        from prisma import Json
        from prisma.errors import UniqueViolationError

        from litellm.proxy.hooks.responses_id_security import decrypted_response_id

        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict) or None
        try:
            await _managed_object_table(self.prisma_client).create(
                data={
                    "unified_object_id": response_id,
                    "model_object_id": decrypted_response_id(response_id),
                    "file_purpose": "response",
                    "file_object": postgres_storable_json(_without_model_output(response)),
                    "status": PENDING_RESPONSE_STATUSES[0],
                    "created_by": resolve_resource_owner_id(user_api_key_dict),
                    "team_id": user_api_key_dict.team_id,
                    "org_id": await self._resolve_creator_org_id(user_api_key_dict),
                    "updated_by": user_api_key_dict.user_id,
                    **({"api_key": api_key} if api_key is not None else {}),
                    **({"end_user_id": user_api_key_dict.end_user_id} if user_api_key_dict.end_user_id else {}),
                    **({"request_tags": Json([_storable_text(tag) for tag in request_tags])} if request_tags else {}),
                }
            )
        except UniqueViolationError:
            return False
        return True

    @with_service_target(_MANAGED_FILES_TARGET)
    async def get_unified_file_id(
        self, file_id: str, litellm_parent_otel_span: Optional[Span] = None
    ) -> Optional[LiteLLM_ManagedFileTable]:
        ## CHECK CACHE
        result = cast(
            Optional[dict],
            await self.internal_usage_cache.async_get_cache(
                key=file_id,
                litellm_parent_otel_span=litellm_parent_otel_span,
            ),
        )

        if result:
            return LiteLLM_ManagedFileTable.model_validate(result)

        ## CHECK DB
        db_object = await _managed_file_table(self.prisma_client).find_first(where={"unified_file_id": file_id})

        if db_object:
            return LiteLLM_ManagedFileTable.model_validate(db_object.model_dump())
        return None

    @with_service_target(_MANAGED_FILES_TARGET)
    async def delete_unified_file_id(
        self, file_id: str, litellm_parent_otel_span: Optional[Span] = None
    ) -> OpenAIFileObject:
        file_table: Final = _managed_file_table(self.prisma_client)
        ## get old value
        initial_value = await file_table.find_first(where={"unified_file_id": file_id})
        if initial_value is None:
            raise Exception(f"LiteLLM Managed File object with id={file_id} not found")
        ## delete old value
        await self.internal_usage_cache.async_set_cache(
            key=file_id,
            value=None,
            litellm_parent_otel_span=litellm_parent_otel_span,
        )
        await file_table.delete(where={"unified_file_id": file_id})
        return initial_value.file_object

    @with_service_target(_MANAGED_FILES_TARGET)
    async def forget_unified_file_id(self, file_id: str, litellm_parent_otel_span: Optional[Span] = None) -> None:
        file_table: Final = _managed_file_table(self.prisma_client)
        spellings: Final = list(provider_file_id_spellings(file_id))
        rows: Final = await file_table.find_many(
            where={
                "OR": [
                    {"unified_file_id": {"in": spellings}},  # bounded-ok: at most four spellings of one file id
                    {"flat_model_file_ids": {"hasSome": spellings}},
                ]
            }
        )
        # A row that maps other provider copies still owns them.
        forgotten_ids: Final = [row.unified_file_id for row in rows if len(row.flat_model_file_ids) <= 1]
        for forgotten_id in forgotten_ids:
            await self.internal_usage_cache.async_set_cache(
                key=forgotten_id, value=None, litellm_parent_otel_span=litellm_parent_otel_span
            )
        await file_table.delete_many(
            where={"unified_file_id": {"in": forgotten_ids}}  # bounded-ok: single-copy rows of one file id
        )

    async def can_user_call_unified_file_id(self, unified_file_id: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
        managed_file = await _managed_file_table(self.prisma_client).find_first(
            where={"unified_file_id": unified_file_id}
        )

        if managed_file:
            return can_access_resource(
                user_api_key_dict=user_api_key_dict,
                created_by=managed_file.created_by,
                resource_team_id=managed_file.team_id,
            )
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {unified_file_id}",
        )

    async def can_user_call_unified_object_id(self, unified_object_id: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
        managed_object = await _managed_object_table(self.prisma_client).find_first(
            where={"unified_object_id": unified_object_id}
        )

        if managed_object:
            return can_access_resource(
                user_api_key_dict=user_api_key_dict,
                created_by=managed_object.created_by,
                resource_team_id=managed_object.team_id,
            )
        raise HTTPException(
            status_code=404,
            detail=f"Object not found: {unified_object_id}",
        )

    async def enforce_batch_object_access(self, object_id: str, user_api_key_dict: UserAPIKeyAuth) -> None:
        """Deny access to a provider-format batch id owned by another caller.

        Ids with no ownership row (batches created before ownership tracking,
        or directly on the provider account) stay accessible so pass-through
        reads keep working.
        """
        if self.prisma_client is None:
            return
        managed_object = await _managed_object_table(self.prisma_client).find_first(
            where={"OR": [{"unified_object_id": object_id}, {"model_object_id": object_id}]}
        )
        if managed_object is None:
            return
        if not can_access_resource(
            user_api_key_dict=user_api_key_dict,
            created_by=managed_object.created_by,
            resource_team_id=managed_object.team_id,
        ):
            raise HTTPException(
                status_code=403,
                detail=f"User {user_api_key_dict.user_id} does not have access to the object {object_id}",
            )

    async def enforce_provider_file_access(self, file_id: str, user_api_key_dict: UserAPIKeyAuth) -> None:
        """Deny access to a provider-format file id owned by another caller.

        Ownership rows for provider-format ids are written when a managed
        batch's output/error files are first synced; ids with no row stay
        accessible so pass-through reads keep working.
        """
        if await self.provider_file_ids_denied_to((file_id,), user_api_key_dict):
            raise HTTPException(
                status_code=403,
                detail=f"User {user_api_key_dict.user_id} does not have access to the file {file_id}",
            )

    async def provider_file_ids_denied_to(
        self, file_ids: Sequence[str], user_api_key_dict: UserAPIKeyAuth
    ) -> Sequence[str]:
        """The provider-format file ids, out of ``file_ids``, that another caller owns. Ids with no ownership row
        are not denied, the same as ``enforce_provider_file_access``."""
        if self.prisma_client is None or not file_ids:
            return ()
        spellings_by_id: Final = MappingProxyType(
            {file_id: frozenset(provider_file_id_spellings(file_id)) for file_id in dict.fromkeys(file_ids)}
        )
        spellings: Final = sorted(frozenset(chain.from_iterable(spellings_by_id.values())))
        table: Final = _managed_file_table(self.prisma_client)
        managed_files: Final = (
            *await find_many_in(table, "unified_file_id", spellings),
            *chain.from_iterable(
                [
                    await table.find_many(
                        where={"flat_model_file_ids": {"hasSome": spellings[start : start + IN_LIST_CHUNK_SIZE]}}
                    )
                    for start in range(0, len(spellings), IN_LIST_CHUNK_SIZE)
                ]
            ),
        )
        denied_files: Final = tuple(
            managed_file
            for managed_file in managed_files
            if not can_access_resource(
                user_api_key_dict=user_api_key_dict,
                created_by=managed_file.created_by,
                resource_team_id=managed_file.team_id,
            )
        )
        denied_spellings: Final = frozenset(
            chain(
                (managed_file.unified_file_id for managed_file in denied_files),
                chain.from_iterable(managed_file.flat_model_file_ids for managed_file in denied_files),
            )
        )
        return tuple(
            file_id
            for file_id, own_spellings in spellings_by_id.items()
            if not own_spellings.isdisjoint(denied_spellings)
        )

    async def store_batch_output_file_ownership(
        self, response: LiteLLMBatch, litellm_parent_otel_span: Optional[Span]
    ) -> None:
        """Record ownership rows for a batch's provider-format output/error
        file ids, inherited from the owning batch row (never the caller), so
        file reads can be isolation-checked."""
        provider_file_ids = tuple(
            file_id
            for file_id in (
                response.output_file_id,
                response.error_file_id,
            )
            if file_id and not _is_base64_encoded_unified_file_id(file_id)
        )
        if not provider_file_ids:
            return
        if self.prisma_client is None:
            return
        batch_row = await _managed_object_table(self.prisma_client).find_first(where={"unified_object_id": response.id})
        if batch_row is None or (batch_row.created_by is None and batch_row.team_id is None):
            return
        owner_identity = UserAPIKeyAuth(user_id=batch_row.created_by, team_id=batch_row.team_id)
        for file_id in provider_file_ids:
            model_name = decode_model_from_file_id(file_id)
            raw_file_id = canonical_provider_file_id(get_original_file_id(file_id))
            await self.store_batch_output_file(
                unified_file_id=file_id,
                provider_file_id=raw_file_id,
                model_id=model_name or None,
                model_name=model_name,
                litellm_parent_otel_span=litellm_parent_otel_span,
                owner=owner_identity,
            )

    async def _afile_retrieve_with_retries(
        self,
        *,
        provider_file_id: str,
        call_options: Mapping[str, object],
    ) -> OpenAIFileObject:
        """Retrieve provider file details with transient retries and SDK retries disabled."""
        retrieve_file: Final = cast(_ManagedFileRetrieve, litellm.afile_retrieve)
        retrieve_options: Final = cast(
            FileRetrieveCallOptions,
            {**call_options, **stored_s3_bucket_kwargs(provider_file_id), "max_retries": 0},
        )
        for attempt in range(len(_PROVIDER_FILE_RETRIEVE_RETRY_DELAYS_SECONDS) + 1):
            if attempt > 0:
                await self._sleep(_PROVIDER_FILE_RETRIEVE_RETRY_DELAYS_SECONDS[attempt - 1])
            try:
                return await retrieve_file(
                    file_id=provider_file_id,
                    **retrieve_options,
                )
            except Exception as error:
                if not _is_transient_file_retrieve_error(error) or attempt == len(
                    _PROVIDER_FILE_RETRIEVE_RETRY_DELAYS_SECONDS
                ):
                    raise
        raise RuntimeError("Provider file retrieve retry loop ended without a result")

    async def _fetch_provider_file_object(
        self,
        *,
        unified_file_id: str,
        provider_file_id: str,
        model_id: str | None,
        model_name: str | None,
        llm_router: Router | None = None,
        raise_on_failure: bool = False,
        allow_default_provider: bool = False,
    ) -> tuple[OpenAIFileObject | None, bool]:
        """Fetch provider file details through the configured route under a total timeout."""
        route_llm_router: Final = llm_router if llm_router is not None else _proxy_llm_router()
        router_credentials: Final = _provider_file_retrieve_credentials(
            llm_router=route_llm_router,
            model_id=model_id,
        )
        model_name_provider: Final = _model_name_file_retrieve_provider(model_name)
        fetch_route_available: Final = _has_provider_file_retrieve_route(
            router_credentials=router_credentials,
            model_name=model_name,
        )
        default_provider_route: Final = allow_default_provider and route_llm_router is not None
        if not fetch_route_available and not default_provider_route:
            return None, False

        try:
            if router_credentials is not None:
                provider_file_object: Final = await asyncio.wait_for(
                    self._afile_retrieve_with_retries(
                        provider_file_id=provider_file_id,
                        call_options=router_credentials,
                    ),
                    timeout=BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS,
                )
                return provider_file_object.model_copy(update={"id": unified_file_id}), True
            if model_name_provider is not None:
                provider_file_object_by_model_name: Final = await asyncio.wait_for(
                    self._afile_retrieve_with_retries(
                        provider_file_id=provider_file_id,
                        call_options={"custom_llm_provider": model_name_provider},
                    ),
                    timeout=BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS,
                )
                return (
                    provider_file_object_by_model_name.model_copy(update={"id": unified_file_id}),
                    True,
                )
            if default_provider_route:
                provider_file_object_by_default_route: Final = await asyncio.wait_for(
                    self._afile_retrieve_with_retries(
                        provider_file_id=provider_file_id,
                        call_options=router_credentials or {},
                    ),
                    timeout=BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS,
                )
                return (
                    provider_file_object_by_default_route.model_copy(update={"id": unified_file_id}),
                    True,
                )
            return None, False
        except Exception as error:
            verbose_logger.warning(
                "Failed to retrieve batch file object for "
                f"provider_file_id={sanitize_for_log(provider_file_id)}: "
                f"{type(error).__name__} {sanitize_for_log(error)}"
            )
            if raise_on_failure:
                if isinstance(error, TimeoutError) and not str(error):
                    raise TimeoutError(
                        f"Provider file retrieve timed out after {BATCH_OUTPUT_FILE_LOOKUP_TIMEOUT_SECONDS} seconds"
                    ) from error
                raise
            return None, True

    async def _save_refreshed_file_object(
        self,
        stored: LiteLLM_ManagedFileTable,
        file_object: OpenAIFileObject,
    ) -> None:
        if not await ManagedFileRepository(self.prisma_client).update_file_object(stored.unified_file_id, file_object):
            return
        refreshed_row: Final = stored.model_copy(update={"file_object": file_object})
        await self.internal_usage_cache.async_set_cache(
            key=stored.unified_file_id,
            value=refreshed_row.model_dump(),
            litellm_parent_otel_span=None,
        )

    async def _save_xai_refreshed_file_object(
        self,
        stored: LiteLLM_ManagedFileTable,
        file_object: OpenAIFileObject,
    ) -> OpenAIFileObject | None:
        """Save an xAI batch output's refreshed details, keeping a known size, only over the row as read; drop the cached copy if a newer write won."""
        stored_object: Final = _parse_managed_file_object(stored.file_object, stored.unified_file_id)
        sized_file_object: Final = _over_stored_object(file_object, stored_object)
        if not await ManagedFileRepository(self.prisma_client).update_file_object(
            stored.unified_file_id,
            sized_file_object,
            if_file_object=_stored_json_text(stored.file_object) if stored.file_object is not None else None,
        ):
            await self.internal_usage_cache.async_set_cache(
                key=stored.unified_file_id, value=None, litellm_parent_otel_span=None
            )
            return None
        await self.internal_usage_cache.async_set_cache(
            key=stored.unified_file_id,
            value=stored.model_copy(update={"file_object": sized_file_object}).model_dump(),
            litellm_parent_otel_span=None,
        )
        return sized_file_object

    async def _save_batch_output_file_object(
        self,
        stored: LiteLLM_ManagedFileTable,
        file_object: OpenAIFileObject,
        size_bytes: int | None,
    ) -> None:
        """Save an xAI batch output's details; after losing to a refresh, size the refreshed details instead of replacing them."""
        current_row: LiteLLM_ManagedFileTable | None = stored  # rebind-ok: the row as last read
        details: OpenAIFileObject = file_object  # rebind-ok: a concurrent refresh's details replace the job's copy
        for _ in range(_MEASURED_SIZE_SAVE_ATTEMPTS):
            if current_row is None:
                return
            saved = await self._save_xai_refreshed_file_object(  # rebind-ok: per attempt
                current_row, _with_measured_size(details, size_bytes)
            )
            if saved is not None or not size_bytes:
                return
            latest_row = await ManagedFileRepository(  # rebind-ok: per attempt
                self.prisma_client, use_writer=True
            ).table.find_first(where={"unified_file_id": stored.unified_file_id})
            current_row = (
                None if latest_row is None else LiteLLM_ManagedFileTable.model_validate(latest_row.model_dump())
            )
            latest_object = None if current_row is None else current_row.file_object  # rebind-ok: per attempt
            if latest_object is not None and not latest_object.litellm_details_fallback:
                details = latest_object

    async def store_batch_output_file(
        self,
        *,
        unified_file_id: str,
        provider_file_id: str,
        model_id: str | None,
        model_name: str | None = None,
        owner: UserAPIKeyAuth,
        litellm_parent_otel_span: Span | None,
        size_bytes: int | None = None,
        fetch_provider_details: bool = True,
    ) -> None:
        """Register batch output or error file metadata, optionally fetching provider details."""
        stored_file: Final = await self.get_unified_file_id(unified_file_id, litellm_parent_otel_span)
        stored_object: Final = stored_file.file_object if stored_file is not None else None
        if not fetch_provider_details:
            if stored_file is not None:
                return
            router_credentials: Final = _provider_file_retrieve_credentials(
                llm_router=_proxy_llm_router(),
                model_id=model_id,
            )
            file_object_without_provider_details: Final = _batch_output_file_object(
                unified_file_id,
                provider_file_id,
                size_bytes or 0,
                fallback=_has_provider_file_retrieve_route(
                    router_credentials=router_credentials,
                    model_name=model_name,
                ),
            )
            await self.store_unified_file_id(
                file_id=unified_file_id,
                file_object=file_object_without_provider_details,
                litellm_parent_otel_span=litellm_parent_otel_span,
                model_mappings={model_id: provider_file_id} if model_id else {},
                user_api_key_dict=owner,
            )
            return
        if stored_object is not None and not stored_object.litellm_details_fallback:
            if (
                stored_file is not None
                and size_bytes
                and not stored_object.bytes
                and _is_xai_batch_output(
                    llm_router=_proxy_llm_router(),
                    model_id=model_id,
                    model_name=model_name,
                    provider_file_id=provider_file_id,
                )
            ):
                await self._save_batch_output_file_object(stored_file, stored_object, size_bytes)
            return

        fallback_written_recently: Final = (
            stored_object is not None
            and time.time() - stored_object.created_at < BATCH_OUTPUT_FILE_FALLBACK_RETRY_AFTER_SECONDS
        )
        provider_fetch_result: Final = (
            (None, True)
            if fallback_written_recently
            else await self._fetch_provider_file_object(
                unified_file_id=unified_file_id,
                provider_file_id=provider_file_id,
                model_id=model_id,
                model_name=model_name,
            )
        )
        provider_object, fetch_route_available = provider_fetch_result
        if (
            stored_file is not None
            and provider_object is None
            and (size_bytes is None or (stored_object is not None and stored_object.bytes == size_bytes))
        ):
            return

        file_object: Final = (
            provider_object
            if provider_object is not None
            else (
                stored_object.model_copy(update={"bytes": size_bytes})
                if stored_object is not None and size_bytes is not None
                else _batch_output_file_object(
                    unified_file_id,
                    provider_file_id,
                    size_bytes or 0,
                    fallback=fetch_route_available,
                )
            )
        )

        xai_batch_output: Final = _is_xai_batch_output(
            llm_router=_proxy_llm_router(),
            model_id=model_id,
            model_name=model_name,
            provider_file_id=provider_file_id,
        )
        if stored_file is not None and xai_batch_output:
            await self._save_batch_output_file_object(stored_file, file_object, size_bytes)
            return
        if stored_file is not None:
            await self._save_refreshed_file_object(stored_file, file_object)
            return

        await self.store_unified_file_id(
            file_id=unified_file_id,
            file_object=_with_measured_size(file_object, size_bytes) if xai_batch_output else file_object,
            litellm_parent_otel_span=litellm_parent_otel_span,
            model_mappings={model_id: provider_file_id} if model_id else {},
            user_api_key_dict=owner,
        )

    async def register_provider_file(
        self,
        *,
        provider_file_id: str,
        content_type: str,
        deployment: TeamProviderDeployment,
        owner: UserAPIKeyAuth,
        llm_router: Router | None,
    ) -> str | None:
        unified_file_id: Final = self.get_unified_output_file_id(
            provider_file_id, deployment.deployment_id, deployment.public_model_name, file_type=content_type
        )
        provider_file_object, _ = await self._fetch_provider_file_object(
            unified_file_id=unified_file_id,
            provider_file_id=provider_file_id,
            model_id=deployment.deployment_id,
            model_name=None,
            llm_router=llm_router,
        )
        if provider_file_object is None:
            return None
        try:
            await self.store_unified_file_id(
                file_id=unified_file_id,
                file_object=provider_file_object,
                litellm_parent_otel_span=None,
                model_mappings={deployment.deployment_id: provider_file_id},
                user_api_key_dict=owner,
            )
        except Exception as error:  # noqa: BLE001  # the upload succeeded, so the caller keeps the provider id
            verbose_logger.warning(
                f"Failed to register provider_file_id={sanitize_for_log(provider_file_id)} as a managed file: "
                f"{type(error).__name__} {sanitize_for_log(error)}"
            )
            return None
        return unified_file_id

    async def list_user_batches(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        limit: Optional[int] = None,
        after: Optional[str] = None,
        provider: Optional[str] = None,
        target_model_names: Optional[str] = None,
        llm_router: Optional[Router] = None,
    ) -> Dict[str, object]:
        # Provider filtering is not supported for managed batches
        # This is because the encoded object ids stored in the managed objects table do not contain the provider information
        # To support provider filtering, we would need to store the provider information in the encoded object ids
        if provider:
            raise ProxyException(
                message="Filtering by 'provider' is not supported when using managed batches.",
                type="invalid_request_error",
                param="provider",
                code=400,
            )

        # Model name filtering is not supported for managed batches
        # This is because the encoded object ids stored in the managed objects table do not contain the model name
        # A hash of the model name + litellm_params for the model name is encoded as the model id. This is not sufficient to reliably map the target model names to the model ids.
        if target_model_names:
            raise ProxyException(
                message="Filtering by 'target_model_names' is not supported when using managed batches.",
                type="invalid_request_error",
                param="target_model_names",
                code=400,
            )

        if limit == 0:
            return build_list_page([])

        owner_filter = build_owner_filter(user_api_key_dict)
        if owner_filter is None:
            return build_list_page([])

        where_clause: Dict[str, object] = {"file_purpose": "batch", **owner_filter}

        if after:
            cursor_row = await _managed_object_table(self.prisma_client).find_first(
                where={**where_clause, "unified_object_id": after}
            )
            if cursor_row is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid 'after' cursor: no batch found with id '{after}'.",
                )

        page_size: Final = min(limit or 20, 100)
        matches: Final = await self._collect_listed_batches(
            where_clause=where_clause,
            after=after,
            wanted=page_size + 1,
            user_api_key_dict=user_api_key_dict,
        )
        return build_list_page(list(matches[:page_size]), has_more=len(matches) > page_size)

    async def _collect_listed_batches(
        self,
        where_clause: Mapping[str, object],
        after: Optional[str],
        wanted: int,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> tuple[LiteLLMBatch, ...]:
        """Read chunks newest-first until ``wanted`` batches survive parsing and
        file-id resolution or the caller's rows run out, so a run of rows that will
        not parse refills the page instead of emptying it. The first chunk is
        ``wanted`` rows, so a healthy page still costs one query; a scan that has to
        continue widens to ``FILE_LIST_CONTINUATION_CHUNK_SIZE`` like ``afile_list``,
        and every chunk advances the keyset cursor, so the walk ends once the
        caller's rows are exhausted."""
        matches: tuple[LiteLLMBatch, ...] = ()  # rebind-ok: accumulates survivors across chunks
        cursor_id: Optional[str] = after  # rebind-ok: keyset cursor advances to each chunk's last row
        chunk_size: int = wanted  # rebind-ok: widens once a scan has to continue past the first chunk
        while len(matches) < wanted:
            cursor_args: _CursorPageArgs = {"cursor": {"unified_object_id": cursor_id}, "skip": 1} if cursor_id else {}
            chunk = await _managed_object_table(self.prisma_client).find_many(
                where=where_clause,
                take=chunk_size,
                order=[{"created_at": "desc"}, {"unified_object_id": "desc"}],
                **cursor_args,
            )
            matches = matches + await self._resolve_listed_rows(
                rows=chunk, wanted=wanted - len(matches), user_api_key_dict=user_api_key_dict
            )
            if len(chunk) < chunk_size:
                break
            cursor_id = chunk[-1].unified_object_id
            chunk_size = max(chunk_size, FILE_LIST_CONTINUATION_CHUNK_SIZE)
        return matches

    async def _resolve_listed_rows(
        self,
        rows: "Sequence[PrismaManagedObjectRow]",
        wanted: int,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> tuple[LiteLLMBatch, ...]:
        parsed_rows: Final = tuple(
            (row, batch_obj) for row in rows if (batch_obj := _parse_managed_batch_row(row)) is not None
        )
        unified_id_by_raw_id: Final = await map_raw_file_ids_to_unified(
            raw_file_ids=frozenset(
                file_id
                for _, batch_obj in parsed_rows
                for file_id in (batch_obj.input_file_id, batch_obj.output_file_id, batch_obj.error_file_id)
                if file_id and not _is_base64_encoded_unified_file_id(file_id)
            ),
            prisma_client=self.prisma_client,
        )
        resolved: Final[list[LiteLLMBatch]] = []  # mutable-ok: resolution stops as soon as the page is full
        for row, batch_obj in parsed_rows:
            if len(resolved) == wanted:
                break
            resolved_batch = await self._resolve_listed_batch(
                row=row,
                batch_obj=batch_obj,
                unified_id_by_raw_id=unified_id_by_raw_id,
                user_api_key_dict=user_api_key_dict,
            )
            if resolved_batch is not None:
                resolved.append(resolved_batch)
        return tuple(resolved)

    async def _resolve_listed_batch(
        self,
        row: "PrismaManagedObjectRow",
        batch_obj: LiteLLMBatch,
        unified_id_by_raw_id: Mapping[str, str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> Optional[LiteLLMBatch]:
        apply_unified_file_ids(batch_obj, unified_id_by_raw_id)
        try:
            await ensure_batch_response_managed_file_ids(
                response=batch_obj,
                managed_files_obj=self,
                prisma_client=self.prisma_client,
                verbose_proxy_logger=verbose_logger,
                user_api_key_dict=user_api_key_dict,
                db_batch_object=row,
                unified_batch_id=_is_base64_encoded_unified_file_id(row.unified_object_id),
                fetch_provider_details=False,
            )
        except Exception as e:
            verbose_logger.warning(f"Failed to resolve managed file ids for batch {row.unified_object_id}: {e}")
            return None
        return batch_obj

    async def get_unified_file_ids_for_provider_file_ids(
        self,
        provider_file_ids: Sequence[str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> Mapping[str, str]:
        if not provider_file_ids:
            return MappingProxyType({})

        unique_provider_file_ids: Final = tuple(dict.fromkeys(provider_file_ids))
        owner_filter: Final = build_owner_filter(user_api_key_dict)
        if owner_filter is None:
            return MappingProxyType({})

        provider_file_ids_list: Final = [  # mutable-ok: Prisma hasSome requires a list
            *dict.fromkeys(_iter_requested_provider_file_id_spellings(unique_provider_file_ids))
        ]
        rows: Final = await _managed_file_table(self.prisma_client).find_many(
            where={  # mutable-ok: Prisma requires a plain dictionary for where
                **owner_filter,
                "flat_model_file_ids": {  # mutable-ok: Prisma requires a plain filter dictionary
                    "hasSome": provider_file_ids_list,
                },
            }
        )
        return MappingProxyType(dict(_iter_provider_file_id_pairs(rows, unique_provider_file_ids)))

    async def get_user_created_file_ids(
        self, user_api_key_dict: UserAPIKeyAuth, model_object_ids: List[str]
    ) -> List[OpenAIFileObject]:
        """
        Get all file ids the caller is allowed to see for a list of model
        object ids. Service-account keys (no user_id) are scoped to their
        team via ``team_id``; admins see all matches.

        Returns:
         - List of OpenAIFileObject's
        """
        owner_filter = build_owner_filter(user_api_key_dict)
        if owner_filter is None:
            return []

        file_ids = await _managed_file_table(self.prisma_client).find_many(
            where={
                **owner_filter,
                "flat_model_file_ids": {"hasSome": model_object_ids},
            }
        )
        return [
            _public_file_object(parsed_file_object, row.unified_file_id)
            for row in file_ids
            if (parsed_file_object := _parse_managed_file_object(row.file_object, row.unified_file_id)) is not None
        ]

    async def check_managed_file_id_access(self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth) -> bool:
        retrieve_file_id = cast(Optional[str], data.get("file_id"))
        potential_file_id = _is_base64_encoded_unified_file_id(retrieve_file_id) if retrieve_file_id else False
        if potential_file_id and retrieve_file_id:
            if await self.can_user_call_unified_file_id(retrieve_file_id, user_api_key_dict):
                return True
            else:
                raise HTTPException(
                    status_code=403,
                    detail=f"User {user_api_key_dict.user_id} does not have access to the file {retrieve_file_id}",
                )
        if retrieve_file_id:
            await self.enforce_provider_file_access(retrieve_file_id, user_api_key_dict)
        return False

    async def _model_routed_file_bucket(
        self, file_id: object, litellm_parent_otel_span: Span | None
    ) -> Mapping[str, str]:
        """Restore storage context from an access-checked direct file's recorded mapping."""
        if not isinstance(file_id, str):
            return {}
        model: Final = decode_model_from_file_id(file_id)
        if model is None:
            return {}
        provider_id: Final = get_original_file_id(file_id)
        if not provider_id.startswith("s3://"):
            return {}
        recorded_file: Final = await self.get_unified_file_id(file_id, litellm_parent_otel_span)
        if recorded_file is None:
            return {}
        stored_provider_id: Final = recorded_file.model_mappings.get(model)
        if stored_provider_id is None or canonical_provider_file_id(stored_provider_id) != canonical_provider_file_id(
            provider_id
        ):
            return {}
        # The caller's encoded URI is only an address; the matching server record grants bucket context.
        return stored_s3_bucket_kwargs(stored_provider_id)

    async def check_image_edit_file_ids_access(
        self, file_ids: Sequence[str], user_api_key_dict: UserAPIKeyAuth
    ) -> None:
        if len(file_ids) > _MAX_IMAGE_EDIT_FILE_IDS:
            raise HTTPException(
                status_code=400,
                detail=f"An image edit can reference at most {_MAX_IMAGE_EDIT_FILE_IDS} distinct files, got {len(file_ids)}",
            )
        unified_file_ids: Final = tuple(filter(_is_base64_encoded_unified_file_id, file_ids))
        for unified_file_id in unified_file_ids:
            await self.check_managed_file_id_access({"file_id": unified_file_id}, user_api_key_dict)
        provider_file_ids: Final = tuple(file_id for file_id in file_ids if file_id not in unified_file_ids)
        denied: Final = await self.provider_file_ids_denied_to(provider_file_ids, user_api_key_dict)
        if denied:
            raise HTTPException(
                status_code=403,
                detail=f"User {user_api_key_dict.user_id} does not have access to the file {denied[0]}",
            )

    async def check_file_ids_access(
        self,
        file_ids: Sequence[str],
        user_api_key_dict: UserAPIKeyAuth,
        *,
        include_gemini_files_api_uris: bool = False,
    ) -> None:
        """
        Check if the user has access to a list of file IDs.
        Checks unified file IDs and, when enabled, Gemini Files API references.

        Args:
            file_ids: List of file IDs to check access for
            user_api_key_dict: User API key authentication details

        Raises:
            HTTPException: If user doesn't have access to any of the files
        """
        for file_id in dict.fromkeys(file_ids):
            if _is_base64_encoded_unified_file_id(file_id) or (
                include_gemini_files_api_uris and file_id.startswith(GEMINI_FILES_API_URI_PREFIXES)
            ):
                await self.check_managed_file_id_access({"file_id": file_id}, user_api_key_dict)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: Dict,
        call_type: CallTypesLiteral,
    ) -> Union[Exception, str, Dict, None]:
        """
        - Detect litellm_proxy/ file_id
        - add dictionary of mappings of litellm_proxy/ file_id -> provider_file_id => {litellm_proxy/file_id: {"model_id": id, "file_id": provider_file_id}}
        """
        ### HANDLE FILE ACCESS ###  - ensure user has access to the file
        if (
            call_type == CallTypes.afile_content.value
            or call_type == CallTypes.afile_delete.value
            or call_type == CallTypes.afile_retrieve.value
            or call_type == CallTypes.afile_content.value
        ):
            await self.check_managed_file_id_access(data, user_api_key_dict)
            stored_bucket: Final = await self._model_routed_file_bucket(
                _REQUEST_FIELDS.validate_python(data).get("file_id"), user_api_key_dict.parent_otel_span
            )
            if stored_bucket:
                return {**data, **stored_bucket}

        ### HANDLE TRANSFORMATIONS ###
        # Check both completion and acompletion call types
        is_completion_call = call_type == CallTypes.completion.value or call_type == CallTypes.acompletion.value

        if is_completion_call:
            messages = data.get("messages")
            if messages:
                file_ids = self.get_file_ids_from_messages(messages)
                if file_ids:
                    # Check user has access to all managed files
                    await self.check_file_ids_access(file_ids, user_api_key_dict, include_gemini_files_api_uris=True)

                    await self._convert_storage_files_to_base64(
                        messages=messages,
                        file_ids=file_ids,
                        litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                    )

                    model_file_id_mapping = await self.get_model_file_id_mapping(
                        file_ids, user_api_key_dict.parent_otel_span
                    )
                    data["model_file_id_mapping"] = model_file_id_mapping
        elif call_type == CallTypes.aresponses.value or call_type == CallTypes.responses.value:
            # Handle managed files in responses API input and tools
            responses_file_ids: Final[list[str]] = []

            # Extract file IDs from input parameter
            input_data = data.get("input")
            if input_data:
                await self.check_file_ids_access(
                    list(_media_file_ids_from_responses_input(_keyed_get(data, "input"))),
                    user_api_key_dict,
                    include_gemini_files_api_uris=True,
                )
                responses_file_ids.extend(self.get_file_ids_from_responses_input(input_data))

            # Extract file IDs from tools parameter (e.g., code_interpreter container)
            tools = data.get("tools")
            if tools:
                responses_file_ids.extend(self.get_file_ids_from_responses_tools(tools))

            if responses_file_ids:
                # Check user has access to all managed files
                await self.check_file_ids_access(
                    responses_file_ids, user_api_key_dict, include_gemini_files_api_uris=True
                )

                stored_files: Final = await self._stored_files(
                    list(dict.fromkeys(responses_file_ids)), user_api_key_dict.parent_otel_span
                )
                input_items: Final = as_object_list(cast(object, input_data))
                if stored_files and input_items is not None:
                    data["input"] = [_inlined_responses_item(item, stored_files) for item in input_items]

                model_file_id_mapping = await self.get_model_file_id_mapping(
                    responses_file_ids, user_api_key_dict.parent_otel_span
                )
                data["model_file_id_mapping"] = model_file_id_mapping

            await self.check_responses_vector_store_access(data, user_api_key_dict)
            create_request: Final = _REQUEST_FIELDS.validate_python(data)
            if _is_streamed_background_create(create_request):
                return _with_managed_background_marker(create_request)
        elif call_type in _GENERATE_CONTENT_CALL_TYPES:
            await self.check_file_ids_access(
                _generate_content_file_ids(_REQUEST_FIELDS.validate_python(data)),
                user_api_key_dict,
                include_gemini_files_api_uris=True,
            )
        elif call_type == CallTypes.acreate_interaction.value:
            interaction_input: Final = _REQUEST_FIELDS.validate_python(data).get("input")
            responses_input: Final[list[dict[str, object]]] = [
                {"role": "user", "content": list(_interaction_parts(interaction_input))}
            ]
            await self.check_file_ids_access(
                (
                    *self.get_file_ids_from_responses_input(responses_input),
                    *_media_file_ids_from_responses_input(responses_input),
                    *_interaction_media_uris(interaction_input),
                ),
                user_api_key_dict,
                include_gemini_files_api_uris=True,
            )
        elif call_type == CallTypes.anthropic_messages.value:
            await self.check_file_ids_access(
                _anthropic_messages_file_ids(_REQUEST_FIELDS.validate_python(data).get("messages")),
                user_api_key_dict,
                include_gemini_files_api_uris=True,
            )
        elif call_type == CallTypes.afile_content.value:
            retrieve_file_id = cast(Optional[str], data.get("file_id"))
            potential_file_id = _is_base64_encoded_unified_file_id(retrieve_file_id) if retrieve_file_id else False
            if potential_file_id and "llm_output_file_id," in potential_file_id:
                model_id = self.get_model_id_from_unified_file_id(potential_file_id)
                if model_id:
                    provider_file_id: Final = self.get_output_file_id_from_unified_file_id(potential_file_id)
                    data["model"] = model_id
                    data["file_id"] = provider_file_id
                    data.update(stored_s3_bucket_kwargs(provider_file_id))
        elif call_type == CallTypes.aimage_edit.value or call_type == CallTypes.image_edit.value:
            image_edit_request: Final = _REQUEST_FIELDS.validate_python(data)
            image_edit_file_ids: Final = _nested_file_ids(image_edit_request)
            await self.check_image_edit_file_ids_access(image_edit_file_ids, user_api_key_dict)
            if image_edit_file_ids:
                return {
                    **image_edit_request,
                    "model_file_id_mapping": await self.get_model_file_id_mapping(
                        image_edit_file_ids, user_api_key_dict.parent_otel_span
                    ),
                }
        elif call_type == CallTypes.acreate_batch.value:
            input_file_id = cast(Optional[str], data.get("input_file_id"))
            if input_file_id:
                await self.check_file_ids_access((input_file_id,), user_api_key_dict)
                if not _is_base64_encoded_unified_file_id(input_file_id):
                    await self.enforce_provider_file_access(input_file_id, user_api_key_dict)
                model_file_id_mapping = await self.get_model_file_id_mapping(
                    [input_file_id], user_api_key_dict.parent_otel_span
                )

                data["model_file_id_mapping"] = model_file_id_mapping
        elif (
            call_type == CallTypes.aretrieve_batch.value
            or call_type == CallTypes.acancel_batch.value
            or call_type == CallTypes.acancel_fine_tuning_job.value
            or call_type == CallTypes.aretrieve_fine_tuning_job.value
        ):
            accessor_key: Optional[str] = None
            retrieve_object_id: Optional[str] = None
            if call_type == CallTypes.aretrieve_batch.value or call_type == CallTypes.acancel_batch.value:
                accessor_key = "batch_id"
            elif (
                call_type == CallTypes.acancel_fine_tuning_job.value
                or call_type == CallTypes.aretrieve_fine_tuning_job.value
            ):
                accessor_key = "fine_tuning_job_id"

            if accessor_key:
                retrieve_object_id = cast(Optional[str], data.get(accessor_key))

            potential_llm_object_id = (
                _is_base64_encoded_unified_file_id(retrieve_object_id) if retrieve_object_id else False
            )
            if potential_llm_object_id and retrieve_object_id:
                ## VALIDATE USER HAS ACCESS TO THE OBJECT ##
                if not await self.can_user_call_unified_object_id(retrieve_object_id, user_api_key_dict):
                    raise HTTPException(
                        status_code=403,
                        detail=f"User {user_api_key_dict.user_id} does not have access to the object {retrieve_object_id}",
                    )

                ## for managed batch id - get the model id
                potential_model_id = get_model_id_from_unified_batch_id(potential_llm_object_id)
                if potential_model_id is None:
                    raise Exception(
                        f"LiteLLM Managed {accessor_key} with id={retrieve_object_id} is invalid - does not contain encoded model_id."
                    )
                data["model"] = potential_model_id
                data[accessor_key] = get_batch_id_from_unified_batch_id(potential_llm_object_id)
            elif retrieve_object_id and accessor_key == "batch_id":
                await self.enforce_batch_object_access(retrieve_object_id, user_api_key_dict)
        elif call_type in _MANAGED_RESPONSE_READ_CALL_TYPES:
            request: Final = _REQUEST_FIELDS.validate_python(data)
            if _addresses_a_proxy_issued_response(request):
                return _with_managed_background_marker(request)
        elif call_type == CallTypes.acreate_fine_tuning_job.value:
            fine_tuning_file_ids: Final = tuple(
                file_id
                for file_id in (data.get("training_file"), data.get("validation_file"))
                if isinstance(file_id, str) and file_id
            )
            await self.check_file_ids_access(fine_tuning_file_ids, user_api_key_dict)
            if fine_tuning_file_ids:
                data["model_file_id_mapping"] = await self.get_model_file_id_mapping(
                    fine_tuning_file_ids, user_api_key_dict.parent_otel_span
                )

        return data

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: List,
        messages: Optional[List[AllMessageValues]],
        request_kwargs: Optional[Dict] = None,
        parent_otel_span: Optional[Span] = None,
    ) -> List[dict[str, object]]:
        if request_kwargs is None:
            return healthy_deployments

        request: Final = cast(Mapping[str, object], request_kwargs)
        model_file_id_mapping: Final = cast(Mapping[str, Mapping[str, str]], request.get("model_file_id_mapping") or {})
        requested_file_ids: Final = (request.get(key) for key in _PROVIDER_FILE_ID_KEYS)
        model_ids_per_file: Final = tuple(
            frozenset(model_file_id_mapping[file_id])
            for file_id in requested_file_ids
            if isinstance(file_id, str) and file_id in model_file_id_mapping
        )
        allowed_model_ids: Final[frozenset[str]] = (
            model_ids_per_file[0].intersection(*model_ids_per_file[1:]) if model_ids_per_file else frozenset()
        )

        if len(allowed_model_ids) == 0:
            return healthy_deployments

        holders: Final[list[dict[str, object]]] = [
            deployment
            for deployment in healthy_deployments
            if deployment.get("model_info", {}).get("id") in allowed_model_ids
        ]
        return holders if holders or "input_file_id" in request else healthy_deployments

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: Optional[CallTypes]
    ) -> Optional[dict[str, object]]:
        """
        Allow modifying the request just before it's sent to the deployment.
        """
        if call_type is CallTypes.aimage_edit or call_type is CallTypes.image_edit:
            return _with_deployment_file_ids(kwargs)
        accessor_keys: Final = _PROVIDER_FILE_ID_KWARGS.get(call_type) if call_type else None
        if accessor_keys is None:
            return kwargs

        model_file_id_mapping = cast(Optional[Dict[str, Dict[str, str]]], kwargs.get("model_file_id_mapping"))
        model_id: Final = _deployment_model_id(kwargs)
        for accessor_key in accessor_keys:
            input_file_id = cast(Optional[str], kwargs.get(accessor_key))
            mapped_file_id: Optional[str] = None
            if input_file_id and model_file_id_mapping and model_id:
                mapped_file_id = model_file_id_mapping.get(input_file_id, {}).get(model_id, None)
            if mapped_file_id:
                kwargs[accessor_key] = mapped_file_id

        return kwargs

    def get_file_ids_from_messages(self, messages: List[AllMessageValues]) -> List[str]:
        return list(self._iter_file_ids_from_messages(messages))

    @staticmethod
    def _iter_file_ids_from_messages(messages: Sequence[AllMessageValues]) -> Iterator[str]:
        for message in messages:
            if not isinstance((role := _keyed_get(message, "role")), str) or role not in (
                "user",
                "system",
                "developer",
                "assistant",
                "tool",
                "function",
            ):
                continue
            if role == "assistant":
                yield from _gemini_assistant_image_file_ids(_keyed_get(message, "images"))
            if not _is_object_iterable(content := _keyed_get(message, "content")) or isinstance(
                content, (str, Mapping)
            ):
                continue
            for part in content:
                if (file_id := _chat_message_file_id(part, _FILE_ACCESS_PART_ROLES.get(role, role))) is not None:
                    yield file_id

    def get_file_ids_from_responses_input(self, input: Union[str, List[Dict[str, object]]]) -> List[str]:
        """
        Gets file ids from responses API input.

        The input can be:
        - A string (no files)
        - A list of input items, where each item can have:
          - type: "input_file" with file_id
          - content: a list whose parts of any type (input_file, input_image, input_video_reference) can have a file_id
          - output: a tool call output's list, whose parts of any type (input_audio, input_file) can have a file_id,
            or a computer call output's single screenshot object with a file_id
        """
        file_ids: List[str] = []

        if isinstance(input, str):
            return file_ids

        if not isinstance(input, list):
            return file_ids

        for item in input:
            if not isinstance(item, dict):
                continue

            # Check for direct input_file type
            if item.get("type") == "input_file":
                file_id = item.get("file_id")
                if isinstance(file_id, str) and file_id:
                    file_ids.append(file_id)

            for parts_field in ("content", "output"):
                field_value = item.get(parts_field)
                parts = [field_value] if isinstance(field_value, dict) else field_value
                if isinstance(parts, list):
                    for part in parts:
                        if isinstance(part, dict):
                            file_id = part.get("file_id")
                            if isinstance(file_id, str) and file_id:
                                file_ids.append(file_id)

        return file_ids

    def get_file_ids_from_responses_tools(self, tools: List[Dict[str, object]]) -> List[str]:
        """
        Gets file ids from responses API tools parameter.

        The tools can contain code_interpreter with container.file_ids:
        [
            {
                "type": "code_interpreter",
                "container": {"type": "auto", "file_ids": ["file-123", "file-456"]}
            }
        ]
        """
        file_ids: List[str] = []

        if not isinstance(tools, list):
            return file_ids

        for tool in tools:
            if not isinstance(tool, dict):
                continue

            # Check for code_interpreter with container file_ids
            if tool.get("type") == "code_interpreter":
                container = tool.get("container")
                if isinstance(container, dict):
                    container_file_ids = container.get("file_ids")
                    if isinstance(container_file_ids, list):
                        for file_id in container_file_ids:
                            if isinstance(file_id, str):
                                file_ids.append(file_id)

        return file_ids

    def get_vector_store_ids_from_file_search_tools(self, tools: List[Dict[str, object]]) -> List[str]:
        """
        Extract unified vector_store_ids from file_search tools.

        Only returns IDs that are LiteLLM-managed (base64 unified IDs).
        Native provider IDs are skipped — they have no LiteLLM access record.
        """
        from litellm.llms.base_llm.managed_resources.utils import (
            is_base64_encoded_unified_id,
        )

        vs_ids: List[str] = []
        if not isinstance(tools, list):
            return vs_ids

        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "file_search":
                continue
            vector_store_ids = tool.get("vector_store_ids")
            if not isinstance(vector_store_ids, list):
                continue
            for vs_id in vector_store_ids:
                if isinstance(vs_id, str) and is_base64_encoded_unified_id(vs_id):
                    vs_ids.append(vs_id)

        return vs_ids

    async def check_responses_vector_store_access(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
    ) -> None:
        tools: Final = data.get("tools")
        unified_vs_ids: Final = self.get_vector_store_ids_from_file_search_tools(
            [
                *(tools if isinstance(tools, list) else []),
                *map(dict, configuration_update_tool_definitions(data.get("input"))),
            ]
        )
        if unified_vs_ids:
            await self.check_vector_store_ids_access(unified_vs_ids, user_api_key_dict)

    async def check_vector_store_ids_access(
        self,
        vector_store_ids: List[str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """
        Verify the caller's team can access each LiteLLM-managed vector store.

        Batch-fetches vector stores from DB and checks team_id.
        Raises HTTPException(403) on the first access violation.
        Non-managed (native) IDs should already be filtered out before calling this.
        """
        from litellm.llms.base_llm.managed_resources.utils import (
            extract_unified_uuid_from_unified_id,
        )
        from litellm.proxy.auth.auth_checks import (
            get_managed_vector_store_rows_by_uuids,
        )
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if not vector_store_ids or prisma_client is None:
            return

        # Map each unified ID to its internal UUID for a single batch DB fetch
        uuid_to_unified: Dict[str, str] = {}
        for vs_id in vector_store_ids:
            uuid = extract_unified_uuid_from_unified_id(vs_id)
            if uuid:
                uuid_to_unified[uuid] = vs_id

        if not uuid_to_unified:
            return

        rows = await get_managed_vector_store_rows_by_uuids(
            uuids=list(uuid_to_unified.keys()),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        found_uuids = {row.vector_store_id for row in rows}

        created_stores: Final = proxy_logging_obj.get_proxy_hook("managed_vector_stores")
        for original_id in dict.fromkeys(vector_store_ids):
            uuid = extract_unified_uuid_from_unified_id(original_id)
            if not uuid or uuid in found_uuids:
                continue
            if isinstance(
                created_stores, _UnifiedVectorStoreAccessChecker
            ) and await created_stores.can_user_access_unified_resource_id(original_id, user_api_key_dict):
                continue
            raise HTTPException(
                status_code=403,
                detail=f"Vector store '{original_id}' not found or access denied.",
            )

        caller_team_id = user_api_key_dict.team_id
        for row in rows:
            vs_team_id = getattr(row, "team_id", None)
            if vs_team_id is not None and vs_team_id != caller_team_id:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Team '{caller_team_id}' does not have access to vector "
                        f"store '{row.vector_store_id}'. The store belongs to team "
                        f"'{vs_team_id}'."
                    ),
                )

    async def get_model_file_id_mapping(
        self, file_ids: Sequence[str], litellm_parent_otel_span: Span | None
    ) -> dict[str, dict[str, str]]:
        """
        Get model-specific file IDs for a list of proxy file IDs.
        Returns a dictionary mapping litellm_proxy/ file_id -> model_id -> model_file_id

        1. Get all the litellm_proxy/ file_ids from the messages
        2. For each file_id, search for cache keys matching the pattern file_id:*
        3. Return a dictionary of mappings of litellm_proxy/ file_id -> model_id -> model_file_id

        Example:
        {
            "litellm_proxy/file_id": {
                "model_id": "model_file_id"
            }
        }
        """

        file_id_mapping: Dict[str, Dict[str, str]] = {}
        litellm_managed_file_ids = []

        for file_id in file_ids:
            ## CHECK IF FILE ID IS MANAGED BY LITELM
            is_base64_unified_file_id = _is_base64_encoded_unified_file_id(file_id)
            if is_base64_unified_file_id:
                litellm_managed_file_ids.append(file_id)

        if litellm_managed_file_ids:
            # Get all cache keys matching the pattern file_id:*
            for file_id in litellm_managed_file_ids:
                # Search for any cache key starting with this file_id
                unified_file_object = await self.get_unified_file_id(file_id, litellm_parent_otel_span)

                if unified_file_object:
                    file_id_mapping[file_id] = unified_file_object.model_mappings

        return file_id_mapping

    async def create_file_for_each_model(
        self,
        llm_router: Optional[Router],
        _create_file_request: CreateFileRequest,
        target_model_names_list: List[str],
        litellm_parent_otel_span: Span | None,
    ) -> List[OpenAIFileObject]:
        if llm_router is None:
            raise Exception("LLM Router not initialized. Ensure models added to proxy.")
        responses: list[OpenAIFileObject] = []
        for model in target_model_names_list:
            if model in _targets_covered_by(responses):
                continue
            individual_response = await llm_router.acreate_file(
                model=model, target_model_names=tuple(target_model_names_list), **_create_file_request
            )
            responses.append(individual_response)

        return responses

    async def acreate_file(
        self,
        create_file_request: CreateFileRequest,
        llm_router: Router,
        target_model_names_list: List[str],
        litellm_parent_otel_span: Span | None,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> OpenAIFileObject:
        responses = await self.create_file_for_each_model(
            llm_router=llm_router,
            _create_file_request=create_file_request,
            target_model_names_list=target_model_names_list,
            litellm_parent_otel_span=litellm_parent_otel_span,
        )
        response = await PROXY_LiteLLMManagedFiles.return_unified_file_id(
            file_objects=responses,
            create_file_request=create_file_request,
            internal_usage_cache=self.internal_usage_cache,
            litellm_parent_otel_span=litellm_parent_otel_span,
            target_model_names_list=target_model_names_list,
        )

        uploads: Final = tuple(chain.from_iterable(map(_provider_uploads, responses)))
        kept_uploads: Final = tuple(upload for index, upload in enumerate(uploads) if _is_kept_upload(uploads, index))
        model_mappings: Final = {upload.model_id: upload.provider_file_id for upload in kept_uploads}

        await self.store_unified_file_id(
            file_id=response.id,
            file_object=response,
            litellm_parent_otel_span=litellm_parent_otel_span,
            model_mappings=model_mappings,
            user_api_key_dict=user_api_key_dict,
        )
        _start_deleting_redundant_uploads(
            llm_router, tuple(upload for upload in uploads[1:] if upload not in kept_uploads), create_file_request
        )

        # Emit Prometheus metrics for managed file creation
        prom_logger = self._get_prometheus_logger()
        if prom_logger:
            first_model = target_model_names_list[0] if target_model_names_list else None
            first_provider = ""
            if responses:
                first_provider = getattr(responses[0], "_hidden_params", {}).get("custom_llm_provider") or ""
            prom_logger.record_managed_file_created(
                model=first_model or "",
                api_provider=first_provider,
                user=user_api_key_dict.user_id or "",
                user_email=getattr(user_api_key_dict, "user_email", None) or "",
                api_key_alias=user_api_key_dict.key_alias or "",
            )
            if response.bytes and response.bytes > 0:
                prom_logger.record_managed_file_size(
                    size_bytes=response.bytes,
                    purpose=response.purpose or "batch",
                    file_type="input",
                    model=first_model,
                    api_provider=first_provider,
                    user=user_api_key_dict.user_id,
                )

        return response

    @staticmethod
    async def return_unified_file_id(
        file_objects: List[OpenAIFileObject],
        create_file_request: CreateFileRequest,
        internal_usage_cache: InternalUsageCache,
        litellm_parent_otel_span: Span | None,
        target_model_names_list: List[str],
    ) -> OpenAIFileObject:
        ## GET THE FILE TYPE FROM THE CREATE FILE REQUEST
        _, file_type = extract_file_metadata(create_file_request["file"])

        output_file_id = file_objects[0].id
        file_hidden_params: Final = cast(dict[str, object], getattr(file_objects[0], HIDDEN_PARAMS_ATTR))
        model_id = file_hidden_params.get("model_id")

        unified_file_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
            file_type,
            str(uuid.uuid4()),
            ",".join(target_model_names_list),
            output_file_id,
            model_id,
        )

        # Convert to URL-safe base64 and strip padding
        base64_unified_file_id = base64.urlsafe_b64encode(unified_file_id.encode()).decode().rstrip("=")

        ## CREATE RESPONSE OBJECT

        response = OpenAIFileObject(
            id=base64_unified_file_id,
            object="file",
            purpose=create_file_request["purpose"],
            created_at=file_objects[0].created_at,
            bytes=file_objects[0].bytes,
            filename=file_objects[0].filename,
            status="uploaded",
            expires_at=file_objects[0].expires_at,
        )

        return response

    def get_unified_generic_response_id(self, model_id: str, generic_response_id: str) -> str:
        unified_generic_response_id = SpecialEnums.LITELLM_MANAGED_GENERIC_RESPONSE_COMPLETE_STR.value.format(
            model_id, generic_response_id
        )
        return base64.urlsafe_b64encode(unified_generic_response_id.encode()).decode().rstrip("=")

    def get_unified_batch_id(self, batch_id: str, model_id: str) -> str:
        unified_batch_id = SpecialEnums.LITELLM_MANAGED_BATCH_COMPLETE_STR.value.format(model_id, batch_id)
        return base64.urlsafe_b64encode(unified_batch_id.encode()).decode().rstrip("=")

    def get_unified_output_file_id(
        self, output_file_id: str, model_id: str, model_name: Optional[str], file_type: str = "application/json"
    ) -> str:
        deterministic_uuid: Final = uuid5(uuid5(NAMESPACE_URL, model_id), output_file_id)
        unified_output_file_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
            file_type,
            str(deterministic_uuid),
            model_name or "",
            output_file_id,
            model_id,
        )
        return base64.urlsafe_b64encode(unified_output_file_id.encode()).decode().rstrip("=")

    def get_model_id_from_unified_file_id(self, file_id: str) -> str:
        return file_id.split("llm_output_file_model_id,")[1].split(";")[0]

    def get_output_file_id_from_unified_file_id(self, file_id: str) -> str:
        marker = "llm_output_file_id,"
        if marker not in file_id:
            raise ValueError(f"Unified id does not contain {marker!r}: {file_id[:80]!r}")
        return file_id.split(marker, 1)[1].split(";")[0]

    async def _store_batch(
        self,
        request_metadata: object,
        user_api_key_dict: UserAPIKeyAuth,
        response: LiteLLMBatch,
        response_hidden_params: Mapping[str, object],
    ) -> None:
        unified_file_id = response_hidden_params.get("unified_file_id")
        unified_batch_id = response_hidden_params.get("unified_batch_id")
        is_batch_create: Final = response_hidden_params.get(BATCH_CREATE_HIDDEN_PARAM) is True
        model_id = cast(str | None, response_hidden_params.get("model_id"))
        model_name = cast(str | None, response_hidden_params.get("model_name"))

        resolved_model_name = resolve_managed_output_file_model_name(
            unified_input_file_id=unified_file_id if isinstance(unified_file_id, str) else response.input_file_id,
            fallback_model_name=model_name,
        )
        original_response_id = response.id

        if (unified_batch_id or unified_file_id) and model_id:
            response.id = self.get_unified_batch_id(batch_id=response.id, model_id=model_id)

            # Handle both output_file_id and error_file_id
            for file_attr in ["output_file_id", "error_file_id"]:
                file_id_value: str | None = getattr(response, file_attr, None)
                if file_id_value and model_id:
                    decoded_output_file_id = _is_base64_encoded_unified_file_id(file_id_value)
                    if decoded_output_file_id and "llm_output_file_id," in decoded_output_file_id:
                        provider_file_id = self.get_output_file_id_from_unified_file_id(decoded_output_file_id)
                        unified_file_id = file_id_value
                    elif decoded_output_file_id:
                        verbose_logger.warning(
                            f"Skipping {file_attr}={file_id_value!r}: unified id is not a managed file output id"
                        )
                        continue
                    else:
                        provider_file_id = file_id_value
                        unified_file_id = self.get_unified_output_file_id(
                            output_file_id=provider_file_id,
                            model_id=model_id,
                            model_name=resolved_model_name,
                        )
                        setattr(response, file_attr, unified_file_id)

                    await self.store_batch_output_file(
                        unified_file_id=unified_file_id,
                        provider_file_id=provider_file_id,
                        model_id=model_id,
                        model_name=resolved_model_name,
                        owner=user_api_key_dict,
                        litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                    )
        keep_stored_status: Final = _status_would_hide_batch_from_cost_poller(request_metadata, response)
        await self.store_unified_object_id(
            unified_object_id=response.id,
            file_object=response,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            model_object_id=original_response_id,
            file_purpose="batch",
            user_api_key_dict=user_api_key_dict,
            request_tags=request_tags_from_metadata(request_metadata if isinstance(request_metadata, dict) else {}),
            persist_attribution=is_batch_create,
            create_if_missing=is_batch_create,
            creating_model_id=model_id if is_batch_create else None,
            keep_stored_status=keep_stored_status,
        )
        if not is_batch_create:
            await self.store_batch_output_file_ownership(
                response=response,
                litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            )

    async def async_post_call_success_hook(
        self, data: Dict, user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> LLMResponseTypes:
        if isinstance(response, LiteLLMBatch):
            decoded_batch_id: Final = _is_base64_encoded_unified_file_id(response.id)
            if decoded_batch_id and is_litellm_executed_batch(decoded_batch_id):
                return response
            response_hidden_params: Final = cast(dict[str, object], getattr(response, HIDDEN_PARAMS_ATTR))
            is_batch_create: Final = response_hidden_params.get(BATCH_CREATE_HIDDEN_PARAM) is True
            request_data: Final = cast(Mapping[str, object], data)
            request_metadata: Final = request_data.get("litellm_metadata")
            if not is_batch_create:
                await self._store_batch(request_metadata, user_api_key_dict, response, response_hidden_params)
                return response
            model_id = cast(Optional[str], response_hidden_params.get("model_id"))
            model_name = cast(Optional[str], response_hidden_params.get("model_name"))
            provider_batch_id: Final = response.id
            try:
                await self._store_batch(request_metadata, user_api_key_dict, response, response_hidden_params)
            except Exception as error:
                unsaved: Final = await _unsaved_batch_error(
                    provider_batch_id,
                    response_hidden_params,
                    user_api_key_dict,
                    request_data,
                    error,
                    self.prisma_client,
                    self._sleep,
                )
                raise unsaved from (CreatedButNotRecorded() if unsaved.may_still_run else None)

            prom_logger = self._get_prometheus_logger()
            if prom_logger:
                batch_provider = ""
                if model_name:
                    try:
                        from litellm.litellm_core_utils.get_llm_provider_logic import (
                            get_llm_provider,
                        )

                        _, batch_provider, _, _ = get_llm_provider(model=model_name)
                    except Exception:
                        if "/" in model_name:
                            batch_provider = model_name.split("/")[0]
                prom_logger.record_managed_batch_created(
                    model=model_name or "",
                    api_provider=batch_provider,
                    user=user_api_key_dict.user_id or "",
                    user_email=getattr(user_api_key_dict, "user_email", None) or "",
                    api_key_alias=user_api_key_dict.key_alias or "",
                )

        elif isinstance(response, LiteLLMFineTuningJob):
            ## Check if unified_file_id is in the response
            finetuning_response_hidden_params: Final = cast(  # cast-ok: preserve dynamic mapping behavior
                dict[str, object], getattr(response, HIDDEN_PARAMS_ATTR)
            )
            unified_file_id = finetuning_response_hidden_params.get("unified_file_id")
            unified_finetuning_job_id = finetuning_response_hidden_params.get("unified_finetuning_job_id")
            model_id = cast(Optional[str], finetuning_response_hidden_params.get("model_id"))
            original_response_id = response.id
            if (unified_file_id or unified_finetuning_job_id) and model_id:
                response.id = self.get_unified_generic_response_id(model_id=model_id, generic_response_id=response.id)
            await self.store_unified_object_id(
                unified_object_id=response.id,
                file_object=response,
                litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                model_object_id=original_response_id,
                file_purpose="fine-tune",
                user_api_key_dict=user_api_key_dict,
            )
        elif isinstance(response, AsyncCursorPage):
            """
            For listing files, filter for the ones created by the user
            """
            ## check if file object
            if hasattr(response, "data") and isinstance(response.data, list):
                if all(isinstance(file_object, FileObject) for file_object in response.data):
                    ## Get all file id's
                    ## Check which file id's were created by the user
                    ## Filter the response to only include the files created by the user
                    ## Return the filtered response
                    file_ids = [
                        file_object.id
                        for file_object in cast(List[FileObject], response.data)  # type: ignore
                    ]
                    user_created_file_ids = await self.get_user_created_file_ids(user_api_key_dict, file_ids)
                    ## Filter the response to only include the files created by the user
                    response.data = user_created_file_ids  # type: ignore
                    self._scope_list_page_cursors(response, user_created_file_ids)
                    return response
            return response
        return response

    @staticmethod
    def _scope_list_page_cursors(response: AsyncCursorPage, data: List[OpenAIFileObject]) -> None:
        """Rebuild ``first_id`` / ``last_id`` from the caller-scoped page.

        The upstream cursors point at rows that were just filtered out, so
        leaving them in place discloses other callers' file ids. ``has_more``
        is always cleared because ``after`` is never forwarded upstream, so
        no further page is reachable through the proxy.
        """
        if hasattr(response, "first_id"):
            response.first_id = data[0].id if data else None
        if hasattr(response, "last_id"):
            response.last_id = data[-1].id if data else None
        if hasattr(response, "has_more"):
            response.has_more = False

    async def afile_retrieve(
        self, file_id: str, litellm_parent_otel_span: Optional[Span], llm_router: Optional[Router] = None
    ) -> OpenAIFileObject:
        """Return public details for a managed file ID, refreshing a basic entry when possible."""
        stored_file_object = await self.get_unified_file_id(file_id, litellm_parent_otel_span)

        # Case 1 : This is not a managed file
        if not stored_file_object:
            raise Exception(f"LiteLLM Managed File object with id={file_id} not found")

        # Case 2: Managed file and the file object exists in the database
        # The stored file_object has the raw provider ID. Replace with the unified ID
        # so callers see a consistent ID (matching Case 3 which does response.id = file_id).
        if stored_file_object.file_object is not None:
            file_object: Final = stored_file_object.file_object
            if file_object.litellm_details_fallback and stored_file_object.model_mappings:
                try:
                    model_id, provider_file_id = next(iter(stored_file_object.model_mappings.items()))
                    refreshed_file_object, _ = await self._fetch_provider_file_object(
                        unified_file_id=file_id,
                        provider_file_id=provider_file_id,
                        model_id=model_id,
                        model_name=model_id,
                        llm_router=llm_router,
                    )
                    if refreshed_file_object is None:
                        return _public_file_object(file_object, file_id)
                    if not _is_xai_batch_output(
                        llm_router=llm_router if llm_router is not None else _proxy_llm_router(),
                        model_id=model_id,
                        model_name=model_id,
                        provider_file_id=provider_file_id,
                    ):
                        await self._save_refreshed_file_object(stored_file_object, refreshed_file_object)
                        return _public_file_object(refreshed_file_object, file_id)
                    saved_file_object: Final = await self._save_xai_refreshed_file_object(
                        stored_file_object, refreshed_file_object
                    )
                    return _public_file_object(
                        saved_file_object or _over_stored_object(refreshed_file_object, file_object), file_id
                    )
                except Exception as error:
                    verbose_logger.warning(
                        "Failed to refresh batch file object for "
                        f"file_id={sanitize_for_log(file_id)}: {sanitize_for_log(error)}"
                    )
            return _public_file_object(file_object, file_id)

        # Case 3: Managed file exists in the database but not the file object (for. e.g the batch task might not have run)
        # So we fetch the file object from the provider. We deliberately do not store the result to avoid interfering with batch cost tracking code.
        model_mapping: Final = next(iter(stored_file_object.model_mappings.items()), None)
        if model_mapping is None:
            raise Exception(
                f"LiteLLM Managed File object with id={file_id} has no file_object and no provider route to fetch it"
            )

        model_id, model_file_id = model_mapping
        try:
            response, fetch_route_available = await self._fetch_provider_file_object(
                unified_file_id=file_id,
                provider_file_id=model_file_id,
                model_id=model_id,
                model_name=model_id,
                llm_router=llm_router,
                raise_on_failure=True,
                allow_default_provider=True,
            )
        except Exception as e:
            raise Exception(f"Failed to retrieve file {file_id} from provider: {str(e)}") from e
        if not fetch_route_available:
            raise Exception(
                f"LiteLLM Managed File object with id={file_id} has no file_object and no provider route to fetch it"
            )
        if response is None:
            raise ValueError("Provider file details could not be retrieved")
        return _public_file_object(response, file_id)

    async def afile_list(
        self,
        purpose: Optional[str],
        litellm_parent_otel_span: Optional[Span],
        user_api_key_dict: UserAPIKeyAuth,
        limit: Optional[int] = None,
        after: Optional[str] = None,
        model_scope: Optional[FileListModelScope] = None,
        before: Optional[str] = None,
        **data: Dict,
    ) -> FileListPage:
        """List the managed files the caller owns, newest first.

        Pagination is keyset based on ``unified_file_id`` so a key that owns
        every file on the proxy still reads one bounded page at a time.
        ``after`` pages toward older files and ``before`` toward newer ones,
        each page still ordered newest first.
        Exact model keys are filtered in the query. A provider with a wildcard
        deployment can also match concrete model names saved at upload, so its
        listing resolves those names while paging through the caller's rows.
        Expiry and purpose are checked against the stored file object. Rows
        whose object will not parse drop out there too, so a chunk of rows can
        yield fewer matches than the page holds. Successive chunks are read
        until the page is full or the caller's rows run out, which keeps
        ``data`` non-empty while matches remain and its last id usable as the
        next cursor. A first chunk that fills the page costs one query; once a
        scan has to continue past it, the chunk widens to
        ``FILE_LIST_CONTINUATION_CHUNK_SIZE``, so the walk costs one query per
        that many rows instead of one per page. That bound is per query, not
        per request: a ``purpose`` filter matching nothing still reads every
        row that passes the query.
        """
        validate_file_list_limit(limit)
        validate_file_list_purpose(purpose)

        owner_filter: Final = build_owner_filter(user_api_key_dict)
        if owner_filter is None:
            return FileListPage.model_validate(build_list_page([]))

        if after and before:
            raise ProxyException(
                message="Pass either 'after' (or 'after_id') or 'before_id' when listing files, not both.",
                type="invalid_request_error",
                param="before_id",
                code=400,
                openai_code="invalid_value",
            )
        cursor_param: Final = "before_id" if before else "after"
        cursor: Final = before or after
        database: Final = _managed_database(self.prisma_client)
        if cursor:
            cursor_row = await database.litellm_managedfiletable.find_first(
                where={**owner_filter, "unified_file_id": cursor}
            )
            if cursor_row is None:
                raise ProxyException(
                    message=f"Invalid '{cursor_param}' cursor: no file found with id '{cursor}'.",
                    type="invalid_request_error",
                    param=cursor_param,
                    code=400,
                    openai_code="invalid_value",
                )

        if model_scope is not None and not model_scope.model_mapping_keys:
            return FileListPage.model_validate(build_list_page([]))

        now: Final = self._clock().timestamp()
        page_size: Final = min(limit or MAX_FILE_LIST_LIMIT, MAX_FILE_LIST_LIMIT)
        matches: Final[List[OpenAIFileObject]] = []
        cursor_id = cursor
        chunk_size = page_size + 1
        direction: Final[Literal["asc", "desc"]] = "asc" if before else "desc"

        while len(matches) <= page_size:
            cursor_args: _CursorPageArgs = {"cursor": {"unified_file_id": cursor_id}, "skip": 1} if cursor_id else {}
            chunk: Sequence[_ListedFileRow] = (
                await _scoped_file_rows(
                    database, owner_filter, model_scope.model_mapping_keys, cursor_id, direction, chunk_size
                )
                if model_scope is not None and model_scope.routes_uploaded_model_name is None
                else await database.litellm_managedfiletable.find_many(
                    where=owner_filter,
                    take=chunk_size,
                    order=[{"created_at": direction}, {"unified_file_id": direction}],
                    **cursor_args,
                )
            )
            matches.extend(
                _public_file_object(parsed_file_object, row.unified_file_id)
                for row in chunk
                if _file_in_scope(row, model_scope)
                and (parsed_file_object := _parse_managed_file_object(row.file_object, row.unified_file_id)) is not None
                # A row with several copies stores only the first copy's expiry.
                and (
                    len(row.model_mappings) > 1
                    or parsed_file_object.expires_at is None
                    or parsed_file_object.expires_at > now
                )
                and (purpose is None or parsed_file_object.purpose == purpose)
            )
            if len(chunk) < chunk_size:
                break
            cursor_id = chunk[-1].unified_file_id
            chunk_size = max(chunk_size, FILE_LIST_CONTINUATION_CHUNK_SIZE)

        page: Final = matches[:page_size]
        return FileListPage.model_validate(
            build_list_page(page[::-1] if before else page, has_more=len(matches) > page_size)
        )

    def _is_batch_polling_enabled(self) -> bool:
        """
        Check if batch cost tracking is actually enabled and running.
        Returns:
            bool: True if batch cost tracking is active, False otherwise
        """
        try:
            # Import here to avoid circular dependencies
            import litellm.proxy.proxy_server as proxy_server_module

            # Check if the scheduler has the batch cost checking job registered
            scheduler: Final[_SchedulerWithJobLookup | None] = getattr(proxy_server_module, "scheduler", None)
            if scheduler is None:
                return False

            # Check if the check_batch_cost_job exists in the scheduler
            try:
                job = scheduler.get_job("check_batch_cost_job")
                if job is not None:
                    return True
            except Exception:
                # Job not found or scheduler doesn't support get_job
                pass

            return False
        except Exception as e:
            verbose_logger.warning(f"Error checking batch polling configuration: {e}. Assuming disabled.")
            return False

    async def _get_batches_referencing_file(self, file_id: str) -> List[Dict[str, object]]:
        """
        Find batches that reference this file and still need cost tracking.
        Find batches that are in non-terminal state and have not yet been processed by CheckBatchCost.
        Args:
            file_id: The unified file ID to check

        Returns:
            List of batch objects referencing this file in non-terminal state
            (max 10 for error message display)
        """
        # Prepare list of file IDs to check (both unified and provider IDs)
        file_ids_to_check = [file_id]

        # Get model-specific file IDs for this unified file ID if it's a managed file
        try:
            model_file_id_mapping = await self.get_model_file_id_mapping([file_id], litellm_parent_otel_span=None)

            if model_file_id_mapping and file_id in model_file_id_mapping:
                # Add all provider file IDs for this unified file
                provider_file_ids = list(model_file_id_mapping[file_id].values())
                file_ids_to_check.extend(provider_file_ids)
        except Exception as e:
            verbose_logger.debug(
                f"Could not get model file ID mapping for {file_id}: {e}. Will only check unified file ID."
            )
        MAX_MATCHES_TO_RETURN = 10

        batches = await _managed_object_table(self.prisma_client).find_many(
            where={
                "file_purpose": "batch",
                "batch_processed": False,
                "status": {"not_in": ["failed", "expired", "cancelled", "stale_expired"]},
            },
            take=MAX_MATCHES_TO_RETURN,
            order={"created_at": "desc"},
        )

        input_file_cutoff: Final = self._clock() - timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS)
        referencing_batches: Final[list[dict[str, object]]] = []
        for batch in batches:
            try:
                # Parse the batch file_object to check for file references
                decoded_file_object = _decode_json_blob(batch.file_object)
                batch_data: Mapping[str, object] = (
                    decoded_file_object if isinstance(decoded_file_object, Mapping) else {}
                )

                # Extract file IDs from batch
                # Batches typically reference the unified file ID in input_file_id
                # Output and error files are generated by the provider
                input_file_id = batch_data.get("input_file_id") if batch.created_at >= input_file_cutoff else None
                output_file_id = batch_data.get("output_file_id")
                error_file_id = batch_data.get("error_file_id")

                referenced_file_ids = [fid for fid in [input_file_id, output_file_id, error_file_id] if fid]

                # Check if any referenced file ID matches the file we're trying to delete
                if any(ref_id in file_ids_to_check for ref_id in referenced_file_ids):
                    referencing_batches.append(
                        {
                            "batch_id": batch.unified_object_id,
                            "status": batch.status,
                            "created_at": batch.created_at,
                        }
                    )
            except Exception as e:
                verbose_logger.warning(f"Error parsing batch object {batch.unified_object_id}: {e}")
                continue

        return referencing_batches

    async def _check_file_deletion_allowed(self, file_id: str) -> None:
        """
        Check if file deletion should be blocked due to batch references.

        Blocks deletion if:
        1. File is referenced by any batch in non-terminal state, AND
        2. Batch polling is configured (user wants cost tracking)

        Args:
            file_id: The unified file ID to check

        Raises:
            HTTPException: If file deletion should be blocked
        """
        # Check if batch polling is enabled
        if not self._is_batch_polling_enabled():
            # Batch polling not configured, allow deletion
            return

        # Check if file is referenced by any non-terminal batches
        referencing_batches = await self._get_batches_referencing_file(file_id)

        if referencing_batches:
            # File is referenced by non-terminal batches and polling is enabled
            MAX_BATCHES_IN_ERROR = 5  # Limit batches shown in error message for readability

            # Show up to MAX_BATCHES_IN_ERROR in the error message
            batches_to_show = referencing_batches[:MAX_BATCHES_IN_ERROR]
            batch_statuses = [f"{b['batch_id']}: {b['status']}" for b in batches_to_show]

            # Determine the count message
            count_message = f"{len(referencing_batches)}"
            if len(referencing_batches) >= 10:  # MAX_MATCHES_TO_RETURN from _get_batches_referencing_file
                count_message = "10+"

            error_message = (
                f"Cannot delete file {file_id}. "
                f"The file is referenced by {count_message} batch(es) in non-terminal state"
            )

            # Add specific batch details if not too many
            if len(referencing_batches) <= MAX_BATCHES_IN_ERROR:
                error_message += f": {', '.join(batch_statuses)}. "
            else:
                error_message += f" (showing {MAX_BATCHES_IN_ERROR} most recent): {', '.join(batch_statuses)}. "

            error_message += (
                "To delete this file before complete cost tracking, please delete or cancel the referencing batch(es) first. "
                "Alternatively, wait for all batches to complete and for cost to be computed (batch_processed=true)."
            )

            # Record blocked deletion metric
            prom_logger = self._get_prometheus_logger()
            if prom_logger:
                prom_logger.record_managed_file_deleted(result="blocked")

            raise HTTPException(
                status_code=400,
                detail=error_message,
            )

    async def afile_delete(
        self,
        file_id: str,
        litellm_parent_otel_span: Optional[Span],
        llm_router: Router,
        **data: Dict,
    ) -> FileDeleted:

        # Check if file deletion should be blocked due to batch references
        await self._check_file_deletion_allowed(file_id)

        managed_file: Final = await self.get_unified_file_id(file_id, litellm_parent_otel_span)
        if managed_file is not None and managed_file.storage_backend and managed_file.storage_url:
            await self._delete_storage_backend_content(managed_file.storage_backend, managed_file.storage_url)
        else:
            await self._delete_provider_files(file_id, litellm_parent_otel_span, llm_router, data)

        await self.delete_unified_file_id(file_id, litellm_parent_otel_span)

        prom_logger = self._get_prometheus_logger()
        if prom_logger:
            prom_logger.record_managed_file_deleted(result="success")
        return FileDeleted(id=file_id, object="file", deleted=True)

    async def _delete_storage_backend_content(self, storage_backend_name: str, storage_url: str) -> None:
        try:
            storage_backend: Final = get_storage_backend(storage_backend_name, prisma_client=self.prisma_client)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Cannot delete the stored file content: {e}") from e
        await storage_backend.delete_file(storage_url)

    async def _delete_provider_files(
        self,
        file_id: str,
        litellm_parent_otel_span: Span | None,
        llm_router: Router,
        data: Mapping[str, object],
    ) -> None:
        model_file_id_mapping: Final = await self.get_model_file_id_mapping([file_id], litellm_parent_otel_span)
        specific_model_file_id_mapping: Final = model_file_id_mapping.get(file_id)
        if not specific_model_file_id_mapping:
            return
        for model_id, model_file_id in specific_model_file_id_mapping.items():
            await _delete_provider_file(llm_router, model_id, model_file_id, data)
        unrecorded_upload: Final = _carried_upload_missing_from(file_id, specific_model_file_id_mapping)
        delete_call_id: Final = data.get("litellm_call_id")
        if unrecorded_upload is not None:
            await _delete_redundant_upload(
                llm_router, unrecorded_upload, data, delete_call_id if isinstance(delete_call_id, str) else None
            )

    async def afile_content(
        self,
        file_id: str,
        litellm_parent_otel_span: Optional[Span],
        llm_router: Router,
        **data: Dict,
    ) -> HttpxBinaryResponseContent:
        """
        Get the content of a file from first model that has it
        """
        managed_file: Final = await self.get_unified_file_id(file_id, litellm_parent_otel_span)
        if managed_file is not None and managed_file.storage_backend and managed_file.storage_url:
            return await self._storage_backend_content(
                managed_file.storage_backend,
                managed_file.storage_url,
                managed_file.file_object.purpose if managed_file.file_object else None,
            )

        model_file_id_mapping = data.pop("model_file_id_mapping", None)
        model_file_id_mapping = model_file_id_mapping or await self.get_model_file_id_mapping(
            [file_id], litellm_parent_otel_span
        )

        specific_model_file_id_mapping = model_file_id_mapping.get(file_id)

        if specific_model_file_id_mapping:
            exception_dict = {}
            for model_id, provider_file_id in specific_model_file_id_mapping.items():
                try:
                    return cast(
                        HttpxBinaryResponseContent,
                        await llm_router.afile_content(
                            model=model_id,
                            file_id=provider_file_id,
                            **cast(
                                _RouterFileCallKwargs,
                                {
                                    **data,
                                    **(
                                        stored_s3_bucket_kwargs(provider_file_id)
                                        if isinstance(provider_file_id, str)
                                        else {}
                                    ),
                                },
                            ),
                        ),
                    )
                except Exception as e:
                    exception_dict[model_id] = str(e)
            raise Exception(
                f"LiteLLM Managed File object with id={file_id} not found. Checked model id's: {specific_model_file_id_mapping.keys()}. Errors: {exception_dict}"
            )
        else:
            raise Exception(f"LiteLLM Managed File object with id={file_id} not found")

    async def _storage_backend_content(
        self, storage_backend_name: str, storage_url: str, purpose: str | None
    ) -> HttpxBinaryResponseContent:
        storage_backend: Final = get_storage_backend(storage_backend_name, prisma_client=self.prisma_client)
        content: Final = await storage_backend.download_file(storage_url)
        return HttpxBinaryResponseContent(
            response=httpx.Response(status_code=httpx.codes.OK, content=content),
            batch_input_format=BatchInputFormat.OPENAI if purpose == "batch" else BatchInputFormat.UNKNOWN,
        )

    async def _stored_files(
        self, file_ids: Sequence[str], litellm_parent_otel_span: Span | None
    ) -> dict[str, _StoredFile]:
        """Download the files that only a storage backend holds, since no provider has a copy of them."""
        stored_files: Final[dict[str, _StoredFile]] = {}
        for file_id in file_ids:
            if not _is_base64_encoded_unified_file_id(file_id):
                continue

            db_file = await self.get_unified_file_id(file_id, litellm_parent_otel_span)

            if not db_file or not db_file.storage_backend or not db_file.storage_url:
                continue

            try:
                try:
                    storage_backend = get_storage_backend(db_file.storage_backend, prisma_client=self.prisma_client)
                except ValueError as e:
                    verbose_logger.warning(
                        f"Storage backend '{db_file.storage_backend}' error for file {file_id}: {str(e)}"
                    )
                    continue

                file_content = await storage_backend.download_file(db_file.storage_url)
                content_type = self._get_content_type_from_file_object(
                    db_file.file_object.model_dump() if db_file.file_object else None
                )
                stored_files[file_id] = _StoredFile(
                    data_uri=f"data:{content_type};base64,{base64.b64encode(file_content).decode('utf-8')}",
                    content_type=content_type,
                    filename=db_file.file_object.filename if db_file.file_object else None,
                )
            except Exception as e:
                verbose_logger.exception(f"Error converting file {file_id} from storage backend to base64: {str(e)}")
                continue
        return stored_files

    async def _convert_storage_files_to_base64(
        self,
        messages: List[AllMessageValues],
        file_ids: List[str],
        litellm_parent_otel_span: Optional[Span],
    ) -> None:
        for file_id, stored in (await self._stored_files(file_ids, litellm_parent_otel_span)).items():
            self._update_messages_with_base64_data(
                messages, file_id, stored.data_uri, stored.content_type, filename=stored.filename
            )

    def _get_content_type_from_file_object(self, file_object: object) -> str:
        """
        Determine content type from file object.

        Uses the MIME type utility for consistent detection and normalization.

        Args:
            file_object: The file object from the database (can be dict, JSON string, or None)

        Returns:
            str: MIME type (defaults to "application/octet-stream" if cannot be determined)
        """
        # Use utility function for detection
        content_type = get_content_type_from_file_object(file_object)

        # Normalize for Gemini/Vertex AI (requires image/jpeg, not image/jpg)
        content_type = normalize_mime_type_for_provider(content_type, provider="gemini")

        return content_type

    def _update_messages_with_base64_data(
        self,
        messages: List[AllMessageValues],
        file_id: str,
        base64_data_uri: str,
        content_type: str,
        filename: str | None = None,
    ) -> None:
        """
        Update messages to replace file_id with base64 data URI.

        Args:
            messages: List of messages to update
            file_id: The file ID to replace
            base64_data_uri: The base64 data URI to use as replacement
            content_type: The MIME type of the file (e.g., "image/jpeg", "application/pdf")
            filename: The uploaded file's name, which Azure OpenAI requires next to inline file data
        """
        for message in messages:
            if message.get("role") == "user":
                content = message.get("content")
                if content and isinstance(content, list):
                    for element in content:
                        if element.get("type") == "file":
                            file_element = cast(ChatCompletionFileObject, element)
                            file_element_file = file_element.get("file", {})

                            if file_element_file.get("file_id") == file_id:
                                # Replace file_id with base64 data
                                file_element_file["file_data"] = base64_data_uri
                                # Set format to help Gemini determine mime type
                                file_element_file["format"] = content_type
                                if filename and not file_element_file.get("filename"):
                                    file_element_file["filename"] = filename
                                # Remove file_id to ensure only file_data is used
                                file_element_file.pop("file_id", None)

                                verbose_logger.debug(
                                    f"Converted file {file_id} from storage backend to base64 with format {content_type}"
                                )


PROXY_LiteLLMManagedFiles = _PROXY_LiteLLMManagedFiles
